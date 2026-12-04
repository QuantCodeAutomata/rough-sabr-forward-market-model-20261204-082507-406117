"""Monte Carlo pricing of swaptions under the full rough SABR forward market model (paper Eq. (15), (20), Appendix A, C).

The model is simulated under the terminal forward measure Q^{T_N}, where (Appendix C)
    dR^j = gamma_j eta_j(R^j) sqrt(V^j) dW^{j,dagger},   log V^j = log xi_j(t) - (1/2) int zeta^2 + int zeta dWbar,
with eta_j(r) = r, and, from Appendix A (Eq. (33)), the drift of the correlated driver W^j under Q^{T_N} is
    -sum_{i>j} theta_i/(1 + theta_i R^i) gamma_i eta_i(R^i) sqrt(V^i) rho_ij dt.
All V^j share the single hybrid-scheme fractional integral of the common volatility driver W^0.

Public signatures
-----------------
chol_psd(corr) -> ndarray                         lower-triangular factor of a PSD correlation matrix (W^0 first)
fmm_swaptions(bank, mkt, params, corr, expiry, tenors, n_paths, seed=...) ->
    {tenor: dict(price, se, iv, rel_k, err)}      prices per unit annuity at S_0-relative strikes
"""

import math
from typing import Dict, List, Sequence

import numba as nb
import numpy as np

from src import config
from src.black import implied_vol
from src.market import smile_inputs
from src.model import xi_curve
from src.rough_mc import NoiseBank, iv_error_band

_CHUNK = 50_000


def chol_psd(corr: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Cholesky factor of a positive semidefinite matrix; a (numerically) zero pivot yields a zero column."""
    n = corr.shape[0]
    low = np.zeros((n, n))
    for j in range(n):
        d = corr[j, j] - np.dot(low[j, :j], low[j, :j])
        if d <= tol:
            continue
        low[j, j] = math.sqrt(d)
        for i in range(j + 1, n):
            low[i, j] = (corr[i, j] - np.dot(low[i, :j], low[j, :j])) / low[j, j]
    return low


@nb.njit(parallel=True, fastmath=True, cache=True)
def _simulate(G, Y, sx, logfac, dt, ys, kappa, r0, low, rho_rr, seed, j_idx, strikes, k_start, out_x, out_c):
    """Simulate rates I+1..N to T_I and record swaption payoffs (per unit of Q^{T_N} numeraire) and martingale controls.

    sx[a, i] = sqrt(xi_{I+1+a}(t_i)); low[a, k] = factor of W^{I+1+a} on independent normals k = 0..(width-1)
    (k = 0 is the volatility driver driving G); rho_rr is the correlation matrix of the simulated rates.
    j_idx[s] = a-index of the last rate J of swaption s; its strikes are strikes[k_start[s]:k_start[s+1]].
    out_c[p, 0] = 1/P(T_I,T_N) and out_c[p, 1+b] = P(T_I,T_{I+1+b})/P(T_I,T_N), b = 0..m-1.
    """
    n_paths, n = G.shape
    m = sx.shape[0]
    width = low.shape[1]
    sdt = math.sqrt(dt)
    n_s = j_idx.shape[0]
    for p in nb.prange(n_paths):
        np.random.seed(seed + p)
        logr = np.empty(m)
        sig = np.empty(m)
        c = np.empty(m)
        dw = np.empty(m)
        z = np.empty(width)
        for a in range(m):
            logr[a] = math.log(r0[a])
        for i in range(n):
            e = logfac[i]
            if i > 0:
                e += kappa * ys * Y[p, i - 1]
            f = math.exp(0.5 * e)
            z[0] = G[p, i]
            for k in range(1, width):
                z[k] = np.random.standard_normal()
            for a in range(m):
                sig[a] = sx[a, i] * f
                r = math.exp(logr[a])
                c[a] = sig[a] * r / (1.0 + r)
                s = 0.0
                for k in range(width):
                    s += low[a, k] * z[k]
                dw[a] = s * sdt
            for a in range(m):
                drift = 0.0
                for b in range(a + 1, m):
                    drift += c[b] * rho_rr[a, b]
                logr[a] += (-sig[a] * drift - 0.5 * sig[a] * sig[a]) * dt + sig[a] * dw[a]
        # discount factors at T_I
        pn = 1.0
        pj = np.empty(m)
        for a in range(m):
            pn /= 1.0 + math.exp(logr[a])
            pj[a] = pn
        out_c[p, 0] = 1.0 / pn
        for a in range(m):
            out_c[p, 1 + a] = pj[a] / pn
        for s_i in range(n_s):
            jj = j_idx[s_i]
            ann = 0.0
            for a in range(jj + 1):
                ann += pj[a]
            swap = (1.0 - pj[jj]) / ann
            for kk in range(k_start[s_i], k_start[s_i + 1]):
                out_x[p, kk] = max(swap - strikes[kk], 0.0) * ann / pn


def fmm_swaptions(bank: NoiseBank, mkt: Dict[str, object], params: Dict[str, object], corr: np.ndarray,
                  expiry: int, tenors: Sequence[int], n_paths: int, seed: int = config.MC_SEED + 7
                  ) -> Dict[int, Dict[str, np.ndarray]]:
    """Swaption prices of all (expiry x tenor) smiles of one expiry from one FMM simulation.

    Control variates: the martingales P(T_I, T_j)/P(T_I, T_N) (known means P_0(T_j)/P_0(T_N)) are regressed
    out of every payoff (this replaces the Black-Scholes control variates, which are specific to model (23))."""
    n_t = config.N_TENORS
    h = bank.h
    assert h is not None and n_paths <= bank.n_paths
    n = bank.n_steps
    m = n_t - expiry
    dt = expiry / n
    t = dt * np.arange(n)
    idx = list(range(expiry + 1, n_t + 1))
    sx = np.array([np.sqrt(xi_curve(j, t, params["alpha"], params["rho0"], params["r0"], params["kappa"], h))
                   for j in idx])
    logfac = -params["kappa"] ** 2 * t ** (2.0 * h) / (4.0 * h)
    low_full = chol_psd(corr)
    low = np.ascontiguousarray(low_full[np.array(idx), : n_t + 1])
    rho_rr = np.ascontiguousarray(corr[np.ix_(idx, idx)])
    r0 = np.array([params["r0"][j] for j in idx])
    smiles = {tn: smile_inputs(mkt, expiry, tn) for tn in tenors}
    j_idx = np.array([expiry + tn - (expiry + 1) for tn in tenors], dtype=np.int64)
    strikes, k_start = [], [0]
    for tn in tenors:
        sm = smiles[tn]
        strikes.extend(list(sm["S0"] * sm["rel_k"]))
        k_start.append(len(strikes))
    strikes = np.array(strikes)
    k_start = np.array(k_start, dtype=np.int64)
    n_x = len(strikes)
    n_c = m + 1
    known = np.array([mkt["P"][expiry] / mkt["P"][n_t]] + [mkt["P"][j] / mkt["P"][n_t] for j in idx])

    sum_c, sum_x = np.zeros(n_c), np.zeros(n_x)
    s_cc, s_cx, s_xx = np.zeros((n_c, n_c)), np.zeros((n_c, n_x)), np.zeros(n_x)
    done = 0
    while done < n_paths:
        e = min(done + _CHUNK, n_paths)
        out_x = np.zeros((e - done, n_x))
        out_c = np.zeros((e - done, n_c))
        _simulate(bank.G[done:e], bank.Y[done:e], sx, logfac, dt, dt ** h, params["kappa"], r0, low, rho_rr,
                  seed + done, j_idx, strikes, k_start, out_x, out_c)
        sum_c += out_c.sum(0)
        sum_x += out_x.sum(0)
        s_cc += out_c.T @ out_c
        s_cx += out_c.T @ out_x
        s_xx += (out_x ** 2).sum(0)
        done = e
    mean_c, mean_x = sum_c / n_paths, sum_x / n_paths
    cov_cc = (s_cc - n_paths * np.outer(mean_c, mean_c)) / (n_paths - 1)
    cov_cx = (s_cx - n_paths * np.outer(mean_c, mean_x)) / (n_paths - 1)
    var_x = (s_xx - n_paths * mean_x ** 2) / (n_paths - 1)
    beta = np.linalg.lstsq(cov_cc, cov_cx, rcond=1e-12)[0]
    est = mean_x - beta.T @ (mean_c - known)
    var_res = np.maximum(var_x - np.einsum("cx,cx->x", beta, cov_cx), 0.0)
    price = est * mkt["P"][n_t]
    se = np.sqrt(var_res / n_paths) * mkt["P"][n_t]
    out: Dict[int, Dict[str, np.ndarray]] = {}
    for s_i, tn in enumerate(tenors):
        sl = slice(k_start[s_i], k_start[s_i + 1])
        sm = smiles[tn]
        res = {"price": price[sl] / (sm["A0"] * sm["S0"]), "se": se[sl] / (sm["A0"] * sm["S0"])}
        res["iv"] = implied_vol(res["price"], 1.0, sm["rel_k"], float(expiry))
        res["err"] = iv_error_band(res, sm["rel_k"], float(expiry))
        res["rel_k"] = sm["rel_k"]
        out[tn] = res
    return out
