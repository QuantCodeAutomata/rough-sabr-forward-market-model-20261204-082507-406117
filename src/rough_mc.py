"""Monte Carlo pricing of the rough Bergomi-type forward swap model (paper Eq. (23)).

dS = sqrt(V) S dW,  V_t = v(t) exp(kappa Y_t - kappa^2 t^{2H}/(4H)),  Y_t = int_0^t (t-s)^{H-1/2} dW0_s,
d<W0, W> = rho dt.  Y is simulated with the hybrid scheme of Bennedsen, Lunde and Pakkanen (2017)
(kappa = 1).  The orthogonal component of W is integrated analytically (conditional Black-Scholes
pricing given the volatility path), and Black-Scholes paths with constant volatility serve as
control variates (paper Section 6.1).  Everything is expressed for S_0 = 1 and relative strikes.
"""

import math
from typing import Callable, Dict, Optional

import numba as nb
import numpy as np

from src import config
from src.black import black_call, implied_vol

_CHUNK = 20_000


@nb.njit(inline="always", cache=True)
def _ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / 1.4142135623730951))


@nb.njit(inline="always", cache=True)
def _bs(f: float, k: float, w2: float) -> float:
    """Black call with unit-free total variance w2 = sigma^2 T."""
    if w2 < 1e-14:
        return max(f - k, 0.0)
    w = math.sqrt(w2)
    d1 = (math.log(f / k) + 0.5 * w2) / w
    return f * _ncdf(d1) - k * _ncdf(d1 - w)


@nb.njit(parallel=True, fastmath=True, cache=True)
def _kernel(G, Y, sqrt_v, logfac, dt, ys, kappa, rho, strikes, sig0, out_model, out_cv):
    n_paths, n = G.shape
    n_k = strikes.shape[0]
    sdt = math.sqrt(dt)
    horizon = dt * n
    r2 = 1.0 - rho * rho
    for p in nb.prange(n_paths):
        i1 = 0.0
        a = 0.0
        w0 = 0.0
        for i in range(n):
            e = logfac[i]
            if i > 0:
                e += kappa * ys * Y[p, i - 1]
            sv = sqrt_v[i] * math.exp(0.5 * e)
            g = sdt * G[p, i]
            i1 += sv * g
            a += sv * sv * dt
            w0 += g
        s1 = math.exp(rho * i1 - 0.5 * rho * rho * a)
        wm = r2 * a
        s1c = math.exp(rho * sig0 * w0 - 0.5 * rho * rho * sig0 * sig0 * horizon)
        wc = r2 * sig0 * sig0 * horizon
        for m in range(n_k):
            out_model[p, m] = _bs(s1, strikes[m], wm)
            out_cv[p, m] = _bs(s1c, strikes[m], wc)


def hybrid_weights(h: float, n: int) -> np.ndarray:
    """Unit-step hybrid-scheme weight matrix W[m, j] = w_{j-m+1} (j >= m), w_k = (k^{H+1/2}-(k-1)^{H+1/2})/(H+1/2)."""
    a1 = h + 0.5
    k = np.arange(1, n + 1, dtype=float)
    w = (k ** a1 - (k - 1.0) ** a1) / a1
    mat = np.zeros((n, n))
    for lag in range(n):
        idx = np.arange(n - lag)
        mat[idx, idx + lag] = w[lag]
    return mat


class NoiseBank:
    """Common random numbers: standard normal increments G and the hybrid-scheme Volterra paths."""

    def __init__(self, n_paths: int, n_steps: int = config.N_STEPS, seed: int = config.MC_SEED):
        self.n_paths, self.n_steps, self.seed = n_paths, n_steps, seed
        rng = np.random.default_rng(seed)
        self.G = np.empty((n_paths, n_steps), dtype=np.float32)
        for s in range(0, n_paths, _CHUNK):
            e = min(s + _CHUNK, n_paths)
            self.G[s:e] = rng.standard_normal((e - s, n_steps), dtype=np.float32)
        self.Y = np.empty_like(self.G)
        self.h: Optional[float] = None

    def set_hurst(self, h: float) -> None:
        """(Re)build the unit-step Volterra paths Y for Hurst exponent h with the stored G."""
        if self.h == h:
            return
        n = self.n_steps
        w = hybrid_weights(h, n).astype(np.float32)
        c = math.sqrt(1.0 / (2.0 * h) - (1.0 / (h + 0.5)) ** 2)  # residual std of the exact last-interval integral
        rng = np.random.default_rng(self.seed + 1)
        for s in range(0, self.n_paths, _CHUNK):
            e = min(s + _CHUNK, self.n_paths)
            z = rng.standard_normal((e - s, n), dtype=np.float32)
            self.Y[s:e] = self.G[s:e] @ w + np.float32(c) * z
        self.h = h


def price_rough_bergomi(bank: NoiseBank, expiry: float, v_fn: Callable[[np.ndarray], np.ndarray],
                        kappa: float, rho: float, rel_strikes: np.ndarray, sig0: float,
                        n_paths: Optional[int] = None) -> Dict[str, np.ndarray]:
    """Call prices (S_0 = 1) of model (23) at relative strikes, with Black-Scholes control variate.

    ``v_fn`` maps the time grid (years) to the forward-variance curve v(t); ``sig0`` is the
    constant volatility of the control-variate Black-Scholes paths. Returns prices, standard
    errors and implied volatilities. ``bank.set_hurst`` must have been called.
    """
    h = bank.h
    assert h is not None, "call bank.set_hurst first"
    n = bank.n_steps
    npaths = n_paths or bank.n_paths
    dt = expiry / n
    t = dt * np.arange(n)
    v = np.asarray(v_fn(t), dtype=np.float64)
    assert v.shape == (n,) and np.all(v > 0)
    logfac = -kappa ** 2 * t ** (2.0 * h) / (4.0 * h)
    ks = np.atleast_1d(np.asarray(rel_strikes, dtype=np.float64))
    out_m = np.empty((npaths, len(ks)))
    out_c = np.empty((npaths, len(ks)))
    _kernel(bank.G[:npaths], bank.Y[:npaths], np.sqrt(v), logfac, dt, dt ** h, kappa, rho, ks, sig0, out_m, out_c)
    diff = out_m - out_c
    cv_exact = black_call(1.0, ks, np.full(len(ks), sig0 ** 2 * expiry))
    price = diff.mean(axis=0) + cv_exact
    se = diff.std(axis=0, ddof=1) / math.sqrt(npaths)
    iv = implied_vol(price, 1.0, ks, expiry)
    return {"price": price, "se": se, "iv": iv}


def iv_error_band(res: Dict[str, np.ndarray], rel_strikes: np.ndarray, expiry: float,
                  n_std: float = config.N_STD_ERRBAR) -> np.ndarray:
    """Half-width of the +/- n_std standard-deviation band of the implied vol (price error mapped through the inversion)."""
    ks = np.atleast_1d(rel_strikes)
    hi = implied_vol(res["price"] + n_std * res["se"], 1.0, ks, expiry)
    lo = implied_vol(res["price"] - n_std * res["se"], 1.0, ks, expiry)
    return 0.5 * np.abs(hi - lo)
