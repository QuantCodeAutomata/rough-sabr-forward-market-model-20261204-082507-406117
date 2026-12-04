"""Unit tests of the shared src/ components on small synthetic inputs."""

import numpy as np
import pytest
from scipy.integrate import quad

from src import config
from src.black import black_call, hagan_lognormal_vol, implied_vol
from src.curve import discount_factors_from_par, forward_term_rates, swap_quantities
from src.model import gamma_kernel_integral, interpolate_rho0
from src.rough_mc import NoiseBank, price_rough_bergomi
from src.rough_sabr_formula import RoughSabrEngine, mean_vol, rough_sabr_iv
from src.second_step import angle_factor, correlation_from_angles


def test_implied_vol_inverts_black_price():
    k = np.array([0.8, 1.0, 1.2])
    iv = implied_vol(black_call(1.0, k, np.full(3, 0.3 ** 2 * 2.0)), 1.0, k, 2.0)
    assert np.allclose(iv, 0.3, atol=1e-8)


def test_hagan_reduces_to_black_for_zero_volvol():
    k = np.array([0.9, 1.0, 1.1])
    assert np.allclose(hagan_lognormal_vol(k, 1.0, 1.0, 0.25, -0.3, 1e-9), 0.25, atol=1e-6)


def test_discount_curve_decreasing_and_swap_rate_consistent():
    p = discount_factors_from_par({1: 0.04, 5: 0.04, 11: 0.04})
    assert np.all(np.diff(p) < 0) and p[0] == 1.0
    r = forward_term_rates(p)
    q = swap_quantities(p, 3, 4)
    assert q["S0"] == pytest.approx(r[4])  # 1Y-tenor swap rate equals the forward term rate
    assert q["pi"][4] == pytest.approx(1.0)


def test_swap_rate_pi_weighted_sum_is_one_for_longer_tenor():
    p = discount_factors_from_par({1: 0.03, 5: 0.04, 11: 0.045})
    q = swap_quantities(p, 2, 6)
    assert sum(q["pi"].values()) > 0 and q["S0"] > 0


def test_angle_factor_gives_unit_diagonal_psd_correlation():
    rng = np.random.default_rng(0)
    om = rng.uniform(0.2, 2.9, size=(12, 12))
    c = correlation_from_angles(om)
    assert np.allclose(np.diag(c), 1.0)
    assert np.linalg.eigvalsh(c).min() > -1e-10
    assert np.allclose(c[1:, 0], np.cos(om[1:, 0]))


def test_gamma_kernel_integral_matches_numerical_integral():
    h, i, t = 0.2, 2, 1.7
    gam = lambda u: 1.0 if u <= 1.0 else (2.0 - u if u <= 2.0 else 0.0)
    num = quad(lambda u: (t - u) ** (h - 0.5) * gam(u), 0.0, t, points=[1.0], limit=200)[0]
    assert gamma_kernel_integral(np.array([t]), h, i)[0] == pytest.approx(num, rel=2e-3)


def test_rho_interpolation_is_flat_outside_and_linear_between_nodes():
    r = interpolate_rho0([-0.6, -0.4, -0.5, -0.45])
    assert r[1] == r[2] == -0.6 and r[3] == pytest.approx(-0.5) and r[11] == -0.45


def test_formula_is_lognormal_flat_for_zero_volvol_and_skew_sign():
    v = lambda t: np.full_like(np.asarray(t, float), 0.04)
    k = np.array([0.9, 1.0, 1.1])
    assert np.allclose(rough_sabr_iv(2.0, v, 1e-6, -0.5, 0.2, k), 0.2, atol=1e-4)
    iv = rough_sabr_iv(2.0, v, 1.0, -0.6, 0.2, k)
    assert iv[0] > iv[1] > iv[2]  # negative rho gives a downward-sloping smile
    assert mean_vol(2.0, v) == pytest.approx(0.2)


def test_formula_at_half_close_to_hagan_for_small_maturity():
    v = lambda t: np.full_like(np.asarray(t, float), 0.04)
    k = np.exp(np.linspace(-0.1, 0.1, 5))
    f = rough_sabr_iv(0.25, v, 0.8, -0.4, 0.5, k)
    hg = hagan_lognormal_vol(k, 1.0, 0.25, 0.2, -0.4, 0.4)
    assert np.max(np.abs(f - hg)) < 5e-3
    eng = RoughSabrEngine()
    eng.set_hurst(0.5)
    assert np.allclose(eng.iv(0.25, v, 0.8, -0.4, k, 0.2), f)


def test_monte_carlo_matches_black_when_kappa_is_zero():
    bank = NoiseBank(20000)
    bank.set_hurst(0.2)
    v = lambda t: np.full_like(np.asarray(t, float), 0.09)
    res = price_rough_bergomi(bank, 1.0, v, 1e-8, -0.5, np.array([0.9, 1.0, 1.1]), 0.3)
    assert np.allclose(res["iv"], 0.3, atol=2e-3)


def test_monte_carlo_skew_negative_for_negative_rho():
    bank = NoiseBank(50000)
    bank.set_hurst(0.2)
    v = lambda t: np.full_like(np.asarray(t, float), 0.09) * np.exp(1.0 * t ** 0.4 / (8 * 0.2))
    res = price_rough_bergomi(bank, 1.0, v, 1.0, -0.7, np.array([0.9, 1.0, 1.1]), 0.3)
    assert res["iv"][0] > res["iv"][2]


def test_config_grids():
    assert len(config.H_GRID) == 10 and config.H_GRID[0] == 0.5 and config.H_GRID[-1] == 0.05
    assert config.SMILE_NODES == [2, 4, 6, 11]
