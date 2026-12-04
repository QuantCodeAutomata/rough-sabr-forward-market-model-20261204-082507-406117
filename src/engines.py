"""Pricing engines for the mapped forward swap model (23) behind one interface.

Public signatures
-----------------
McEngine(bank, n_paths).iv(expiry, v_fn, kappa, rho, rel_k, sig0) -> ndarray of lognormal implied vols
McEngine.set_hurst(h) -> None
(the rough SABR formula engine of Appendix B lives in src/rough_sabr_formula.py with the same ``iv`` method)

``v_fn`` maps a time grid (years) to the forward-variance curve v(t) of (23); ``sig0`` is the
control-variate volatility (the Monte Carlo engine only); ``rel_k`` are strikes K / S_0.
"""

from typing import Callable, Optional

import numpy as np

from src.rough_mc import NoiseBank, price_rough_bergomi


class McEngine:
    """Hybrid-scheme Monte Carlo with Black-Scholes control variates (paper Section 6.1)."""

    def __init__(self, bank: NoiseBank, n_paths: Optional[int] = None):
        self.bank = bank
        self.n_paths = n_paths

    @property
    def h(self) -> Optional[float]:
        return self.bank.h

    def set_hurst(self, h: float) -> None:
        self.bank.set_hurst(h)

    def with_paths(self, n_paths: Optional[int]) -> "McEngine":
        """Same noise, different number of paths."""
        return McEngine(self.bank, n_paths)

    def iv(self, expiry: float, v_fn: Callable[[np.ndarray], np.ndarray], kappa: float, rho: float,
           rel_k: np.ndarray, sig0: float) -> np.ndarray:
        return price_rough_bergomi(self.bank, expiry, v_fn, kappa, rho, rel_k, sig0, self.n_paths)["iv"]

    def result(self, expiry: float, v_fn: Callable[[np.ndarray], np.ndarray], kappa: float, rho: float,
               rel_k: np.ndarray, sig0: float) -> dict:
        """Full output (price, se, iv)."""
        return price_rough_bergomi(self.bank, expiry, v_fn, kappa, rho, rel_k, sig0, self.n_paths)
