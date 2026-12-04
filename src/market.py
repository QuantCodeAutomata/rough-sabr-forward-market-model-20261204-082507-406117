"""Assembly of the market inputs (curve, smiles, ATM surface) shared by all experiments.

Public signatures
-----------------
build_market() -> dict(P, R0, smiles, atm_fn, rates)
smile_inputs(mkt, expiry, tenor) -> dict(S0, A0, rel_k, iv, atm_iv, offsets, Pi, pi)
"""

from typing import Dict

import numpy as np

from data.data_loader import load_market_smiles, load_rate_inputs
from src import config
from src.calibration import atm_surface, rel_strikes
from src.curve import discount_factors_from_par, forward_term_rates, swap_quantities


def build_market() -> Dict[str, object]:
    """Discount curve on T_j = j (j = 0..N), market smiles and the interpolated ATM surface."""
    rates = load_rate_inputs()
    p = discount_factors_from_par({m: y + config.PAR_YIELD_SHIFT for m, y in rates["par_yields"].items()})
    smiles = load_market_smiles()
    atm_points = {}
    for key, sm in smiles.items():
        atm_points[key] = float(sm["iv"][int(np.argmin(np.abs(sm["offsets"])))])
    return {"P": p, "R0": forward_term_rates(p), "smiles": smiles, "atm_fn": atm_surface(atm_points),
            "atm_points": atm_points, "rates": rates}


def smile_inputs(mkt: Dict[str, object], expiry: int, tenor: int) -> Dict[str, object]:
    """Forward swap rate, relative strikes and market IVs of the (expiry x tenor) smile."""
    q = swap_quantities(mkt["P"], expiry, expiry + tenor)
    sm = mkt["smiles"][(expiry, tenor)]
    return {"S0": q["S0"], "A0": q["A0"], "Pi": q["Pi"], "pi": q["pi"], "offsets": sm["offsets"],
            "iv": sm["iv"], "rel_k": rel_strikes(q["S0"], sm["offsets"]),
            "atm_iv": float(sm["iv"][int(np.argmin(np.abs(sm["offsets"])))])}
