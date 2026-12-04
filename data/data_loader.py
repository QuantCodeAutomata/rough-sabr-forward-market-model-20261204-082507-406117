"""Market inputs for the rough SABR forward market model experiments (9 December 2024).

* Funding and Treasury par yields come from the Massive REST API (``/fed/v1``).
* Swaption smiles are the market implied volatilities printed in the paper's
  Figures 2 and 4 (the authors' published data); QuantX/Massive do not serve
  swaption volatilities or a SOFR swap curve.

All values returned here are plain inputs; curve construction lives in ``src/curve.py``.
"""

import os
import time
from typing import Dict, Tuple

import numpy as np
import requests
from dotenv import load_dotenv

MASSIVE_ROOT = "https://api.massive.com"
VALUATION_DATE = "2024-12-09"

# Strike offsets (in absolute rate units) around the ATM strike, paper Section 6.1.
# The paper's Figure 1-2 tables label the nine 1Y-tenor strikes on a uniform 0.5% grid; that grid is used
# (its Hagan fit residuals match the paper's RMSE scale, unlike the non-uniform grid listed in Section 6.1).
SMILE_OFFSETS_1Y = np.linspace(-0.02, 0.02, 9)
SMILE_OFFSETS_LONG = np.array([-0.02, -0.01, 0.0, 0.01, 0.02])

# Market implied volatilities (in %) from the paper's Figure 2 (1Y tenor) and Figure 4 (tenor >= 2Y),
# column "Market"; keys are (expiry in years, tenor in years).
_MARKET_IV_PERCENT: Dict[Tuple[int, int], list] = {
    (1, 1): [53, 49, 40, 34, 32, 29, 27, 27, 27],
    (3, 1): [44, 40, 35, 31, 29, 28, 28, 29, 28],
    (5, 1): [41, 37, 33, 30, 29, 28, 27, 27, 26],
    (10, 1): [34, 32, 29, 28, 27, 26, 25, 24, 24],
    (1, 2): [52, 39, 31, 27, 27],
    (1, 5): [48, 35, 31, 28, 28],
    (1, 10): [44, 32, 29, 26, 27],
    (3, 2): [46, 35, 31, 29, 28],
    (3, 5): [45, 34, 30, 28, 28],
    (5, 2): [41, 33, 30, 27, 27],
    (5, 5): [37, 30, 28, 26, 25],
}


def load_market_smiles() -> Dict[Tuple[int, int], Dict[str, np.ndarray]]:
    """Return {(expiry, tenor): {"offsets": array, "iv": array}} with lognormal IVs as decimals."""
    out = {}
    for key, vals in _MARKET_IV_PERCENT.items():
        offsets = SMILE_OFFSETS_1Y if key[1] == 1 else SMILE_OFFSETS_LONG
        iv = np.asarray(vals, dtype=float) / 100.0
        assert len(iv) == len(offsets)
        out[key] = {"offsets": offsets.copy(), "iv": iv}
    return out


def _massive_get(route: str, params: dict) -> dict:
    load_dotenv()
    key = os.environ.get("MASSIVE_API_KEY")
    if not key:
        raise RuntimeError("MASSIVE_API_KEY must be set")
    for attempt in range(3):
        resp = requests.get(MASSIVE_ROOT + route, params=params,
                            headers={"Authorization": f"Bearer {key}"}, timeout=60)
        if resp.status_code not in (429, 503, 504) or attempt == 2:
            break
        time.sleep(5 * 2 ** attempt)
    if resp.status_code != 200:
        raise RuntimeError(f"{route}: HTTP {resp.status_code}")
    body = resp.json()
    if body.get("status") != "OK" or not body.get("results"):
        raise RuntimeError(f"{route}: empty or failed response: {body.get('error', '')}")
    return body["results"][0]


def load_rate_inputs(date: str = VALUATION_DATE) -> Dict[str, object]:
    """Overnight SOFR (decimal) and Treasury par yields (decimal) by maturity in years on ``date``."""
    sofr = _massive_get("/fed/v1/funding-conditions", {"date": date})["secured_overnight_financing_rate"]
    ty = _massive_get("/fed/v1/treasury-yields", {"date": date})
    maturities = {1: "yield_1_year", 2: "yield_2_year", 5: "yield_5_year", 10: "yield_10_year", 30: "yield_30_year"}
    par = {m: float(ty[f]) / 100.0 for m, f in maturities.items()}
    return {"date": date, "sofr": float(sofr) / 100.0, "par_yields": par}
