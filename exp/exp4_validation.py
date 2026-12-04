"""Validation of the calibrated FMM and the mapped swap model (paper Section 6.3, Figures 1-4, Table 6).

Requires results/exp2_*.csv and results/exp3_omega_H*.csv. Run: python -m exp.exp4_validation [--full]
"""

import argparse
from typing import Dict, List, Optional

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import config  # noqa: E402
from src.engines import McEngine  # noqa: E402
from src.first_step import load_first_step  # noqa: E402
from src.fmm import fmm_swaptions  # noqa: E402
from src.market import build_market, smile_inputs  # noqa: E402
from src.paper_values import TABLE6  # noqa: E402
from src.rough_mc import NoiseBank, iv_error_band  # noqa: E402
from src.second_step import correlation_from_angles, make_params, mapped_swaption  # noqa: E402


def load_corr(h: float) -> np.ndarray:
    """Correlation matrix of (W_0..W_N) rebuilt from the saved second-step angles."""
    omega = pd.read_csv(f"results/exp3_omega_H{h}.csv").to_numpy(float)
    return correlation_from_angles(np.nan_to_num(omega, nan=0.0))


def curves_for_h(mkt: dict, bank: NoiseBank, engine: McEngine, h: float, n_paths: int) -> Dict[tuple, dict]:
    """FMM and mapped-SMM implied vols (with Monte Carlo error bands) for all pairs of config.EXP4_PAIRS."""
    fs = load_first_step(h)
    params = make_params(mkt, h, fs["kappa"], fs["alpha"], fs["rho0"])
    corr = load_corr(h)
    bank.set_hurst(h)
    out: Dict[tuple, dict] = {}
    for expiry in sorted({e for e, _ in config.EXP4_PAIRS}):
        tenors = [t for e, t in config.EXP4_PAIRS if e == expiry]
        fmm = fmm_swaptions(bank, mkt, params, corr, expiry, tenors, n_paths)
        for tn in tenors:
            sm = smile_inputs(mkt, expiry, tn)
            m = mapped_swaption(mkt, params, corr, expiry, tn)
            res = engine.result(m["expiry"], m["v_fn"], params["kappa"], m["rho"], sm["rel_k"], m["sig0"])
            out[(expiry, tn)] = {"offsets": sm["offsets"], "market": sm["iv"], "fmm": fmm[tn]["iv"],
                                 "fmm_err": fmm[tn]["err"], "smm": res["iv"],
                                 "smm_err": iv_error_band(res, sm["rel_k"], float(expiry))}
    return out


def rmse_pts(model: np.ndarray, market: np.ndarray) -> float:
    """RMSE in volatility points (percent) over the smile strikes."""
    return float(100 * np.sqrt(np.mean((model - market) ** 2)))


def plot_curves(curves: Dict[tuple, dict], h: float, path: str) -> None:
    """One panel per (expiry x tenor): FMM, mapped SMM (+/- 2 sd bars) and market implied vols versus strike offset."""
    fig, axes = plt.subplots(3, 4, figsize=(18, 11))
    for ax, (key, c) in zip(axes.ravel(), curves.items()):
        x = 100 * c["offsets"]
        ax.errorbar(x, 100 * c["fmm"], yerr=100 * c["fmm_err"], marker="o", ms=3, capsize=2, label="FMM")
        ax.errorbar(x, 100 * c["smm"], yerr=100 * c["smm_err"], marker="s", ms=3, capsize=2, label="Mapped SMM")
        ax.plot(x, 100 * c["market"], "k--", marker="x", label="Market")
        ax.set_title(f"{key[0]}Y x {key[1]}Y (H={h})")
        ax.set_xlabel("strike - ATM strike (%)")
        ax.set_ylabel("implied vol (%)")
        ax.legend(fontsize=7)
    for ax in axes.ravel()[len(curves):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run(full: bool = False, h_values: Optional[List[float]] = None) -> pd.DataFrame:
    """Compute the Table 6 analogue (RMSE per pair for FMM / mapped SMM at each H) and the Figures 1-4 analogues."""
    n_paths = config.EXP4_FMM_PATHS_PAPER if full else config.EXP4_FMM_PATHS
    mkt = build_market()
    bank = NoiseBank(n_paths)
    engine = McEngine(bank, n_paths)
    hs = h_values or config.EXP4_H_VALUES
    table: dict = {}
    for h in hs:
        curves = curves_for_h(mkt, bank, engine, h, n_paths)
        plot_curves(curves, h, f"results/exp4_smiles_H{h}.png")
        for key, c in curves.items():
            table.setdefault(key, {})[f"FMM_H{h}"] = rmse_pts(c["fmm"], c["market"])
            table[key][f"SMM_H{h}"] = rmse_pts(c["smm"], c["market"])
            table[key][f"max_abs_FMM_minus_SMM_H{h}"] = float(100 * np.max(np.abs(c["fmm"] - c["smm"])))
        print(f"H={h} done", flush=True)
    df = pd.DataFrame(table).T
    df.index = [f"{e}Yx{t}Y" for e, t in df.index]
    cols = [f"{m}_H{h}" for m in ("FMM", "SMM") for h in hs]
    names = ["FMM_H0.5", "FMM_H0.2", "SMM_H0.5", "SMM_H0.2"]
    paper = pd.DataFrame(dict(zip(names, zip(*TABLE6.values()))), index=[f"{e}Yx{t}Y" for e, t in TABLE6])
    df.to_csv("results/exp4_table6_model.csv", float_format="%.3f")
    paper.to_csv("results/exp4_table6_paper.csv", float_format="%.2f")
    if len(hs) == 2:
        better = {m: int((df[f"{m}_H0.2"] < df[f"{m}_H0.5"]).sum()) for m in ("FMM", "SMM")}
        print("pairs with lower RMSE at H=0.2:", better, "of", len(df))
        pd.DataFrame([better]).to_csv("results/exp4_h02_better_counts.csv", index=False)
    print(df[cols].round(2))
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="use the paper's 1,000,000 paths")
    a = ap.parse_args()
    run(a.full)
