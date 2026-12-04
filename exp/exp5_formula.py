"""Rough SABR formula as pricing engine: recalibration of all stages and comparison with Monte Carlo
(paper Appendix B, Tables 7-10, Figures 5-8).

Run: python -m exp.exp5_formula [--full] [--stages 1 2 3 4]
  stage 1: separate-tenor calibration (Table 7)        stage 2: first step (Table 8)
  stage 3: second step, H in {0.5, 0.15} (Tables 9-10)  stage 4: validation curves and RMSE (Figures 5-8)
"""

import argparse
import time
from typing import Dict, List

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import config  # noqa: E402
from src.engines import McEngine  # noqa: E402
from src.first_step import evaluate, fit, load_first_step  # noqa: E402
from src.fmm import fmm_swaptions  # noqa: E402
from src.market import build_market, smile_inputs  # noqa: E402
from src.paper_values import TABLE7_KAPPA, TABLE8  # noqa: E402
from src.rough_mc import NoiseBank, iv_error_band  # noqa: E402
from src.rough_sabr_formula import RoughSabrEngine  # noqa: E402
from src.second_step import calibrate_second_step, correlation_from_angles, make_params, mapped_swaption  # noqa: E402
from src.separate_tenor import calibrate_smile_engine  # noqa: E402

TABLE8_CSV = "results/exp5_table8.csv"
NODES_CSV = "results/exp5_alpha_rho_all_nodes.csv"
ROW_LABELS = ["1Y", "3Y", "5Y", "10Y"]


def stage1_separate(mkt: dict, engine: RoughSabrEngine) -> pd.DataFrame:
    """Table 7 analogue: kappa per 1Y-tenor smile and fixed H with the formula as pricing engine."""
    rows, details = [], []
    for h in config.H_GRID:
        kap = []
        for expiry in config.SMILE_EXPIRIES:
            s = smile_inputs(mkt, expiry, 1)
            c = calibrate_smile_engine(engine, float(expiry), s["rel_k"], s["iv"], s["atm_iv"], h)
            kap.append(c["kappa"])
            details.append({"H": h, "expiry": expiry, "kappa": c["kappa"], "rho": c["rho"],
                            "rmse_vol_pts": 100 * c["rmse"]})
        rows.append({"row": f"H={h}", **dict(zip(ROW_LABELS, kap))})
        print(f"[stage1] H={h} kappa={np.round(kap, 3)}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv("results/exp5_table7_kappa.csv", index=False, float_format="%.4f")
    pd.DataFrame(details).to_csv("results/exp5_table7_details.csv", index=False, float_format="%.5f")
    paper = pd.DataFrame([{"row": f"H={h}", **dict(zip(ROW_LABELS, v))} for h, v in TABLE7_KAPPA.items()])
    paper.to_csv("results/exp5_table7_paper.csv", index=False, float_format="%.3f")
    return table


def stage2_first_step(mkt: dict, engine: RoughSabrEngine) -> pd.DataFrame:
    """Table 8 analogue: first-step calibration with the formula for every H of the grid."""
    rows, nodes, x0 = [], [], None
    for h in config.H_GRID:
        t0 = time.time()
        sol = fit(engine, mkt, h, x0, max_nfev=config.EXP5_MAX_NFEV)
        x0 = sol["x"]
        out = evaluate(engine, mkt, h, sol["kappa"], sol["rho_nodes"])
        row = {"H": h, "kappa": sol["kappa"], "rmse_pct": 100 * out["rmse"], "nfev": sol["nfev"]}
        row.update({f"alpha_{i}": out["alpha"][i] for i in config.SMILE_NODES})
        row.update({f"rho_0_{i}": out["rho0"][i] for i in config.SMILE_NODES})
        rows.append(row)
        nodes.append({"H": h, **{f"alpha_{i}": out["alpha"][i] for i in range(2, config.N_TENORS + 1)},
                      **{f"rho_0_{i}": out["rho0"][i] for i in range(1, config.N_TENORS + 1)}})
        print(f"[stage2] H={h} kappa={sol['kappa']:.4f} rmse={100 * out['rmse']:.3f}% ({time.time() - t0:.0f}s)", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(TABLE8_CSV, index=False, float_format="%.5f")
    pd.DataFrame(nodes).to_csv(NODES_CSV, index=False, float_format="%.5f")
    paper = pd.DataFrame([{"H": h, "kappa": v["kappa"], "rmse_pct": 100 * v["rmse"],
                           **{f"alpha_{i}": a for i, a in zip(config.SMILE_NODES, v.get("alpha", [np.nan] * 4))},
                           **{f"rho_0_{i}": r for i, r in zip(config.SMILE_NODES, v.get("rho", [np.nan] * 4))}}
                          for h, v in TABLE8.items()])
    paper.to_csv("results/exp5_table8_paper.csv", index=False, float_format="%.5f")
    print(table.round(4).to_string())
    return table


def stage3_second_step(mkt: dict, engine: RoughSabrEngine) -> Dict[float, dict]:
    """Tables 9-10 analogue: correlation matrices from the co-terminal ATM swaptions with the formula engine."""
    out = {}
    for h in config.EXP5_H_VALUES_STEP2:
        fs = load_first_step(h, TABLE8_CSV, NODES_CSV)
        params = make_params(mkt, h, fs["kappa"], fs["alpha"], fs["rho0"])
        res = calibrate_second_step(engine, mkt, params, max_nfev=config.EXP5_MAX_NFEV, verbose=False)
        out[h] = res
        pd.DataFrame(res["corr"][2:, 2:], index=range(2, 12), columns=range(2, 12)).to_csv(
            f"results/exp5_corr_H{h}.csv", float_format="%.4f")
        pd.DataFrame(res["omega"]).to_csv(f"results/exp5_omega_H{h}.csv", index=False, float_format="%.6f")
        print(f"[stage3] H={h} row rmse % {[round(100 * v, 3) for v in res['rmse_by_row'].values()]}", flush=True)
    return out


def rmse_pts(model: np.ndarray, market: np.ndarray) -> float:
    """RMSE in volatility points (percent) over the smile strikes."""
    return float(100 * np.sqrt(np.mean((model - market) ** 2)))


def stage4_validation(mkt: dict, engine: RoughSabrEngine, full: bool) -> pd.DataFrame:
    """Figures 5-8 analogue: FMM (MC), mapped SMM (MC) and mapped SMM (formula) at the formula-calibrated parameters."""
    n_paths = config.EXP4_FMM_PATHS_PAPER if full else config.EXP4_FMM_PATHS
    bank = NoiseBank(n_paths)
    mc = McEngine(bank, n_paths)
    table: dict = {}
    for h in config.EXP5_H_VALUES_STEP2:
        fs = load_first_step(h, TABLE8_CSV, NODES_CSV)
        params = make_params(mkt, h, fs["kappa"], fs["alpha"], fs["rho0"])
        omega = pd.read_csv(f"results/exp5_omega_H{h}.csv").to_numpy(float)
        corr = correlation_from_angles(np.nan_to_num(omega, nan=0.0))
        bank.set_hurst(h)
        engine.set_hurst(h)
        curves: Dict[tuple, dict] = {}
        for expiry in sorted({e for e, _ in config.EXP4_PAIRS}):
            tenors = [t for e, t in config.EXP4_PAIRS if e == expiry]
            fmm = fmm_swaptions(bank, mkt, params, corr, expiry, tenors, n_paths)
            for tn in tenors:
                sm = smile_inputs(mkt, expiry, tn)
                m = mapped_swaption(mkt, params, corr, expiry, tn)
                res = mc.result(m["expiry"], m["v_fn"], params["kappa"], m["rho"], sm["rel_k"], m["sig0"])
                form = engine.iv(m["expiry"], m["v_fn"], params["kappa"], m["rho"], sm["rel_k"], m["sig0"])
                curves[(expiry, tn)] = {"offsets": sm["offsets"], "market": sm["iv"], "fmm": fmm[tn]["iv"],
                                        "fmm_err": fmm[tn]["err"], "smm": res["iv"],
                                        "smm_err": iv_error_band(res, sm["rel_k"], float(expiry)), "formula": form}
        plot_curves(curves, h, f"results/exp5_smiles_H{h}.png")
        for key, c in curves.items():
            row = table.setdefault(f"{key[0]}Yx{key[1]}Y", {})
            row[f"FMM_H{h}"] = rmse_pts(c["fmm"], c["market"])
            row[f"SMM_MC_H{h}"] = rmse_pts(c["smm"], c["market"])
            row[f"SMM_formula_H{h}"] = rmse_pts(c["formula"], c["market"])
            row[f"max_abs_formula_minus_SMM_MC_H{h}"] = float(100 * np.max(np.abs(c["formula"] - c["smm"])))
        print(f"[stage4] H={h} done", flush=True)
    df = pd.DataFrame(table).T
    df.to_csv("results/exp5_validation_rmse.csv", float_format="%.3f")
    print(df.round(2).to_string())
    return df


def plot_curves(curves: Dict[tuple, dict], h: float, path: str) -> None:
    """One panel per (expiry x tenor): FMM, mapped SMM (MC), mapped SMM (formula) and market implied vols."""
    fig, axes = plt.subplots(3, 4, figsize=(18, 11))
    for ax, (key, c) in zip(axes.ravel(), curves.items()):
        x = 100 * c["offsets"]
        ax.errorbar(x, 100 * c["fmm"], yerr=100 * c["fmm_err"], marker="o", ms=3, capsize=2, label="FMM (MC)")
        ax.errorbar(x, 100 * c["smm"], yerr=100 * c["smm_err"], marker="s", ms=3, capsize=2, label="Mapped SMM (MC)")
        ax.plot(x, 100 * c["formula"], "g^-", ms=3, label="Mapped SMM (formula)")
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


def run(full: bool = False, stages: List[int] = (1, 2, 3, 4)) -> None:
    """Run the requested stages in order; stages 3 and 4 read the files written by stage 2 (and 3)."""
    mkt = build_market()
    engine = RoughSabrEngine()
    if 1 in stages:
        stage1_separate(mkt, engine)
    if 2 in stages:
        stage2_first_step(mkt, engine)
    if 3 in stages:
        stage3_second_step(mkt, engine)
    if 4 in stages:
        stage4_validation(mkt, engine, full)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="use the paper's 1,000,000 paths in the validation stage")
    ap.add_argument("--stages", type=int, nargs="*", default=[1, 2, 3, 4])
    a = ap.parse_args()
    run(a.full, a.stages)
