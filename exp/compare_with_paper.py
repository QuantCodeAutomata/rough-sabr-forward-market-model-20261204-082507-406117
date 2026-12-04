"""Cell-by-cell comparison of the saved result tables with the values reported in the paper.

Verdict per cell: reproduced (same sign, within 10% of the paper value), not reproduced (opposite sign or more
than 50% away), partially reproduced otherwise. Reads results/*.csv; writes results/comparison_summary.csv.
Run: python -m exp.compare_with_paper
"""

import numpy as np
import pandas as pd

RESULTS = "results"
REL_OK, REL_BAD = 0.10, 0.50  # relative-difference thresholds for the verdicts


def verdict(model: float, paper: float) -> str:
    """Verdict of one metric from its relative difference to the paper value."""
    if np.isnan(model) or np.isnan(paper):
        return "n/a"
    if model * paper < 0:
        return "not reproduced"
    rel = abs(model - paper) / abs(paper)
    return "reproduced" if rel <= REL_OK else ("not reproduced" if rel > REL_BAD else "partially reproduced")


def grid_verdicts(name: str, model: pd.DataFrame, paper: pd.DataFrame) -> list:
    """Counts of verdicts over all cells present in both tables (same row/column labels)."""
    rows, cols = model.index.intersection(paper.index), model.columns.intersection(paper.columns)
    verdicts = [verdict(float(model.loc[r, c]), float(paper.loc[r, c])) for r in rows for c in cols]
    verdicts = [v for v in verdicts if v != "n/a"]
    out = {"metric": name, "cells": len(verdicts)}
    for v in ("reproduced", "partially reproduced", "not reproduced"):
        out[v] = verdicts.count(v)
    diffs = [abs(float(model.loc[r, c]) - float(paper.loc[r, c])) / abs(float(paper.loc[r, c]))
             for r in rows for c in cols if not np.isnan(paper.loc[r, c])]
    out["median_rel_diff"] = float(np.median(diffs))
    return [out]


def read(name: str, index: str) -> pd.DataFrame:
    return pd.read_csv(f"{RESULTS}/{name}.csv", index_col=index)


def correlation_comparison() -> pd.DataFrame:
    """Tables 4-5: compares the estimated correlation matrices (indices 2..11) with the paper's printed entries."""
    from src import paper_values as pv

    out = []
    p4 = np.array(pv.TABLE4, dtype=float)
    m4 = pd.read_csv(f"{RESULTS}/exp3_corr_H0.5.csv", index_col=0).values
    iu = np.triu_indices(p4.shape[0], 1)
    out.append({"item": "Table 4 (H=0.5), all 45 off-diagonal entries", "paper_mean": p4[iu].mean(), "model_mean": m4[iu].mean(),
                "mean_abs_diff": np.abs(m4 - p4)[iu].mean(), "corr_model_paper": np.corrcoef(m4[iu], p4[iu])[0, 1]})
    p5 = np.array(pv.TABLE5_FIRST_ROW[1:], dtype=float)
    m5 = pd.read_csv(f"{RESULTS}/exp3_corr_H0.2.csv", index_col=0).values[0, 1:]
    out.append({"item": "Table 5 (H=0.2), first row (9 entries)", "paper_mean": p5.mean(), "model_mean": m5.mean(),
                "mean_abs_diff": np.abs(m5 - p5).mean(), "corr_model_paper": np.corrcoef(m5, p5)[0, 1]})
    table = pd.DataFrame(out)
    table.to_csv(f"{RESULTS}/exp3_vs_paper.csv", index=False, float_format="%.4f")
    print(table.to_string())
    return table


def main() -> pd.DataFrame:
    correlation_comparison()
    rows = []
    rows += grid_verdicts("Table 2 kappa, Hagan + MC rows (exp1)", read("exp1_table2_kappa", "row"), read("exp1_table2_paper", "row"))
    t3, t3p = read("exp2_table3", "H"), read("exp2_table3_paper", "H")
    for col in ("kappa", "rmse_pct", "alpha_2", "alpha_4", "alpha_6", "alpha_11", "rho_0_2", "rho_0_4", "rho_0_6", "rho_0_11"):
        rows += grid_verdicts(f"Table 3 {col} (exp2)", t3[[col]], t3p[[col]])
    rows += grid_verdicts("Table 6 RMSE (exp4)", read("exp4_table6_model", "Unnamed: 0")[["FMM_H0.5", "FMM_H0.2", "SMM_H0.5", "SMM_H0.2"]],
                          read("exp4_table6_paper", "Unnamed: 0"))
    rows += grid_verdicts("Table 7 kappa, formula (exp5)", read("exp5_table7_kappa", "row"), read("exp5_table7_paper", "row"))
    t8, t8p = read("exp5_table8", "H"), read("exp5_table8_paper", "H")
    for col in ("kappa", "rmse_pct", "alpha_2", "alpha_4", "alpha_6", "alpha_11", "rho_0_2", "rho_0_4", "rho_0_6", "rho_0_11"):
        rows += grid_verdicts(f"Table 8 {col} (exp5)", t8[[col]], t8p[[col]])
    table = pd.DataFrame(rows)
    table.to_csv(f"{RESULTS}/comparison_summary.csv", index=False, float_format="%.3f")
    print(table.to_string())
    return table


if __name__ == "__main__":
    main()
