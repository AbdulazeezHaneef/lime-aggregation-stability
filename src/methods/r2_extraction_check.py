"""
r2_extraction_check.py

Extracts the real local-fidelity (R^2) distribution from the main grid's
raw replicate data -- every explain_instance() call already recorded its
own exp.score (R^2) in run_d_replicates, unfiltered, for every one of the
~1.46 million LIME calls in the main grid run. This script is read-only:
no new LIME/model compute, just aggregation of what's already on disk.

Purpose: ground the local-fidelity sensitivity check (next script) in the
REAL R^2 distribution, and report where it sits relative to the adopted
gate -- R^2 >= 0.9, per Visani, Bagli & Chesani (2020), "OptiLIME:
Optimized LIME Explanations for Diagnostic Computer Algorithms," CIKM
2020 (CEUR-WS Vol. 2699; arXiv:2006.05714) -- the authors' own stated
"reasonable level of adherence," used in both their toy-dataset example
and their real NHANES-I medical case study.

A secondary, looser reference point (R^2 < 0.5) is also reported for
context, from the general LIME-fidelity literature's informal convention
that R^2 below roughly 0.5 indicates poor local fit -- NOT adopted as
this project's gate, reported only so the real distribution's shape is
visible against more than one reference point.

Reads data/raw/main_grid/rho=*/draw=*.parquet (808 files, already on
disk from the main grid run -- the same files run_grid.py's own
compute_per_instance_variances() reads).
"""
import pathlib

import numpy as np
import pandas as pd

MAIN_GRID_ROOT = pathlib.Path("data/raw/main_grid")
OPTILIME_GATE = 0.9     # Visani, Bagli & Chesani (2020) -- see module docstring
LOOSE_REFERENCE = 0.5   # informal literature convention, context only -- not the gate


def load_all_replicates() -> pd.DataFrame:
    paths = sorted(MAIN_GRID_ROOT.glob("rho=*/draw=*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No replicate parquet files under {MAIN_GRID_ROOT}.")
    frames = []
    for p in paths:
        rho = float(p.parent.name.split("=")[1])
        draw = int(p.stem.split("=")[1])
        df = pd.read_parquet(p)
        df["rho"] = rho
        df["draw"] = draw
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def summarize_r2(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (rho, method), g in df.groupby(["rho", "method"]):
        r2 = g["r2"].dropna()
        rows.append({
            "rho": rho, "method": method,
            "n_replicates": len(r2),
            "n_undefined": int(g["r2"].isna().sum()),
            "median_r2": r2.median(),
            "q25_r2": r2.quantile(0.25),
            "q75_r2": r2.quantile(0.75),
            "pct_below_0.9": 100 * (r2 < OPTILIME_GATE).mean(),
            "pct_below_0.5": 100 * (r2 < LOOSE_REFERENCE).mean(),
            "min_r2": r2.min(),
            "max_r2": r2.max(),
        })
    return pd.DataFrame(rows)


def run():
    print(f"[r2_extraction_check] loading all main-grid replicate files from "
          f"{MAIN_GRID_ROOT} ...")
    df = load_all_replicates()
    print(f"[r2_extraction_check] loaded {len(df)} replicate rows "
          f"({df['rho'].nunique()} rho levels x {df['draw'].nunique()} draws x "
          f"{df['method'].nunique()} methods)")

    n_nan_total = int(df["r2"].isna().sum())
    if n_nan_total:
        print(f"[r2_extraction_check] WARNING -- {n_nan_total} replicate(s) have "
              f"an undefined r2 (LIME's degenerate-surrogate case); excluded "
              f"from the stats below, counted separately per cell.")

    summary = summarize_r2(df)
    print(summary.to_string(index=False))

    overall = summarize_r2(df.assign(rho="ALL", method="ALL"))
    print("\n[r2_extraction_check] pooled across all rho/method:")
    print(overall.to_string(index=False))

    out_path = MAIN_GRID_ROOT / "r2_distribution_summary.csv"
    summary.to_csv(out_path, index=False)
    print(f"\n[r2_extraction_check] wrote {out_path}")


if __name__ == "__main__":
    run()
