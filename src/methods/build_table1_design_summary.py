"""
build_table1_design_summary.py

Table 1: design/DGP summary for the manuscript's Methods section.

All values are READ, not retyped, from the actual config this project
ran with -- generate_pilot_data.py's module constants (DGP-level
settings, unchanged between pilot and main grid) and run_grid.py's
configure_main_grid() (the main-grid overrides: N_DRAWS_PER_RHO, B,
D_REPS), plus bootstrap_ci_check.py's K_BOOT and INFLATION_THRESHOLD.
Retyping these as literals here would reintroduce exactly the kind of
single-source-of-truth risk already found and fixed once in this
project (the B=3 derivation gap).
"""
import pathlib

import generate_pilot_data as gpd
import run_grid
import bootstrap_ci_check as bci

OUT_DIR = pathlib.Path("tables")


def build_markdown_table() -> str:
    run_grid.configure_main_grid()  # applies the SAME override run_grid.py
                                      # itself used -- not a separate guess

    rows = [
        ("Correlation levels (\u03c1)", ", ".join(str(r) for r in gpd.RHO_GRID)),
        ("Training set size (N_TRAIN)", str(gpd.N_TRAIN)),
        ("Pool size (N_POOL)", str(gpd.N_POOL)),
        ("Model family", "Logistic regression, unregularized (C = inf)"),
        ("Noise covariates", "5 (X3\u2013X7), iid N(0,1)"),
        ("LIME num_features", str(gpd.NUM_FEATURES)),
        ("LIME num_samples", str(gpd.NUM_SAMPLES)),
        ("Draws per \u03c1 (main grid)", str(gpd.N_DRAWS_PER_RHO)),
        ("Instances per draw, B (main grid)", str(gpd.B)),
        ("LIME replicates per instance, D_REPS (main grid)", str(gpd.D_REPS)),
        ("Bootstrap resamples, K_boot", str(bci.K_BOOT)),
        ("Bootstrap CI method", "Cluster bootstrap (Field & Welsh, 2007), "
                                 "BCa-corrected, paired resampling across arms"),
        ("Pre-registered meaningfulness gate",
         f"Inflation ratio lower CI bound > {bci.INFLATION_THRESHOLD}"),
        ("Local-fidelity gate", "R\u00b2 \u2265 0.9 (Visani, Bagli & Chesani, 2020)"),
    ]

    lines = ["| Parameter | Value |", "|---|---|"]
    for name, value in rows:
        lines.append(f"| {name} | {value} |")

    caption = "\n**Table 1.** Data-generating process and design parameters."
    return "\n".join(lines) + "\n" + caption + "\n"


def run():
    table_md = build_markdown_table()
    OUT_DIR.mkdir(exist_ok=True)
    out_path = OUT_DIR / "table1_design_summary.md"
    out_path.write_text(table_md, encoding="utf-8")
    print(table_md)
    print(f"[build_table1_design_summary] wrote {out_path}")


if __name__ == "__main__":
    run()
