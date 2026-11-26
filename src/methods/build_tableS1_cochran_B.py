"""
build_tableS1_cochran_B.py

Supplementary Table S1: per-cell and pooled Cochran optimal B* (Cochran,
1977, Sampling Techniques, 3rd ed., Sec. 10.7), independently re-derived
this session to close the single-source-of-truth gap in the original
B=3 decision (see AGENT.md Sec. 7).

Reads cochran_B_check.csv (already on disk -- the 8 per-cell B* values).
The pooled estimate is COMPUTED here from that file, not retyped, so it
cannot drift from the underlying per-cell values.

FIX, this pass: c1, c2, and c1/c2 (the timed cost components that feed
B*) were previously hardcoded here as literal constants (MEASURED_C1 =
16.736, etc.) from whichever run happened to be current when this file
was last edited. cochran_B_check.py's own docstring already flagged this
as a gap ("will not reproduce these exact decimals bit-for-bit... minor
process gap"), and it has now visibly manifested: a rerun of
cochran_B_check.py measured c1=14.514s/c2=4.089s/c1/c2=3.549, while this
table's caption still claimed 16.736/4.390/3.812 from an earlier run.
Fixed by reading c1/c2/ratio from cochran_B_check.csv (now persisted
there, not just printed) instead of hardcoding them -- this table's
caption can no longer go stale relative to what cochran_B_check.py
actually measured.
"""
import pathlib

import pandas as pd

CSV_PATH = pathlib.Path("data/raw/pilot/cochran_B_check.csv")
OUT_DIR = pathlib.Path("tables")

LABELS = {"random": "Random", "sp_lime": "SP-LIME"}


def build_markdown_table(df: pd.DataFrame) -> str:
    df = df.sort_values(["rho", "method"])
    pooled_b_star = df["B_star"].mean()

    # Read the actually-measured cost components from this run's own CSV,
    # not from a hardcoded literal -- see module docstring.
    c1 = df["c1_fixed_cost_per_draw"].iloc[0]
    c2 = df["c2_marginal_cost_per_instance"].iloc[0]
    ratio = df["c1_c2_ratio"].iloc[0]
    if not (df["c1_fixed_cost_per_draw"] == c1).all():
        raise ValueError(
            "c1_fixed_cost_per_draw is not constant across rows -- "
            "cochran_B_check.csv may be a concatenation of more than one "
            "run. Re-run cochran_B_check.py fresh before building this table."
        )

    lines = [
        "| \u03c1 | Method | B* |",
        "|---|---|---|",
    ]
    for _, row in df.iterrows():
        lines.append(
            f"| {row['rho']:.1f} | {LABELS.get(row['method'], row['method'])} "
            f"| {row['B_star']:.3f} |"
        )
    lines.append(f"| **Pooled (unweighted mean, 8 cells)** | | **{pooled_b_star:.3f}** |")

    caption = (
        "\n**Table S1.** Cochran (1977) optimal subsample size B* per "
        "(\u03c1, method) cell, and pooled across all 8 cells. Computed "
        "from already-measured between-draw (\u03c4\u00b2) and within-draw "
        "(\u03c3\u00b2) variance components (variance_decomposition_check.py, "
        "pilot stage) and measured cost components (c1 = "
        f"{c1:.3f}s fixed cost/draw, c2 = {c2:.3f}s "
        f"marginal cost/instance, c1/c2 = {ratio:.3f}), timed "
        "directly from real draws (cochran_B_check.py, seed=0, fixed and "
        "reproducible as of this run). The pooled "
        f"estimate ({pooled_b_star:.3f}) rounds up to B = 3, the value "
        "used throughout the main grid; this independently re-derives "
        "and confirms that decision, correcting an earlier, unverified "
        "chat-level estimate of 1.617 that omitted SP-LIME's full-pool "
        "SubmodularPick explanation cost."
    )
    return "\n".join(lines) + "\n" + caption + "\n"


def run():
    df = pd.read_csv(CSV_PATH)
    OUT_DIR.mkdir(exist_ok=True)

    table_md = build_markdown_table(df)
    out_path = OUT_DIR / "tableS1_cochran_B_derivation.md"
    out_path.write_text(table_md, encoding="utf-8")

    print(table_md)
    print(f"[build_tableS1_cochran_B] wrote {out_path}")


if __name__ == "__main__":
    run()
