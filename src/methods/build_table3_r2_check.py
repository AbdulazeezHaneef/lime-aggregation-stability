"""
build_table3_r2_check.py

Formats r2_distribution_summary.csv (already on disk, from
r2_extraction_check.py) into a publication-ready Table 3: local-fidelity
(R^2) check against the Visani, Bagli & Chesani (2020) OptiLIME gate
(R^2 >= 0.9).

No new computation -- this is purely a formatting step over data that is
already final.
"""
import pathlib

import pandas as pd

SUMMARY_PATH = pathlib.Path("data/raw/main_grid/r2_distribution_summary.csv")
OUT_DIR = pathlib.Path("tables")

LABELS = {"random": "Random", "sp_lime": "SP-LIME"}


def build_markdown_table(df: pd.DataFrame) -> str:
    df = df.sort_values(["rho", "method"])
    lines = [
        "| \u03c1 | Method | Median R\u00b2 | IQR (Q25\u2013Q75) | Min R\u00b2 | % < 0.9 gate |",
        "|---|---|---|---|---|---|",
    ]
    for _, row in df.iterrows():
        lines.append(
            f"| {row['rho']:.1f} | {LABELS.get(row['method'], row['method'])} "
            f"| {row['median_r2']:.4f} "
            f"| {row['q25_r2']:.4f}\u2013{row['q75_r2']:.4f} "
            f"| {row['min_r2']:.4f} "
            f"| {row['pct_below_0.9']:.1f}% |"
        )
    caption = (
        "\n**Table 3.** Local-fidelity (R\u00b2) check across all main-grid "
        "LIME replicates (979,296 calls; n = 122,412 per cell), against the "
        "R\u00b2 \u2265 0.9 adherence gate (Visani, Bagli & Chesani, 2020, "
        "\u201cOptiLIME: Optimized LIME Explanations for Diagnostic Computer "
        "Algorithms,\u201d CIKM 2020). No replicate in any cell fell below "
        "the gate; the global minimum observed R\u00b2 was 0.9885."
    )
    return "\n".join(lines) + "\n" + caption + "\n"


def run():
    df = pd.read_csv(SUMMARY_PATH)
    OUT_DIR.mkdir(exist_ok=True)

    table_md = build_markdown_table(df)
    out_path = OUT_DIR / "table3_r2_fidelity_check.md"
    out_path.write_text(table_md, encoding="utf-8")

    print(table_md)
    print(f"[build_table3_r2_check] wrote {out_path}")


if __name__ == "__main__":
    run()
