"""
build_table2_headline_result.py

Table 2: headline result -- inflation ratio (V_sp_lime / V_random) with
95% CI by rho, from the CORRECTED paired-bootstrap result
(paired_bootstrap_ci_check.csv). Deliberately does NOT read
final_results.csv (superseded -- independent-resampling bug, see
AGENT.md Sec. 8).

No new computation -- formatting only, over data that is already final.
"""
import pathlib

import pandas as pd

CSV_PATH = pathlib.Path("data/raw/main_grid/paired_bootstrap_ci_check.csv")
OUT_DIR = pathlib.Path("tables")
GATE = 1.5


def build_markdown_table(df: pd.DataFrame) -> str:
    df = df.sort_values("rho")
    lines = [
        "| \u03c1 | Inflation ratio (SP-LIME / Random) | 95% CI | Clears 1.5 gate? |",
        "|---|---|---|---|",
    ]
    for _, row in df.iterrows():
        clears = "Yes" if row["clears_threshold"] else "No"
        lines.append(
            f"| {row['rho']:.1f} | {row['point_inflation_ratio']:.3f} "
            f"| [{row['ci_lo']:.3f}, {row['ci_hi']:.3f}] | {clears} |"
        )
    caption = (
        "\n**Table 2.** Inflation ratio of SP-LIME's explanation "
        "instability relative to random instance selection, by "
        "correlation level, with 95% CI from the paired cluster "
        "bootstrap (BCa-corrected, K_boot = 1000). No level approaches "
        f"the pre-registered gate ({GATE})."
    )
    return "\n".join(lines) + "\n" + caption + "\n"


def run():
    df = pd.read_csv(CSV_PATH)
    OUT_DIR.mkdir(exist_ok=True)

    table_md = build_markdown_table(df)
    out_path = OUT_DIR / "table2_headline_result.md"
    out_path.write_text(table_md, encoding="utf-8")

    print(table_md)
    print(f"[build_table2_headline_result] wrote {out_path}")


if __name__ == "__main__":
    run()
