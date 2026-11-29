"""
plot_fig2_inflation_ratio.py

Figure 2 ("plot of performance"): forest/lolly plot of the inflation
ratio (V_sp_lime / V_random) with 95% CI per rho, reference lines at
1.0 (no difference) and 1.5 (pre-registered meaningfulness gate).

Reads data/raw/main_grid/paired_bootstrap_ci_check.csv -- the corrected,
paired-resampling result. Does NOT read final_results.csv (superseded,
buggy independent-resampling CI).

This version retains the original Figure 2 naming, terminology, title,
and 6 x 4 inch canvas, while applying cleaner publication-style formatting.
It does not recompute or alter the statistical results.
Run from the project root so the relative input path resolves.
"""
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

CSV_PATH = Path("data/raw/main_grid/paired_bootstrap_ci_check.csv")
OUT_DIR = Path("figures")
GATE = 1.5


def set_publication_style():
    """Set restrained typography and line weights for publication output."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def make_figure(df: pd.DataFrame):
    required = {"rho", "point_inflation_ratio", "ci_lo", "ci_hi"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    # Keep the original ordering and rho presentation.
    df = df.sort_values("rho").reset_index(drop=True)

    # Validate the confidence intervals before plotting them.
    if (df["ci_lo"] > df["point_inflation_ratio"]).any() or (
        df["point_inflation_ratio"] > df["ci_hi"]
    ).any():
        raise ValueError(
            "Each point estimate must lie within its confidence interval.")

    set_publication_style()

    # Retain the original script's canvas dimensions to avoid an overly compact figure.
    fig, ax = plt.subplots(figsize=(6, 4))

    y_pos = list(range(len(df)))
    xerr = [
        (df["point_inflation_ratio"] - df["ci_lo"]).to_numpy(),
        (df["ci_hi"] - df["point_inflation_ratio"]).to_numpy(),
    ]

    # Preserve the original reference-line meanings and labels, but soften
    # their appearance so the estimates and confidence intervals remain primary.
    ax.axvline(
        1.0,
        color="#777777",
        linestyle=(0, (4, 2)),
        linewidth=0.9,
        zorder=1,
        label="No difference (1.0)",
    )
    ax.axvline(
        GATE,
        color="#555555",
        linestyle=(0, (1, 2)),
        linewidth=1.0,
        zorder=1,
        label=f"Pre-specified gate ({GATE})",
    )

    ax.errorbar(
        df["point_inflation_ratio"],
        y_pos,
        xerr=xerr,
        fmt="o",
        color="#222222",
        ecolor="#222222",
        markerfacecolor="#222222",
        markeredgecolor="white",
        markeredgewidth=0.7,
        markersize=6,
        elinewidth=1.1,
        capsize=3,
        capthick=1.0,
        zorder=3,
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([rf"$\rho = {r:.1f}$" for r in df["rho"]])
    ax.invert_yaxis()  # rho=0.0 at top, as in the original figure

    # Keep the original Figure 2 title and axis wording.
    ax.set_xlabel("Inflation ratio (SP-LIME / Random), 95% CI", labelpad=5)
    ax.set_title(
        "SP-LIME vs. Random instance selection: instability ratio",
        pad=8,
    )

    # Retain the original x-axis padding so the plot does not feel compressed.
    xmin = min(float(df["ci_lo"].min()), 1.0) - 0.1
    xmax = max(float(df["ci_hi"].max()), GATE) + 0.1
    ax.set_xlim(xmin, xmax)

    ax.tick_params(direction="out", pad=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#E0E0E0", linewidth=0.45, alpha=0.65, zorder=0)
    ax.set_axisbelow(True)

    # Place the legend below the axes to prevent it from covering estimates
    # or confidence intervals. Keep the original legend wording.
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
        handlelength=2.0,
        columnspacing=1.6,
        borderaxespad=0.0,
    )

    fig.tight_layout(pad=1.1)
    fig.subplots_adjust(bottom=0.23)
    return fig


def run():
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Cannot find {CSV_PATH}. Run this script from the project root."
        )

    df = pd.read_csv(CSV_PATH)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig = make_figure(df)
    stem = OUT_DIR / "fig2_inflation_ratio_forest"

    # Retain both original output names and formats, and add a 600-dpi TIFF
    # for the journal submission workflow.
    png_path = stem.with_suffix(".png")
    pdf_path = stem.with_suffix(".pdf")
    tiff_path = stem.with_suffix(".tiff")

    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(
        tiff_path,
        dpi=600,
        bbox_inches="tight",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)

    print(f"[plot_fig2_inflation_ratio] wrote {png_path}")
    print(f"[plot_fig2_inflation_ratio] wrote {pdf_path}")
    print(f"[plot_fig2_inflation_ratio] wrote {tiff_path}")


if __name__ == "__main__":
    run()
