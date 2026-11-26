"""
Publication-style Figure 1.
Reads the existing summary CSV; does not recompute any statistics.
Run from the project root so the relative input path resolves.
"""
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

SUMMARY_PATH = Path("data/raw/main_grid/V_by_rho_method_summary.csv")
OUT_DIR = Path("figures")

# Values in the supplied figure are on the order of 10^-9.
Y_SCALE = 1e-9

METHODS = {
    "random": {"label": "Random", "marker": "o", "color": "#2878A5"},
    "sp_lime": {"label": "SP-LIME", "marker": "s", "color": "#D97732"},
}


def set_publication_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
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
    required = {"rho", "mean_V", "mcse", "method"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    set_publication_style()

    # 170 mm wide: suitable for a full-width journal figure.
    fig, ax = plt.subplots(figsize=(170 / 25.4, 105 / 25.4))

    for method in ["random", "sp_lime"]:
        g = df.loc[df["method"] == method].sort_values("rho")
        if g.empty:
            continue
        style = METHODS[method]
        ax.errorbar(
            g["rho"],
            g["mean_V"] / Y_SCALE,
            yerr=g["mcse"] / Y_SCALE,
            label=style["label"],
            color=style["color"],
            marker=style["marker"],
            markersize=5,
            markeredgewidth=0.8,
            markeredgecolor="white",
            linewidth=1.4,
            elinewidth=1.0,
            capsize=2.5,
            capthick=1.0,
            zorder=3,
        )

    ax.set_xlabel(r"Correlation, $\rho(X_1, X_2)$", labelpad=5)
    ax.set_ylabel(r"Mean per-instance variance ($\times 10^{-9}$)", labelpad=6)

    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.tick_params(direction="out", pad=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.45, alpha=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(
        frameon=False, loc="upper left", ncol=2,
        handlelength=2.0, columnspacing=1.5, borderaxespad=0.2,
    )
    ax.margins(x=0.05, y=0.12)

    # No in-figure title: BMC-style figure titles and legends belong in the manuscript.
    fig.tight_layout(pad=1.0)
    return fig


def run():
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(
            f"Cannot find {SUMMARY_PATH}. Run this script from the project root."
        )
    df = pd.read_csv(SUMMARY_PATH)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig = make_figure(df)
    stem = OUT_DIR / "Figure1_instability_by_correlation"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight",
                pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {stem}.pdf, .tiff and .png")


if __name__ == "__main__":
    run()
