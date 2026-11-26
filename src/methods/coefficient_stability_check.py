"""
coefficient_stability_check.py

Pilot script 2 of 5 (AGENT.md §8). Diagnoses whether N_DRAWS_PER_RHO=30
(item 55, "explicitly provisional") is enough to estimate the
training-data-redraw variance (source a) of the fitted model's own
coefficient on the true feature (coef_X1), using the relative-SE
formula AGENT.md already vets for exactly this purpose: Casella &
Berger (2002), sqrt(2/(n-1)) -- the approximate relative SE of a
sample-variance estimate from n iid draws (item 37/§5.10, "Source-(a)
MCSE convergence formula").

Reads generate_pilot_data.py's model_coefficients.parquet. Deliberately
does NOT touch the heavy per-replicate parquet files -- model
coefficients are a source-(a)-only quantity; the LIME replicate rows
belong to this script's sibling, lime_repetition_check.py.

Threshold: 10% relative SE. NOT an AGENT.md value -- chosen for
consistency with the same threshold used for D_REPS's sizing
(generate_pilot_data.py's header), which is itself not from AGENT.md
either. A stated, open choice, not a hidden default.
"""
import numpy as np
import pandas as pd

from generate_data import TRUE_FEATURE
from generate_pilot_data import OUTPUT_ROOT, N_DRAWS_PER_RHO

RELATIVE_SE_THRESHOLD = 0.10  # see module docstring


def theoretical_relative_se(n: int) -> float:
    """Casella & Berger (2002): relative SE of a sample-variance estimate
    from n iid draws ~= sqrt(2/(n-1)). Same formula item 37 already uses
    to justify 30 draws; applied here directly, not re-derived."""
    if n < 2:
        return np.inf
    return np.sqrt(2.0 / (n - 1))


def n_draws_needed_for_threshold(threshold: float = RELATIVE_SE_THRESHOLD) -> int:
    """Smallest n with theoretical_relative_se(n) < threshold. A property
    of the formula alone, not of the data -- deterministic."""
    n = 2
    while theoretical_relative_se(n) >= threshold:
        n += 1
    return n


def cumulative_variance_curve(values: np.ndarray) -> pd.DataFrame:
    """Running sample variance of `values` using the first n draws, for
    n = 2..len(values), in generation order. Draws are iid, so order
    carries no information about the true variance -- this is one
    realized trace, not an average over orderings."""
    rows = []
    for n in range(2, len(values) + 1):
        rows.append({
            "n_draws": n,
            "sample_variance": np.var(values[:n], ddof=1),
            "theoretical_relative_se": theoretical_relative_se(n),
        })
    return pd.DataFrame(rows)


def run():
    coef_path = OUTPUT_ROOT / "model_coefficients.parquet"
    df = pd.read_parquet(coef_path)
    col = f"coef_{TRUE_FEATURE}"

    needed_n = n_draws_needed_for_threshold()
    print(f"[coefficient_stability_check] {RELATIVE_SE_THRESHOLD:.0%} relative SE on the "
          f"variance estimate itself requires n>={needed_n} draws, by the formula alone "
          f"(a property of n, not of this data).")

    for rho, group in df.groupby("rho"):
        values = group.sort_values("draw")[col].to_numpy()
        n = len(values)
        curve = cumulative_variance_curve(values)
        final_rel_se = theoretical_relative_se(n)
        status = "OK" if final_rel_se < RELATIVE_SE_THRESHOLD else "BELOW TARGET PRECISION"
        print(f"[coefficient_stability_check] rho={rho}: n={n} draws, "
              f"Var(coef_{TRUE_FEATURE})={np.var(values, ddof=1):.6g}, "
              f"theoretical relative SE of that variance estimate={final_rel_se:.1%} -- {status}")
        out_path = OUTPUT_ROOT / f"rho={rho}" / "coefficient_stability_curve.csv"
        curve.to_csv(out_path, index=False)
        print(f"[coefficient_stability_check]   wrote {out_path}")

    if needed_n > N_DRAWS_PER_RHO:
        print(f"[coefficient_stability_check] NOTE -- {needed_n} draws would be needed to hit "
              f"{RELATIVE_SE_THRESHOLD:.0%} relative SE directly from the pilot's own "
              f"{N_DRAWS_PER_RHO} draws. This does NOT mean the 30-draw pilot fails its actual "
              f"purpose: items 51/52's bootstrap allocation (K_boot, derived from this pilot's "
              f"own variance components) is AGENT.md's stated mechanism for reaching full "
              f"precision on the main grid, not the raw pilot draws themselves. This check only "
              f"reports where the raw pilot sits against the benchmark -- it does not override "
              f"item 52's allocation step.")


if __name__ == "__main__":
    run()
