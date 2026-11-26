"""
power_check.py

Item 46's power check: before committing compute to the full main grid,
confirms the planned design (N_DRAWS=202/rho, B=3 -- the settled
allocation -- plus the already-validated bootstrap CI mechanism) can
actually DETECT a real effect, if one exists, at an acceptable rate --
not just that it produces a narrow CI. Precision and power are different
questions; item 46 is explicit that both need checking.

Power(true_ratio) = P(bootstrap CI lower bound > 1.5 | the true
inflation ratio is actually true_ratio), estimated via Monte Carlo:
simulate many synthetic datasets at the PLANNED design's scale, using
each rho's own REAL measured relative noise structure (tau2/sigma2 from
variance_decomposition_check.py and lime_repetition_check.py's actual
pilot output, rescaled to be dimensionless relative to each arm's own
real mean V -- preserves the real signal-to-noise ratio while letting
the hypothesized true_ratio vary), and checking how often the CI
correctly clears 1.5.

Uses the PLAIN percentile bootstrap, not BCa -- a reasoned trade, not an
unexamined shortcut: both were validated to ~94% coverage in
bootstrap_ci_check.py's own self-test after its simulator fix, so there
is no remaining accuracy gap to justify BCa's O(n_draws^2) jackknife
cost across the hundreds of simulations x candidate ratios this check
needs.

SEEDING -- fixed, reproducibility is mandatory project-wide. Previously
unseeded here. This script's output (power_check.csv) backs the power-
adequacy claim run_grid.py's own docstring cites as justification for
the chosen design (202 draws/rho, B=3) -- a methodological claim that
should be exactly regenerable, not a one-off Monte Carlo realization.
SEED is fixed, documented below, and recorded in the output CSV.
"""
import numpy as np
import pandas as pd

from generate_pilot_data import OUTPUT_ROOT
from bootstrap_ci_check import _simulate_clustered_dataset, _group_by_draw, cluster_bootstrap_V

N_DRAWS_PLANNED = 202     # the settled main-grid design
B_PLANNED = 3             # the settled main-grid design
D_REPS_PLANNED = 202      # the settled main-grid design -- drives chi2_df below
N_SIMS = 100              # Monte Carlo datasets per (rho, true_ratio) cell
K_BOOT_POWER = 200        # reduced from the real K_boot=1000 for this check's own speed
INFLATION_THRESHOLD = 1.5
CANDIDATE_RATIOS = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]
SEED = 0                  # fixed, documented, matches the project's other seeded scripts

# Real measured values: (tau2, sigma2, mean_V), from variance_decomposition_check.py
# and lime_repetition_check.py's own printed output on the real pilot run.
REAL_STATS = {
    0.0: {"random": (2.153e-17, 3.869e-17, 6.021548e-09), "sp_lime": (2.174e-17, 2.820e-17, 6.058436e-09)},
    0.3: {"random": (1.469e-17, 3.559e-17, 5.755274e-09), "sp_lime": (1.600e-17, 2.143e-17, 5.793067e-09)},
    0.6: {"random": (6.403e-18, 8.904e-18, 4.142765e-09), "sp_lime": (5.273e-18, 1.273e-17, 4.200181e-09)},
    0.9: {"random": (8.462e-17, 3.749e-17, 7.120835e-09), "sp_lime": (8.150e-17, 4.432e-17, 7.083759e-09)},
}


def relative_tau2_sigma2(tau2, sigma2, mean_v):
    """Rescales to dimensionless units where the arm's own mean V = 1.0,
    matching _simulate_clustered_dataset's parameterization. Preserves
    the REAL relative noise-to-signal ratio measured from actual data."""
    return tau2 / mean_v ** 2, sigma2 / mean_v ** 2


def bootstrap_ci_plain(sp_arrays, rand_arrays, rng, k_boot):
    boot_ratio = np.empty(k_boot)
    for k in range(k_boot):
        v_sp = cluster_bootstrap_V(sp_arrays, rng)
        v_rand = cluster_bootstrap_V(rand_arrays, rng)
        boot_ratio[k] = v_sp / v_rand if v_rand else np.nan
    return np.percentile(boot_ratio, [2.5, 97.5])


def power_at(rho, true_ratio, rng):
    rand_tau2, rand_sigma2, rand_mean = REAL_STATS[rho]["random"]
    sp_tau2, sp_sigma2, sp_mean = REAL_STATS[rho]["sp_lime"]
    tau2_rand_rel, sigma2_rand_rel = relative_tau2_sigma2(rand_tau2, rand_sigma2, rand_mean)
    tau2_sp_rel, sigma2_sp_rel = relative_tau2_sigma2(sp_tau2, sp_sigma2, sp_mean)

    detections = 0
    for _ in range(N_SIMS):
        data = _simulate_clustered_dataset(
            rng, n_draws=N_DRAWS_PLANNED, B=B_PLANNED,
            tau2_sp=tau2_sp_rel, sigma2_sp=sigma2_sp_rel,
            tau2_rand=tau2_rand_rel, sigma2_rand=sigma2_rand_rel,
            true_ratio=true_ratio, chi2_df=D_REPS_PLANNED - 1,
        )
        sp = data[data["method"] == "sp_lime"]
        rand = data[data["method"] == "random"]
        sp_arrays = _group_by_draw(sp)
        rand_arrays = _group_by_draw(rand)
        ci_lo, ci_hi = bootstrap_ci_plain(sp_arrays, rand_arrays, rng, K_BOOT_POWER)
        if ci_lo > INFLATION_THRESHOLD:
            detections += 1
    return detections / N_SIMS


def run():
    print(f"[power_check] seed={SEED} (fixed -- rerun reproduces these exact power figures)")
    rng = np.random.default_rng(SEED)
    rows = []
    for rho in REAL_STATS:
        print(f"[power_check] rho={rho}:")
        for true_ratio in CANDIDATE_RATIOS:
            power = power_at(rho, true_ratio, rng)
            rows.append({"rho": rho, "true_ratio": true_ratio, "power": power, "seed": SEED})
            print(f"  true_ratio={true_ratio}: power={power:.2f}")

    # Explicit row-count check -- added after a console paste appeared to
    # show true_ratio=1.75 missing under rho=0.6 and true_ratio=2.0 missing
    # under rho=0.9. cochran_B_check.py hit an identical-looking situation
    # that turned out, once checked explicitly, to be a pure terminal
    # paste artifact. Same risk here -- check it directly rather than
    # re-reading pasted console text.
    expected = len(REAL_STATS) * len(CANDIDATE_RATIOS)
    if len(rows) != expected:
        raise RuntimeError(
            f"power_check produced {len(rows)} rows, expected {expected} "
            f"({len(REAL_STATS)} rhos x {len(CANDIDATE_RATIOS)} candidate "
            f"ratios). At least one (rho, true_ratio) cell is missing -- "
            f"investigate before trusting the power curve below."
        )
    print(f"[power_check] row count check: {len(rows)}/{expected} OK")

    out = pd.DataFrame(rows)
    out_path = OUTPUT_ROOT / "power_check.csv"
    out.to_csv(out_path, index=False)
    print(f"[power_check] wrote {out_path}")
    print()
    print("[power_check] INTERPRETATION: power = fraction of simulated datasets, at that")
    print("TRUE inflation ratio and the PLANNED design (202 draws/rho, B=3), where the")
    print("bootstrap CI's lower bound correctly clears 1.5. Conventional target: 80%.")
    print("Sanity check: power at true_ratio=1.0 should be LOW (close to the test's own")
    print("false-positive rate, not anywhere near 50%+) -- if it isn't, something is wrong.")


if __name__ == "__main__":
    run()
