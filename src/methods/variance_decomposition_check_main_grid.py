"""
variance_decomposition_check_main_grid.py

Main-grid counterpart to variance_decomposition_check.py. That script's
ICC values (3.1 of the manuscript) were computed at pilot precision
(N_DRAWS_PER_RHO=30, D_REPS=150, B=20) and never recomputed at the
precision the headline result (3.3/3.4) actually uses. This script
applies the identical one-way random-effects ANOVA decomposition --
same function, same self-tests, unchanged -- to the main-grid data
instead, so the manuscript can report ICC at the precision it actually
relies on, not just at pilot precision.

Only two things differ from the pilot version:
1. Input path: data/raw/main_grid/per_instance_variances.csv instead of
   data/raw/pilot/lime_repetition_check_per_instance.csv.
2. No instance_pos sort before grouping by draw -- the main-grid file's
   own consumer, nested_pool_bootstrap_ci_check.py, reads it the same
   way (plain groupby("draw"), no instance-level sort), and the
   decomposition itself is order-invariant within a draw regardless.

Everything else -- the decomposition function, the balanced-design
check, both self-tests, the ICC interpretation printout -- is copied
unchanged from variance_decomposition_check.py.

Reads:
  data/raw/main_grid/per_instance_variances.csv
Writes:
  data/raw/main_grid/variance_decomposition_main_grid.csv
"""
import pathlib
import numpy as np
import pandas as pd

MAIN_GRID_ROOT = pathlib.Path("data/raw/main_grid")


def one_way_variance_decomposition(values_by_draw: list) -> dict:
    """Classical method-of-moments ANOVA estimator (Searle, Casella &
    McCulloch, "Variance Components," 1992 -- the standard reference for
    this decomposition; not independently page-checked here, but the
    mean-square identity itself is verified below by recovering known
    tau^2/sigma^2 from simulated data before trusting it on real
    main-grid numbers). Requires a balanced design: same instance count
    B in every draw -- holds here since B=3 is fixed throughout the
    main grid."""
    n_draws = len(values_by_draw)
    B = len(values_by_draw[0])
    assert all(len(v) == B for v in values_by_draw), "unbalanced design"

    draw_means = np.array([v.mean() for v in values_by_draw])
    grand_mean = draw_means.mean()

    ms_between = B * np.sum((draw_means - grand_mean) ** 2) / (n_draws - 1)
    ss_within = sum(np.sum((v - m) ** 2)
                    for v, m in zip(values_by_draw, draw_means))
    ms_within = ss_within / (n_draws * (B - 1))

    sigma2 = ms_within
    tau2 = max((ms_between - ms_within) / B, 0.0)
    icc = tau2 / (tau2 + sigma2) if (tau2 + sigma2) > 0 else np.nan

    return {
        "n_draws": n_draws, "B": B,
        "ms_between": ms_between, "ms_within": ms_within,
        "tau2_between_draw": tau2, "sigma2_within_draw": sigma2,
        "icc": icc,
    }


def _self_test(scale=1.0):
    rng = np.random.default_rng(0)
    true_tau2, true_sigma2 = 2.0 * scale, 0.5 * scale
    n_draws, B = 500, 20
    draw_effects = rng.normal(0, np.sqrt(true_tau2), n_draws)
    values_by_draw = [rng.normal(effect, np.sqrt(true_sigma2), B)
                      for effect in draw_effects]
    result = one_way_variance_decomposition(values_by_draw)
    print(f"[self-test scale={scale:.0e}] true tau2={true_tau2:.3e} sigma2={true_sigma2:.3e} | "
          f"recovered tau2={result['tau2_between_draw']:.3e} sigma2={result['sigma2_within_draw']:.3e} "
          f"icc_true={true_tau2/(true_tau2+true_sigma2):.3f} icc_recovered={result['icc']:.3f}")


def run():
    _self_test(scale=1.0)
    # main-grid v_i values are also ~1e-9 scale (same metric as pilot), so v_i^2 terms ~1e-18 -- confirm no precision issue at that scale
    _self_test(scale=1e-18)

    per_instance_path = MAIN_GRID_ROOT / "per_instance_variances.csv"
    if not per_instance_path.exists():
        raise FileNotFoundError(
            f"{per_instance_path} not found -- run run_grid.py first.")
    df = pd.read_csv(per_instance_path)

    rows = []
    for (rho, method), group in df.groupby(["rho", "method"]):
        values_by_draw = [
            g["v_rho_method_i"].to_numpy()
            for _, g in group.groupby("draw")
        ]
        b_counts = {len(v) for v in values_by_draw}
        if len(b_counts) > 1:
            print(f"[variance_decomposition_check_main_grid] rho={rho} method={method}: "
                  f"UNBALANCED instance counts across draws ({b_counts}) -- skipping.")
            continue

        result = one_way_variance_decomposition(values_by_draw)
        result["rho"] = rho
        result["method"] = method
        rows.append(result)
        print(f"[variance_decomposition_check_main_grid] rho={rho} method={method}: "
              f"ICC={result['icc']:.3f} (tau2={result['tau2_between_draw']:.3e}, "
              f"sigma2={result['sigma2_within_draw']:.3e}) -- "
              f"{'draw-level variance dominates' if result['icc'] > 0.5 else 'within-draw variance dominates'}")

    out = pd.DataFrame(rows)
    out_path = MAIN_GRID_ROOT / "variance_decomposition_main_grid.csv"
    out.to_csv(out_path, index=False)
    print(f"[variance_decomposition_check_main_grid] wrote {out_path}")
    print()
    print("[variance_decomposition_check_main_grid] INTERPRETATION: ICC near 1 means")
    print("draw-level (between-model) variance dominates at main-grid precision;")
    print("near 0 means within-draw (instance-level) variance dominates.")


if __name__ == "__main__":
    run()
