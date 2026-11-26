"""
variance_decomposition_check.py

NOT one of AGENT.md's original 5 pilot scripts -- follow-up analysis
triggered by hierarchy_convergence_check.py's B-growth result on the
first real pilot run: the empirical/theoretical SE ratio grew
monotonically with B instead of staying near 1.0, across all 4 rho
levels and both methods. That result is consistent with the 20
instances selected within one draw NOT being independent realizations
of v_i -- they share whatever model got fit in that draw, so if models
vary in "jumpiness" draw to draw, every instance under a jumpy draw
inherits that jumpiness together.

This script tests that diagnosis directly: a one-way random-effects
ANOVA decomposition of v_rho,method,i's total variance into a
between-draw component (tau^2 -- variance of the typical v_i level from
one draw's fitted model to the next) and a within-draw component
(sigma^2 -- variance among the B instances sharing one draw's model).
ICC = tau^2 / (tau^2 + sigma^2) is the single-number summary: near 1
means draw-level sharing dominates, confirming the diagnosis and
pointing at more independent draws (not more instances/draw) as the
fix; near 0 means the diagnosis does NOT hold and the B-growth result
needs a different explanation.

No new data generation -- reads lime_repetition_check_per_instance.csv,
already on disk from the pilot run.
"""
import pathlib
import numpy as np
import pandas as pd

from generate_pilot_data import OUTPUT_ROOT


def one_way_variance_decomposition(values_by_draw: list) -> dict:
    """Classical method-of-moments ANOVA estimator (Searle, Casella &
    McCulloch, "Variance Components," 1992 -- the standard reference for
    this decomposition; not independently page-checked here, but the
    mean-square identity itself is verified below by recovering known
    tau^2/sigma^2 from simulated data before trusting it on real pilot
    numbers). Requires a balanced design: same instance count B in
    every draw."""
    n_draws = len(values_by_draw)
    B = len(values_by_draw[0])
    assert all(len(v) == B for v in values_by_draw), "unbalanced design"

    draw_means = np.array([v.mean() for v in values_by_draw])
    grand_mean = draw_means.mean()

    ms_between = B * np.sum((draw_means - grand_mean) ** 2) / (n_draws - 1)
    ss_within = sum(np.sum((v - m) ** 2) for v, m in zip(values_by_draw, draw_means))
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
    values_by_draw = [rng.normal(effect, np.sqrt(true_sigma2), B) for effect in draw_effects]
    result = one_way_variance_decomposition(values_by_draw)
    print(f"[self-test scale={scale:.0e}] true tau2={true_tau2:.3e} sigma2={true_sigma2:.3e} | "
          f"recovered tau2={result['tau2_between_draw']:.3e} sigma2={result['sigma2_within_draw']:.3e} "
          f"icc_true={true_tau2/(true_tau2+true_sigma2):.3f} icc_recovered={result['icc']:.3f}")


def run():
    _self_test(scale=1.0)
    _self_test(scale=1e-18)  # pilot's actual v_i values are ~1e-9, so v_i^2 terms ~1e-18 -- confirm no precision issue at that scale

    per_instance_path = OUTPUT_ROOT / "lime_repetition_check_per_instance.csv"
    if not per_instance_path.exists():
        raise FileNotFoundError(f"{per_instance_path} not found -- run lime_repetition_check.py first.")
    df = pd.read_csv(per_instance_path)

    rows = []
    for (rho, method), group in df.groupby(["rho", "method"]):
        values_by_draw = [
            g.sort_values("instance_pos")["v_rho_method_i"].to_numpy()
            for _, g in group.groupby("draw")
        ]
        b_counts = {len(v) for v in values_by_draw}
        if len(b_counts) > 1:
            print(f"[variance_decomposition_check] rho={rho} method={method}: "
                  f"UNBALANCED instance counts across draws ({b_counts}) -- skipping.")
            continue

        result = one_way_variance_decomposition(values_by_draw)
        result["rho"] = rho
        result["method"] = method
        rows.append(result)
        print(f"[variance_decomposition_check] rho={rho} method={method}: "
              f"ICC={result['icc']:.3f} (tau2={result['tau2_between_draw']:.3e}, "
              f"sigma2={result['sigma2_within_draw']:.3e}) -- "
              f"{'draw-level variance dominates' if result['icc'] > 0.5 else 'within-draw variance dominates'}")

    out = pd.DataFrame(rows)
    out_path = OUTPUT_ROOT / "variance_decomposition.csv"
    out.to_csv(out_path, index=False)
    print(f"[variance_decomposition_check] wrote {out_path}")
    print()
    print("[variance_decomposition_check] INTERPRETATION: ICC near 1 confirms the")
    print("B-growth result (more instances/draw won't buy precision; more")
    print("independent draws would). ICC near 0 means the diagnosis does NOT hold.")


if __name__ == "__main__":
    run()
