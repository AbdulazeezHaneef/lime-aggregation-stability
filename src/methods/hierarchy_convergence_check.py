"""
hierarchy_convergence_check.py

Pilot script 5 of 5 (AGENT.md §8). Two distinct jobs are assigned to
this script in AGENT.md, and they are NOT equally implementable from
what AGENT.md actually specifies:

1. B-growth convergence (§5.10, "Across-instance (B-growth) convergence.
   SE of the across-instance mean ~= SD-across-instances/sqrt(B)."),
   swept over B in {5,10,15,20} (§5.10). Implemented below using item
   50's own definition of V_rho,method as the mean of per-instance
   variances v_rho,method,i over B selected instances.

   Empirical SE at each B' comes from variability ACROSS THE PILOT'S
   INDEPENDENT DRAWS (source a), not from bootstrap-resampling within
   one draw's already-fixed B=20 instances. The latter was tried first
   and is WRONG: at B'==B (20==20, which is also the real pipeline's
   own B per item 59 -- not just a smoke-test edge case), there is only
   one possible subset of all 20 instances, so resampling-without-
   replacement from a fixed set of 20 collapses to the same value every
   time and the empirical SE falls to ~machine epsilon -- falsely
   suggesting total breakdown of the scaling law at the top of the
   sweep, caught empirically while testing this script against real
   output, not anticipated in the original design. Using each draw's
   own independent instance selection as the unit of replication avoids
   this: every draw gives a genuinely independent realization of
   V_rho,method(B') for any B' <= B, including B'==B.

2. "Whether [item 48's] baseline-degenerate floor holds at K_boot's
   reduced allocated inner-d" (§5.1: "hierarchy_convergence_check.py
   must check this empirically"). NOT IMPLEMENTED. This needs K_boot
   and "the per-resample inner-(d) count," which items 51/52 say are
   "derived from the pilot's own measured variance components" --
   AGENT.md never states the actual formula for that derivation
   anywhere in the document as given. Inventing one here would be
   exactly the kind of silent fabrication this project's 25 drafts of
   citation-by-citation verification were built to avoid. See
   check_baseline_degenerate_at_reduced_d() below: it names precisely
   what input is missing and raises rather than guessing.

   NOTE on attribution: §5.10's "Provisional outer-resample count for
   hierarchy_convergence_check.py's dry run: 200 (Efron & Tibshirani's
   corroborated-tier guidance)" was initially (wrongly) used as the
   B-growth check's bootstrap-resample count below. On reflection, that
   number almost certainly belongs to THIS blocked K_boot/baseline-
   degenerate piece instead -- "outer-resample count" and "dry run" are
   K_boot's own vocabulary (§5.6/5.7), not the B-growth check's, and the
   B-growth check (once fixed to use across-draw replication, see above)
   doesn't need a resample count at all. Left here, not reused below, so
   whoever implements this function later has it.
"""
import numpy as np
import pandas as pd

from generate_pilot_data import OUTPUT_ROOT

B_SWEEP = [5, 10, 15, 20]  # §5.10


def load_per_instance_variances() -> pd.DataFrame:
    """Prefers lime_repetition_check.py's already-computed v_rho,method,i;
    falls back to recomputing from the raw replicate parquet files so
    this script is still independently runnable on its own."""
    cached = OUTPUT_ROOT / "lime_repetition_check_per_instance.csv"
    if cached.exists():
        return pd.read_csv(cached)

    paths = sorted(OUTPUT_ROOT.glob("rho=*/draw=*.parquet"))
    if not paths:
        raise FileNotFoundError(
            f"No replicate parquet files under {OUTPUT_ROOT} and no cached "
            f"{cached.name}. Run generate_pilot_data.py (and ideally "
            f"lime_repetition_check.py) first."
        )
    frames = []
    for p in paths:
        rho = float(p.parent.name.split("=")[1])
        draw = int(p.stem.split("=")[1])
        df = pd.read_parquet(p)
        df["rho"] = rho
        df["draw"] = draw
        frames.append(df)
    full = pd.concat(frames, ignore_index=True)
    return (
        full.groupby(["rho", "method", "draw", "instance_pos"])["x1_weight"]
            .agg(v_rho_method_i=lambda s: np.var(s, ddof=1))
            .reset_index()
    )


def b_growth_convergence_check(per_instance: pd.DataFrame) -> pd.DataFrame:
    """
    For each (rho, method) and each B' in B_SWEEP: within EACH draw,
    takes that draw's first B' selected instances (by instance_pos,
    i.e. selection order) and computes that draw's own partial
    V_rho,method(B') = mean(v_i over those B' instances) -- item 50's
    own definition, restricted to a prefix of the full B. The SD of
    these partial-V values ACROSS DRAWS is the Monte Carlo estimate of
    V's own SE at that B': every draw is an independent realization of
    the whole selection-and-measurement process (source a), so this
    works even at B'==B, unlike resampling within one draw's fixed set.
    """
    rows = []
    for (rho, method), group in per_instance.groupby(["rho", "method"]):
        pop_sd = group["v_rho_method_i"].std(ddof=1)
        n_draws = group["draw"].nunique()
        if n_draws < 2:
            continue  # SD across draws is undefined with fewer than 2 draws

        for b_prime in B_SWEEP:
            partial_means = []
            insufficient = False
            for _, draw_group in group.groupby("draw"):
                draw_group = draw_group.sort_values("instance_pos")
                if len(draw_group) < b_prime:
                    insufficient = True
                    break
                partial_means.append(draw_group["v_rho_method_i"].iloc[:b_prime].mean())
            if insufficient:
                continue  # this draw selected fewer than B' instances -- config mismatch, skip

            partial_means = np.array(partial_means)
            empirical_se = partial_means.std(ddof=1)
            theoretical_se = pop_sd / np.sqrt(b_prime)
            rows.append({
                "rho": rho, "method": method, "B_prime": b_prime,
                "n_draws": n_draws,
                "empirical_se": empirical_se,
                "theoretical_se": theoretical_se,
                "empirical_over_theoretical": (empirical_se / theoretical_se
                                                if theoretical_se else np.nan),
            })
    return pd.DataFrame(rows)


def check_baseline_degenerate_at_reduced_d():
    """
    NOT IMPLEMENTED -- blocked on a genuine spec gap, not deferred out
    of laziness.

    AGENT.md item 48 flags: "whether this floor holds at K_boot's
    reduced allocated inner-d," and assigns the empirical check to this
    script (§5.1). Items 51/52 name the INPUTS this needs -- K_boot and
    the per-resample inner-(d) count -- and say they are "derived from
    the pilot's own measured variance components," but no formula
    connecting those variance components to an actual K_boot/inner-d
    number appears anywhere in AGENT.md draft 25 as given. Without that
    formula, any K_boot value used here would be fabricated, not
    derived -- exactly what this project's own standing verification
    discipline (§3: "every claim's confidence tiered ... rather than
    letting 'already written down' pass for verified") rules out.

    Resolve item 51/52's allocation formula first (outside this
    script), then implement this function against it.
    """
    raise NotImplementedError(
        "Blocked on item 51/52's bootstrap-allocation formula (K_boot, "
        "reduced inner-d), which is not specified anywhere in AGENT.md "
        "draft 25. Not implemented, to avoid fabricating that formula."
    )


def run():
    per_instance = load_per_instance_variances()

    results = b_growth_convergence_check(per_instance)
    print("[hierarchy_convergence_check] B-growth convergence "
          "(empirical SE from variability across the pilot's own independent draws):")

    if results.empty:
        max_available = int(per_instance.groupby(["rho", "method", "draw"]).size().max())
        n_draws_seen = int(per_instance.groupby(["rho", "method"])["draw"].nunique().max())
        print(f"[hierarchy_convergence_check] NO B-sweep POINTS COMPUTED -- either every value "
              f"in B_SWEEP={B_SWEEP} exceeds the {max_available} instance(s) actually selected "
              f"per draw, or fewer than 2 draws are available ({n_draws_seen} seen). Both are "
              f"config mismatches (e.g. a pilot run with generate_pilot_data.B < max(B_SWEEP), "
              f"or N_DRAWS_PER_RHO=1), not a crash to ignore: nothing below was computed.")
    else:
        summary = (results.groupby(["rho", "method", "B_prime"])["empirical_over_theoretical"]
                   .mean().reset_index())
        print(summary.to_string(index=False))
        print("[hierarchy_convergence_check] ratio near 1.0 confirms SD-across-"
              "instances/sqrt(B) scaling (§5.10); systematic departure from 1.0 "
              "flags where that approximation breaks down for this B-sweep.")

    out_path = OUTPUT_ROOT / "hierarchy_b_growth_check.csv"
    results.to_csv(out_path, index=False)
    print(f"[hierarchy_convergence_check] wrote {out_path}")

    print("[hierarchy_convergence_check] baseline-degenerate-at-reduced-d "
          "check (item 48/§5.1): NOT RUN -- see "
          "check_baseline_degenerate_at_reduced_d()'s docstring for exactly "
          "what AGENT.md is missing before this can be implemented.")


if __name__ == "__main__":
    run()
