"""
cochran_B_check.py

Closes the single-source-of-truth gap flagged in review: run_grid.py's
B=3 was justified only by a chat-level claim ("Cochran-pooled optimum
across all 8 rho/method cells, 1.617, rounded up"), with no script in
this repo actually computing it. This script computes it directly.

Cochran (1977, Sampling Techniques, 3rd ed., section 10.7), two-stage
optimal subsample-size formula:

    B* = sqrt( (c1/c2) * (S_w^2 / S_b^2) )

Mapped onto this project:
  - S_b^2 = tau^2 (between-draw variance of a draw's own mean V),
    S_w^2 = sigma^2 (within-draw variance among the B instances sharing
    one draw's model) -- BOTH ALREADY MEASURED, per (rho, method), in
    variance_decomposition_check.py's own pilot-stage output (B=20,
    more within-draw df per draw than the main grid's B=3 -- using the
    pilot's richer estimate here is the correct textbook order: pilot
    study estimates variance components at generous scale, THEN Cochran
    allocates the real study's B from them. Re-estimating tau^2/sigma^2
    from the main grid's own B=3 data would be circular).
  - c1 = fixed cost per draw, independent of B: model fit + pool/train
    generation + (sp_lime arm only) SubmodularPick's own full-pool
    explanation step. That step explains ALL N_POOL pool instances
    regardless of how many (B) end up selected -- a cost NOT previously
    documented anywhere in this repo's comments, and almost certainly
    the dominant piece of c1 for the sp_lime arm.
  - c2 = marginal cost of adding ONE more instance to B, counted across
    BOTH arms together (B is one shared config value -- raising it adds
    one replicate-set to EACH arm, not just one): 2 * D_REPS * (one
    explain_instance() call's wall time).

c1 and c2 are MEASURED directly below, by timing the real
generate_pilot_data.py functions on a handful of real draws at the
pilot's own settings (B=20, D_REPS=150) -- not back-derived from the
aggregate 52-56s/draw figure, which bundles c1 and c2 together and
can't be split apart after the fact.

Runtime cost of running this script: a few real draws at pilot settings,
~52-56s each (per generate_pilot_data.py's own confirmed timing) -- a
few minutes total, not a rerun of the main grid.

c1, c2, and c1/c2 are now written into cochran_B_check.csv alongside each
row's B* (previously printed to console only, then retyped as literal
constants in build_tableS1_cochran_B.py -- that script now reads them
from this CSV instead, so the two can no longer drift apart).

ASSUMPTION, flagged rather than silently matched: per-cell B* is pooled
across all 8 (rho, method) cells by a straight UNWEIGHTED mean. This is
the same granularity the original chat-level "1.617" claimed, but the
exact pooling method used there was never stated anywhere checkable. If
a cost- or precision-weighted pooling was actually intended, this will
give a different number and needs re-deriving against that scheme.

SEEDING -- fixed, reproducibility is mandatory project-wide. Previously
the root SeedSequence used to pick which real draws get timed was
unseeded, so a different set of draws (and therefore a different model,
pool, and set of instances) got timed every run. Fixed below: a single
module-level SEED roots the whole spawn tree, so the SAME draws are
timed on every run. This does NOT make the wall-clock timings themselves
(t_model_fit, t_pool_gen, etc.) bit-for-bit reproducible across
different machines or OS scheduling -- that limitation is real and
already disclosed honestly in build_tableS1_cochran_B.py's own
docstring. What seeding fixes is which synthetic data and model get
timed, which was previously not fixed either.
"""
import time

import numpy as np
import pandas as pd

from generate_pilot_data import (
    fit_model_and_coef, select_sp_lime, run_d_replicates,
    OUTPUT_ROOT, N_POOL, D_REPS as PILOT_D_REPS, B as PILOT_B,
)
from generate_data import generate_dataset, FEATURE_COLUMNS

N_TIMING_DRAWS = 3          # real draws timed per rho -- cheap: a few minutes total
N_TIMING_INSTANCES = 5      # instances' worth of replicate cost timed directly per
                            # draw (not all B=20), then averaged -- D_REPS replicate
                            # cost is the same per instance regardless of which one
TIMING_RHOS = (0.0, 0.9)    # cost should be rho-independent in principle -- this
                            # checks that empirically rather than assuming it
SEED = 0                    # fixed, documented -- see module docstring


def time_one_draw(rho: float, seed: np.random.SeedSequence) -> dict:
    """Times, on one real draw: (a) model fit, (b) pool generation,
    (c) SubmodularPick's own full-pool explanation step (sp_lime-only,
    B-independent), (d) per-instance replicate cost (D_REPS calls),
    averaged over a handful of instances (shared cost unit, same for
    both arms)."""
    train_seed, pool_seed, c_seed = seed.spawn(3)

    t0 = time.perf_counter()
    model, train_df, _ = fit_model_and_coef(train_seed, rho, draw_idx=-1)
    t_model_fit = time.perf_counter() - t0

    t0 = time.perf_counter()
    pool_rng = np.random.default_rng(pool_seed)
    pool_df = generate_dataset(pool_rng, N_POOL, rho)
    t_pool_gen = time.perf_counter() - t0

    predict_fn = model.predict_proba
    sp_c_seed, _rand_c_seed = c_seed.spawn(2)

    t0 = time.perf_counter()
    sp_idx, _, _ = select_sp_lime(pool_df, predict_fn, sp_c_seed)
    t_submodular_pick = time.perf_counter() - t0

    d_seeds = sp_c_seed.spawn(N_TIMING_INSTANCES)
    per_instance_times = []
    for pool_i, d_seed in zip(sp_idx[:N_TIMING_INSTANCES], d_seeds):
        instance_row = pool_df.iloc[pool_i][FEATURE_COLUMNS].values
        t0 = time.perf_counter()
        run_d_replicates(instance_row, train_df[FEATURE_COLUMNS].values,
                          predict_fn, d_seed, d_reps=PILOT_D_REPS)
        per_instance_times.append(time.perf_counter() - t0)

    return {
        "rho": rho,
        "t_model_fit": t_model_fit,
        "t_pool_gen": t_pool_gen,
        "t_submodular_pick": t_submodular_pick,
        "t_replicate_per_instance": float(np.mean(per_instance_times)),
    }


def measure_costs() -> pd.DataFrame:
    root = np.random.SeedSequence(SEED)
    rho_seeds = root.spawn(len(TIMING_RHOS))
    rows = []
    for rho, rho_seed in zip(TIMING_RHOS, rho_seeds):
        seeds = rho_seed.spawn(N_TIMING_DRAWS)
        for seed in seeds:
            rows.append(time_one_draw(rho, seed))

    # Explicit row-count check -- added after two separate runs both
    # showed 5 timing rows printed instead of the expected 6 (3 draws x
    # 2 rhos), identically shaped (3 at rho=0.0, 2 at rho=0.9) both
    # times. That consistency is NOT what a terminal paste/render glitch
    # looks like (those varied randomly elsewhere in this project's
    # output); it looks like a real, reproducible gap. This makes the
    # count explicit and fails loudly rather than leaving it to be
    # (mis)read off a terminal paste again.
    expected = len(TIMING_RHOS) * N_TIMING_DRAWS
    if len(rows) != expected:
        raise RuntimeError(
            f"measure_costs() produced {len(rows)} timing rows, expected "
            f"{expected} ({len(TIMING_RHOS)} rhos x {N_TIMING_DRAWS} draws "
            f"each). At least one time_one_draw() call did not return a "
            f"row. Investigate before trusting c1/c2/B* below -- do not "
            f"proceed on a partial timing sample silently."
        )
    print(f"[cochran_B_check] timing row count check: {len(rows)}/{expected} OK")
    return pd.DataFrame(rows)


def cochran_B_star(tau2: float, sigma2: float, c1: float, c2: float) -> float:
    """Cochran (1977), section 10.7: m* = sqrt((c1/c2) * (S_w^2/S_b^2)).
    Returns the unrounded optimum -- rounding/safety-margin decisions
    belong to run_grid.py's config, not to this measurement."""
    if tau2 <= 0:
        return np.inf
    return np.sqrt((c1 / c2) * (sigma2 / tau2))


def run():
    print(f"[cochran_B_check] seed={SEED} (fixed -- rerun times the SAME draws; wall-clock "
          f"costs themselves will still vary by machine, see module docstring)")
    print(f"[cochran_B_check] pilot settings used for timing: B={PILOT_B}, "
          f"D_REPS={PILOT_D_REPS}, N_POOL={N_POOL}")
    print(f"[cochran_B_check] timing {N_TIMING_DRAWS} real draw(s) per rho "
          f"across rho={TIMING_RHOS} ...")
    timing = measure_costs()
    print(timing.to_string(index=False))

    t_model_fit = timing["t_model_fit"].mean()
    t_pool_gen = timing["t_pool_gen"].mean()
    t_submodular = timing["t_submodular_pick"].mean()
    t_replicate = timing["t_replicate_per_instance"].mean()

    c1 = t_model_fit + t_pool_gen + t_submodular
    c2 = 2 * t_replicate

    print(f"\n[cochran_B_check] c1 (fixed cost/draw) = {c1:.3f}s "
          f"(model_fit={t_model_fit:.3f}, pool_gen={t_pool_gen:.3f}, "
          f"submodular_pick={t_submodular:.3f})")
    print(f"[cochran_B_check] c2 (marginal cost/instance, both arms) = {c2:.3f}s "
          f"(2 x {t_replicate:.3f}s/instance)")
    print(f"[cochran_B_check] c1/c2 ratio = {c1 / c2:.3f}")

    var_decomp_path = OUTPUT_ROOT / "variance_decomposition.csv"
    var_decomp = pd.read_csv(var_decomp_path)

    rows = []
    for _, row in var_decomp.iterrows():
        b_star = cochran_B_star(row["tau2_between_draw"], row["sigma2_within_draw"], c1, c2)
        rows.append({
            "rho": row["rho"], "method": row["method"], "B_star": b_star,
            # c1/c2/ratio persisted here, not just printed -- previously
            # build_tableS1_cochran_B.py hardcoded these as stale literals
            # from an earlier run, which silently drifted out of sync with
            # whatever this script actually measured on the next rerun.
            "c1_fixed_cost_per_draw": c1, "c2_marginal_cost_per_instance": c2,
            "c1_c2_ratio": c1 / c2, "seed": SEED,
        })
        print(f"[cochran_B_check] rho={row['rho']} method={row['method']}: B*={b_star:.3f}")

    out = pd.DataFrame(rows)
    pooled_B_star = out["B_star"].mean()
    print(f"\n[cochran_B_check] pooled B* (unweighted mean across {len(out)} cells) "
          f"= {pooled_B_star:.3f}")
    print(f"[cochran_B_check] run_grid.py used B=3 (chat-level claim: 1.617, rounded "
          f"up). This measurement: {pooled_B_star:.3f}.")

    out_path = OUTPUT_ROOT / "cochran_B_check.csv"
    out.to_csv(out_path, index=False)
    print(f"[cochran_B_check] wrote {out_path}")


if __name__ == "__main__":
    run()
