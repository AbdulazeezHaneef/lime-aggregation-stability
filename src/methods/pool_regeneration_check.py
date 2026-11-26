"""
pool_regeneration_check.py

NOT one of AGENT.md's original scripts -- built to answer one specific
question before K_boot can be set honestly: do the already-measured
tau^2 (between-draw) and sigma^2 (within-draw) components capture ALL
the relevant variance, or does regenerating the pool and reselecting
instances -- holding the fitted model fixed -- ALSO move V_rho,method
by a non-trivial amount? "Full resimulation" (AGENT.md §5.6) implies
K_boot redoes pool-gen + selection per resample, which is a variance
source this project has not yet measured at all.

Method: take a handful of already-fitted models from the real pilot
(reconstructed from model_coefficients.parquet -- no refit needed,
LogisticRegression(C=np.inf) coefficients are set directly), regenerate
the pool K_TEST times per model with FRESH independent seeds, reselect
both arms' instances each time, and measure how much V_rho,method moves
across pool regenerations, holding the model fixed. Compare that spread
to the already-measured tau^2.

Uses a REDUCED B and D_REPS for speed (this is a diagnostic sizing check,
not a precision measurement) -- stated explicitly, not hidden.

SEEDING -- fixed, reproducibility is mandatory for every script in this
project, no exceptions for diagnostic/sizing checks. Previously the root
SeedSequence here was left unseeded, on the reasoning that it was
"diagnostic-only -- not part of the pilot's own master-seed hierarchy."
That reasoning is overridden: this script's output (pool_regen_relative_sd)
now feeds directly into nested_pool_bootstrap_ci_check.py, which feeds a
reported manuscript result. SEED is fixed, documented below, and
recorded in the output CSV. IMPORTANT: any pool_regeneration_check.csv
generated before this fix was produced by an unseeded run and cannot be
exactly reproduced -- re-run this script to get the reproducible version,
then re-run nested_pool_bootstrap_ci_check.py against the new output.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from generate_data import generate_dataset, FEATURE_COLUMNS, TRUE_FEATURE
from generate_pilot_data import (
    OUTPUT_ROOT, select_sp_lime, select_random, run_d_replicates,
    N_POOL, NUM_FEATURES,
)

N_MODELS_TO_TEST = 3          # how many real (rho, draw) models to sample
K_POOL_REGENERATIONS = 10     # fresh pools per model
B_TEST = 10                   # reduced from the real B for speed -- diagnostic only
D_REPS_TEST = 20              # reduced from the real D_REPS for speed -- diagnostic only
SEED = 0                      # fixed, documented, matches the project's other seeded scripts


def load_real_model(rho: float, draw: int, coef_df: pd.DataFrame) -> LogisticRegression:
    """Reconstructs the EXACT fitted model from the real pilot's saved
    coefficients -- no refit, no approximation. LogisticRegression lets
    coef_/intercept_/classes_ be set directly and used for predict_proba
    immediately."""
    row = coef_df[(coef_df["rho"] == rho) & (coef_df["draw"] == draw)].iloc[0]
    model = LogisticRegression(C=np.inf)
    model.classes_ = np.array([0, 1])
    model.coef_ = np.array([[row[f"coef_{f}"] for f in FEATURE_COLUMNS]])
    model.intercept_ = np.array([row["intercept"]])
    return model


def one_pool_V(model, rho, seed):
    """One fresh pool regeneration + reselection + measurement, holding
    the model fixed. Returns {method: V_rho,method} for this one pool."""
    pool_seed, c_seed = seed.spawn(2)
    pool_rng = np.random.default_rng(pool_seed)
    pool_df = generate_dataset(pool_rng, N_POOL, rho)
    predict_fn = model.predict_proba

    sp_c_seed, rand_c_seed = c_seed.spawn(2)
    results = {}

    sp_idx, _, _ = select_sp_lime(pool_df, predict_fn, sp_c_seed)
    # select_sp_lime's B comes from generate_pilot_data's module-level B;
    # override for this diagnostic's smaller test scale.
    sp_idx = sp_idx[:B_TEST]
    d_seeds_sp = sp_c_seed.spawn(len(sp_idx))
    v_sp = []
    for pool_i, d_seed in zip(sp_idx, d_seeds_sp):
        instance_row = pool_df.iloc[pool_i][FEATURE_COLUMNS].values
        weights, _ = run_d_replicates(instance_row, pool_df[FEATURE_COLUMNS].values,
                                       predict_fn, d_seed, d_reps=D_REPS_TEST)
        v_sp.append(np.var(weights, ddof=1))
    results["sp_lime"] = np.mean(v_sp)

    rand_rng = np.random.default_rng(rand_c_seed)
    rand_idx = list(rand_rng.choice(len(pool_df), size=B_TEST, replace=False))
    d_seeds_rand = rand_c_seed.spawn(len(rand_idx))
    v_rand = []
    for pool_i, d_seed in zip(rand_idx, d_seeds_rand):
        instance_row = pool_df.iloc[pool_i][FEATURE_COLUMNS].values
        weights, _ = run_d_replicates(instance_row, pool_df[FEATURE_COLUMNS].values,
                                       predict_fn, d_seed, d_reps=D_REPS_TEST)
        v_rand.append(np.var(weights, ddof=1))
    results["random"] = np.mean(v_rand)

    return results


def run():
    coef_path = OUTPUT_ROOT / "model_coefficients.parquet"
    coef_df = pd.read_parquet(coef_path)

    rhos = sorted(coef_df["rho"].unique())
    root = np.random.SeedSequence(SEED)
    print(f"[pool_regeneration_check] seed={SEED} (fixed -- rerun reproduces this exact output)")

    rows = []
    for rho in rhos:
        available_draws = coef_df[coef_df["rho"] == rho]["draw"].tolist()
        test_draws = available_draws[:N_MODELS_TO_TEST]

        for draw in test_draws:
            model = load_real_model(rho, draw, coef_df)
            model_seed = root.spawn(1)[0]
            pool_seeds = model_seed.spawn(K_POOL_REGENERATIONS)

            v_by_method = {"sp_lime": [], "random": []}
            for pool_seed in pool_seeds:
                v = one_pool_V(model, rho, pool_seed)
                for method, val in v.items():
                    v_by_method[method].append(val)

            for method, values in v_by_method.items():
                pool_variance = np.var(values, ddof=1)
                pool_mean = np.mean(values)
                rows.append({
                    "rho": rho, "draw": draw, "method": method,
                    "pool_regen_variance": pool_variance,
                    "pool_regen_mean": pool_mean,
                    "pool_regen_relative_sd": np.sqrt(pool_variance) / pool_mean if pool_mean else np.nan,
                    "seed": SEED,
                })
                print(f"[pool_regeneration_check] rho={rho} draw={draw} method={method}: "
                      f"pool-to-pool variance={pool_variance:.3e} (mean V={pool_mean:.3e}, "
                      f"relative SD={100*np.sqrt(pool_variance)/pool_mean:.1f}%)" if pool_mean else "")

    # Explicit row-count check -- added after a console paste appeared to
    # show rho=0.6/draw=0/method=random missing entirely. cochran_B_check.py
    # hit an identical-looking situation (5 rows shown instead of 6, twice)
    # that turned out, once checked explicitly, to be a pure terminal
    # paste artifact -- real data was there both times. Same risk here:
    # don't resolve this by re-reading pasted console text again. Check
    # it directly.
    expected = len(rhos) * N_MODELS_TO_TEST * 2  # 2 methods: sp_lime, random
    if len(rows) != expected:
        raise RuntimeError(
            f"pool_regeneration_check produced {len(rows)} rows, expected "
            f"{expected} ({len(rhos)} rhos x {N_MODELS_TO_TEST} draws x 2 "
            f"methods). At least one (rho, draw, method) cell is missing. "
            f"Investigate before trusting this CSV -- nested_pool_bootstrap_"
            f"ci_check.py silently defaults a missing cell's injected noise "
            f"to zero, which would understate that cell's CI without warning."
        )
    print(f"[pool_regeneration_check] row count check: {len(rows)}/{expected} OK")

    out = pd.DataFrame(rows)
    out_path = OUTPUT_ROOT / "pool_regeneration_check.csv"
    out.to_csv(out_path, index=False)
    print(f"[pool_regeneration_check] wrote {out_path}")
    print()
    print("[pool_regeneration_check] NEXT: compare 'pool_regen_variance' above to the")
    print("already-measured tau2 per (rho,method) from variance_decomposition_check.py.")
    print("If pool_regen_variance << tau2: pool regeneration adds little -- K_boot can use")
    print("a standard citation-backed count (e.g. Efron & Tibshirani's guidance already in")
    print("AGENT.md item 5.10). If comparable or larger: K_boot needs its own Cochran-style")
    print("allocation, same treatment as B just got.")


if __name__ == "__main__":
    run()
