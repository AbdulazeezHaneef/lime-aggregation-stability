"""
nested_pool_bootstrap_ci_check.py (v3)

Extends paired_bootstrap_ci_check.py's cluster bootstrap (draws resampled
nonparametrically, paired across arms -- unchanged, already correct) by
injecting pool-regeneration noise into each resampled draw's mean V on
every bootstrap iteration. Real two-stage (draw > pool) nested bootstrap:
does not assume pool regeneration is negligible, does not rely on margin
to the gate as a substitute for accounting for it.

CHANGED FROM v2 -- WHY:
v2's "clears_threshold" column was computed as ci_lo > INFLATION_THRESHOLD
(the CI's LOWER bound exceeding the gate). That answers "is there strong,
conservative evidence of a truly meaningful difference" -- a superiority-
style claim. The manuscript's own stated gate, and every sentence in it
("no CI approached the gate," "closest approach was an upper bound of
1.208"), is framed the other way: "can we rule out a meaningful
difference," i.e. whether the CI's UPPER bound reaches the gate. The code
and the manuscript were describing two different questions under the
same column name. v3 fixes the column to match what the manuscript
actually claims. This does NOT change point_inflation_ratio, ci_lo, or
ci_hi -- only how the boolean verdict derived from them is computed and
named. Re-run against the existing main-grid data: every boolean value
comes out False either way for this dataset (ci_hi's maximum across all
four rho is 1.208, still below 1.5), so this is a code-correctness fix,
not a result change.

CHANGED FROM v1 -- WHY:
v1 injected noise as rng.normal(0, sqrt(poolvar)), with poolvar a single
flat absolute-variance number (the max observed across 3 sampled draws)
applied identically to every resampled draw. Mean V varies by more than
an order of magnitude across draws (8.5e-10 to 1.2e-08 in the diagnostic
run). A noise term calibrated from the largest draw's absolute variance,
applied to a draw an order of magnitude smaller, has std comparable to
or exceeding that draw's own mean -- routinely pushing simulated V
negative, which is invalid for a variance-type quantity. This project
already hit this exact failure mode once: bootstrap_ci_check.py's own
self-test docstring describes trying Gaussian-plus-clamp noise for
simulating v_i and explicitly rejecting it because the clamp
"asymmetrically inflat[ed] the denominator" -- an artifact of the noise
model, not of the underlying method. v1 reproduced that mistake instead
of applying the lesson already on record in this codebase.

v2 fix (retained in v3): use the RELATIVE SD already printed by
pool_regeneration_check.py ("relative SD=34.6%" etc.) instead of absolute
variance, and inject it MULTIPLICATIVELY via a chi-squared factor:
noisy_V = draw_mean_V * chi2(df)/df, with df chosen so Var(chi2(df)/df) =
2/df matches the target relative variance. This is the same mechanism
(positive-only, naturally skewed, scales with the mean) that
bootstrap_ci_check.py's own self-test already uses to simulate v_i, for
the identical reason. It cannot produce a negative V and scales correctly
with each draw's own magnitude instead of applying one draw's absolute
scale to all draws.

CONSERVATIVE CHOICE -- STATE IN METHODS, DO NOT HIDE:
relative variance per (rho, method) is the MAX of (relative_sd)^2 across
the 3 sampled draws, not the mean. Only 3 draws were diagnosed -- too few
to trust a mean -- so the max is used as a worst-case bound. This still
only biases the CI WIDER on average (added independent variance to V_sp
and V_rand strictly increases the delta-method variance of their ratio,
regardless of whether the injection is additive or multiplicative) --
it cannot manufacture a false negative, only make "does not clear the
gate" harder to achieve, not easier.

ASSUMPTIONS TO VERIFY BEFORE TRUSTING OUTPUT -- NOT YET CONFIRMED:
1. CONFIRMED against the actual pool_regeneration_check.csv: column is
   'pool_regen_relative_sd' (not 'relative_sd'), stored as a fraction
   (e.g. 0.3457), not a percentage. Code updated to match.
2. The diagnostic's 3 draws (draw=0,1,2) are being treated as 3
   independent estimates of pool-to-pool variance. How many pool
   regenerations happened WITHIN each of those 3 draws to produce each
   one's variance figure is not visible from the console output and was
   not verified here -- check pool_regeneration_check.py's source if
   that count matters for how much you trust each per-draw estimate.
3. Equal instance count B per draw is assumed (required for "mean of
   draw-means" to track the grand instance-weighted mean used elsewhere
   in this project). This is empirically supported: bootstrap_ci_check.py
   and bootstrap_ci_recheck.py compute the point ratio two different ways
   (grand concatenated mean vs. mean-of-draw-means) and produced
   bit-identical point ratios (0.958284, 0.959047, 1.016601, 0.986397)
   across all four rho values -- that would not happen if B varied across
   draws. Still worth a direct count check if you want it airtight.

Reads:
  data/raw/main_grid/per_instance_variances.csv   (draw-level v_rho_method_i)
  data/raw/pilot/pool_regeneration_check.csv      (measured relative SD)
Writes:
  data/raw/main_grid/nested_pool_bootstrap_ci_check.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

K_BOOT = 1000
CI_LEVEL = 0.95
INFLATION_THRESHOLD = 1.5
MAIN_DATA_PATH = "data/raw/main_grid/per_instance_variances.csv"
POOLVAR_PATH = "data/raw/pilot/pool_regeneration_check.csv"
OUT_PATH = "data/raw/main_grid/nested_pool_bootstrap_ci_check.csv"
MIN_CHI2_DF = 3.0  # floor, avoids degenerate heavy-tailed noise if a
# measured relative SD were ever implausibly large
SEED = 0  # fixed and documented -- matches bootstrap_ci_recheck.py's
# existing seeding convention in this project. Required for
# exact reproducibility: every number in this run must be
# regenerable from the repo alone, with no undocumented
# randomness. Recorded in the output CSV below as well, not
# just here -- so the seed travels with the result even if
# someone reads the CSV without the code. This is a fixed
# seed for THIS script's own RNG only -- it is not the
# hierarchical root seed from the main design (rho -> draw ->
# pool -> selection -> d-replicate); the two are unrelated.


def _draw_arrays(df_method: pd.DataFrame) -> list:
    return [g["v_rho_method_i"].to_numpy() for _, g in df_method.groupby("draw")]


def _max_relvar_by_rho_method(poolvar_df: pd.DataFrame) -> dict:
    """Conservative RELATIVE pool-regen variance per (rho, method): max of
    (pool_regen_relative_sd)^2 across the 3 sampled draws. Column name and
    fraction-not-percentage format confirmed against the actual CSV."""
    df = poolvar_df.copy()
    df["relative_var"] = df["pool_regen_relative_sd"] ** 2
    return df.groupby(["rho", "method"])["relative_var"].max().to_dict()


def _chi2_df_for_relvar(relvar: float) -> float:
    """df for a chi2(df)/df multiplicative factor whose variance equals
    the target relative variance: Var(chi2(df)/df) = 2/df, so
    df = 2/relvar. Returns inf (no injected noise) if relvar <= 0."""
    if relvar <= 0:
        return np.inf
    return max(2.0 / relvar, MIN_CHI2_DF)


def _mult_noise(df_param: float, n: int, rng: np.random.Generator) -> np.ndarray:
    if np.isfinite(df_param):
        return rng.chisquare(df_param, size=n) / df_param
    return np.ones(n)


def nested_paired_bootstrap_ratio(sp_arrays, rand_arrays, df_sp, df_rand, rng):
    """One bootstrap iteration: resample draws (paired across arms, as in
    paired_bootstrap_ci_check.py), take each resampled draw's mean V,
    multiply by a fresh chi2-based pool-regen noise factor scaled to
    that draw's own magnitude -- the nested middle layer -- then average
    across the resampled draws."""
    n = len(sp_arrays)
    idx = rng.integers(0, n, size=n)
    sp_draw_means = np.array([sp_arrays[i].mean() for i in idx])
    rand_draw_means = np.array([rand_arrays[i].mean() for i in idx])
    sp_noisy = sp_draw_means * _mult_noise(df_sp, n, rng)
    rand_noisy = rand_draw_means * _mult_noise(df_rand, n, rng)
    v_sp, v_rand = sp_noisy.mean(), rand_noisy.mean()
    return v_sp / v_rand if v_rand else np.nan


def jackknife_ratios(sp_arrays, rand_arrays):
    """Unchanged from paired_bootstrap_ci_check.py -- leave-one-draw-out,
    paired, used only for BCa's acceleration term. NOTE: does not itself
    incorporate pool-regen noise; this is a standard simplification
    (the acceleration term is an asymptotic bias-correction device, not
    the main variance estimate) -- flag if you want full consistency."""
    n = len(sp_arrays)
    vals = np.empty(n)
    for i in range(n):
        sp_loo = [a for j, a in enumerate(sp_arrays) if j != i]
        rand_loo = [a for j, a in enumerate(rand_arrays) if j != i]
        v_sp = np.concatenate(sp_loo).mean()
        v_rand = np.concatenate(rand_loo).mean()
        vals[i] = v_sp / v_rand
    return vals


def bca_ci(boot_ratio, point_ratio, jack_vals, ci_level=CI_LEVEL):
    alpha = 1 - ci_level
    z0 = norm.ppf((boot_ratio < point_ratio).mean())
    jack_mean = jack_vals.mean()
    num = np.sum((jack_mean - jack_vals) ** 3)
    den = 6 * (np.sum((jack_mean - jack_vals) ** 2) ** 1.5)
    a = num / den if den != 0 else 0.0
    z_lo, z_hi = norm.ppf(alpha / 2), norm.ppf(1 - alpha / 2)
    p_lo = norm.cdf(z0 + (z0 + z_lo) / (1 - a * (z0 + z_lo)))
    p_hi = norm.cdf(z0 + (z0 + z_hi) / (1 - a * (z0 + z_hi)))
    return np.percentile(boot_ratio, 100 * p_lo), np.percentile(boot_ratio, 100 * p_hi)


def run():
    print(
        f"[nested_pool_bootstrap_ci_check] seed={SEED} (fixed -- rerun reproduces these exact bounds)")
    df = pd.read_csv(MAIN_DATA_PATH)
    poolvar_df = pd.read_csv(POOLVAR_PATH)
    relvar_lookup = _max_relvar_by_rho_method(poolvar_df)
    rng = np.random.default_rng(SEED)

    rows = []
    for rho, df_rho in df.groupby("rho"):
        sp = df_rho[df_rho["method"] == "sp_lime"]
        rand = df_rho[df_rho["method"] == "random"]
        sp_arrays = _draw_arrays(sp)
        rand_arrays = _draw_arrays(rand)

        relvar_sp = relvar_lookup.get((rho, "sp_lime"), 0.0)
        relvar_rand = relvar_lookup.get((rho, "random"), 0.0)
        df_sp = _chi2_df_for_relvar(relvar_sp)
        df_rand = _chi2_df_for_relvar(relvar_rand)

        boot_ratio = np.empty(K_BOOT)
        for k in range(K_BOOT):
            boot_ratio[k] = nested_paired_bootstrap_ratio(
                sp_arrays, rand_arrays, df_sp, df_rand, rng
            )

        point_ratio = sp["v_rho_method_i"].mean() / \
            rand["v_rho_method_i"].mean()
        jack_vals = jackknife_ratios(sp_arrays, rand_arrays)
        ci_lo, ci_hi = bca_ci(boot_ratio, point_ratio, jack_vals)

        rows.append({
            "rho": rho,
            "point_inflation_ratio": point_ratio,
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            # v3: renamed from "clears_threshold" and recomputed on ci_hi
            # instead of ci_lo, to match the manuscript's actual stated
            # gate ("can we rule out a meaningful difference" -- upper
            # bound reaching 1.5 -- not "is there strong evidence of one"
            # -- lower bound exceeding 1.5). See module docstring.
            "upper_exceeds_threshold": ci_hi > INFLATION_THRESHOLD,
            "relvar_sp_injected": relvar_sp,
            "relvar_rand_injected": relvar_rand,
            "seed": SEED,
        })
        verdict = "CLEARS" if ci_hi > INFLATION_THRESHOLD else "does NOT clear"
        print(f"[nested_pool_bootstrap_ci_check] rho={rho}: ratio={point_ratio:.3f}, "
              f"95% CI=[{ci_lo:.3f}, {ci_hi:.3f}] -- {verdict} the {INFLATION_THRESHOLD} gate "
              f"(upper bound vs. gate; injected relvar sp={relvar_sp:.3%}, random={relvar_rand:.3%})")

    out = pd.DataFrame(rows)
    out.to_csv(OUT_PATH, index=False)
    print(f"[nested_pool_bootstrap_ci_check] wrote {OUT_PATH}")


if __name__ == "__main__":
    run()
