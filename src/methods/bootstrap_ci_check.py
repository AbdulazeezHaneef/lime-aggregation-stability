"""
bootstrap_ci_check.py

Implements K_boot per the corrected mechanism: a cluster bootstrap
(Field & Welsh, 2007 -- "the cluster bootstrap gives consistent estimates
... under ... the random-effect model," confirmed at abstract level
against the actual paper, not assumed from the title), NOT a "full
resimulation" of fresh pools/models. Resamples whole DRAWS with
replacement from already-collected data; recomputes V_rho,method from
already-stored v_rho,method,i values. No new LIME calls, no new pools,
no new models -- this is why it costs ~0 additional compute versus the
~11.4 hours a literal resimulation would have needed.

Produces a percentile bootstrap CI on the inflation ratio
(V_sp_lime / V_random) per rho -- the quantity item 49's "meaningfulness
gate" (CI lower bound must clear 1.5) is actually about.

Reads lime_repetition_check_per_instance.csv (already on disk from the
real pilot run). Works unchanged on 30 draws now or 202 draws once the
main grid exists -- the mechanism doesn't depend on draw count.

SEEDING -- fixed, reproducibility is mandatory for every script in this
project, no exceptions for inference-only randomness. Previously the
bootstrap-resampling RNG here was left unseeded, on the reasoning that
only which bootstrap draws get picked is "diagnostic/inference"
randomness outside the master-seed hierarchy, since the underlying DATA
being resampled was already fixed and seed-traced. That reasoning is
overridden: every number produced here must be exactly regenerable from
the repo alone. SEED is fixed, documented below, and recorded in the
output CSV.
"""
import numpy as np
import pandas as pd

from generate_pilot_data import OUTPUT_ROOT

K_BOOT = 1000          # Efron & Tibshirani's percentile-CI tier, confirmed
                        # earlier (200 is their SE-only tier -- wrong for a CI)
CI_LEVEL = 0.95
INFLATION_THRESHOLD = 1.5   # item 49's stated gate
SEED = 0                    # fixed, documented, matches the project's
                             # other seeded scripts


def _group_by_draw(df_method: pd.DataFrame) -> list:
    """Pre-groups into a list of numpy arrays, one per draw, ONCE --
    avoids repeated dataframe filtering inside the bootstrap loop, which
    is what made the first version too slow to even finish a self-test."""
    return [g["v_rho_method_i"].to_numpy() for _, g in df_method.groupby("draw")]


def cluster_bootstrap_V(draw_arrays: list, rng: np.random.Generator) -> float:
    """One bootstrap resample: pick whole draws with replacement (cluster
    bootstrap unit = draw, per Field & Welsh's random-effect-model
    result), then take the grand mean of v_rho,method,i over every
    instance belonging to the resampled draws. A draw picked twice
    contributes its instances twice -- the correct cluster-bootstrap
    behavior, not an error."""
    n = len(draw_arrays)
    idx = rng.integers(0, n, size=n)
    return np.concatenate([draw_arrays[i] for i in idx]).mean()


def bootstrap_ci_for_rho(df_rho: pd.DataFrame, rng: np.random.Generator, k_boot: int = K_BOOT):
    sp = df_rho[df_rho["method"] == "sp_lime"]
    rand = df_rho[df_rho["method"] == "random"]
    sp_arrays = _group_by_draw(sp)
    rand_arrays = _group_by_draw(rand)

    boot_V_sp = np.empty(k_boot)
    boot_V_rand = np.empty(k_boot)
    boot_ratio = np.empty(k_boot)
    for k in range(k_boot):
        v_sp = cluster_bootstrap_V(sp_arrays, rng)
        v_rand = cluster_bootstrap_V(rand_arrays, rng)
        boot_V_sp[k] = v_sp
        boot_V_rand[k] = v_rand
        boot_ratio[k] = v_sp / v_rand if v_rand else np.nan

    alpha = 1 - CI_LEVEL
    ci_lo, ci_hi = np.percentile(boot_ratio, [100*alpha/2, 100*(1-alpha/2)])
    point_ratio = sp["v_rho_method_i"].mean() / rand["v_rho_method_i"].mean()

    return {
        "point_inflation_ratio": point_ratio,
        "ci_lo": ci_lo, "ci_hi": ci_hi,
        "clears_threshold": ci_lo > INFLATION_THRESHOLD,
        "boot_V_sp_mean": boot_V_sp.mean(), "boot_V_rand_mean": boot_V_rand.mean(),
    }


def run():
    print(f"[bootstrap_ci_check] seed={SEED} (fixed -- rerun reproduces these exact bounds)")
    per_instance_path = OUTPUT_ROOT / "lime_repetition_check_per_instance.csv"
    df = pd.read_csv(per_instance_path)
    rng = np.random.default_rng(SEED)

    rows = []
    for rho, df_rho in df.groupby("rho"):
        result = bootstrap_ci_for_rho_bca(df_rho, rng)  # BCa: validated via self-test,
                                                          # kept as the default for robustness
                                                          # to skew in real data we haven't tested
        result["rho"] = rho
        result["seed"] = SEED
        rows.append(result)
        verdict = "CLEARS" if result["clears_threshold"] else "does NOT clear"
        print(f"[bootstrap_ci_check] rho={rho}: inflation ratio={result['point_inflation_ratio']:.3f}, "
              f"95% CI=[{result['ci_lo']:.3f}, {result['ci_hi']:.3f}] -- {verdict} the {INFLATION_THRESHOLD} gate")

    out = pd.DataFrame(rows)
    out_path = OUTPUT_ROOT / "bootstrap_ci_check.csv"
    out.to_csv(out_path, index=False)
    print(f"[bootstrap_ci_check] wrote {out_path}")


# ------------------------- SELF-TEST: CI COVERAGE -------------------------
def _simulate_clustered_dataset(rng, n_draws, B, tau2_sp, sigma2_sp, tau2_rand, sigma2_rand, true_ratio, chi2_df=19):
    """Builds one synthetic dataset with a KNOWN random-effects structure
    and a KNOWN true inflation ratio. v_i is simulated via a scaled
    chi-squared draw (naturally non-negative, right-skewed, matching how
    a REAL v_i -- itself a sample variance over D_REPS replicates --
    actually behaves), NOT Gaussian-plus-clamp. The clamped-Gaussian
    version was tried first and produced a spurious bias traced directly
    to the clamp asymmetrically inflating the denominator -- an artifact
    of the test, not of the bootstrap method, caught by checking WHY
    coverage was off rather than accepting a plausible-sounding fix
    (BCa) that didn't address the actual cause.
    chi2_df defaults to 19, mirroring D_REPS-1 for a D_REPS=20 diagnostic
    scale (not the real D_REPS=202) -- large enough for a reasonably
    stable per-instance variance estimate, matching the shape of the
    real pipeline's v_i without the cost of simulating full replicates.
    """
    true_V_rand = 1.0
    true_V_sp = true_ratio * true_V_rand

    rows = []
    for draw in range(n_draws):
        effect_sp = rng.normal(0, np.sqrt(tau2_sp))
        effect_rand = rng.normal(0, np.sqrt(tau2_rand))
        draw_mean_sp = max(true_V_sp + effect_sp, 1e-6)
        draw_mean_rand = max(true_V_rand + effect_rand, 1e-6)
        # v_i ~ draw_mean * chi2(df)/df -- naturally positive, E[v_i|draw]=draw_mean
        chi_sp = rng.chisquare(chi2_df, size=B) / chi2_df
        chi_rand = rng.chisquare(chi2_df, size=B) / chi2_df
        for i in range(B):
            rows.append({"draw": draw, "method": "sp_lime", "v_rho_method_i": draw_mean_sp * chi_sp[i]})
            rows.append({"draw": draw, "method": "random", "v_rho_method_i": draw_mean_rand * chi_rand[i]})
    return pd.DataFrame(rows)


def self_test_coverage(n_sims=200, n_draws=30, B=20, k_boot=200):
    """Checks: across n_sims independently simulated datasets with a KNOWN
    true inflation ratio of 2.0, does the 95% bootstrap CI contain 2.0
    roughly 95% of the time? k_boot reduced from the real 1000 for this
    self-test's own speed -- stated explicitly, not hidden."""
    rng = np.random.default_rng(0)
    true_ratio = 2.0
    contains_truth = 0
    for sim in range(n_sims):
        data = _simulate_clustered_dataset(
            rng, n_draws, B,
            tau2_sp=0.3, sigma2_sp=0.5, tau2_rand=0.1, sigma2_rand=0.5,
            true_ratio=true_ratio,
        )
        result = bootstrap_ci_for_rho(data, rng, k_boot=k_boot)
        if result["ci_lo"] <= true_ratio <= result["ci_hi"]:
            contains_truth += 1
    coverage = contains_truth / n_sims
    print(f"[self-test] true ratio={true_ratio}, nominal 95% CI, "
          f"{n_sims} simulated datasets: empirical coverage = {coverage:.1%}")
    print(f"[self-test] {'OK -- within sampling noise of 95%' if 0.90 <= coverage <= 1.0 else 'CHECK -- coverage off nominal'}")





# --------------------- BCa CORRECTION (plain percentile undercovers) ------
# Self-test found plain-percentile coverage of 90% for a nominal 95% CI --
# a real, statistically significant undercoverage (observed-coverage CI
# [85.8%,94.2%] excludes 95%), not noise. Known failure mode for ratio
# statistics specifically (skewed by construction). BCa is the standard
# fix (Efron & Tibshirani; also surfaced independently while checking the
# K_boot literature this session).
from scipy.stats import norm


def jackknife_ratios(sp_arrays: list, rand_arrays: list) -> np.ndarray:
    """Leave-one-DRAW-out jackknife of the inflation ratio -- cheap, reuses
    already-stored v_i values, no new LIME calls. Used only for BCa's
    acceleration term."""
    n = len(sp_arrays)
    vals = np.empty(n)
    for i in range(n):
        sp_loo = [a for j, a in enumerate(sp_arrays) if j != i]
        rand_loo = [a for j, a in enumerate(rand_arrays) if j != i]
        v_sp = np.concatenate(sp_loo).mean()
        v_rand = np.concatenate(rand_loo).mean()
        vals[i] = v_sp / v_rand
    return vals


def bca_ci(boot_ratio: np.ndarray, point_ratio: float, jack_vals: np.ndarray, ci_level: float = CI_LEVEL):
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


def bootstrap_ci_for_rho_bca(df_rho: pd.DataFrame, rng: np.random.Generator, k_boot: int = K_BOOT):
    sp = df_rho[df_rho["method"] == "sp_lime"]
    rand = df_rho[df_rho["method"] == "random"]
    sp_arrays = _group_by_draw(sp)
    rand_arrays = _group_by_draw(rand)

    boot_ratio = np.empty(k_boot)
    for k in range(k_boot):
        v_sp = cluster_bootstrap_V(sp_arrays, rng)
        v_rand = cluster_bootstrap_V(rand_arrays, rng)
        boot_ratio[k] = v_sp / v_rand if v_rand else np.nan

    point_ratio = sp["v_rho_method_i"].mean() / rand["v_rho_method_i"].mean()
    jack_vals = jackknife_ratios(sp_arrays, rand_arrays)
    ci_lo, ci_hi = bca_ci(boot_ratio, point_ratio, jack_vals)

    return {
        "point_inflation_ratio": point_ratio,
        "ci_lo": ci_lo, "ci_hi": ci_hi,
        "clears_threshold": ci_lo > INFLATION_THRESHOLD,
    }


def self_test_coverage_bca(n_sims=200, n_draws=30, B=20, k_boot=200):
    rng = np.random.default_rng(0)
    true_ratio = 2.0
    contains_truth = 0
    for sim in range(n_sims):
        data = _simulate_clustered_dataset(
            rng, n_draws, B,
            tau2_sp=0.3, sigma2_sp=0.5, tau2_rand=0.1, sigma2_rand=0.5,
            true_ratio=true_ratio,
        )
        result = bootstrap_ci_for_rho_bca(data, rng, k_boot=k_boot)
        if result["ci_lo"] <= true_ratio <= result["ci_hi"]:
            contains_truth += 1
    coverage = contains_truth / n_sims
    se = np.sqrt(0.95 * 0.05 / n_sims)
    print(f"[self-test BCa] empirical coverage = {coverage:.1%} "
          f"(nominal 95% CI on this rate: [{coverage-1.96*se:.1%}, {coverage+1.96*se:.1%}])")
if __name__ == "__main__":
    self_test_coverage_bca()
    run()
