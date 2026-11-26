"""
paired_bootstrap_ci_check.py

Corrected cluster-bootstrap CI for the inflation ratio (V_sp_lime / V_random).

Bug being fixed, confirmed by reading bootstrap_ci_check.py's
bootstrap_ci_for_rho_bca: the original draws a SEPARATE resampled set of
draw indices for sp_lime and for random -- each call to
cluster_bootstrap_V calls rng.integers() independently. Per
variance_decomposition_check.py's own ICC measurements (0.29-0.69 across
rho), both arms share real between-draw variance from the same fitted
model each draw -- resampling them independently breaks that pairing and
inflates the ratio's bootstrap variance. This version draws ONE set of
resampled draw indices per bootstrap iteration and applies it to BOTH
arms together, preserving the pairing. BCa correction, K_boot=1000, and
all inputs are otherwise unchanged from the original.

SEEDING -- fixed, reproducibility is mandatory project-wide, no
exceptions for bootstrap/inference randomness. Previously unseeded here;
corrected. SEED is fixed, documented below, and recorded in the output
CSV. Rerunning this script now reproduces the exact same CI bounds every
time, not a new draw of them -- re-running against the SAME input data
with the OLD (unseeded) version would have produced a different CI each
time, which is not acceptable for a published, GitHub-deposited result.

Reads data/raw/main_grid/per_instance_variances.csv (already on disk --
no new LIME/model compute, only the CI step reruns).
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

K_BOOT = 1000
CI_LEVEL = 0.95
INFLATION_THRESHOLD = 1.5
DATA_PATH = "data/raw/main_grid/per_instance_variances.csv"
SEED = 0  # fixed, documented, matches the project's other seeded scripts


def _draw_arrays(df_method: pd.DataFrame) -> list:
    """One array of v_rho_method_i values per draw, in ascending draw
    order -- the SAME ordering convention used for both arms, so index k
    in the sp list and index k in the random list refer to the SAME
    draw."""
    return [g["v_rho_method_i"].to_numpy() for _, g in df_method.groupby("draw")]


def paired_cluster_bootstrap_ratio(sp_arrays: list, rand_arrays: list,
                                    rng: np.random.Generator) -> float:
    """One bootstrap resample: ONE set of resampled draw indices, applied
    to BOTH arms -- this is the fix. A draw picked twice contributes its
    instances twice, in both arms together, not independently."""
    n = len(sp_arrays)
    idx = rng.integers(0, n, size=n)
    v_sp = np.concatenate([sp_arrays[i] for i in idx]).mean()
    v_rand = np.concatenate([rand_arrays[i] for i in idx]).mean()
    return v_sp / v_rand if v_rand else np.nan


def jackknife_ratios(sp_arrays: list, rand_arrays: list) -> np.ndarray:
    """Leave-one-DRAW-out jackknife, same draw excluded from both arms --
    unchanged from the original; this part was already paired correctly."""
    n = len(sp_arrays)
    vals = np.empty(n)
    for i in range(n):
        sp_loo = [a for j, a in enumerate(sp_arrays) if j != i]
        rand_loo = [a for j, a in enumerate(rand_arrays) if j != i]
        v_sp = np.concatenate(sp_loo).mean()
        v_rand = np.concatenate(rand_loo).mean()
        vals[i] = v_sp / v_rand
    return vals


def bca_ci(boot_ratio: np.ndarray, point_ratio: float, jack_vals: np.ndarray,
           ci_level: float = CI_LEVEL):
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


def paired_bootstrap_ci_for_rho(df_rho: pd.DataFrame, rng: np.random.Generator,
                                 k_boot: int = K_BOOT) -> dict:
    sp = df_rho[df_rho["method"] == "sp_lime"]
    rand = df_rho[df_rho["method"] == "random"]
    sp_arrays = _draw_arrays(sp)
    rand_arrays = _draw_arrays(rand)

    boot_ratio = np.empty(k_boot)
    for k in range(k_boot):
        boot_ratio[k] = paired_cluster_bootstrap_ratio(sp_arrays, rand_arrays, rng)

    point_ratio = sp["v_rho_method_i"].mean() / rand["v_rho_method_i"].mean()
    jack_vals = jackknife_ratios(sp_arrays, rand_arrays)
    ci_lo, ci_hi = bca_ci(boot_ratio, point_ratio, jack_vals)

    return {
        "point_inflation_ratio": point_ratio,
        "ci_lo": ci_lo, "ci_hi": ci_hi,
        "clears_threshold": ci_lo > INFLATION_THRESHOLD,
    }


def run():
    print(f"[paired_bootstrap_ci_check] seed={SEED} (fixed -- rerun reproduces these exact bounds)")
    df = pd.read_csv(DATA_PATH)
    rng = np.random.default_rng(SEED)

    rows = []
    for rho, df_rho in df.groupby("rho"):
        result = paired_bootstrap_ci_for_rho(df_rho, rng)
        result["rho"] = rho
        result["seed"] = SEED
        rows.append(result)
        verdict = "CLEARS" if result["clears_threshold"] else "does NOT clear"
        print(f"[paired_bootstrap_ci_check] rho={rho}: "
              f"inflation ratio={result['point_inflation_ratio']:.3f}, "
              f"95% CI=[{result['ci_lo']:.3f}, {result['ci_hi']:.3f}] -- "
              f"{verdict} the {INFLATION_THRESHOLD} gate")

    out = pd.DataFrame(rows)
    out_path = "data/raw/main_grid/paired_bootstrap_ci_check.csv"
    out.to_csv(out_path, index=False)
    print(f"[paired_bootstrap_ci_check] wrote {out_path}")

    print()
    print("Cross-check against data/raw/main_grid/final_results.csv -- NOTE: since")
    print("run_grid.py's run_final_bootstrap_ci() fix, that file is written by the SAME")
    print("paired method as this script, so the two should now MATCH, not differ. If")
    print("final_results.csv still shows the old independently-resampled-arms numbers,")
    print("run_grid.py hasn't been re-run yet (see rerun_final_ci.py) -- that's expected")
    print("mid-transition, not a bug in this script.")
    cross_check = pd.read_csv("data/raw/main_grid/final_results.csv")
    print(cross_check.to_string(index=False))


if __name__ == "__main__":
    run()
