"""
run_grid.py

Phase 2-5 orchestrator for Work 4's main grid. Reuses
generate_pilot_data.py's already-tested crash-safety machinery (atomic
writes, resumability, config-drift protection, per-draw failure
handling) by overriding its module-level config constants to the
settled main-grid design, rather than duplicating or refactoring that
already-validated code -- a run this expensive (~118 min at minimum)
isn't the place to risk a refactor of code whose crash-safety was
specifically validated by killing it mid-run and checking the recovery.

Settled design, this conversation (items 51/52/46), nothing new decided
here:
- RHO_GRID, N_POOL, NUM_SAMPLES, model family: unchanged from the pilot.
- N_DRAWS_PER_RHO = 202 (coefficient_stability_check.py / lime_repetition_check.py's
  10%-relative-SE target).
- B = 3 (Cochran-pooled optimum across all 8 rho/method cells, 1.617,
  rounded up for a safety margin given no stated budget constraint).
- D_REPS = 202 (same 10%-relative-SE target, applied to source d).
- OUTPUT_ROOT = data/raw/main_grid/... -- deliberately separate from the
  pilot's data/raw/pilot/... (item 58's own, still-literal path), so the
  config-drift check never has to choose between refusing a 202-draw
  run or silently conflating it with the 30-draw pilot's data.
- K_boot = 1000, cluster bootstrap (Field & Welsh 2007, confirmed valid
  under the random-effects structure this data actually has), BCa-
  corrected (bootstrap_ci_check.py, validated to ~94% coverage against
  a 95% nominal target after fixing its self-test's own simulator bug).
- Power confirmed adequate (power_check.py): this design detects a true
  inflation ratio of ~1.7-2.3 (varying by rho) at >=80% power.

FIX, this pass: run_final_bootstrap_ci() previously called
bci.bootstrap_ci_for_rho_bca directly -- the independently-resampled-
arms method later found buggy (see paired_bootstrap_ci_check.py's
docstring) and already called "superseded" in build_table2_headline_
result.py's own docstring. That left this orchestrator producing a
"final_results.csv" that this project's own other files call wrong,
rather than actually fixing it at the source. Now calls the paired
version directly, imported from paired_bootstrap_ci_check.py, so
final_results.csv is correct at generation time, not just overridden by
a separate patch script run afterward. Also fixes: previously unseeded
(np.random.default_rng() with no seed) -- every run of this orchestrator
produced a different, non-reproducible headline CI. Now seeded.

This script's own job is ONLY to wire the above together and report the
headline result. No new methodology is introduced here beyond the fix
above, which consolidates a correction that was previously only applied
downstream.
"""
import time

import numpy as np
import pandas as pd

import generate_pilot_data as gpd
import bootstrap_ci_check as bci
import paired_bootstrap_ci_check as pbci

MAIN_GRID_ROOT = gpd._REPO_ROOT / "data" / "raw" / "main_grid"
SEED = 0  # fixed, documented, matches the project's other seeded scripts


def configure_main_grid():
    """Overrides generate_pilot_data's module-level constants to the
    settled main-grid design. Deliberate, explicit monkey-patching of an
    already-validated module, not a refactor."""
    gpd.N_DRAWS_PER_RHO = 202
    gpd.B = 3
    gpd.D_REPS = 202
    gpd.OUTPUT_ROOT = MAIN_GRID_ROOT
    # RHO_GRID, N_POOL, NUM_SAMPLES, and the model choice are left
    # UNCHANGED from the pilot -- gpd's own existing values apply.


def generate_main_grid():
    """Runs generate_pilot_data's main() against the main-grid config.
    Inherits everything already tested there: atomic writes, resume-
    after-crash, config-drift refusal, per-draw failure logging."""
    configure_main_grid()
    print(f"[run_grid] generating main grid at {gpd.OUTPUT_ROOT}")
    print(f"[run_grid] RHO_GRID={gpd.RHO_GRID} N_DRAWS_PER_RHO={gpd.N_DRAWS_PER_RHO} "
          f"B={gpd.B} D_REPS={gpd.D_REPS}")
    gpd.main()


def compute_per_instance_variances() -> pd.DataFrame:
    """Reuses lime_repetition_check.py's own per-instance variance
    computation logic, pointed at the main grid's output instead of the
    pilot's."""
    paths = sorted(MAIN_GRID_ROOT.glob("rho=*/draw=*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No main-grid replicate files under {MAIN_GRID_ROOT} -- "
                                 f"run generate_main_grid() first.")
    frames = []
    for p in paths:
        rho = float(p.parent.name.split("=")[1])
        draw = int(p.stem.split("=")[1])
        df = pd.read_parquet(p)
        df["rho"] = rho
        df["draw"] = draw
        frames.append(df)
    full = pd.concat(frames, ignore_index=True)
    per_instance = (
        full.groupby(["rho", "method", "draw", "instance_pos"])["x1_weight"]
            .agg(v_rho_method_i=lambda s: np.var(s, ddof=1))
            .reset_index()
    )
    out_path = MAIN_GRID_ROOT / "per_instance_variances.csv"
    per_instance.to_csv(out_path, index=False)
    print(f"[run_grid] wrote {out_path} ({len(per_instance)} rows)")
    return per_instance


def run_final_bootstrap_ci(per_instance: pd.DataFrame) -> pd.DataFrame:
    """The REAL, CORRECTED (paired-resampling) cluster-bootstrap CI,
    BCa-corrected, K_boot=1000. See module docstring's "FIX, this pass"
    note: this now calls the paired version directly instead of the
    buggy independently-resampled-arms version this orchestrator used
    to call. Seeded -- see module docstring."""
    rng = np.random.default_rng(SEED)
    rows = []
    for rho, df_rho in per_instance.groupby("rho"):
        result = pbci.paired_bootstrap_ci_for_rho(df_rho, rng, k_boot=pbci.K_BOOT)
        result["rho"] = rho
        result["seed"] = SEED
        rows.append(result)
        verdict = "CLEARS" if result["clears_threshold"] else "does NOT clear"
        print(f"[run_grid] rho={rho}: inflation ratio={result['point_inflation_ratio']:.3f}, "
              f"95% CI=[{result['ci_lo']:.3f}, {result['ci_hi']:.3f}] -- "
              f"{verdict} the {pbci.INFLATION_THRESHOLD} gate")

    out = pd.DataFrame(rows)

    # Written under both names: final_results.csv (this orchestrator's own
    # output -- now actually correct, not a buggy placeholder) and
    # paired_bootstrap_ci_check.csv (the filename build_table2_headline_
    # result.py, plot_fig2_BMC_style.py, and plot_fig2_inflation_ratio.py
    # already read) -- identical content, so none of those three need
    # touching.
    out_path = MAIN_GRID_ROOT / "final_results.csv"
    out.to_csv(out_path, index=False)
    print(f"[run_grid] wrote {out_path}")

    paired_path = MAIN_GRID_ROOT / "paired_bootstrap_ci_check.csv"
    out.to_csv(paired_path, index=False)
    print(f"[run_grid] wrote {paired_path} (identical content -- for the "
          f"downstream table/figure scripts that already read this filename)")

    return out


def run():
    t0 = time.time()
    generate_main_grid()
    per_instance = compute_per_instance_variances()
    final = run_final_bootstrap_ci(per_instance)
    elapsed = time.time() - t0
    print(f"[run_grid] done in {elapsed/60:.1f} min")
    print()
    print("[run_grid] FINAL RESULT:")
    print(final.to_string(index=False))


if __name__ == "__main__":
    run()
