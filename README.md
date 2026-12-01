# LIME Aggregation / Stability-Recovery Validation Study
Target: Statistical Methods in Medical Research (Sage).

## Overview
Code and scripts for a Monte Carlo simulation study comparing SP-LIME
against random instance selection on LIME explanation stability, across
a four-point correlation ladder (rho = 0.0, 0.3, 0.6, 0.9) between a true
predictive feature and a correlated, non-causal shadow feature.

## Summary
**Aim**: tests whether SP-LIME changes LIME's measured explanation
instability relative to random instance selection, specifically at
the point most likely to show a difference: a feature correlated with,
but not itself affecting, the outcome (a "shadow" feature), where
collinearity is the known risk factor for LIME's local-linear surrogate
to behave unstably.

**Method**: Monte Carlo simulation across four correlation levels
between a true predictive feature and its shadow (rho = 0.0, 0.3, 0.6,
0.9). For each, the variance of LIME's weight on the shadow feature was
measured across repeated LIME calls, separately for SP-LIME-selected
and randomly-selected instances, and compared as an inflation ratio
(SP-LIME / random), against a pre-specified meaningfulness gate
(95% CI upper bound ≥ 1.5).

**Result**: the inflation ratio stayed close to 1.0 at every
correlation level (0.958 to 1.017), with no 95% CI upper bound
approaching the 1.5 gate. No evidence that SP-LIME inflates explanation
instability relative to random instance selection, at any correlation
level tested.

## Repository structure
- `src/methods/` — all pipeline scripts (generation, diagnostics,
  bootstrap CI, table/figure builders).
- `data/raw/pilot/` — pilot-stage data and diagnostic outputs
  (N_DRAWS_PER_RHO=30, D_REPS=150, B=20).
- `data/raw/main_grid/` — main-grid data and results
  (N_DRAWS_PER_RHO=202, D_REPS=202, B=3), including the main-grid
  variance decomposition (`variance_decomposition_main_grid.csv`).
- `figures/` — Figure 1 (instability by correlation) and Figure 2
  (inflation ratio forest plot), as generated.
- `tables/` — Table 1 (design summary), Table 2 (headline result),
  Table 3 (R² fidelity check), Table S1 (Cochran B derivation,
  supplementary).

## Setup

python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt


## Reproducing the results

### 1. Pilot stage
Run in this order:
1. `src/methods/generate_pilot_data.py` — generates pilot data.
2. `src/methods/coefficient_stability_check.py` and
   `src/methods/lime_repetition_check.py` — precision checks that
   justify the main grid's draw and replicate counts.
3. `src/methods/hierarchy_convergence_check.py` — motivates the
   variance decomposition below.
4. `src/methods/variance_decomposition_check.py` — ANOVA variance
   decomposition (tau-squared, sigma-squared, ICC), at pilot precision.
5. `src/methods/pool_regeneration_check.py`, then
   `src/methods/pool_regen_vs_tau2_check.py` — pool-regeneration
   variance, resolved against the decomposition above.
6. `src/methods/power_check.py` — confirms the design's statistical
   power.
7. `src/methods/cochran_B_check.py` — derives B=3 (uses this stage's
   variance decomposition, plus independently timed draws).

Optional, not required for the final results: `src/methods/bootstrap_ci_check.py`
is an early prototype bootstrap CI run on pilot data, superseded by the
corrected method in the main-grid stage below.

### 2. Main grid stage
1. `src/methods/run_grid.py` — generates the main-grid data (rho x 202
   draws x 2 methods x 3 instances x 202 replicates) and computes the
   primary headline result (`final_results.csv`,
   `paired_bootstrap_ci_check.csv`) in the same run. Long-running
   (several hours).
2. `src/methods/verify_main_grid_integrity.py` — confirms every
   expected output file and row count is present.
3. `src/methods/r2_extraction_check.py` — local-fidelity (R²) check.
4. `src/methods/nested_pool_bootstrap_ci_check.py` (v3) — produces the
   nested-sensitivity result (wider CIs under the pool-regeneration
   correction); its output's threshold-verdict column is
   `upper_exceeds_threshold` (CI upper bound vs. the 1.5 gate), matching
   the gate direction stated in the manuscript.
5. `src/methods/variance_decomposition_check_main_grid.py` — same
   ANOVA decomposition as the pilot-stage script, applied to
   `per_instance_variances.csv` at main-grid precision, superseding the
   pilot-stage ICC values for the headline result's own precision.

Optional independent checks, not required to reproduce the primary
result: `src/methods/bootstrap_ci_recheck.py`,
`src/methods/rerun_final_ci.py`, `src/methods/summarize_variances.py`.

### 3. Tables and figures
`src/methods/build_table1_design_summary.py`,
`build_table2_headline_result.py`, `build_table3_r2_check.py`,
`build_tableS1_cochran_B.py`, `plot_fig1_V_by_rho.py`,
`plot_fig2_inflation_ratio.py`.

## Reproducibility
Each stage is seeded (SEED=0 convention) and its root seed, git commit
hash, full config, and installed package versions are recorded in
`run_manifest.json` under each of `data/raw/pilot/` and
`data/raw/main_grid/`.
