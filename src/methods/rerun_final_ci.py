"""
rerun_final_ci.py

Recomputes ONLY run_grid.py's final bootstrap CI step (step 6 of the
rerun order), against the already-existing
data/raw/main_grid/per_instance_variances.csv. Does NOT call
run_grid.run() -- that regenerates the entire main grid from scratch
(~118 min of real LIME compute) for a step that did not change. Use
this instead, after the pairing/seed fix to run_grid.py's
run_final_bootstrap_ci().

Writes the corrected, seeded final_results.csv and
paired_bootstrap_ci_check.csv (identical content, both filenames, so
build_table2_headline_result.py / plot_fig2_BMC_style.py /
plot_fig2_inflation_ratio.py need no changes).
"""
import pandas as pd
from run_grid import run_final_bootstrap_ci, MAIN_GRID_ROOT

per_instance = pd.read_csv(MAIN_GRID_ROOT / "per_instance_variances.csv")
run_final_bootstrap_ci(per_instance)
