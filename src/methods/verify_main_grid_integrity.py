"""
verify_main_grid_integrity.py

Checks AGENT.md §8.1's claim ("all row/recompute counts reconcile
exactly") directly against what's actually on disk -- no recomputation,
no re-running the ~436-minute main grid. Pure counting.

Expected totals, derived from run_grid.py's own settled design
(RHO_GRID=4 levels, N_DRAWS_PER_RHO=202, B=3, D_REPS=202, 2 methods):
  - parquet files:        4 rho x 202 draws               = 808
  - total replicate rows: 808 files x (3 x 2 x 202)        = 979,296
    (this number is independently corroborated: r2_extraction_check.py's
    own docstring already states "979,296 main-grid replicates" from a
    full read of these same files -- this script checks it a second,
    independent way, by counting rather than loading full data.)
  - model_coefficients.parquet rows: 4 rho x 202 draws     = 808
  - per_instance_variances.csv rows: 4 x 2 x 202 x 3       = 4,848

Uses pyarrow's parquet metadata (row count without loading full data)
for the 808-file check, so this stays cheap even though it touches every
file.
"""
import pathlib
import pandas as pd
import pyarrow.parquet as pq

MAIN_GRID_ROOT = pathlib.Path("data/raw/main_grid")
RHO_GRID = [0.0, 0.3, 0.6, 0.9]
N_DRAWS_PER_RHO = 202
B = 3
D_REPS = 202
N_METHODS = 2

EXPECTED_FILES = len(RHO_GRID) * N_DRAWS_PER_RHO
EXPECTED_ROWS_PER_FILE = B * N_METHODS * D_REPS
EXPECTED_TOTAL_ROWS = EXPECTED_FILES * EXPECTED_ROWS_PER_FILE
EXPECTED_COEF_ROWS = len(RHO_GRID) * N_DRAWS_PER_RHO
EXPECTED_PER_INSTANCE_ROWS = len(RHO_GRID) * N_METHODS * N_DRAWS_PER_RHO * B


def check_parquet_files():
    paths = sorted(MAIN_GRID_ROOT.glob("rho=*/draw=*.parquet"))
    n_files = len(paths)
    print(f"[verify] parquet files found: {n_files} (expected {EXPECTED_FILES})")
    ok_files = n_files == EXPECTED_FILES

    total_rows = 0
    bad_files = []
    for p in paths:
        n_rows = pq.ParquetFile(p).metadata.num_rows
        total_rows += n_rows
        if n_rows != EXPECTED_ROWS_PER_FILE:
            bad_files.append((p, n_rows))

    print(f"[verify] total replicate rows across all files: {total_rows} "
          f"(expected {EXPECTED_TOTAL_ROWS})")
    ok_total = total_rows == EXPECTED_TOTAL_ROWS

    if bad_files:
        print(f"[verify] {len(bad_files)} file(s) with an unexpected row count "
              f"(expected {EXPECTED_ROWS_PER_FILE} each):")
        for p, n in bad_files[:20]:
            print(f"    {p}: {n} rows")
        if len(bad_files) > 20:
            print(f"    ... and {len(bad_files) - 20} more")
    else:
        print(f"[verify] every file has exactly {EXPECTED_ROWS_PER_FILE} rows.")

    # Confirm every (rho, draw) combination is present -- not just the right count.
    seen = {(float(p.parent.name.split("=")[1]), int(p.stem.split("=")[1])) for p in paths}
    expected = {(rho, d) for rho in RHO_GRID for d in range(N_DRAWS_PER_RHO)}
    missing = expected - seen
    extra = seen - expected
    if missing:
        print(f"[verify] MISSING (rho, draw) combinations: {sorted(missing)[:20]}"
              f"{' ...' if len(missing) > 20 else ''}")
    if extra:
        print(f"[verify] UNEXPECTED (rho, draw) combinations present: {sorted(extra)[:20]}"
              f"{' ...' if len(extra) > 20 else ''}")
    ok_combos = not missing and not extra

    return ok_files and ok_total and ok_combos and not bad_files


def check_coefficients():
    path = MAIN_GRID_ROOT / "model_coefficients.parquet"
    if not path.exists():
        print(f"[verify] {path} does not exist -- cannot check.")
        return False
    n = pq.ParquetFile(path).metadata.num_rows
    print(f"[verify] model_coefficients.parquet rows: {n} (expected {EXPECTED_COEF_ROWS})")
    return n == EXPECTED_COEF_ROWS


def check_per_instance_variances():
    path = MAIN_GRID_ROOT / "per_instance_variances.csv"
    if not path.exists():
        print(f"[verify] {path} does not exist -- cannot check.")
        return False
    n = len(pd.read_csv(path))
    print(f"[verify] per_instance_variances.csv rows: {n} (expected {EXPECTED_PER_INSTANCE_ROWS})")
    return n == EXPECTED_PER_INSTANCE_ROWS


def run():
    ok1 = check_parquet_files()
    ok2 = check_coefficients()
    ok3 = check_per_instance_variances()
    print()
    if ok1 and ok2 and ok3:
        print("[verify] ALL COUNTS RECONCILE EXACTLY.")
    else:
        print("[verify] MISMATCH FOUND -- see above. §8.1's claim does not "
              "hold as stated until this is resolved.")


if __name__ == "__main__":
    run()
