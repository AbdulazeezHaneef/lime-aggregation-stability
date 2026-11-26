"""
lime_repetition_check.py

Pilot script 3 of 5 (AGENT.md §8). Diagnoses whether D_REPS (source d:
repeated LIME perturbation draws, model and instance fixed) is large
enough, using the identical relative-SE-of-a-variance-estimate formula
coefficient_stability_check.py applies to source (a) -- Casella &
Berger (2002), sqrt(2/(n-1)) -- reapplied here to source (d)'s
replicate count instead of source (a)'s draw count. Same math, same
threshold, different source; see generate_pilot_data.py's header for
why this reuse (not a new citation) is the intended design.

Reads the per-replicate parquet files generate_pilot_data.py writes
under data/raw/pilot/rho=<v>/draw=<i>.parquet. This is the one pilot
script that touches that full, heavy output (coefficient_stability_check.py
deliberately does not).

generate_pilot_data.py's D_REPS=150 is explicitly throwaway scaffolding
(see its header) -- this script's job is to say what the real number
should be, not just confirm 150.
"""
import numpy as np
import pandas as pd

from generate_pilot_data import OUTPUT_ROOT, D_REPS

RELATIVE_SE_THRESHOLD = 0.10  # same threshold as coefficient_stability_check.py, for consistency


def theoretical_relative_se(n: int) -> float:
    """Identical formula to coefficient_stability_check.py's function of
    the same name -- Casella & Berger (2002), applied to a different n
    (replicate count here, draw count there)."""
    if n < 2:
        return np.inf
    return np.sqrt(2.0 / (n - 1))


def n_reps_needed_for_threshold(threshold: float = RELATIVE_SE_THRESHOLD) -> int:
    n = 2
    while theoretical_relative_se(n) >= threshold:
        n += 1
    return n


def load_all_replicates() -> pd.DataFrame:
    paths = sorted(OUTPUT_ROOT.glob("rho=*/draw=*.parquet"))
    if not paths:
        raise FileNotFoundError(
            f"No replicate parquet files found under {OUTPUT_ROOT}. "
            f"Run generate_pilot_data.py first."
        )
    frames = []
    for p in paths:
        rho = float(p.parent.name.split("=")[1])
        draw = int(p.stem.split("=")[1])
        df = pd.read_parquet(p)
        df["rho"] = rho
        df["draw"] = draw
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def run():
    needed_n = n_reps_needed_for_threshold()
    print(f"[lime_repetition_check] {RELATIVE_SE_THRESHOLD:.0%} relative SE on the per-instance "
          f"variance estimate (v_rho,method,i, item 50) requires n>={needed_n} replicates -- "
          f"identical to coefficient_stability_check.py's number, same formula, same threshold.")

    df = load_all_replicates()

    # Per-instance variance of the x1 attribution across its replicates --
    # this IS v_rho,method,i from §5.0, computed directly.
    per_instance = (
        df.groupby(["rho", "method", "draw", "instance_pos"])["x1_weight"]
          .agg(v_rho_method_i=lambda s: np.var(s, ddof=1), n_reps="count")
          .reset_index()
    )

    # Read the ACTUAL replicate count achieved in the data, not the live
    # D_REPS module constant: if D_REPS gets reassigned between generating
    # this data and running this diagnostic (exactly the scenario item 1's
    # fix in generate_pilot_data.py was about), trusting the live import
    # here would silently report a number that doesn't match what's
    # actually in the parquet files.
    actual_d_reps = int(per_instance["n_reps"].mode().iloc[0])
    if (per_instance["n_reps"] != actual_d_reps).any():
        print(f"[lime_repetition_check] WARNING -- replicate count is not uniform across "
              f"instances (mode={actual_d_reps}); reporting against the mode. Check for a "
              f"partial/interrupted run.")
    if actual_d_reps != D_REPS:
        print(f"[lime_repetition_check] NOTE -- generate_pilot_data.D_REPS is currently "
              f"{D_REPS}, but this data was generated with {actual_d_reps} replicates/instance. "
              f"Reporting against the data's actual {actual_d_reps}, not the live constant.")
    print(f"[lime_repetition_check] replicates/instance in this data: {actual_d_reps}: "
          f"theoretical relative SE = {theoretical_relative_se(actual_d_reps):.1%}")

    summary = (
        per_instance.groupby(["rho", "method"])["v_rho_method_i"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    print("[lime_repetition_check] per-instance variance summary by (rho, method):")
    print(summary.to_string(index=False))

    out_path = OUTPUT_ROOT / "lime_repetition_check_per_instance.csv"
    per_instance.to_csv(out_path, index=False)
    print(f"[lime_repetition_check] wrote {out_path}")

    if needed_n > actual_d_reps:
        print(f"[lime_repetition_check] NOTE -- this data's {actual_d_reps} replicates/instance "
              f"falls short of the {needed_n} needed for {RELATIVE_SE_THRESHOLD:.0%} relative SE "
              f"on v_rho,method,i directly. As with coefficient_stability_check.py's equivalent "
              f"note: items 51/52's bootstrap allocation (K_boot, derived from this pilot's own "
              f"variance components) is AGENT.md's stated mechanism for reaching final precision "
              f"-- this script reports where the raw pilot number sits, it does not replace that "
              f"allocation step. Recommend setting generate_pilot_data.py's D_REPS to {needed_n} "
              f"for the next pilot run if a tighter raw-pilot estimate is wanted before allocation.")
    else:
        print(f"[lime_repetition_check] {actual_d_reps} replicates/instance already clears the "
              f"{needed_n}-replicate threshold for {RELATIVE_SE_THRESHOLD:.0%} relative SE.")


if __name__ == "__main__":
    run()
