"""
pool_regen_vs_tau2_check.py

Closes the open item flagged in AGENT.md §5/§12: pool_regeneration_check.py's
own stated "NEXT" step -- compare its measured pool_regen_variance against
the already-measured tau2 (variance_decomposition_check.py) -- was never
actually run as a script and confirmed in this repo. A chat-computed
version of this ratio was produced by hand earlier this session and
turned out to have been run against STALE data (the pre-seed, pre-24/24-
check pool_regeneration_check.csv). This script computes it directly from
whatever is currently on disk, so the number is reproducible and not
something to re-derive by hand again.

Per (rho, method): pool_regen_variance is averaged across the 3 sampled
draws in pool_regeneration_check.csv (NOT the max -- that conservative
choice belongs to nested_pool_bootstrap_ci_check.py's noise injection,
a different purpose; here the question is "what's our best estimate of
whether this is negligible," which wants the average, not a worst case).
Divided by variance_decomposition_check.py's tau2_between_draw for the
same (rho, method). Flagged against the 10% cutoff pool_regeneration_
check.py's own NEXT-step note names.

Reads:
  data/raw/pilot/pool_regeneration_check.csv
  data/raw/pilot/variance_decomposition.csv
Writes:
  data/raw/pilot/pool_regen_vs_tau2_check.csv
"""
import pandas as pd

POOLVAR_PATH = "data/raw/pilot/pool_regeneration_check.csv"
TAU2_PATH = "data/raw/pilot/variance_decomposition.csv"
OUT_PATH = "data/raw/pilot/pool_regen_vs_tau2_check.csv"
CUTOFF = 0.10  # pool_regeneration_check.py's own stated negligibility threshold


def run():
    poolvar = pd.read_csv(POOLVAR_PATH)
    tau2 = pd.read_csv(TAU2_PATH)

    mean_poolvar = (
        poolvar.groupby(["rho", "method"])["pool_regen_variance"]
        .mean()
        .reset_index(name="mean_pool_regen_variance")
    )

    merged = mean_poolvar.merge(
        tau2[["rho", "method", "tau2_between_draw"]], on=["rho", "method"], how="left"
    )
    if merged["tau2_between_draw"].isna().any():
        missing = merged[merged["tau2_between_draw"].isna()][["rho", "method"]]
        raise RuntimeError(
            f"No tau2_between_draw found for these (rho, method) cells -- "
            f"check variance_decomposition.csv is current:\n{missing}"
        )

    merged["ratio"] = merged["mean_pool_regen_variance"] / merged["tau2_between_draw"]
    merged["exceeds_10pct_cutoff"] = merged["ratio"] > CUTOFF
    merged = merged.sort_values(["rho", "method"])

    print(f"[pool_regen_vs_tau2_check] cutoff = {CUTOFF:.0%}")
    for _, row in merged.iterrows():
        verdict = "EXCEEDS" if row["exceeds_10pct_cutoff"] else "negligible"
        print(f"[pool_regen_vs_tau2_check] rho={row['rho']} method={row['method']}: "
              f"pool_regen_variance/tau2 = {row['ratio']:.2%} -- {verdict}")

    n_exceed = int(merged["exceeds_10pct_cutoff"].sum())
    print(f"\n[pool_regen_vs_tau2_check] {n_exceed}/{len(merged)} cells exceed the "
          f"{CUTOFF:.0%} cutoff.")

    merged.to_csv(OUT_PATH, index=False)
    print(f"[pool_regen_vs_tau2_check] wrote {OUT_PATH}")


if __name__ == "__main__":
    run()
