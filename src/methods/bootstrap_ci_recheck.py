import pandas as pd
import numpy as np

np.random.seed(0)
N_BOOT = 10000

df = pd.read_csv("data/raw/main_grid/per_instance_variances.csv")

draw_means = (
    df.groupby(["rho", "method", "draw"])["v_rho_method_i"]
    .mean()
    .reset_index(name="draw_mean_v")
)

rows = []
for rho, g in draw_means.groupby("rho"):
    piv = g.pivot(index="draw", columns="method", values="draw_mean_v")
    random_v = piv["random"].to_numpy()
    sp_v = piv["sp_lime"].to_numpy()
    n = len(random_v)

    point_ratio = sp_v.mean() / random_v.mean()

    boot_ratios = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = np.random.randint(0, n, size=n)
        boot_ratios[b] = sp_v[idx].mean() / random_v[idx].mean()

    ci_lo, ci_hi = np.percentile(boot_ratios, [2.5, 97.5])
    rows.append({"rho": rho, "point_ratio": point_ratio, "ci_lo": ci_lo, "ci_hi": ci_hi})

recheck = pd.DataFrame(rows)
print("Independent recomputation (percentile bootstrap):")
print(recheck.to_string(index=False))

final = pd.read_csv("data/raw/main_grid/final_results.csv")
print("\nOriginal run_grid.py result:")
print(final.to_string(index=False))
