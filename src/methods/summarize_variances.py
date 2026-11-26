import pandas as pd
import numpy as np

df = pd.read_csv("data/raw/main_grid/per_instance_variances.csv")

draw_means = (
    df.groupby(["rho", "method", "draw"])["v_rho_method_i"]
    .mean()
    .reset_index(name="draw_mean_v")
)

summary = (
    draw_means.groupby(["rho", "method"])["draw_mean_v"]
    .agg(mean_V="mean", sd="std", n="count")
    .reset_index()
)
summary["mcse"] = summary["sd"] / np.sqrt(summary["n"])

print(summary.to_string(index=False))
summary.to_csv("data/raw/main_grid/V_by_rho_method_summary.csv", index=False)
