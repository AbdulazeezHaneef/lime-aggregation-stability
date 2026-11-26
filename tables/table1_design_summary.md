| Parameter | Value |
|---|---|
| Correlation levels (ρ) | 0.0, 0.3, 0.6, 0.9 |
| Training set size (N_TRAIN) | 2000 |
| Pool size (N_POOL) | 1000 |
| Model family | Logistic regression, unregularized (C = inf) |
| Noise covariates | 5 (X3–X7), iid N(0,1) |
| LIME num_features | 10 |
| LIME num_samples | 5000 |
| Draws per ρ (main grid) | 202 |
| Instances per draw, B (main grid) | 3 |
| LIME replicates per instance, D_REPS (main grid) | 202 |
| Bootstrap resamples, K_boot | 1000 |
| Bootstrap CI method | Cluster bootstrap (Field & Welsh, 2007), BCa-corrected, paired resampling across arms |
| Pre-registered meaningfulness gate | Inflation ratio lower CI bound > 1.5 |
| Local-fidelity gate | R² ≥ 0.9 (Visani, Bagli & Chesani, 2020) |

**Table 1.** Data-generating process and design parameters.
