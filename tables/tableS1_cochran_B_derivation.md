| ρ | Method | B* |
|---|---|---|
| 0.0 | Random | 2.477 |
| 0.0 | SP-LIME | 2.105 |
| 0.3 | Random | 2.876 |
| 0.3 | SP-LIME | 2.138 |
| 0.6 | Random | 2.179 |
| 0.6 | SP-LIME | 2.871 |
| 0.9 | Random | 1.230 |
| 0.9 | SP-LIME | 1.363 |
| **Pooled (unweighted mean, 8 cells)** | | **2.155** |

**Table S1.** Cochran (1977) optimal subsample size B* per (ρ, method) cell, and pooled across all 8 cells. Computed from already-measured between-draw (τ²) and within-draw (σ²) variance components (variance_decomposition_check.py, pilot stage) and measured cost components (c1 = 16.623s fixed cost/draw, c2 = 4.868s marginal cost/instance, c1/c2 = 3.415), timed directly from real draws (cochran_B_check.py, seed=0, fixed and reproducible as of this run). The pooled estimate (2.155) rounds up to B = 3, the value used throughout the main grid; this independently re-derives and confirms that decision, correcting an earlier, unverified chat-level estimate of 1.617 that omitted SP-LIME's full-pool SubmodularPick explanation cost.
