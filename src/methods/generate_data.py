"""
generate_data.py

Pure data-generating-process functions for the LIME aggregation /
instance-selection stability study (Work 4).

Per AGENT.md item 58: this module holds ONLY the pure DGP functions
(correlation construction, outcome generation, noise-covariate assembly).
No randomness-spawning (no SeedSequence creation), no I/O. All functions
take an already-constructed numpy.random.Generator as input. Seed
ownership belongs entirely to generate_pilot_data.py.
"""
import numpy as np
import pandas as pd

N_NOISE_COVARIATES = 5          # X3..X7, per item 55 ("p=5")
BETA0 = 0.0                     # item 55
BETA1 = np.log(2) / 2           # item 55: ln(2)/2 ~= 0.34657


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def draw_correlated_signal(rng: np.random.Generator, n: int, rho: float):
    """
    X1 = Z1
    X2 = rho * Z1 + sqrt(1 - rho^2) * Z2
    Z1, Z2 iid N(0,1) -> Corr(X1, X2) = rho exactly.
    (item 55, "Correlation construction")
    """
    z1 = rng.standard_normal(n)
    z2 = rng.standard_normal(n)
    x1 = z1
    x2 = rho * z1 + np.sqrt(1.0 - rho ** 2) * z2
    return x1, x2


def draw_noise_covariates(rng: np.random.Generator, n: int,
                           p: int = N_NOISE_COVARIATES) -> np.ndarray:
    """
    X3..X(2+p): iid N(0,1), independent of X1/X2 and of each other.
    ASSUMPTION — distribution not stated explicitly in AGENT.md beyond
    "noise covariates, p=5"; standard normal chosen for consistency with
    X1/X2's scale. Flagged for confirmation.
    """
    return rng.standard_normal((n, p))


def draw_outcome(rng: np.random.Generator, x1: np.ndarray,
                  beta0: float = BETA0, beta1: float = BETA1) -> np.ndarray:
    """
    Y ~ Bernoulli(sigmoid(beta0 + beta1 * X1)).
    Marginal event rate = 0.5 exactly, given beta0=0 and X1 symmetric
    about 0 (item 55).
    """
    p = sigmoid(beta0 + beta1 * x1)
    return rng.binomial(1, p)


def generate_dataset(rng: np.random.Generator, n: int, rho: float) -> pd.DataFrame:
    """
    Assembles one full dataset: X1, X2 (correlated at rho), X3-X7 (noise),
    Y (function of X1 only). Fixed column order: X1..X7, Y.
    Total feature count = 7 (item 55).
    """
    x1, x2 = draw_correlated_signal(rng, n, rho)
    noise = draw_noise_covariates(rng, n)
    y = draw_outcome(rng, x1)

    data = {"X1": x1, "X2": x2}
    for j in range(noise.shape[1]):
        data[f"X{3 + j}"] = noise[:, j]
    data["Y"] = y
    return pd.DataFrame(data)


FEATURE_COLUMNS = ["X1", "X2"] + [f"X{3 + j}" for j in range(N_NOISE_COVARIATES)]
TRUE_FEATURE = "X1"
SHADOW_FEATURE = "X2"
