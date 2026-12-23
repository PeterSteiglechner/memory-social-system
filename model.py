"""Base model (Copy & Integrate, after Kontalexi et al.):
y_n = x_n with prob. c, else alpha*x_n + (1-alpha)*p_n;  x_n = median of the k previous estimates."""
import numpy as np
import pandas as pd
from utils import AGG, all_errors

PARAM_NAMES = ("c", "alpha")


def default_params(kind):
    """list of (c, alpha)"""
    if kind == "examples":
        return [(0.1, 0.5), (0.1, 0.1), (0.7, 0.1), (0.7, 0.5)]
    g = np.linspace(0, 1, 21).round(2)
    return [(c, a) for c in g for a in g]


def draw_beliefs(rng, n_seeds, n, T=0.0, sigma=1.0, bias=0.0, empirical=None):
    """Private beliefs (n_seeds, n). bias is in units of sigma. empirical: bootstrap real control answers."""
    if empirical is not None:
        return rng.choice(np.asarray(empirical, float), size=(n_seeds, n))
    return rng.normal(T + bias * sigma, sigma, size=(n_seeds, n))


def simulate(k, c, alpha, beliefs, u, gfunc="median"):
    n_seeds, n = beliefs.shape
    agg = AGG[gfunc]
    y = np.empty((n_seeds, n))
    y[:, 0] = beliefs[:, 0]
    copy = u < c
    for i in range(1, n):
        x = agg(y[:, max(0, i - k):i], axis=1)
        y[:, i] = np.where(copy[:, i], x, alpha * x + (1 - alpha) * beliefs[:, i])
    return y


def run_grid(beliefs, u, T, sigma, memory_sizes, params, gfunc="median"):
    n_seeds, n = beliefs.shape
    seeds, rows = np.arange(n_seeds), []
    for c, alpha in params:
        for k in memory_sizes:
            y = beliefs if k == 0 else simulate(k, c, alpha, beliefs, u, gfunc)
            rows.append(pd.DataFrame({"seed": seeds, "k": k, "c": c, "alpha": alpha,
                                      **all_errors(y, k, T, sigma, gfunc)}))
    return pd.concat(rows, ignore_index=True).assign(n=n, gfunc=gfunc)


def run(rng, n, n_seeds, params, memory_sizes, T=0.0, sigma=1.0, bias=0.0, gfunc="median"):
    beliefs = draw_beliefs(rng, n_seeds, n, T, sigma, bias)
    u = rng.random((n_seeds, n))
    return run_grid(beliefs, u, T, sigma, memory_sizes, params, gfunc)