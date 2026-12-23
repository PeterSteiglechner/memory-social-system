"""Expertise model (Mayer & Heck 2025), parametrised as in the manuscript.
copy w.p. C*[1-erf((x-T)/(D(1-E)sqrt2))^2], else y = T + (1-E)(x-T) + eps, eps ~ N(0, R*D*(1-E)).
Control SD is s0 = D(1-E)."""
import numpy as np
import pandas as pd
from scipy.special import erf, expit as logist, logit
from utils import AGG, all_errors

SQ2 = np.sqrt(2.0)
PARAM_NAMES = ("C", "E")


def default_params(kind):
    """list of (C, E) as PROBABILITIES (FIX: no more logit-space columns)."""
    if kind == "examples":
        lo, hi = logist(-1.0), logist(1.0)          # 0.27 / 0.73
        return [(C, E) for C in (lo, hi) for E in (lo, hi)]
    g = np.linspace(logist(-4.0), logist(4.0), 21)  # 0.018 ... 0.982
    return [(C, E) for C in g for E in g]


def simulate_mh(k, E, C, D, R, T, z, u, gfunc="median", anchoring=True):
    """E, C, z, u: arrays (n_seeds, n). FIX: removed the unused `bias` argument."""
    n_seeds, n = E.shape
    agg = AGG[gfunc]
    s0 = D * (1 - E)
    y = np.empty((n_seeds, n))
    y[:, 0] = T + s0[:, 0] * z[:, 0]                 # first rater: no signal, R=1
    for i in range(1, n):
        x = agg(y[:, max(0, i - k):i], axis=1)
        p_copy = C[:, i] * (1 - erf((x - T) / (s0[:, i] * SQ2)) ** 2)
        loc = T + anchoring * (1 - E[:, i]) * (x - T)
        new = loc + R * s0[:, i] * z[:, i]
        y[:, i] = np.where(u[:, i] < p_copy, x, new)
    return y


def _draw(rng, p0, sig, shape):
    return np.full(shape, float(p0)) if sig == 0 else logist(rng.normal(logit(p0), sig, shape))


def run(rng, n, n_seeds, params, memory_sizes, T=0.0, D=3.0, R=0.4, sigE=0.0, sigC=0.0,
        anchoring=True, gfunc="median"):
    z = rng.standard_normal((n_seeds, n))
    u = rng.random((n_seeds, n))
    seeds, rows = np.arange(n_seeds), []
    for C0, E0 in params:
        E, C = _draw(rng, E0, sigE, (n_seeds, n)), _draw(rng, C0, sigC, (n_seeds, n))
        sigma = (D * (1 - E)).mean(axis=1)
        for k in memory_sizes:
            y = T + D * (1 - E) * z if k == 0 else simulate_mh(k, E, C, D, R, T, z, u, gfunc, anchoring)
            rows.append(pd.DataFrame({"seed": seeds, "k": k, "C": C0, "E": E0, "D": D, "R": R,
                                      **all_errors(y, k, T, sigma, gfunc)}))
    return pd.concat(rows, ignore_index=True).assign(n=n, gfunc=gfunc)