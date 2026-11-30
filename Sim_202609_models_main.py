#%%
import os
import numpy as np
import pandas as pd
from scipy.special import erf
from scipy.special import expit as logist
from scipy.special import logit

SQ2 = 2 ** 0.5

#%%
n_seeds = 300
n = 127  # raters
N_evaluate = [n]
T = 0.2
gfuncs = ["median"]
seeds = np.arange(n_seeds)

os.makedirs("simData", exist_ok=True)


def _agg(gfunc):
    return np.mean if gfunc == "mean" else np.median


def _fname(prefix, run, n):
    suffix = f"_N{n}" if n != 100 else ""
    return f"simData/{prefix}{run}{suffix}.csv"


#%%
# -----   MAYER AND HECK
def simulateMH(k, Estar, Gstar, D, gfunc, guess_noise, unif_noise, T,
               anchoring=True, R=0.4, bias=0):
    """All seeds at once. Estar, Gstar, guess_noise, unif_noise: shape (n_seeds, n)."""
    n_seeds, n = Estar.shape
    E = logist(Estar)
    G = logist(Gstar)
    agg = _agg(gfunc)
    estimates = np.empty((n_seeds, n))
    estimates[:, 0] = T  + D * E[:, 0] * guess_noise[:, 0]   # first guess: no signal
    for i in range(1, n):
        signal = agg(estimates[:, max(0, i - k):i], axis=1)
        p_copy = 1 - (G[:, i] + (1 - G[:, i]) *
                      erf((signal - T) / (D * E[:, i] * SQ2)) ** 2)
        copy = unif_noise[:, i] < p_copy
        loc = T + anchoring * E[:, i] * (signal - T)
        new = loc + R * D * E[:, i] * guess_noise[:, i] 
        estimates[:, i] = np.where(copy, signal, new)
    return estimates


def errors_from_estimatesMH(estimates, N_evaluate, k, Estar, D, T, gfunc="median"):
    g = _agg(gfunc)
    crowd_err, ind_err, woc_err = [], [], []
    E = logist(Estar)
    for N in N_evaluate:
        sig = (D * E[:, :N]).mean(axis=1)
        y = estimates[:, :N]
        if k == 0:
            crowd = np.abs(np.median(y, axis=1) - T) / sig
        else:
            x_next = g(y[:, max(0, N - k):N], axis=1)
            crowd = np.abs(x_next - T) / sig
        crowd_err.append(crowd)
        ind_err.append(np.median(np.abs(y - T), axis=1) / sig)
        woc_err.append(np.abs(np.median(y, axis=1) - T) / sig)   # FIXED: abs of the difference
    return tuple(np.stack(e, axis=1) for e in (crowd_err, ind_err, woc_err))


def simMH(rng, n, n_seeds, N_evaluate, T, memory_sizes, paramsMH,
          sigE, sigG, R=0.4, anchoring=True, D=3, verbose=True, skew="None", bias=0):
    rows = []
    for counter, (Gstarmean, Estarmean) in enumerate(paramsMH):
        Estar = rng.normal(Estarmean, sigE, (n_seeds, n))
        Gstar = rng.normal(Gstarmean, sigG, (n_seeds, n))
        for gfunc in gfuncs:
            if verbose and counter % 10 == 0:
                print(f"__{counter / len(paramsMH):.2f}", end=" ")
            for k in memory_sizes:
                if bias==0 and skew=="None": 
                    guess_noise = rng.standard_normal((n_seeds, n))
                elif skew=="_lognorm":
                    guess_noise = rng.lognormal(size=(n_seeds, n))
                elif bias>0:
                    guess_noise = rng.standard_normal((n_seeds, n))+ bias

                unif_noise = rng.random((n_seeds, n))
                if k == 0:
                    estimates = T + D * logist(Estar) * guess_noise
                else:
                    estimates = simulateMH(k, Estar, Gstar, D, gfunc, guess_noise,
                                           unif_noise, T, anchoring=anchoring, R=R, bias=bias)
                crowd_err, ind_err, woc_err = errors_from_estimatesMH(
                    estimates, N_evaluate, k, Estar, D, T, gfunc=gfunc)

                rows.append(pd.DataFrame({
                    "seed": np.repeat(np.arange(n_seeds), len(N_evaluate)),
                    "N": np.tile(N_evaluate, n_seeds),
                    "n": n, "gfunc": gfunc, "D": D,
                    "Estarmean": Estarmean, "Gstarmean": Gstarmean, "R": R, "k": k,
                    "relative_error_woc": woc_err.ravel(),
                    "relative_error_ind": ind_err.ravel(),
                    "relative_error_crowd": crowd_err.ravel()}))
    return pd.concat(rows, ignore_index=True)


#%%
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    R = 0.4
    anchoring = True
    sigG, sigE = 1e-5, 1e-5
    skew = "None"
    bias = 0.5
    for run in ["_bias", "_bias_examples"]:
        print(f"running MH{run}:")
        if "examples" in run :
            memory_sizes = [0] + list(range(1, min(n, 100), 2)) + [127]
            memory_sizes = [k for k in memory_sizes if k <= n]
            MHparams = [(-1, -1), (1, -1), (-1, 1), (1, 1)]
        else:
            memory_sizes = [0, 1, 3, 9, 19, 99, 127]
            Gstars = logit(np.linspace(logist(-4), logist(4), 21))
            Estars = logit(np.linspace(logist(-4), logist(4), 21))
            MHparams = [(G, E) for G in Gstars for E in Estars]
        errorsMH = simMH(rng, n, n_seeds, N_evaluate, T, memory_sizes, MHparams,
                         sigE=sigE, sigG=sigG, R=R, anchoring=anchoring, skew=skew, bias=bias)
        out = _fname("mh", run if bias==0 else run.replace("bias", f"bias{bias}"), n)
        print("\n" + out)
        errorsMH.loc[errorsMH.N == n].to_csv(out, index=False)


#%%
# -----   Copy and Integrate (Marina, Alexandros, Pantelis et al.)
def simulate(k, c, alpha, gfunc, beliefs, uniformRand):
    n_seeds, n = beliefs.shape
    estimates = np.empty((n_seeds, n))
    estimates[:, 0] = beliefs[:, 0]
    copy = uniformRand < c
    agg = _agg(gfunc)
    for i in range(1, n):
        signal = agg(estimates[:, max(0, i - k):i], axis=1)
        estimates[:, i] = np.where(copy[:, i], signal,
                                   alpha * signal + (1 - alpha) * beliefs[:, i])
    return estimates


def errors_from_estimates(estimates, N_evaluate, k, sig, T, gfunc="median"):
    g = _agg(gfunc)
    crowd_err, ind_err, woc_err = [], [], []
    for N in N_evaluate:
        y = estimates[:, :N]
        if k == 0:
            crowd = np.abs(np.median(y, axis=1) - T) / sig
        else:
            x_next = g(y[:, max(0, N - k):N], axis=1)
            crowd = np.abs(x_next - T) / sig
        crowd_err.append(crowd)
        ind_err.append(np.median(np.abs(y - T), axis=1) / sig)
        woc_err.append(np.abs(np.median(y, axis=1) - T) / sig)   # FIXED
    return tuple(np.stack(e, axis=1) for e in (crowd_err, ind_err, woc_err))


def simCI(rng, n, n_seeds, N_evaluate, sig, T, memory_sizes, paramsCI, verbose=False, skew="None", bias=0):
    if bias==0 and skew=="None":
        beliefs = rng.normal(T, sig, size=(n_seeds, n))   # shared by all configs
    elif skew=="_lognorm":
        beliefs = rng.lognormal(T, sig, size=(n_seeds, n))   # shared by all configs
    elif bias>0:
        beliefs = rng.normal(T+bias, sig, size=(n_seeds, n))   # shared by all configs

    u = rng.random((n_seeds, n))

    rows = []
    for gfunc in gfuncs:
        if verbose: print(gfunc, end=": ")
        last_c = None
        for c, alpha in paramsCI:
            if verbose and c != last_c:                # FIXED: no dependence on global `alphas`
                print(f"\t {c}")
                last_c = c
            for k in memory_sizes:
                if k == 0:
                    estimates = beliefs
                else:
                    estimates = simulate(k, c, alpha, gfunc, beliefs, u)
                crowd_err, ind_err, woc_err = errors_from_estimates(
                    estimates, N_evaluate, k, sig, T, gfunc=gfunc)
                rows.append(pd.DataFrame({
                    "seed": np.repeat(np.arange(n_seeds), len(N_evaluate)),
                    "k": k, "alpha": alpha, "N": np.tile(N_evaluate, n_seeds),
                    "relative_error_woc": woc_err.ravel(),
                    "relative_error_ind": ind_err.ravel(),
                    "relative_error_crowd": crowd_err.ravel(),
                    "gfunc": gfunc, "c": c}))
    return pd.concat(rows, ignore_index=True)


#%%
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    SIG_CI = 1
    bias = 0.5
    skew = "None"
    for run in [f"_bias_examples", f"_bias"]:
        print(f"running CI{run}:")
        if "examples" in run:
            memory_sizes = [0] + list(range(1, min(n, 100), 2)) + [127]
            memory_sizes = [k for k in memory_sizes if k <= n]
            paramsCI = [(0.2, 0.7), (0.2, 0.2), (0.8, 0.2), (0.8, 0.7)]
        else:
            memory_sizes = [0, 1, 3, 9, 19, 99, 127]
            cs = np.linspace(0, 1, 21).round(2)
            alphas = np.linspace(0, 1, 21).round(2)
            paramsCI = [(c, a) for c in cs for a in alphas]

        errorsCI = simCI(rng, n, n_seeds, N_evaluate, SIG_CI, T, memory_sizes, paramsCI, skew=skew, bias=0.5)
        out = _fname("ci", run if bias==0 else run.replace("bias", f"bias{bias}"), n)
        print("\n" + out)
        errorsCI.loc[errorsCI.N == n].to_csv(out, index=False)
# %%
