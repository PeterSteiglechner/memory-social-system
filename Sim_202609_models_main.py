#%% 
import numpy as np
import pandas as pd
from scipy.special import erf
from scipy.special import expit as logist
from scipy.special import logit

SQ2 = 2 ** 0.5

# %%
# 
n_seeds = 1000
n = 127  # raters
# N_evaluate = np.array([10,20,30,40,50,75,100,150,200,250,300,400,500,600,700,800,900,1000])
# N_evaluate = [N for N in N_evaluate if N<=n]
N_evaluate = [n]
inds = np.arange(n)
T = 0.2
gfuncs = ["median"]
seeds = np.arange(n_seeds)

# %%
# -----   RUN MAYER AND HECK
# ---------------------

def simulateMH(k, Estar, Gstar, D, gfunc, gauss_noise, unif_noise):
    """All seeds at once. Estar, G, gauss_noise, u have shape (n_seeds, n)."""
    n_seeds, n = Estar.shape
    E = logist(Estar)
    estimates = np.empty((n_seeds, n))
    estimates[:, 0] = T + D * E[:, 0] * gauss_noise[:, 0]                      # first guess: no signal
    agg = np.mean if gfunc == "mean" else np.median
    G = logist(Gstar)                                            # precompute
    for i in range(1, n):
        signal = agg(estimates[:, max(0, i - k):i], axis=1)
        p_copy = 1 - (G[:, i] + (1 - G[:, i]) *
                      erf((signal - T) / (D * E[:, i] * (2**0.5))) ** 2)
        copy = unif_noise[:, i] < p_copy
        loc = T + anchoring * E[:, i] * (signal - T)
        new = loc + R * D * E[:, i] * gauss_noise[:, i]
        estimates[:, i] = np.where(copy, signal, new)
    return estimates


# def errors_from_estimatesMH(estimates, Estar, D, N_evaluate, k, gfunc="median"):
#     E = logist(Estar)
#     wocMean_err, ind_err, ind_errMedian, fin_err = [], [], [], []
#     for N in N_evaluate:
#         avgSigma = (D * E[:, :N]).mean(axis=1)
#         est = estimates[:, :N]                              # guesses 0..N
#         dev = np.abs(est - T)
#         agg = np.mean if gfunc == "mean" else np.median
#         signals = agg(estimates[:, max(0, N - k):N], axis=1)
#         wocMean_err.append(np.abs(np.median(est, axis=1) - T) / avgSigma)
#         ind_err.append(dev.mean(axis=1) / avgSigma)
#         ind_errMedian.append(np.median(dev, axis=1) / avgSigma)
#         # exp_err.append(dev.mean(axis=1) / (D * logist(E[:, :N + 1].mean(axis=1))))
#         fin_err.append(np.abs(signals - T) / avgSigma)
#     # each has shape (n_seeds, len(N_evaluate))
#     return tuple(np.stack(errors, axis=1) for errors in (wocMean_err, ind_err, ind_errMedian, fin_err))

def errors_from_estimatesMH(estimates, N_evaluate, k, Estar, D, T, gfunc="median"):
    g = np.mean if gfunc == "mean" else np.median
    crowd_err, ind_err, woc_err = [], [], []
    E = logist(Estar)
    for N in N_evaluate:
        sig = (D * E[:, :N]).mean(axis=1)
        y = estimates[:, :N]             # first N raters
        if k == 0:
            crowd = np.abs(np.median(y, axis=1) - T) / sig
        else:
            x_next = g(y[:, max(0, N - k):N], axis=1)   # social signal after rater N
            crowd = np.abs(x_next - T) / sig
        crowd_err.append(crowd)
        ind_err.append(np.median(np.abs(y - T), axis=1) / sig)
        woc_err.append((np.abs(np.median(y, axis=1)) - T) / sig)
    return (np.stack(crowd_err, axis=1), np.stack(ind_err, axis=1), np.stack(woc_err, axis=1))


#%%
def simMH(n, n_seeds, N_evaluate, T, memory_sizes, paramsMH, D=3, verbose=True):
    rows = []
    for counter, (Gstarmean, Estarmean) in enumerate(paramsMH):
        Estar = rng.normal(Estarmean, sigE, (n_seeds, n))
        Gstar = rng.normal(Gstarmean, sigG, (n_seeds, n))
        for gfunc in gfuncs:
            if verbose and (paramsMH.index((Gstarmean, Estarmean)) % 10 == 0): print(f"__{counter/len(paramsMH):.2f}", end=" ")
            for k in memory_sizes:
                gauss_noise = rng.standard_normal((n_seeds, n))
                unif_noise = rng.random((n_seeds, n))
                if k == 0:
                    estimates = T + D * logist(Estar) * gauss_noise
                    # crowd_err, ind_err = errors_from_estimates(estimates, E, D)
                else:
                    estimates = simulateMH(k, Estar, Gstar, D, gfunc, gauss_noise, unif_noise)
                crowd_err, ind_err, woc_err = errors_from_estimatesMH(estimates, N_evaluate, k, Estar, D, T, gfunc=gfunc)

                rows.append(pd.DataFrame({
                    "seed": np.repeat(seeds, len(N_evaluate)),
                    "N": np.tile(N_evaluate, n_seeds),
                    "n": n, "gfunc": gfunc, "D": D,
                    "Estarmean": Estarmean, "Gstarmean": Gstarmean, "R": R, "k": k,
                    "relative_error_woc": woc_err.ravel(),
                    "relative_error_ind": ind_err.ravel(),
                    # "relative_error_indMedian": ind_errMedian.ravel(),
                    # "relative_error_ind": e_exp.ravel(),
                    "relative_error_crowd": crowd_err.ravel()}))
    errorsMH = pd.concat(rows, ignore_index=True)
    # errorsMH = errorsMH.rename(columns = {"relative_error_ind_expectedSigma":"relative_error_ind"})
    # errorsMH.loc[errorsMH["k"]>errorsMH["N"], [col for col in errorsMH.columns if "relative_error" in col]] = np.nan
    return errorsMH

#%%
if __name__=="__main__":

    rng = np.random.default_rng(0)

    R = 0.4
    anchoring = True
    sigG, sigE = (1e-5, 1e-5)

    for run in ["", "_examples"]:
        print(f"running MH{run}:")
        if run=="_examples":
            memory_sizes = [0] + list(range(1, min(n, 100), 2))+ [127]#+,149,199,249,299] + list(np.arange(399,1000,100))
            memory_sizes = [k for k in memory_sizes if k<=n]
            #MHparams = [(-1,3,0), (-1,3,-2), (-1,3,2), (0,3,0), (-1,1,0)] # (-4,3,-4), (4,3,-4), (-4,3,4), (4,3,4), 
            MHparams = [(-1,-1), (1,-1), (-1,1), (1,1)]
        else:
            memory_sizes = [0,1,3,9,19,99,127]
            Gstars = logit(np.linspace(logist(-4), logist(4), 21))
            Estars = logit(np.linspace(logist(-4), logist(4), 21))
            MHparams = [(G,E) for G in Gstars for E in Estars]
        errorsMH = simMH(n, n_seeds, N_evaluate, T, memory_sizes, MHparams)
        print("\n" + f"simData/mh{run}{f'_N{n}' if n!=100 else ''}.csv")
        (errorsMH.loc[errorsMH.N==n]).to_csv(f"simData/mh{run}{f'_N{n}' if n!=100 else ''}.csv", index=False)

#%%
#%%
# ---------------------
# -----   Copy and Integrate by Marina, Alexandros, Pantelis et al
# ---------------------

def simulate(k, c, alpha, gfunc, beliefs, uniformRand):
    n_seeds, n = beliefs.shape
    estimates = np.empty((n_seeds, n))
    estimates[:, 0] = beliefs[:, 0]
    copy = uniformRand < c            # all coin flips in one draw
    agg = np.mean if gfunc == "mean" else np.median
    for i in range(1, n):
        signal = agg(estimates[:, max(0, i - k):i], axis=1)
        estimates[:, i] = np.where(copy[:, i], signal,
                           alpha * signal + (1 - alpha) * beliefs[:, i])
    return estimates

# def errors_from_estimates(estimates, N_evaluate, k, sig, gfunc="median"):
#     wocMean_err, ind_err, indMedian_err, fin_err = [], [], [], []
#     agg = np.mean if gfunc == "mean" else np.median
#     for N in N_evaluate:
#         est = estimates[:, :N]   # guesses 0..N
#         dev = np.abs(est - T)
#         last_signal = agg(est[:, max(0, N - k):N], axis=1)
#         wocMean_err.append(np.abs(np.median(est, axis=1) - T) /sig)
#         ind_err.append((dev / sig).mean(axis=1))
#         indMedian_err.append(np.median(dev / sig, axis=1))
#         fin_err.append(np.abs(last_signal[:]-T) / (sig))
#     return tuple(np.stack(a, axis=1) for a in (wocMean_err, ind_err, indMedian_err, fin_err))


def errors_from_estimates(estimates, N_evaluate, k, sig, T, gfunc="median"):
    g = np.mean if gfunc == "mean" else np.median
    crowd_err, ind_err, woc_err = [], [], []
    for N in N_evaluate:
        y = estimates[:, :N]             # first N raters
        if k == 0:
            crowd = np.abs(np.median(y, axis=1) - T) / sig
        else:
            x_next = g(y[:, max(0, N - k):N], axis=1)   # social signal after rater N
            crowd = np.abs(x_next - T) / sig
        crowd_err.append(crowd)
        ind_err.append(np.median(np.abs(y - T), axis=1) / sig)
        woc_err.append((np.abs(np.median(y, axis=1)) - T) / sig)
    return (np.stack(crowd_err, axis=1), np.stack(ind_err, axis=1), np.stack(woc_err, axis=1))

def simCI(n, n_seeds, N_evaluate, sig, T, memory_sizes, paramsCI):
    beliefs = rng.normal(T, sig, size=(n_seeds, n))   # generated once, shared by all configs
    u = rng.random((n_seeds, n))

    rows = []
    for gfunc in gfuncs:
        print(gfunc)
        for c, alpha in paramsCI:
            if alpha==alphas[0]: print(f"\t {c}")
            # k = 0: independent of c, alpha, and gfunc
            for k in memory_sizes:
                if k==0:
                    estimates = beliefs
                else:
                    estimates = simulate(k, c, alpha, gfunc, beliefs, u)
                crowd_err, ind_err, woc_err = errors_from_estimates(estimates, N_evaluate, k, sig, T, gfunc=gfunc)
                rows.append(pd.DataFrame({
                    "seed": np.repeat(seeds, len(N_evaluate)), 
                    "k": k, "alpha":alpha,"N": np.tile(N_evaluate, n_seeds),
                    "relative_error_wocMean": woc_err.ravel(), 
                    "relative_error_ind": ind_err.ravel(),
                    # "relative_error_indMedian": indMedian_err.ravel(),
                    "relative_error_crowd": crowd_err.ravel(), 
                    "gfunc": gfunc, "c": c}))

    errorsCI = pd.concat(rows, ignore_index=True)
    # errorsCI.loc[errorsCI["k"] > errorsCI["N"] , [col for col in errorsCI.columns if "relative_error" in col]] = np.nan
    return errorsCI


#%%

if __name__=="__main__":
        
    rng = np.random.default_rng(0)
    SIG_CI = 1

    for run in ["", "_examples"]:
        print(f"running CI{run}:")
        if run=="_examples":
            memory_sizes = [0] + list(range(1, min(n, 100), 2))+ [127]#+,149,199,249,299] + list(np.arange(399,1000,100))
            memory_sizes = [k for k in memory_sizes if k<=n]
            paramsCI = [(0.2,0.7), (0.2,0.2), (0.8, 0.2), (0.8,0.7)]
        else:
            memory_sizes = [0,1,3,9,19,99,127]
            cs = np.linspace(0,1,21).round(2)
            alphas = np.linspace(0,1,21).round(2)       
            paramsCI = [(c,a) for c in cs for a in alphas]
        
        errorsCI  = simCI(n,n_seeds,N_evaluate,SIG_CI,T,memory_sizes,paramsCI)
        print("\n" + f"simData/ci{run}{f'_N{n}' if n!=100 else ''}.csv")
        (errorsCI.loc[errorsCI.N==n]).to_csv(f"simData/ci{run}{f'_N{n}' if n!=100 else ''}.csv", index=False)



#%%

# %%

# %%
