#%%
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from tqdm.auto import tqdm
from Sim_202609_models_main import *
from Data_202609_fitSimoiu import *

def simCIemp(rng, df, tid, n_seeds, sig, memory_sizes, paramsCI, verbose=False):
    sub = df.loc[(df.cond == "Control") & (df.task_id == tid)]
    beliefs = (sub["answer"] - sub["correct_answer"])
    T = 0
    n = beliefs.shape[0]
    N_evaluate = [n]
    memory_sizes = list(memory_sizes) + [n]          
    sig = np.std(beliefs) 
    beliefs = rng.choice(beliefs.values, size=(n_seeds, n))  / sig 
    u = rng.random((n_seeds, n))

    rows = []
    for gfunc in gfuncs:
        for c, alpha in paramsCI:
            for k in memory_sizes:
                estimates = beliefs if k == 0 else simulate(k, c, alpha, gfunc, beliefs, u)
                crowd_err, ind_err, woc_err = errors_from_estimates(
                    estimates, N_evaluate, k, sig, T, gfunc=gfunc)
                rows.append(pd.DataFrame({
                    "seed": np.repeat(np.arange(n_seeds), len(N_evaluate)),
                    "k": k, "alpha": alpha, "N": np.tile(N_evaluate, n_seeds),
                    "relative_error_woc": woc_err.ravel(),
                    "relative_error_ind": ind_err.ravel(),
                    "relative_error_crowd": crowd_err.ravel(),
                    "gfunc": gfunc, "c": c}))
    return pd.concat(rows, ignore_index=True), n

#%% ---- run all tasks ----
rng = np.random.default_rng(42)
k_short = 3
cs = [0.2, 0.8]
alphas = [0.2, 0.8]
paramsCI = [(c, a) for c in cs for a in alphas]
n_seeds, sig = 100, 1
err_cols = ["relative_error_woc", "relative_error_ind", "relative_error_crowd"]

all_tids = df.task_id.unique()      # should be 400
results = []
errsAll = []
for tid in tqdm(all_tids):
    errs, n = simCIemp(rng, df, tid, n_seeds, sig, [k_short], paramsCI)
    errs["task_id"] = tid
    errs["memory"] = np.where(errs["k"] == n, "long", "short")
    agg = (errs.groupby(["gfunc", "c", "alpha", "k"])[err_cols]
               .mean().reset_index())
    agg["task_id"] = tid
    agg["n"] = n
    agg["memory"] = np.where(agg["k"] == agg["n"], "long", "short")
    results.append(agg)
    errsAll.append(errs)

res = pd.concat(results, ignore_index=True)
res = res.merge(tasks[["task_id", "domain_name"]].drop_duplicates(), on="task_id", how="left")
errsAll = pd.concat(errsAll, ignore_index=False)
errsAll = errsAll.merge(tasks[["task_id", "domain_name"]].drop_duplicates(), on="task_id", how="left")
suffix = ""
prefix = "ci"
run = "_realBeliefDists"
fname = f"simData/{prefix}{run}{suffix}.csv"
errsAll.to_csv(fname, index=False)
print(fname)

#%% ---- short vs long advantage ----
ERR = "relative_error_woc"    # or "_woc" / "_crowd"

wide = (res.pivot_table(index=["task_id", "domain_name", "gfunc", "c", "alpha"],
                        columns="memory", values=ERR).reset_index())
# lower error = better, so positive diff => short memory wins
wide["short_advantage"] = wide["long"] - wide["short"]
wide["short_wins"] = wide["short_advantage"] > 0
wide["cond"] = "c=" + wide["c"].astype(str) + ", α=" + wide["alpha"].astype(str)

#%% ---- Plot 1: domain × (c, alpha) heatmap of mean advantage, one panel per gfunc ----
gf = wide.gfunc.unique()
fig, axes = plt.subplots(1, len(gf), figsize=(5 * len(gf), 8), sharey=True, squeeze=False)
for ax, g in zip(axes[0], gf):
    m = (wide[wide.gfunc == g]
         .pivot_table(index="domain_name", columns="cond", values="short_advantage"))
    lim = np.nanmax(np.abs(m.values))
    sns.heatmap(m, ax=ax, cmap="RdBu_r", center=0, vmin=-lim, vmax=lim,
                cbar_kws={"label": "err(long) − err(short)\n(red: short better, blue: long better)"})
    ax.set_title(f"gfunc: {g}"); ax.set_xlabel(""); ax.set_ylabel("")
plt.tight_layout(); plt.show()

#%% ---- Plot 2: share of tasks per domain where short memory wins ----
fig, axes = plt.subplots(1, len(gf), figsize=(5 * len(gf), 8), sharey=True, squeeze=False)
for ax, g in zip(axes[0], gf):
    m = (wide[wide.gfunc == g]
         .pivot_table(index="domain_name", columns="cond", values="short_wins"))
    sns.heatmap(m, ax=ax, cmap="RdBu_r", center=0.5, vmin=0, vmax=1, annot=True, fmt=".2f",
                cbar_kws={"label": "share of tasks where short (k=3) wins"})
    ax.set_title(f"gfunc: {g}"); ax.set_xlabel(""); ax.set_ylabel("")
plt.tight_layout(); plt.show()

#%% ---- Plot 3: task-level spread within domains (are domains homogeneous?) ----
g = gf[0]
d = wide[wide.gfunc == g]
grid = sns.catplot(data=d, x="short_advantage", y="domain_name", col="cond", col_wrap=2,
                   kind="strip", size=3, alpha=.6, height=5, aspect=1.2, sharex=True)
for ax in grid.axes.flat:
    ax.axvline(0, color="k", lw=1, ls="--")
plt.show()

#%% ---- Table: best regime per domain ----
best = (wide.groupby(["gfunc", "domain_name", "cond"])["short_advantage"].mean()
            .reset_index()
            .sort_values("short_advantage", ascending=False))
print(best.head(20))
# %%

# %%
