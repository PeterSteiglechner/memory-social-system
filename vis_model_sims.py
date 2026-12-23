#%%
# 
"""Simulation figures: error vs history length k, phase diagrams, tasks with real beliefs.
python vis_model_sims.py [ci|mh]"""
import string
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from utils import NAMING_CONVENTION, COLORS, SPEC, PROC_DIR, ANSWERS_CSV, FIG_DIR, K_SHORT, get_model, sim_path
from model import default_params
    
TINY, SMALL, HUGE = 6.5, 8, 12
plt.rcParams.update({"font.size": SMALL})
MODEL = get_model()
TASKS = [10132, 10130]
KS_BASE = [0, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 29, 39, 49, 59, 69, 79, 89, 99, 109, 119, 127]


THETA = {"ind": (r"\theta_{\mathrm{ind}}", "individual"), "crowd": (r"\theta_{\mathrm{crowd}}", "crowd")}


#%%
def ks_plot(n):
    return [k for k in KS_BASE if k < n] + [n]


def prepare_plot_df(df, model):
    spec = SPEC[model]
    df = df.copy()
    if "gfunc" in df:
        df = df[df.gfunc == "median"]
    df["k"] = df["k"].astype(float).replace(0, 0.5)           # k=0 drawn at 0.5 on the log axis
    df["parameters"] = spec["label"](df)
    order = df.drop_duplicates(spec["params"]).sort_values(spec["params"])["parameters"].tolist()
    colors = COLORS if len(order) <= len(COLORS) else sns.color_palette("tab20", len(order))
    return df, dict(zip(order, colors))


def draw_theta_panel(ax, sub, errcol, palette, kmax):
    for mask, ls in [(sub.k <= 1, "--"), (sub.k >= 1, "-")]:
        sns.lineplot(data=sub[mask], x="k", y=errcol, hue="parameters", hue_order=list(palette), palette=palette,
                     ax=ax, marker="o", alpha=0.7, linestyle=ls, lw=2, legend=False, errorbar="sd",
                     err_kws={"alpha": 0.1}, clip_on=False, markersize=5)
    m = sub.groupby(["parameters", "k"], as_index=False)[errcol].mean()
    if "crowd" in errcol:
        m = m[m.k > 0.9]                                      # k=0 excluded from the optimum for crowd error
    best = m.loc[m.groupby("parameters")[errcol].idxmin()]
    ax.scatter(best["k"], best[errcol], c=best["parameters"].map(palette).tolist(), marker="*", s=120,
               edgecolor="k", linewidth=0.5, zorder=5, clip_on=False)
    ax.set_xscale("log"); ax.set_ylim(bottom=0)
    ax.axvspan(0.35, 0.75, color="gainsboro", zorder=-1)
    ax.set_xticks([x for x in ax.get_xticks(minor=True) if x >= 1], minor=True)
    major = [x for x in ax.get_xticks() if x >= 1]
    ax.set_xticks([0.5] + major); ax.set_xticklabels(["0"] + [int(x) for x in major])
    ax.set_xlim(0.35, kmax + 1); ax.grid(axis="y", zorder=-2)
    ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.1f"))


def plot_theta_over_k(dfs, model, out, insets=None, figsize=(8 / 2.54, 8.5 / 2.54), ymax=None, legend_at=(0, 0), expres=None):
    """one column per DataFrame in dfs; rows = theta_ind, theta_crowd; insets: list of callables(ax)."""
    prepared = [prepare_plot_df(d, model) for d in dfs]
    kmax = max(d.k.max() for d, _ in prepared)
    fig, axs = plt.subplots(len(THETA), len(dfs), figsize=figsize, sharex=True, squeeze=False)
    for i, (df, palette) in enumerate(prepared):
        for j, (theta, (sym, word)) in enumerate(THETA.items()):
            ax = axs[j, i]
            draw_theta_panel(ax, df, f"relative_error_{theta}", palette, kmax)
            ax.text(-0.1, 1.0, string.ascii_uppercase[2 * i + j], fontsize=HUGE, weight="bold",
                    transform=ax.transAxes, ha="left", va="top")
            ax.set_ylabel(rf"{word} error ${sym}$")
            ax.set_xlabel(r"history length $k$ in social signal" if j == len(THETA) - 1 else "")
            if ymax and ax.get_ylim()[1] > 1.5:
                ax.set_ylim(0, ymax)
            if expres is not None:
                    cmapCond =  {"Control":"k", "Most recent":"tomato", "Consensus": "cornflowerblue"}
                    for n, r in expres[i].iterrows():
                        err = r[f"relative_error_{theta}"] 
                        x = {"Control":0.45, "Most recent":2.75, "Consensus": 100}[r["cond"]]
                        ax.plot(x, err, marker="s", alpha=1, color=cmapCond[r["cond"]], clip_on=False)
        if insets:
            insets[i](axs[0, i].inset_axes((0.37, 0.67, 0.6, 0.3)))
        pal = prepared[0][1]
    axs[legend_at].legend(handles=[Line2D([], [], color=c, marker="o", label=l) for l, c in pal.items()],
                          fontsize=SMALL, ncol=2, handlelength=1.5, columnspacing=1, handletextpad=0.4, frameon=False)
    axs[-1, 0].text(0.38, 1.02, "Control\n" + r"$k=0$", ha="left", va="bottom", fontsize=SMALL)
    fig.tight_layout()
    fig.savefig(out, dpi=600)
    print(out)


def hist_inset(answers, tid):
    ctrl = answers[(answers.task_id == tid) & (answers.cond == "Control")]
    mr = answers[(answers.task_id == tid) & (answers.cond == "Most recent")]
    cons = answers[(answers.task_id == tid) & (answers.cond == "Consensus")]

    def draw(ax):
        ax.hist(ctrl["answer_clean"].dropna(), color="grey", edgecolor="w", bins=21)   # FIX: dropna
        ax.axvline(ctrl["correct_answer_clean"].iloc[0], color="k")
        ax.set_yticks([]); ax.tick_params(labelsize=SMALL)
        # if ctrl.domain_name.isin(["car_manufacture_year"]):
        #     ax.set_yticklabels([f"{y[2:]}" for y in ax.get_yticklabels()])
        ax.text(0.01, 0.99, "task "+str(tid), ha="left", va="top", fontsize=TINY, transform=ax.transAxes)
        ax.plot([np.median(ctrl["answer_clean"].dropna())], [ax.get_ylim()[1]*0.72], marker="v", alpha=0.7, color="k")
        ax.plot([np.median(cons["answer_clean"].dropna())], [ax.get_ylim()[1]*0.77], marker="v", alpha=0.7, color="cornflowerblue")
        ax.plot([np.median(mr.iloc[-3:]["answer_clean"].dropna())], [ax.get_ylim()[1]*0.67], marker="v", alpha=0.7, color="tomato")
        if tid==10132:
            ax.text(0.98,0.98, "Control", ha="right", va="top", color="k", fontsize=TINY, transform=ax.transAxes)
            ax.text(0.98,0.98, "\nConsensus", ha="right", va="top", color="cornflowerblue", fontsize=TINY, transform=ax.transAxes)
            ax.text(0.98,0.98, "\n\nMostrecent", ha="right", va="top", color="tomato", fontsize=TINY, transform=ax.transAxes)
    
    return draw

#%%
# ------------------------------------------------------------------ phase diagrams
def mean_grid(df, params, err, k):
    return (df[df.k == k].pivot_table(index=params[1], columns=params[0], values=err, aggfunc="mean")
            .sort_index().sort_index(axis=1).astype(float))


def draw_grid(ax, grid, **kw):
    return ax.pcolormesh(grid.columns.values, grid.index.values, np.ma.masked_invalid(grid.values),
                         shading="nearest", **kw)


def mark_examples(ax, ex, model, palette, label=False):
    spec = SPEC[model] 
    P = spec["params"]
    for _, r in ex.assign(lab=spec["label"](ex)).query("k==127").drop_duplicates("lab").iterrows():
        ax.scatter(r[P[0]], r[P[1]], s=50, marker="s", facecolor="none", edgecolor=palette[r["lab"]],
                   linewidth=1.5, zorder=5)
        if label:
            print(r.relative_error_crowd)
            name = NAMING_CONVENTION[rf"{r['lab']}"]  #r["lab"].replace(",", "\n")
            ax.text(r[P[0]], r[P[1]] + 0.05, name, ha="center", va="bottom", fontsize=SMALL, color="white" if r["c"]<0.5 else "k")


def phase_figure(grid_df, examples, model, ks, out, vmax=1.0):
    spec = SPEC[model]; P = spec["params"]; k_lo, k_hi = ks
    kname = {k_lo: "short history", k_hi: "long history"}
    fig = plt.figure(figsize=(16 / 2.54, 10 / 2.54), layout="constrained")
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.07])
    axs = [fig.add_subplot(gs[0, 0])]
    axs += [fig.add_subplot(gs[i, j], sharex=axs[0], sharey=axs[0]) for i, j in [(0, 1), (1, 0), (1, 1)]]
    cax = fig.add_subplot(gs[:, 2])
    k0 = {e: grid_df.loc[grid_df.k == 0, f"relative_error_{e}"].mean() for e in THETA}
    _, palette = prepare_plot_df(examples, model)
    for ax, (k, e) in zip(axs, [(k_lo, "ind"), (k_lo, "crowd"), (k_hi, "ind"), (k_hi, "crowd")]):
        grid = mean_grid(grid_df, P, f"relative_error_{e}", k)
        mesh = draw_grid(ax, grid, cmap="viridis", vmin=0, vmax=vmax)
        Z = np.ma.masked_invalid(grid.values)
        if Z.min() < k0[e] < Z.max():                          # inside the contour: better than k=0
            ax.contour(grid.columns.values, grid.index.values, Z, levels=[k0[e]], colors="white", linewidths=1.5)
            ax.text(*spec["contour_xy"], r"$\theta(k)=\theta(k=0)$", color="white", ha="center",
                    rotation=spec["contour_rot"], fontsize=SMALL)
        ax.set_title(rf"{kname[k]} $k={k}$, error ${THETA[e][0]}$")
        ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.1f"))
        ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.1f"))
        if ax.get_subplotspec().is_last_row(): ax.set_xlabel(spec["xlabel"])
        if ax.get_subplotspec().is_first_col(): ax.set_ylabel(spec["ylabel"])
        else: ax.tick_params(labelleft=False)
        mark_examples(ax, examples, model, palette, label=ax is axs[-1])
    fig.colorbar(mesh, cax=cax, label=r"average error $\overline{\theta}$")
    # fig.suptitle(f"{spec['name']}; phase diagram")
    fig.savefig(out, dpi=600)
    print(out)


#%%
if __name__ == "__main__":
    n = 127
    ex = pd.read_csv(sim_path(MODEL, "examples", n))
    grid = pd.read_csv(sim_path(MODEL, "grid", n))
    plot_theta_over_k([ex[ex.k.isin(ks_plot(n))]], MODEL, FIG_DIR / f"grid_results_N{n}_{MODEL.upper()}.png")
    phase_figure(grid, ex, MODEL, (K_SHORT, n), FIG_DIR / f"ErrorPhase_{MODEL.upper()}_{K_SHORT}v{n}.png")
    if MODEL == "ci":                                          # real private beliefs (two tasks)
        answers = pd.read_csv(ANSWERS_CSV)
        errors = pd.read_csv(PROC_DIR / "simoiu_errors.csv")
        dfs, expres, insets = [], [], []
        for tid in TASKS:
            task = answers[(answers.task_id == tid)]
            n_t = int(task.loc[(task.cond == "Control")]["answer_clean"].notna().sum())
            d = pd.read_csv(sim_path("ci", "examples", n_t, task_id=tid))
            dfs.append(d[d.k.isin(ks_plot(n_t))]); 
            insets.append(hist_inset(answers, tid))
            expres.append(errors.loc[(errors.task_id==tid)])
        plot_theta_over_k(dfs, "ci", FIG_DIR / f"grid_results_CI_tasks{TASKS[0]}-{TASKS[1]}.png", insets=insets, 
                          figsize=(16 / 2.54, 10 / 2.54), ymax=2.4, legend_at=(1, 1), expres=expres)
# %%
