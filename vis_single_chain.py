#%%
"""Single chains: (1) one empirical chain, (2) simulated chains of the two models."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import model, model_mh
from utils import ANSWERS_CSV, FIG_DIR, K_SHORT, RAW_DIR, all_errors

plt.rcParams.update({"font.size": 9})


#%%
def plot_empirical_chain(df, tid=10001, cond="Most recent", out=None):
    g = df[(df.task_id == tid) & (df.cond == cond)].sort_values("start_time")
    T = g["correct_answer_clean"].iloc[0]
    k = K_SHORT if cond == "Most recent" else len(g)
    y, x = (g["answer_clean"] - T).to_numpy(float), (g["xn"] - T).to_numpy(float)   # FIX: cleaned columns only
    idx, yv = np.arange(len(y)), y[np.isfinite(y)]
    th_ind, x_next = np.median(np.abs(yv)), np.median(yv[-k:])                      # FIX: works for even n
    lim = 1.3 * np.nanpercentile(np.abs(y), 99)

    fig, ax = plt.subplots(figsize=(8 / 2.54, 5 / 2.54))
    ax.axhline(0, color="k")
    ax.bar(idx, y, color="orange", alpha=.6, zorder=10)
    for s in (-1, 1):
        ax.axhline(s * th_ind, color="orange", ls="--", lw=1)
    # ax.text(len(y) * 0.02, th_ind + .03 * lim, r"$\theta_{\rm ind}$", color="orange", va="bottom")
    ax.annotate(r"$\theta_{\rm ind}$",(idx[-1]+7, -th_ind-0*lim), (idx[-1]+8, -th_ind-.4*lim),  color="orange", arrowprops={"arrowstyle":"->", "color":"orange"}, ha="right", va="top", zorder=14)
    ax.annotate(r"$\theta_{\rm crowd}$",(idx[-1] + 1, x_next +  0*lim), (idx[-1]+1, x_next+.4*lim),  color="tomato", arrowprops={"arrowstyle":"->", "color":"tomato"}, ha="center", va="bottom", zorder=14)

    ax.plot(idx, x, lw=2, color="tomato", alpha=.8, zorder=12, label=r"social signal $x_n$")
    ax.plot([idx[-1], idx[-1] + 1], [x[-1], x_next], lw=2, color="tomato", alpha=.8, zorder=12)
    ax.plot(idx[-1] + 1, x_next, "o", mfc="none", color="red", zorder=14)
    ax.plot(idx, y, "o", ms=4, mec="none", color="cornflowerblue", alpha=.6, zorder=11, label=r"estimate $y_n$")
    ax.set(xlim=(-4, idx[-1] + 14), ylim=(-lim, lim), xticks=[], yticks=[], xlabel=r"raters $n$")
    ax.text(-6, 0, "$T$", ha="right", va="center")
    ax.legend(frameon=False, handlelength=1.5)
    fig.tight_layout()
    fig.savefig(out or FIG_DIR / "typicalChain.png", dpi=600)
    print(pd.read_csv(RAW_DIR / "tasks.csv").query("task_id == @tid")["prompt"].iloc[0])


def errors_over_time(y, k, T, sigma):
    outs = [all_errors(y[:, :N], k, T, sigma) for N in range(2, y.shape[1] + 1)]
    return {key: np.array([o[key][0] for o in outs]) for key in outs[0]}


def plot_sim_chains(which="ci", n=127, out=None):
    ex = {"ci": [(0.2, 0.2), (0.8, 0.2)], "mh": [model_mh.default_params("examples")[i] for i in (0, 3)]}[which]
    D, R = 3.0, 0.4
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12 / 2.54, 10 / 2.54), sharex=True)
    for k in (K_SHORT, n):
        for pars in ex:
            rng = np.random.default_rng(4242)
            if which == "ci":
                (c, a), sigma = pars, 1.0
                y = model.simulate(k, c, a, rng.normal(size=(1, n)), rng.random((1, n)))
                label = rf"$c={c}$, $\alpha={a}$, $k={k}$"
            else:
                (C, E) = pars
                sigma = D * (1 - E)
                z, u = rng.standard_normal((1, n)), rng.random((1, n))
                y = model_mh.simulate_mh(k, np.full((1, n), E), np.full((1, n), C), D, R, 0.0, z, u)
                label = rf"$C={C:.2f}$, $E={E:.2f}$, $k={k}$"
            e = errors_over_time(y, k, 0.0, sigma)
            line, = ax.plot(y[0], alpha=.5, label=label)
            ax2.plot(range(2, n + 1), e["relative_error_crowd"], color=line.get_color())
            ax2.plot(range(2, n + 1), e["relative_error_ind"], color=line.get_color(), ls="--")
    ax2.plot([], [], "k-", label="crowd error")
    ax2.plot([], [], "k--", label="ind error")                      # FIX: legend now matches the line styles
    ax.set_ylabel("estimates"); ax2.set_ylabel("errors"); ax2.set_xlabel("time")
    ax.legend(ncol=2, fontsize=6); ax2.legend(ncol=2, fontsize=6)
    fig.tight_layout()
    fig.savefig(out or FIG_DIR / f"singleSim_{which}.png", dpi=300)

#%%
if __name__ == "__main__":
    plot_empirical_chain(pd.read_csv(ANSWERS_CSV, parse_dates=["start_time"]))
    # plot_sim_chains("ci")
    # plot_sim_chains("mh")
# %%
