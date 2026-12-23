#%%
"""Phase diagrams (short vs long memory) + empirical fits per domain.   python vis_model_data_comparison.py [ci|mh]
Squares = Most recent (k=3), diamonds = Consensus (k=all), joined by a line."""
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
import model 
import seaborn as sns
from utils import CONDS, SPEC, COLORS, NAMING_CONVENTION, FIG_DIR, FITS_CSV, K_SHORT, DOM_MAPPER, get_model, sim_path

MODEL = get_model()
N_EVAL, K_LONG = 127, 127
COND_SHORT, COND_LONG = CONDS
ERR_KIND = "crowd"                    # "ind" | "crowd"  (FIX: labels now follow this switch)
METRIC = "diff"                       # "diff" | "winprob"
THETA_VMAX = 1.0
ERR, SYM = f"relative_error_{ERR_KIND}", rf"\theta_{{\rm {ERR_KIND}}}"
PARAMS = ["c", "alpha"] if MODEL == "ci" else ["C", "E"]
XLAB, YLAB = ((r"copy rate $c$", r"social weight $\alpha$") if MODEL == "ci"
              else (r"base copy rate $C$", r"expertise $E$"))
TINY, SMALL, HUGE = 6.5, 8, 12
plt.rcParams.update({"font.size": SMALL})
OUT = FIG_DIR / f"phase_{MODEL.upper()}_{K_SHORT}v{K_LONG}_withSimoiuFits_{ERR_KIND}_{METRIC}.png"

#%%
# ------------------------------------------------------------------ simulation grids
sim = pd.read_csv(sim_path(MODEL, "grid", N_EVAL))
if "gfunc" in sim:
    sim = sim[sim.gfunc == "median"]
assert {0, K_SHORT, K_LONG} <= set(sim.k.unique()), "missing k in simulation file"


def mean_grid(df, k):
    return (df[df.k == k].pivot_table(index=PARAMS[1], columns=PARAMS[0], values=ERR, aggfunc="mean")
            .sort_index().sort_index(axis=1))

def mark_examples(ax, ex, model, label=False):
    spec = SPEC[model] 
    P = spec["params"]
    ex["parameters"] = spec["label"](ex)
    order = ex.drop_duplicates(spec["params"]).sort_values(spec["params"])["parameters"].tolist()
    colors = COLORS if len(order) <= len(COLORS) else sns.color_palette("tab20", len(order))
    palette = dict(zip(order, colors))
    for _, r in ex.assign(lab=spec["label"](ex)).query("k==127").drop_duplicates("lab").iterrows():
        ax.scatter(r[P[0]], r[P[1]], s=50, marker="s", facecolor="none", edgecolor=palette[r["lab"]],
                   linewidth=1.5, zorder=5)
        if label:
            print(r.relative_error_crowd)
            name = NAMING_CONVENTION[rf"{r['lab']}"]  #r["lab"].replace(",", "\n")
            ax.text(r[P[0]]+0.02, r[P[1]] + 0.1, name, ha="center", va="bottom", fontsize=TINY, color="white" if r["c"]<0.5 else "k")


def winprob_grid(df):
    """P(short < long) over paired seeds; ties count 1/2."""
    w = (df[df.k.isin([K_SHORT, K_LONG])].pivot_table(index=PARAMS + ["seed"], columns="k", values=ERR, aggfunc="first"))
    win = (w[K_SHORT] < w[K_LONG]).astype(float) + 0.5 * (w[K_SHORT] == w[K_LONG])
    return win.groupby(level=PARAMS).mean().unstack(PARAMS[0]).sort_index().sort_index(axis=1)   # FIX: unstack c only


gridA, gridB = mean_grid(sim, K_SHORT), mean_grid(sim, K_LONG)
if METRIC == "diff":
    gridC = gridA - gridB
    vlim = np.ceil(np.nanmax(np.abs(gridC.values)) * 10) / 10
    cmap_C, norm_C, level_C = "coolwarm_r", mcolors.Normalize(-vlim, vlim), 0.0     # red = short better
    cb_label = rf"${SYM}(k={K_SHORT})-{SYM}(k={K_LONG})$" + "\nred: short memory better"
    dot_col = "diff"
else:
    gridC = winprob_grid(sim)
    cmap_C, norm_C, level_C = "coolwarm", mcolors.Normalize(0, 1), 0.5
    cb_label = rf"share with ${SYM}(k={K_SHORT})<{SYM}(k={K_LONG})$" + "\nred: short memory better"
    dot_col = "share"

# ------------------------------------------------------------------ empirical fits per domain
fits = pd.read_csv(FITS_CSV[MODEL])
fits = fits[fits.cond.isin(CONDS)]
wide = fits.pivot_table(index=["domain_name", "task_id"], columns="cond", values=PARAMS + [ERR], aggfunc="first").dropna()
d_task = wide[ERR][COND_SHORT] - wide[ERR][COND_LONG]               # < 0: short memory better


def per_domain(s, how):
    return getattr(s.groupby(level="domain_name"), how)()
def per_task(s, how):
    return getattr(s.groupby(level="task_id"), how)()


dom = pd.DataFrame({
    f"{PARAMS[0]}_s": per_domain(wide[PARAMS[0]][COND_SHORT], "mean"), f"{PARAMS[1]}_s": per_domain(wide[PARAMS[1]][COND_SHORT], "mean"),
    f"{PARAMS[0]}_l": per_domain(wide[PARAMS[0]][COND_LONG], "mean"), f"{PARAMS[1]}_l": per_domain(wide[PARAMS[1]][COND_LONG], "mean"),
    "diff": per_domain(d_task, "median"), "share": per_domain((d_task < 0).astype(float), "mean"),
    "n_tasks": per_domain(d_task, "count")}).sort_index()

 
 
# def lookup(grid, p0, p1):
#     return grid.values[np.abs(grid.index.values - p1).argmin(), np.abs(grid.columns.values - p0).argmin()]
def run_config(p0, p1):
    N, N_SEEDS = 127, 1000
    rng = np.random.default_rng(0)                 # same noise for both runs
    res = model.run(rng, N, N_SEEDS,[[p0,p1]], [3,N])
    piv = res.pivot_table(index="seed", columns="k", values=ERR)
    if METRIC == "diff":
        return (piv[3] - piv[N]).mean()
    else:
        return (piv[3] < piv[N]).mean()

dom[f"pred_{METRIC}_mid"] = [run_config((r[f"{PARAMS[0]}_s"] + r[f"{PARAMS[0]}_l"]) / 2, (r[f"{PARAMS[1]}_s"] + r[f"{PARAMS[1]}_l"]) / 2)
               for _, r in dom.iterrows()]
dom[f"pred_{METRIC}_s"] = [run_config(r[f"{PARAMS[0]}_s"], r[f"{PARAMS[1]}_s"]) for _, r in dom.iterrows()]
dom[f"pred_{METRIC}_l"] = [run_config(r[f"{PARAMS[0]}_l"], r[f"{PARAMS[1]}_l"]) for _, r in dom.iterrows()]

print(dom.round(2).to_markdown())

print(f"corr(model prediction (short+long)/2, data) over domains [{dot_col}]: r = {dom[[f'pred_{METRIC}_mid', dot_col]].corr().iloc[0, 1]:.2f}")
print(f"corr(model prediction short, data) over domains [{dot_col}]: r = {dom[[f'pred_{METRIC}_s', dot_col]].corr().iloc[0, 1]:.2f}")
print(f"corr(model prediction long, data) over domains [{dot_col}]: r = {dom[[f'pred_{METRIC}_l', dot_col]].corr().iloc[0, 1]:.2f}")


#%%
plot_task_data = False
if plot_task_data:
    tas = pd.DataFrame({
        f"{PARAMS[0]}_s": per_task(wide[PARAMS[0]][COND_SHORT], "mean"), f"{PARAMS[1]}_s": per_task(wide[PARAMS[1]][COND_SHORT], "mean"),
        f"{PARAMS[0]}_l": per_task(wide[PARAMS[0]][COND_LONG], "mean"), f"{PARAMS[1]}_l": per_task(wide[PARAMS[1]][COND_LONG], "mean"),
        "diff": per_task(d_task, "median"), "share": per_task((d_task < 0).astype(float), "mean"),
        "n_tasks": per_task(d_task, "count")}).sort_index()

    tas[f"pred_{METRIC}_mid"] = [run_config((r[f"{PARAMS[0]}_s"] + r[f"{PARAMS[0]}_l"]) / 2, (r[f"{PARAMS[1]}_s"] + r[f"{PARAMS[1]}_l"]) / 2)
                for _, r in tas.iterrows()]
    tas[f"pred_{METRIC}_s"] = [run_config(r[f"{PARAMS[0]}_s"], r[f"{PARAMS[1]}_s"]) for _, r in tas.iterrows()]
    tas[f"pred_{METRIC}_l"] = [run_config(r[f"{PARAMS[0]}_l"], r[f"{PARAMS[1]}_l"]) for _, r in tas.iterrows()]

    print(tas.round(2).to_markdown())

    print(f"corr(model prediction (short+long)/2, data) over tasks [{dot_col}]: r = {tas[[f'pred_{METRIC}_mid', dot_col]].corr().iloc[0, 1]:.2f}")
    print(f"corr(model prediction short, data) over tasks [{dot_col}]: r = {tas[[f'pred_{METRIC}_s', dot_col]].corr().iloc[0, 1]:.2f}")
    print(f"corr(model prediction long, data) over tasks [{dot_col}]: r = {tas[[f'pred_{METRIC}_l', dot_col]].corr().iloc[0, 1]:.2f}")

#%%


# ------------------------------------------------------------------ figure
def draw_grid(ax, grid, **kw):
    return ax.pcolormesh(grid.columns.values, grid.index.values, np.ma.masked_invalid(grid.values), shading="nearest", **kw)


def panel_letter(ax, s):
    ax.text(0.0, 1.03, s, fontsize=HUGE, weight="bold", transform=ax.transAxes)

#%%
n = 127
ex = pd.read_csv(sim_path(MODEL, "examples", n))

fig = plt.figure(figsize=(14 / 2.54, 10 / 2.54), layout="constrained")
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.05], height_ratios=[1, 2])
axA = fig.add_subplot(gs[0, 0]); axB = fig.add_subplot(gs[0, 1], sharex=axA, sharey=axA)
caxAB = fig.add_subplot(gs[0, 2])#, fig.add_subplot(gs[0, 3])
axC, caxC = fig.add_subplot(gs[1, :2], sharex=axA), fig.add_subplot(gs[1, 2])

for ax, grid, k, letter in [(axA, gridA, K_SHORT, "A"), (axB, gridB, K_LONG, "B")]:
    mesh = draw_grid(ax, grid, cmap="viridis", vmin=0, vmax=THETA_VMAX)
    ax.set_title(rf"{ {K_SHORT: 'short', K_LONG: 'long'}[k] } memory, $k={k}$", fontsize=SMALL, x=0.18, ha="left")
    ax.set_xlabel(XLAB); panel_letter(ax, letter)
    ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.1f"))
    mark_examples(ax, ex, "ci", label=ax==axB)

axA.set_ylabel(YLAB); axB.tick_params(labelleft=False)
fig.colorbar(mesh, cax=caxAB, label=rf"mean error ${SYM}$")
axA.set_xlim(-0.025, 1.025); axA.set_ylim(-0.025, 1.025)

draw_grid(axC, gridC, cmap=cmap_C, norm=norm_C)
Zc = np.ma.masked_invalid(gridC.values)
# if Zc.min() < level_C < Zc.max():
#     axC.contour(gridC.columns.values, gridC.index.values, Zc, levels=[level_C], colors="k", linewidths=1, linestyles="--")
cm, halo = mpl.colormaps[cmap_C], [pe.withStroke(linewidth=1.8, foreground="white")]
if plot_task_data:
    for i, (name, r) in enumerate(tas.iterrows()):
        col = cm(norm_C(r[dot_col]))
        xs, ys = [r[f"{PARAMS[0]}_s"], r[f"{PARAMS[0]}_l"]], [r[f"{PARAMS[1]}_s"], r[f"{PARAMS[1]}_l"]]
        axC.scatter(xs[1], ys[1], marker="D", s=5, color=col, edgecolor="k", linewidth=0.9, zorder=10, alpha=0.5)
        axC.scatter(xs[0], ys[0], marker="s", s=8, color=col, edgecolor="k", linewidth=0.9, zorder=11, alpha=0.5)

for i, (name, r) in enumerate(dom.iterrows()):
    col = cm(norm_C(r[dot_col]))
    xs, ys = [r[f"{PARAMS[0]}_s"], r[f"{PARAMS[0]}_l"]], [r[f"{PARAMS[1]}_s"], r[f"{PARAMS[1]}_l"]]
    axC.plot(xs, ys, color=col, lw=2, zorder=8, path_effects=[pe.Stroke(linewidth=3.6, foreground="k"), pe.Normal()])
    axC.scatter(xs[1], ys[1], marker="D", s=55, color=col, edgecolor="k", linewidth=0.9, zorder=10)
    axC.scatter(xs[0], ys[0], marker="s", s=95, color=col, edgecolor="k", linewidth=0.9, zorder=11)
    axC.text(xs[0], ys[0], DOM_MAPPER[name], fontsize=TINY, ha="center", va="center", zorder=12, path_effects=halo)
axC.set_xlabel(XLAB); axC.set_ylabel(YLAB); axC.set_ylim(-0.025, 1.025)

axC.set_title("Model vs. Empirical Data", fontsize=SMALL, x=0.1, ha="left")
panel_letter(axC, "C")
fig.colorbar(ScalarMappable(norm_C, cmap_C), cax=caxC, label=cb_label)

# axLeg.axis("off")
axC.legend(handles=[
    Line2D([], [], marker="s", ls="none", mfc="lightgrey", mec="k", ms=7, label=f"'{COND_SHORT}' $k={K_SHORT}$ fit"),
    Line2D([], [], marker="D", ls="none", mfc="lightgrey", mec="k", ms=5, label=f"'{COND_LONG}' $k=N$ fit"),
    # Line2D([], [], color="grey", lw=2, label="same domain"),
    # Line2D([], [], color="k", lw=1, ls="--", label="model: no difference")
    ],
    loc="best", frameon=False, fontsize=SMALL, handlelength=1.5, labelspacing=1.1)

# axKey.axis("off")
# axKey.text(0, 1, "Domains (colour = " + ("median error diff.)" if METRIC == "diff" else "share short wins)"),
#            fontsize=SMALL, va="top", transform=axKey.transAxes)
# dy = 0.93 / (len(dom) + 1)
# for i, name in enumerate(dom.index):
#     axKey.text(0.02, 0.96 - (i + 1) * dy, f"{i}: {name.replace('_', ' ')} (n={int(dom.n_tasks[name])})",
#                fontsize=TINY, va="top", transform=axKey.transAxes)
fig.savefig(OUT, dpi=600)
print(OUT)
# %%


# %%
