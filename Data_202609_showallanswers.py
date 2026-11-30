#%%
# 
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from tqdm.auto import tqdm
from Sim_202609_models_main import *
from Data_202609_fitSimoiu import *

#%%
MRwinshares = {} 
for dom in df.domain_name.unique()[:]:
    MRwinshares[dom] = 0
    tids = df.loc[df.domain_name==dom].task_id.unique()      # should be 400
    fig, axs = plt.subplots(5,4, figsize=(8,6), sharex=False, sharey=False)
    for tid, ax in zip(tids, axs.flatten()):
        prompt = tasks.loc[tasks.task_id==tid, "prompt"].values[0]
        dom = tasks.loc[tasks.task_id==tid, "domain_name"].values[0]
        resp = df.loc[(df.cond=="Control") & (df.task_id==tid), "answer"]
        bins = (
            np.logspace(np.log10(max(resp.min(), 0.1)),np.log10(resp.max()),base=10, num=41) if "population" in prompt  or 'country_size' in dom or "energy" in dom or "retweet" in dom else
            31
            )     
        resp.plot.hist(bins=bins, ax=ax, alpha=0.2, color="blue")
        respk3 = df.loc[(df.cond=="Most recent") & (df.task_id==tid), "answer"]
        respk3.plot.hist(bins=bins, ax=ax, alpha=0.2, color="red")
        respkN = df.loc[(df.cond=="Consensus") & (df.task_id==tid), "answer"]
        respkN.plot.hist(bins=bins, ax=ax, alpha=0.2, color="green")
        xnMR = df.loc[(df.cond=="Most recent") & (df.task_id==tid), "xn"].iloc[-1]
        ax.axvline(xnMR, color="red", alpha=0.7, ls="-")
        xnCons = df.loc[(df.cond=="Consensus") & (df.task_id==tid), "xn"].iloc[-1]
        ax.axvline(xnCons, color="green", alpha=0.7, ls="-.")
        MedControl = df.loc[(df.cond=="Control") & (df.task_id==tid), "answer"].median()
        ax.axvline(MedControl, color="blue", alpha=0.7, ls="-")
        T = df.loc[(df.cond=="Control") & (df.task_id==tid), "correct_answer"].iloc[0]
        ax.axvline(T, color="k", alpha=0.7, ls=":")
        order = np.argsort([abs(MedControl-T), abs(xnCons-T), abs(xnMR-T)])
        conds = np.array(["Control", "Consensus", "Most recent"])[order]
        colors = np.array(["blue", "green", "red"])[order]
        if abs(xnMR-T) < abs(xnCons-T): MRwinshares[dom] += 1
        for nn, (col,cond) in enumerate(zip(colors, conds)):
            ax.text(0.05,0.9-nn * 0.15, cond, color=col, va="top", transform=ax.transAxes, fontsize=6)

        if "population" in prompt or 'country_size' in dom or "energy" in dom or "retweet" in dom: 
            ax.set_xscale("log")
            ax.text(0,0,"log", color="k", transform=ax.transAxes, fontsize=7, ha="left", va="bottom")
        ax.set_title(str(tid), y=0.8, va="top", fontsize=6)

    for ax in axs.flat: 
        # ax.set_xticks([])
        # ax.set_xticklabels([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
    fig.suptitle(f'{dom}, MR vs Cons win share: {MRwinshares[dom]/len(tids):.1f}')
    fig.tight_layout(h_pad=0.1, w_pad=0.03)
    plt.savefig(f"figs/simoiu_answers_{dom}.png",dpi=600, )#bbox_inches="tight")





# %%
