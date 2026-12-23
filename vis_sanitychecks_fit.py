"""Sanity checks of the fits.   python vis_sanitychecks_fit.py [ci|mh]
If the recovery plot is off the diagonal, the fit is wrong, not the data."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import model, model_mh
from data_fit import ALPHA_MAX, COPY_TOL, Z_MAX, fit_ci, load_answers, prepare_all, w1_alpha
from data_fit_mh import fit_mh, p_copy
from utils import CONDS, FITS_CSV, FIG_DIR, get_model, robust_sigma

plt.rcParams.update({"font.size": 8})
MODEL, OUT = get_model(), FIG_DIR / "fitdiag"


def audit(PREP):
    d = pd.DataFrame([dict(domain=p["domain"], cond=p["cond"], frac_dropped=1 - p["n_kept"] / p["n_raw"],
                           bias=p["bias"], copy_rate=p["is_copy"].mean(), copies_other_cue=p["share_copy_other"])
                      for p in PREP.values()])
    cols = [("frac_dropped", f"share dropped (> {Z_MAX} control SD)"),
            ("bias", "control median - truth\n(control SDs)"), ("copy_rate", r"copy rate ($x_n$)"),
            ("copies_other_cue", "share copying the low/high cue\n(not counted as copy)")]
    fig, axs = plt.subplots(1, 4, figsize=(24 / 2.54, 11 / 2.54), sharey=True, layout="constrained")
    for ax, (col, ttl) in zip(axs, cols):
        sns.stripplot(data=d, y="domain", x=col, hue="cond", dodge=True, size=2.5, ax=ax)
        ax.set_title(ttl, fontsize=7); ax.set_ylabel(""); ax.grid(alpha=.3)
        if ax is not axs[-1] and ax.get_legend() is not None:
            ax.get_legend().remove()
    axs[1].axvline(0, c="k", lw=.8)
    fig.savefig(OUT / "01_audit.png", dpi=300)


def copy_tolerance(PREP):
    fig, axs = plt.subplots(1, 2, figsize=(14 / 2.54, 5.5 / 2.54), sharey=True, layout="constrained")
    for ax, cond in zip(axs, CONDS):
        d = np.concatenate([np.abs(p["x_all"] - p["y_all"]) / p["s0"] for p in PREP.values() if p["cond"] == cond])
        ax.hist(np.log10(np.maximum(d, 1e-12)), bins=60)
        ax.axvline(np.log10(COPY_TOL), c="r")
        ax.set_title(cond); ax.set_xlabel("log10 |answer - signal| / control SD\n(-12 = exact copy)")
    fig.savefig(OUT / "02_copy_tolerance.png", dpi=300)


def binned(xv, yv, pv, nb=12):
    edges = np.unique(np.quantile(xv, np.linspace(0, 1, nb + 1)))
    b = np.clip(np.digitize(xv, edges[1:-1]), 0, len(edges) - 2)
    rows = [(xv[m].mean(), yv[m].mean(), yv[m].std(ddof=1) / np.sqrt(m.sum()), pv[m].mean())
            for m in (b == k for k in range(len(edges) - 1)) if m.sum() >= 5]
    return np.array(rows, float)


def mh_assumptions(PREP, mh):
    idx = mh.set_index(["task_id", "cond"])
    fig, axs = plt.subplots(2, 2, figsize=(14 / 2.54, 11 / 2.54), layout="constrained")
    for col, cond in enumerate(CONDS):
        A, K, P, U, V, EU = [], [], [], [], [], []
        for (tid, c_), p in PREP.items():
            if c_ != cond or not np.isfinite(idx.loc[(tid, cond), "C"]):
                continue
            r = idx.loc[(tid, cond)]
            u, v, nc = (p["x"] - p["T"]) / p["s0"], (p["y"] - p["T"]) / p["s0"], ~p["is_copy"]
            A.append(np.abs(u)); K.append(p["is_copy"]); P.append(p_copy(u, r["C"]))
            U.append(u[nc]); V.append(v[nc]); EU.append((1 - r["E"]) * u[nc])
        A, K, P, U, V, EU = [np.concatenate(z) for z in (A, K, P, U, V, EU)]
        b = binned(A, K.astype(float), P)
        ax = axs[0, col]
        ax.errorbar(b[:, 0], b[:, 1], b[:, 2], fmt="o", ms=3, label="data")
        ax.plot(b[:, 0], b[:, 3], "r-", label="MH fit")
        ax.set(title=cond, xlabel=r"$|x-T|/s_0$", ylabel="P(copy)"); ax.legend(frameon=False)
        b = binned(U, V, EU)
        ax = axs[1, col]
        ax.errorbar(b[:, 0], b[:, 1], b[:, 2], fmt="o", ms=3, label="data (binned mean)")
        ax.plot(b[:, 0], b[:, 3], "r-", label=r"MH: $(1-E)\,(x-T)$")          # FIX: label
        lim = np.array(ax.get_xlim())
        ax.plot(lim, lim, ":", c="grey"); ax.axhline(0, ls=":", c="grey")
        ax.set(xlabel=r"signal $(x-T)/s_0$", ylabel=r"answer $(y-T)/s_0$ (adjusters)"); ax.legend(frameon=False)
    fig.savefig(OUT / "03_mh_assumptions.png", dpi=300)


def ci_examples(PREP, ci):
    ok = ci[(ci.cond == "Most recent") & ci.alpha.notna()].sort_values("alpha")
    pick = ok.iloc[np.unique(np.round(np.linspace(0, len(ok) - 1, 4)).astype(int))]
    fig, axs = plt.subplots(2, int(len(pick)), figsize=(6.6 * len(pick) / 2.54, 11 / 2.54), layout="constrained", squeeze=False)
    q = np.linspace(0.02, 0.98, 50)
    for k, (_, r) in enumerate(pick.iterrows()):
        p = PREP[(int(r["task_id"]), r["cond"])]
        u, v, cu = (p["x"] - p["T"]) / p["s0"], (p["y"] - p["T"]) / p["s0"], (p["ctrl"] - p["T"]) / p["s0"]
        nc, grid = ~p["is_copy"], np.linspace(0, ALPHA_MAX, 100)
        ax = axs[0 if k<4 else 2, k%4]
        ax.plot(grid, [w1_alpha(a, u[nc], v[nc], cu) for a in grid]); ax.axvline(r["alpha"], c="r")
        if np.isfinite(r["alpha_lo"]):
            ax.axvspan(r["alpha_lo"], r["alpha_hi"], color="r", alpha=.15)
        ax.set(title=f"task {int(r['task_id'])} ({p['domain']})\n" rf"MR-fits $c$={r['c']:.2f}, $\alpha$={r['alpha']:.2f}",
               xlabel=r"$\alpha$", ylabel="Wasserstein-1")
        ax = axs[1 if k<4 else 3, k%4]
        ax.plot(np.quantile(cu, q), np.quantile(v[nc], q), "o", ms=3, label=r"$\alpha=0$ (raw answers)")
        ax.plot(np.quantile(cu, q), np.quantile((v[nc] - r["alpha"] * u[nc]) / (1 - r["alpha"]), q), "o", ms=3,
                label=r"$\hat\alpha$ (inferred $p$)")
        lim = np.array(ax.get_xlim()); ax.plot(lim, lim, "k:", lw=.8)
        ax.set(xlabel="control quantiles", ylabel="non-copier quantiles"); ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "04_ci_examples.png", dpi=300)


def ppc_compare():
    ci, mh = (pd.read_csv(FITS_CSV[m]) for m in ("ci", "mh"))
    m = ci.merge(mh, on=["task_id", "cond"], suffixes=("_ci", "_mh")).dropna(subset=["wasserstein_ppc_ci", "wasserstein_ppc_mh"])
    fig, ax = plt.subplots(figsize=(8 / 2.54, 8 / 2.54), layout="constrained")
    sns.scatterplot(data=m, x="wasserstein_ppc_ci", y="wasserstein_ppc_mh", hue="cond", s=14, ax=ax)
    lim = [0, max(m.wasserstein_ppc_ci.max(), m.wasserstein_ppc_mh.max())]
    ax.plot(lim, lim, "k:", lw=.8)
    ax.set(xlabel="CI: PPC Wasserstein (control SD)", ylabel="MH: PPC Wasserstein (control SD)",
           title=f"MH closer to data in {np.mean(m.wasserstein_ppc_mh < m.wasserstein_ppc_ci):.0%} of fits")
    fig.savefig(OUT / "05_ppc_ci_vs_mh.png", dpi=300)


# ------------------------------------------------------------------ parameter recovery with the simulation functions
K_REC, N_REC, N_TRIALS = 3, 127, 150


def chain_to_xy(y, k):
    return np.array([np.median(y[max(0, i - k):i]) for i in range(1, len(y))]), y[1:]


def synthetic_prepared(x, y, ctrl, T=0.0):
    s0 = robust_sigma(ctrl)
    return dict(x=x, y=y, ctrl=ctrl, T=T, s0=s0, is_copy=np.abs(x - y) <= COPY_TOL * s0)


def recover_ci(rng):
    c, a = rng.uniform(0.05, 0.95), rng.uniform(0.05, 0.9)
    y = model.simulate(K_REC, c, a, rng.normal(0, 1, (1, N_REC)), rng.random((1, N_REC)))[0]
    f = fit_ci(synthetic_prepared(*chain_to_xy(y, K_REC), rng.normal(0, 1, N_REC)))
    return dict(c=c, c_hat=f["c"], alpha=a, alpha_hat=f["alpha"])


def recover_mh(rng, D=3.0):
    C, E, R = rng.uniform(0.05, 0.95), rng.uniform(0.05, 0.95), rng.uniform(0.2, 0.8)
    y = model_mh.simulate_mh(K_REC, np.full((1, N_REC), E), np.full((1, N_REC), C), D, R, 0.0,
                             rng.standard_normal((1, N_REC)), rng.random((1, N_REC)))[0]
    f = fit_mh(synthetic_prepared(*chain_to_xy(y, K_REC), D * (1 - E) * rng.standard_normal(N_REC)))
    return dict(C=C, C_hat=f["C"], E=E, E_hat=f["E"], R=R, R_hat=f["R_hat"])


def recovery(model_name, rng):
    fn, names = ({"ci": (recover_ci, ["c", "alpha"]), "mh": (recover_mh, ["C", "E", "R"])})[model_name]
    rec = pd.DataFrame([fn(rng) for _ in range(N_TRIALS)])
    fig, axs = plt.subplots(1, len(names), figsize=(6 * len(names) / 2.54, 5.5 / 2.54), layout="constrained")
    for ax, nm in zip(np.atleast_1d(axs), names):
        t, h = rec[nm].to_numpy(), rec[f"{nm}_hat"].to_numpy()
        ok = np.isfinite(h)
        ax.scatter(t[ok], h[ok], s=8)
        lim = [min(t.min(), np.nanmin(h)), max(t.max(), np.nanmax(h))]
        ax.plot(lim, lim, "k:", lw=.8)
        name = "$"+(r"\ "[0] if 'alpha' in nm else '')+f"{nm}$"
        stats = fr"$r={np.corrcoef(t[ok], h[ok])[0, 1]:.2f}$"+"\n"+rf"$bias={np.mean(h[ok] - t[ok]):+.2f}$"
        ax.set(title=f"{name}",
               xlabel="true", ylabel="recovered", aspect="equal")
        ax.text(0.95,0.05,stats, va="bottom", ha="right", transform=ax.transAxes)
    fig.tight_layout()
    fig.savefig(OUT / f"06_parameter_recovery_{model_name}.png", dpi=600)


if __name__ == "__main__":
    df, groups, domain = load_answers()
    PREP = prepare_all(groups, domain)
    fits = pd.read_csv(FITS_CSV[MODEL])
    audit(PREP)
    copy_tolerance(PREP)
    ci_examples(PREP, fits) if MODEL == "ci" else mh_assumptions(PREP, fits)
    if all(FITS_CSV[m].exists() for m in FITS_CSV):
        ppc_compare()
    recovery(MODEL, np.random.default_rng(1))