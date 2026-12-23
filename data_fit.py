"""Empirical errors + Copy&Integrate fit.  Also provides prepare_task/fit_all for data_fit_mh.py."""
#%%
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import wasserstein_distance
from utils import (ANSWERS_CSV, CONDS, FITS_CSV, K_SHORT, PROC_DIR, DOM_MAPPER, all_errors, crowd_estimate, robust_sigma)

Z_MAX = 10                # drop answers/signals > Z_MAX robust control-SDs from the control median
COPY_TOL = 1e-3           # |y - x| <= COPY_TOL * s0 -> copy
COPY_RULE = "median"      # "median" (as in the manuscript) | "any_cue" (also copying the low/high cue counts)
MIN_CONTROL, MIN_CHAIN, MIN_NONCOPY = 20, 100, 20
ALPHA_MAX, N_BOOT, SEED = 0.98, 1000, 0

#%%


def load_answers():
    df = pd.read_csv(ANSWERS_CSV, parse_dates=["start_time"])
    groups = {k: g.sort_values("start_time", kind="stable") for k, g in df.groupby(["task_id", "cond"])}
    domain = df.drop_duplicates("task_id").set_index("task_id")["domain_name"]
    return df, groups, domain


def safe_pct(a, q=(2.5, 97.5)):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return tuple(np.percentile(a, q)) if len(a) >= 20 else (np.nan, np.nan)


# ------------------------------------------------------------------ empirical errors
def history_k(cond, n):
    return {"Control": 0, "Most recent": K_SHORT, "Consensus": n}[cond]


def empirical_errors(groups, domain):
    rows = []
    for (tid, cond), g in groups.items():
        if cond not in ("Control",) + CONDS or (tid, "Control") not in groups:  
            continue
        ctrl = groups[(tid, "Control")]["answer_clean"].dropna().to_numpy(float)
        sigma = robust_sigma(ctrl)
        y = g["answer_clean"].dropna().to_numpy(float)                            # chronological
        if len(y) == 0 or not np.isfinite(sigma):
            continue
        T = float(g["correct_answer_clean"].iloc[0])
        k = history_k(cond, len(y))
        errors = {key: float(v) for key, v in all_errors(y, k, T, sigma).items()}
        rank = 100 * np.mean(np.abs(crowd_estimate(y, k) - T) < np.abs(ctrl - T))   # FIX: uses x_{N+1}
        rows.append(dict(domain_name=domain[tid], task_id=tid, cond=cond, n=len(y),
                         crowd_percentile_rank=rank, **errors))
    return pd.DataFrame(rows)


def short_vs_long_table(errors):
    """number of tasks per domain in which short history (Most recent) beats long history (Consensus)"""
    metrics = ["relative_error_ind", "relative_error_woc", "relative_error_crowd"]
    sub = errors[errors.cond.isin(CONDS)]
    pt = sub.pivot_table(index=["domain_name", "task_id"], columns="cond", values=metrics, aggfunc="first")
    diff = pd.DataFrame({m: pt[m]["Most recent"] - pt[m]["Consensus"] for m in metrics})
    win = (diff < 0).astype(float).where(diff.notna())
    out = win.groupby("domain_name").sum()
    out["n_tasks"] = diff["relative_error_crowd"].notna().groupby("domain_name").sum()
    return out


def focus_table(errors, tasks):
    for t in tasks:   # generate the manuscript table from the data instead of typing it
        print(errors.loc[errors.task_id == t, ["cond", "relative_error_ind", "relative_error_crowd"]]
              .to_latex(index=False, float_format="%.2f"))


def domain_table(fits, cols):
    fits["domain_short"] = fits.domain_name.replace(DOM_MAPPER)
    t = (fits[fits.cond.isin(CONDS)].groupby(["domain_short", "domain_name", "cond"])[cols].mean().round(2)
         .reset_index().sort_values(["cond", "domain_short", "domain_name"]))
    return t.to_latex(float_format="%.2f", index=False).replace("_", " ")

def domain_table_tight(fits, cols):
    fits["domain_short"] = fits.domain_name.replace(DOM_MAPPER)
    t = (fits[fits.cond.isin(CONDS)].groupby(["domain_short", "domain_name", "cond"])[cols].mean().round(2)
         .reset_index().sort_values(["cond", "domain_short", "domain_name"]))
    t["c_tex"] = t.apply(lambda r: fr"${r.c:.1f} \ [{r.c_lo:.1f},{r.c_hi:.1f}]$", axis=1)
    t["a_tex"] = t.apply(lambda r: fr"${r.alpha:.1f} \ [{r.alpha_lo:.1f},{r.alpha_hi:.1f}]$", axis=1)
    t = t.melt(id_vars =["domain_short", "domain_name", "cond"], value_name="val", value_vars=["c_tex", "a_tex"])
    t["cond_par"] = t["cond"]+"_"+t["variable"] 
    t = t.pivot_table(index="domain_name" , columns="cond_par", values="val", aggfunc="first").reset_index()
    t["domain"] = t["domain_name"].replace(DOM_MAPPER)
    t = t[["domain"]+[f"{c}_{p}_tex"  for c in CONDS for p in ['c', 'a']]]
    return t.to_latex(float_format="%.1f", index=False).replace("_", " ")



# ------------------------------------------------------------------ one (task, condition)
def prepare_task(groups, domain, tid, cond, z_max=Z_MAX, copy_tol=COPY_TOL, copy_rule=COPY_RULE, center="truth"):
    gc, gx = groups.get((tid, "Control")), groups.get((tid, cond))
    if gc is None or gx is None:
        return None
    truth = float(gx["correct_answer_clean"].iloc[0])
    ctrl_all = gc["answer_clean"].dropna().to_numpy(float)
    if len(ctrl_all) < MIN_CONTROL:
        return None
    med0 = np.median(ctrl_all)
    s0 = robust_sigma(ctrl_all)  
    if not np.isfinite(s0):
        return None
    ctrl = ctrl_all[np.abs(ctrl_all - med0) <= z_max * s0]
    removed = np.sum(np.abs(ctrl_all - med0) > z_max * s0)#/  len(ctrl_all)

    ch = gx[["answer_clean", "xn", "cue_min", "cue_max"]].dropna(subset=["answer_clean", "xn"])
    x_all = ch["xn"].to_numpy(float)
    y_all = ch["answer_clean"].to_numpy(float)
    keep = (np.abs(x_all - med0) <= z_max * s0) & (np.abs(y_all - med0) <= z_max * s0)
    x, y = x_all[keep], y_all[keep]
    if len(x) < MIN_CHAIN or len(ctrl) < MIN_CONTROL:
        return None

    tol = copy_tol * s0
    cmin, cmax = ch["cue_min"].to_numpy(float)[keep], ch["cue_max"].to_numpy(float)[keep]
    copy_med = np.abs(x - y) <= tol
    copy_other = ~copy_med & ((np.abs(cmin - y) <= tol) | (np.abs(cmax - y) <= tol))   # copied low/high cue
    return dict(
        task_id=tid,
        cond=cond,
        domain=domain[tid],
        outliers_removed = removed,
        x=x,
        y=y,
        x_all=x_all,
        y_all=y_all,
        ctrl=ctrl,
        s0=s0,
        is_copy=(copy_med | copy_other) if copy_rule == "any_cue" else copy_med,  # ONLY copy_rule="median"
        copy_med=copy_med,            # NEW: rule-independent flags for the audit
        copy_other=copy_other,        # NEW
        share_copy_other=copy_other.mean(),
            T=truth if center == "truth" else med0,  # ONLY center="truth"
        truth=truth,
        bias=(med0 - truth) / s0,
        n_raw=len(x_all),
        n_kept=len(x),
    )


def prepare_all(groups, domain, **kw):
    PREP = {}
    for tid in sorted({t for t, _ in groups}):
        for cond in CONDS:
            p = prepare_task(groups, domain, tid, cond, **kw)
            if p is not None:
                PREP[(tid, cond)] = p
    return PREP


def task_meta(p):
    return dict(task_id=p["task_id"], cond=p["cond"], n=len(p["x"]), n_noncopy=int((~p["is_copy"]).sum()),
                n_control=len(p["ctrl"]), T=p["T"], control_bias=p["bias"],
                frac_dropped=1 - p["n_kept"] / p["n_raw"], share_copy_other=p["share_copy_other"])


def copy_audit(PREP):
    """Copy rates from exactly the flags used in the fit (same tolerance, rows, Z_MAX filter), per condition.
    pooled = every kept answer counts once; task_mean = unweighted mean over tasks (what domain_table averages)."""
    d = pd.DataFrame([dict(task_id=t, cond=c, domain=p["domain"], n=len(p["x"]),
                           n_med=int(p["copy_med"].sum()), n_other=int(p["copy_other"].sum()))
                      for (t, c), p in PREP.items()])
    d["n_any"] = d.n_med + d.n_other
    rows = {}
    for cond, g in d.groupby("cond"):
        rows[cond] = dict(tasks=len(g), answers=g.n.sum(),
                          pooled_median=g.n_med.sum() / g.n.sum(),
                          pooled_other=g.n_other.sum() / g.n.sum(),
                          pooled_any=g.n_any.sum() / g.n.sum(),
                          median_share_of_copies=g.n_med.sum() / max(g.n_any.sum(), 1),
                          taskmean_median=(g.n_med / g.n).mean(),
                          taskmean_other=(g.n_other / g.n).mean())
    print(pd.DataFrame(rows).T.round(3).to_string())
    return 

def fit_all(fit_fn, PREP, rng, n_boot=N_BOOT):
    rows = []
    for i, p in enumerate(PREP.values()):
        if i % 20 == 0:
            print(f"fit {i}/{len(PREP)}")
        rows.append({**task_meta(p), **fit_fn(p, rng, n_boot)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Copy & Integrate
#  r = m (prob c) | alpha*m + (1-alpha)*p.  c = copy share (exact MLE); alpha: the inferred private beliefs
#  (r - alpha*m)/(1-alpha) of the non-copiers must look like the control answers (Wasserstein-1).
def w1_alpha(alpha, u_nc, v_nc, cu):
    return wasserstein_distance(cu, (v_nc - alpha * u_nc) / (1.0 - alpha))


def alpha_hat(u_nc, v_nc, cu, n_grid=100):
    grid = np.linspace(0, ALPHA_MAX, n_grid)
    w = np.array([w1_alpha(a, u_nc, v_nc, cu) for a in grid])
    i = w.argmin()
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, n_grid - 1)]
    r = minimize_scalar(w1_alpha, bounds=(lo, hi), args=(u_nc, v_nc, cu), method="bounded")
    return (r.x, r.fun) if r.fun < w[i] else (grid[i], w[i])


def ppc_ci(u, v, c, alpha, cu, rng, n_rep=20):
    out = []
    for _ in range(n_rep):
        pb = rng.choice(cu, len(u))
        v_sim = np.where(rng.random(len(u)) < c, u, alpha * u + (1 - alpha) * pb)
        out.append(wasserstein_distance(v, v_sim))
    return float(np.mean(out))

#%%


def fit_ci(p, rng=None, n_boot=0, n_grid=100):
    is_copy, T, s0 = p["is_copy"], p["T"], p["s0"]
    u, v, cu = (p["x"] - T) / s0, (p["y"] - T) / s0, (p["ctrl"] - T) / s0
    nc = ~is_copy
    out = dict(c=is_copy.mean(), c_lo=np.nan, c_hi=np.nan, alpha=np.nan, alpha_lo=np.nan, alpha_hi=np.nan,
               at_boundary=False, wasserstein_min=np.nan, wasserstein_null=np.nan, wasserstein_ppc=np.nan)
    if nc.sum() < MIN_NONCOPY:
        return out
    a, w = alpha_hat(u[nc], v[nc], cu, n_grid)
    out.update(alpha=a, wasserstein_min=w, wasserstein_null=w1_alpha(0.0, u[nc], v[nc], cu),
               at_boundary=bool(a < 0.005 or a > ALPHA_MAX - 0.005))
    if rng is not None:
        out["wasserstein_ppc"] = ppc_ci(u, v, out["c"], a, cu, rng)
    if n_boot and rng is not None:
        cb, ab = [], []
        for _ in range(n_boot):
            i, j = rng.integers(0, len(u), len(u)), rng.integers(0, len(cu), len(cu))
            cb.append(is_copy[i].mean())
            nci = ~is_copy[i]
            if nci.sum() >= MIN_NONCOPY:
                ab.append(alpha_hat(u[i][nci], v[i][nci], cu[j], 25)[0])
        out["c_lo"], out["c_hi"] = np.percentile(cb, [0,100])
        out["alpha_lo"], out["alpha_hi"] = safe_pct(ab)
    return out

#%%

if __name__ == "__main__":
    
    print("Domains:", ", ".join([f"{s}: {l.replace("_", " ").replace("log10 ", "")}" for l,s in DOM_MAPPER.items()]))

    df, groups, domain = load_answers()
    errors = empirical_errors(groups, domain)
    errors.to_csv(PROC_DIR / "simoiu_errors.csv", index=False)
    print(errors.groupby("cond")[["relative_error_ind", "relative_error_woc", "relative_error_crowd",
                                  "crowd_percentile_rank"]].agg(["mean", "std"]).round(2))
    print(short_vs_long_table(errors).to_latex(float_format="%.d").replace("_", " "))
    focus_table(errors, [10132, 10130])
    PREP = prepare_all(groups, domain)
    print("outliers removed: ",pd.DataFrame(PREP).T.query("cond=='Most recent'").outliers_removed.sum(), " out of ", df.loc[df.cond=="Control"]["answer_clean"].count().sum())
    copy_audit(PREP)                    
    run= False
    if run:
        ci = fit_all(fit_ci, PREP, np.random.default_rng(SEED))
        fits = ci.merge(errors, on=["task_id", "cond"], how="left")
        fits.to_csv(FITS_CSV["ci"], index=False)
        print("fits at a parameter boundary:", ci.groupby("cond").at_boundary.mean().round(2).to_dict())
    else:
        fits = pd.read_csv(FITS_CSV["ci"])
    print(domain_table_tight(fits, ["c", "c_lo", "c_hi", "alpha", "alpha_lo", "alpha_hi"]))
    print(f"correlation of c across tasks: {fits.pivot_table(index="task_id", columns="cond", values="c").corr().iloc[0,1]:.2f}")
    print(f"correlation of alpha across tasks: {fits.pivot_table(index="task_id", columns="cond", values="alpha").corr().iloc[0,1]:.2f}")
    piv = fits.pivot_table(index="task_id", columns="cond", values=["c", "alpha"], aggfunc="first")
    print("corr across tasks (Consensus vs Most recent): " +
          "; ".join(f"{p} = {piv[p][list(CONDS)].dropna().corr().iloc[0, 1]:.2f}" for p in ("c", "alpha")))
    
    print(errors.loc[errors.task_id.isin([10132, 10130])][["task_id", "cond", "crowd_percentile_rank", "relative_error_ind", "relative_error_crowd"]].to_latex(float_format="%.2f", index=False))
# %%
