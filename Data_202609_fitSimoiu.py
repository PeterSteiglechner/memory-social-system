#%%
import json
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.optimize import minimize, minimize_scalar
from scipy.special import erf
from scipy.stats import wasserstein_distance, norm

plt.rcParams.update({"font.size": 8})

#%%
# ---------------------------------------------------------------- load
answers = pd.read_csv("wisdom-of-crowds-master/data/original/answers.csv")
tasks = pd.read_csv("wisdom-of-crowds-master/data/original/tasks.csv")
domains = pd.read_csv("wisdom-of-crowds-master/data/original/domains.csv")
users = pd.read_csv("wisdom-of-crowds-master/data/original/users.csv")

answers = answers.loc[answers.task_id != 10752]  # has no correct answer

answers = answers.merge(tasks[["task_id", "correct_answer"]], on="task_id", how="left")
tasks = tasks.merge(domains[["domain_id", "domain_name", "answer_type", "knowledge_type"]],
                    on="domain_id", how="left")
answers = answers.merge(tasks[["task_id", "domain_name", "answer_type", "knowledge_type"]],
                        on="task_id", how="left")
users = users.rename(columns={"experimental_condition": "cond"})
answers = answers.merge(users[["user_id", "cond"]], on="user_id", how="left")
answers = answers.dropna(subset=["answer"])

df = answers.loc[answers.answer_type == "open-ended"].copy()
df["correct_answer"] = df["correct_answer"].astype(float)
df["answer"] = df["answer"].astype(float)
df["start_time"] = pd.to_datetime(df["start_time"])
df = df.sort_values(["domain_name", "task_id", "cond", "start_time"])


def stdTrimmed(x, trim=0):
    x = np.asarray(x)
    q_low = np.percentile(x, q=trim / 2, method="closest_observation")
    q_hi = np.percentile(x, q=100 - trim / 2, method="closest_observation")
    return x[(x <= q_hi) & (x >= q_low)].std()


def meanTrimmed(x, trim=0):
    x = np.asarray(x)
    q_low = np.percentile(x, q=trim / 2, method="closest_observation")
    q_hi = np.percentile(x, q=100 - trim / 2, method="closest_observation")
    return x[(x <= q_hi) & (x >= q_low)].mean()


#%%
# ---------------------------------------------------------------- clean answers FIRST
factor = 10
n_before = len(df)

ctrl = df.loc[df.cond == "Control"].groupby("task_id")["answer"]
ref = ctrl.quantile([0.025, 0.975]).unstack()
ref.columns = ["ctrlLoPerc", "ctrlHiPerc"]
ref["nCtrl"] = ctrl.size()
ref["ctrlMed"] = ctrl.median()
ref["ctrlIQR"] = ctrl.quantile(0.75) - ctrl.quantile(0.25)
df = df.merge(ref.reset_index(), on="task_id", how="left")

c = df.correct_answer
reach = pd.concat([(df.ctrlHiPerc - c).abs(), (df.ctrlLoPerc - c).abs()], axis=1).max(axis=1)
floor = pd.concat([0.05 * c.abs(), df.ctrlIQR], axis=1).max(axis=1)
scale = pd.concat([reach, floor], axis=1).max(axis=1)

few = df.nCtrl.fillna(0) < 10
poolSd = df.groupby("task_id")["answer"].transform("std")
scale = scale.where(~few, pd.concat([scale, poolSd], axis=1).max(axis=1))

df["dist"] = (df.answer - c).abs()
df["isOutlier"] = df.dist >= factor * scale

print(df.groupby("task_id").isOutlier.mean().sort_values(ascending=False).head(10))
outliers = df[df.isOutlier]
df = df[~df.isOutlier].copy()
print(f"fraction of outliers (> {factor}x control reach): {len(outliers)/n_before:.3f}")

#%%
# ---------------------------------------------------------------- stats on CLEANED data
stds = (df.loc[df.cond == "Control"].groupby("task_id")["answer"]
        .agg(stdTrimmed, trim=0).rename("std_Control").reset_index())
stds.loc[stds.std_Control <= 0, "std_Control"] = np.nan      # avoid division by zero
df = df.merge(stds, on="task_id", how="left")


def get_median(x, trim=0):
    v = json.loads(x)
    if v == "Not enough data":
        return np.nan
    v = np.array([float(a) for a in v])
    return np.median(v) if trim == 0 else meanTrimmed(v, trim)


df["xn"] = np.nan
m = df.cond == "Most recent"
df.loc[m, "xn"] = df.loc[m, "cues"].apply(get_median)
m = df.cond == "Most confident"
df.loc[m, "xn"] = df.loc[m, "cues"].apply(get_median)
m = df.cond == "Consensus"
df.loc[m, "xn"] = pd.to_numeric(df.loc[m, "cues"], errors="coerce")   # any "not enough data" string -> NaN

medianCrowdAnswers = (df.groupby(["task_id", "cond"])["answer"].median()
                      .rename("medianCrowdAnswer").reset_index())
df = df.merge(medianCrowdAnswers.loc[medianCrowdAnswers.cond == "Control"]
              .rename(columns={"medianCrowdAnswer": "controlCrowdAnswer"}).drop(columns="cond"),
              on="task_id", how="left")
df = df.merge(medianCrowdAnswers, on=["task_id", "cond"], how="left")


def get_chain(task, cond):
    return (df.loc[(df.task_id == task) & (df.cond == cond)]
            [["start_time", "answer", "xn", "correct_answer", "std_Control", "medianCrowdAnswer"]]
            .sort_values("start_time").reset_index(drop=True))


#%%
# ---------------------------------------------------------------- errors
df["diff_rel"] = (df["answer"] - df["correct_answer"]) / df["std_Control"]
df["dev_rel"] = (df["answer"] - df["correct_answer"]).abs() / df["std_Control"]
df["signaldev_rel"] = (df["xn"] - df["correct_answer"]).abs() / df["std_Control"]

keys = ["domain_name", "task_id", "cond"]
# indErr = df.groupby(keys)["dev_rel"].mean().rename("ind_error").reset_index()
# finErr = df.groupby(keys)["signaldev_rel"].last().rename("final_error").reset_index()
ind_err = df.groupby(keys)["dev_rel"].median().rename("relative_error_ind").reset_index()
crowd_err = df.groupby(keys)["signaldev_rel"].last().rename("relative_error_crowd").reset_index()
woc_err = df.groupby(keys)["diff_rel"].median().abs().rename("relative_error_woc").reset_index()

errors = (ind_err.merge(crowd_err, how="left", on=keys)
          .merge(woc_err, how="left", on=keys))

err = "relative_error_woc"
best = (errors.pivot_table(index="task_id", columns="cond", values=err)[["Consensus", "Most recent"]]
        .idxmin(axis="columns").rename("bestCondition"))
errors = errors.join(best, on="task_id")
print(err, best.value_counts())

metrics = ["relative_error_ind", "relative_error_woc", "relative_error_crowd"]
errs = errors.groupby(keys)[metrics].mean().reset_index()
sub = errs.loc[errs.cond.isin(["Consensus", "Most recent"])]
assert sub.groupby(keys).size().eq(1).all()

pt = sub.pivot_table(index=["domain_name", "task_id"], columns="cond", values=metrics, aggfunc="first")
diff = pd.DataFrame({mt: pt[mt]["Most recent"] - pt[mt]["Consensus"] for mt in metrics})
win = (diff < 0).astype(float).where(diff.notna())      # NaN stays NaN
summary = win.groupby("domain_name").sum()
summary["n_tasks"] = diff["relative_error_crowd"].notna().groupby("domain_name").sum()
print(summary.to_latex().replace("_", " "))

print(errors.groupby("cond").relative_error_woc.agg(["mean", "std"]))

#%%
# percentile rank of the crowd answer among control individuals
for tid in df.task_id.unique():
    truth = df.loc[df.task_id == tid, "correct_answer"].iloc[0]
    ctrl_dev = np.abs(get_chain(tid, "Control")["answer"] - truth).values
    for cond in ["Control", "Most recent", "Consensus", "Most confident"]:
        chain = get_chain(tid, cond)
        if chain.empty:
            continue
        agg_dev = abs(chain["medianCrowdAnswer"].iloc[0] - truth)
        errors.loc[(errors.task_id == tid) & (errors.cond == cond), "percentileRank"] = \
            np.mean(agg_dev < ctrl_dev) * 100
print(errors.groupby("cond").percentileRank.agg(["mean", "std"]))

#%%
# ---------------------------------------------------------------- FIT CI model
# r = m with prob c, else alpha*m + (1-alpha)*p ; p = private belief (control answers)
def get_private_givenAlpha(m, r, alpha):
    return (r - alpha * m) / (1.0 - alpha)


def wass_for_alpha(alpha, m, r, control):
    return wasserstein_distance(control, get_private_givenAlpha(m, r, alpha))


def trim_mask(s, zmax=5):
    sd = stdTrimmed(s, trim=0.)
    if np.isnan(sd) or sd == 0:
        return pd.Series(True, index=s.index)
    return ((s - meanTrimmed(s, trim=0)) / sd).abs() <= zmax


ALPHA_MAX = 0.98


def fit_alpha(m, r, control, grid_size=100, alpha_max=ALPHA_MAX):
    m, r = np.asarray(m, float), np.asarray(r, float)
    if len(m) < 10 or len(control) < 10:
        return np.nan, np.nan, None, None
    grid = np.linspace(0, alpha_max, grid_size)
    dists = np.array([wass_for_alpha(a, m, r, control) for a in grid])
    i = dists.argmin()
    best, best_d = grid[i], dists[i]
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, grid_size - 1)]
    res = minimize_scalar(wass_for_alpha, bounds=(lo, hi), args=(m, r, control), method="bounded")
    if res.fun < best_d:
        best, best_d = res.x, res.fun
    return best, best_d, grid, dists


def estimate_c_alpha(xn, yn, control, grid_size=100):
    is_copy = np.isclose(xn, yn)
    c = is_copy.mean()
    nc = ~is_copy
    alpha, w, _, _ = fit_alpha(xn[nc], yn[nc], control, grid_size)
    return c, alpha, w


def safe_pct(x, q=(2.5, 97.5)):
    return np.percentile(x, q) if len(x) >= 20 else (np.nan, np.nan)


#%%
if __name__=='__main__':
    N_BOOT, MIN_N = 100, 20
    rng = np.random.default_rng(0)

    fits = []
    for tid in df.task_id.unique():
        if tid in df.task_id.unique()[::10]:
            print(tid)
        ctrl_raw = get_chain(task=tid, cond="Control")["answer"]
        control = ctrl_raw[trim_mask(ctrl_raw)].to_numpy(float)

        for cond in ["Most recent", "Consensus"]:
            chain = get_chain(task=tid, cond=cond).dropna(subset=["xn"])
            chain = chain[trim_mask(chain["answer"])]
            xn = chain["xn"].to_numpy(float)
            yn = chain["answer"].to_numpy(float)
            if len(xn) == 0 or len(control) == 0:
                continue

            is_copy = np.isclose(xn, yn)
            n_noncopy = int((~is_copy).sum())
            c = is_copy.mean()

            c_b = [is_copy[rng.integers(0, len(xn), len(xn))].mean() for _ in range(N_BOOT)]
            c_lo, c_hi = np.percentile(c_b, [2.5, 97.5])

            if n_noncopy >= MIN_N:
                _, alpha, w_min = estimate_c_alpha(xn, yn, control)
                nc = ~is_copy
                w_null = wass_for_alpha(0.0, xn[nc], yn[nc], control)
                a_b = []
                for _ in range(N_BOOT):
                    i = rng.integers(0, len(xn), len(xn))
                    j = rng.integers(0, len(control), len(control))
                    if (~np.isclose(xn[i], yn[i])).sum() < MIN_N:
                        continue
                    a_b.append(estimate_c_alpha(xn[i], yn[i], control[j], grid_size=40)[1])
                a_lo, a_hi = safe_pct(a_b)
            else:
                alpha = w_min = w_null = a_lo = a_hi = np.nan

            fits.append(dict(
                task_id=tid, cond=cond,
                n=len(chain), n_noncopy=n_noncopy, n_control=len(control),
                c=c, c_lo=c_lo, c_hi=c_hi,
                alpha=alpha, alpha_lo=a_lo, alpha_hi=a_hi,
                at_boundary=(alpha < 0.005) or (alpha > ALPHA_MAX - 0.005),
                wasserstein_min=w_min, wasserstein_null=w_null,
            ))

    fits_df = pd.DataFrame(fits)

    df2 = df.merge(fits_df, how="left", on=["task_id", "cond"])
    df3 = df2.merge(errors, how="left", on=["task_id", "cond", "domain_name"])
    # one row per (task, cond): domain averages are then per task, not per answer
    df3_task = df3.drop_duplicates(["task_id", "cond"])

    ci_cols = ["c", "c_lo", "c_hi", "alpha", "alpha_lo", "alpha_hi"]
    print(df3_task.loc[df3_task.cond.isin(["Most recent", "Consensus"])]
        .groupby(["domain_name", "cond"])[ci_cols].mean().round(2).reset_index()
        .sort_values(["cond", "domain_name"]).to_latex(float_format="%.2f").replace("_", " "))

    df3_task.to_csv("processed_data/simoiu_fitsCI.csv", index=False)


    fitsKontalexi = (pd.read_table("kontalexiFits.md", sep="|", header=0, index_col=1, skipinitialspace=True)
                    .dropna(axis=1, how="all").iloc[1:])
    fitsKontalexi.index = fitsKontalexi.index.str.strip()
    myfit = df3_task.loc[df3_task.cond == "Consensus"].groupby("domain_name")[["c"]].mean().round(2)
    fitsKontalexi = pd.DataFrame(fitsKontalexi).join(myfit)
    fitsKontalexi.corr()

#%%
# ---------------------------------------------------------------- FIT MH model
D_MODE = "fixed"      # "free" | "control" | "fixed"
R_MODE = "fixed"      # "free" | "fixed"
D_FIXED = 3.0
R_FIXED = 0.4
USE_CTRL_LL = True
STANDARDIZE = True
E_MIN, R_MIN, EPS = 1e-3, 1e-3, 1e-9


def get_truth(tid):
    return float(df.loc[df.task_id == tid, "correct_answer"].iloc[0])


def mh_p_adjust(signal, T, G, E, D):
    z = (signal - T) / (D * E * np.sqrt(2))
    return G + (1.0 - G) * erf(z) ** 2


def mh_sigma(D, E, R):
    return R * D * E


def unpack(theta, D_mode, R_mode, sd_ctrl):
    G, E = theta[0], theta[1]
    R = theta[2] if R_mode == "free" else R_FIXED
    if D_mode == "free":
        D = np.exp(theta[3 if R_mode == "free" else 2])
    else:
        D = sd_ctrl / E if D_mode == "control" else D_FIXED
    return G, E, R, D


def mh_negll(theta, x, y, is_copy, T, control, D_mode, R_mode, sd_ctrl):
    G, E, R, D = unpack(theta, D_mode, R_mode, sd_ctrl)
    sigma = mh_sigma(D, E, R)
    pa = np.clip(mh_p_adjust(x, T, G, E, D), EPS, 1 - EPS)
    ll = np.log(1.0 - pa[is_copy]).sum()
    nc = ~is_copy
    mu = T + E * (x[nc] - T)
    ll += (np.log(pa[nc]) + norm.logpdf(y[nc], mu, sigma)).sum()
    if D_mode == "free" and USE_CTRL_LL:
        ll += norm.logpdf(control, T, D * E).sum()
    return -ll


def fit_mh(x, y, T, control, D_mode="fixed", R_mode="fixed", starts=None):
    x, y = np.asarray(x, float), np.asarray(y, float)
    is_copy = np.isclose(x, y)
    nan = (np.nan,) * 5 + (None,)
    if len(x) < 10 or (~is_copy).sum() < 5:
        return nan
    sd_ctrl = np.std(control)
    if not np.isfinite(sd_ctrl) or sd_ctrl <= 0:
        return nan

    bounds = [(0.0, 1.0), (E_MIN, 1.0)]
    if R_mode == "free":
        bounds.append((R_MIN, 1))
    if D_mode == "free":
        bounds.append((np.log(0.05 * sd_ctrl), np.log(100 * sd_ctrl)))
    if starts is None:
        Rs = (0.3, 0.8) if R_mode == "free" else (None,)
        Ds = (1.0, 3.0) if D_mode == "free" else (None,)
        starts = []
        for G in (0.1, 0.5, 0.9):
            for E in (0.1, 0.5, 0.9):
                for R in Rs:
                    for D in Ds:
                        s = [G, E]
                        if R is not None: s.append(R)
                        if D is not None: s.append(np.log(D * sd_ctrl))
                        starts.append(tuple(s))

    best = None
    for s in starts:
        r = minimize(mh_negll, s, args=(x, y, is_copy, T, control, D_mode, R_mode, sd_ctrl),
                     method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    G, E, R, D = unpack(best.x, D_mode, R_mode, sd_ctrl)
    return G, E, R, D, -best.fun, best.x


def ppc_wass(x, y, T, G, E, R, D, rng, n_rep=20):
    sigma = mh_sigma(D, E, R)
    out = []
    for _ in range(n_rep):
        adj = rng.random(len(x)) < mh_p_adjust(x, T, G, E, D)
        y_sim = np.where(adj, T + E * (x - T) + rng.normal(0, sigma, len(x)), x)
        out.append(wasserstein_distance(y, y_sim))
    return float(np.mean(out))


#%%
if __name__=='__main__':
    N_BOOT, MIN_N = 100, 20
    rng = np.random.default_rng(0)

    mh_fits = []
    task_ids = df.task_id.unique()
    for ti, tid in enumerate(task_ids):
        if ti % 10 == 0:
            print(f"run task {tid} ({ti / len(task_ids) * 100:.1f}%)")
        T_raw = get_truth(tid)
        ctrl_raw = get_chain(task=tid, cond="Control")["answer"]
        control_raw = ctrl_raw[trim_mask(ctrl_raw)].to_numpy(float)
        scale = np.std(control_raw) if STANDARDIZE else 1.0
        if not np.isfinite(scale) or scale <= 0:
            scale = 1.0
        T = 0.0 if STANDARDIZE else T_raw
        shift = T_raw if STANDARDIZE else 0.0
        control = (control_raw - shift) / scale

        for cond in ["Most recent", "Consensus"]:
            chain = get_chain(task=tid, cond=cond).dropna(subset=["xn"])
            chain = chain[trim_mask(chain["answer"])]
            xn = (chain["xn"].to_numpy(float) - shift) / scale
            yn = (chain["answer"].to_numpy(float) - shift) / scale
            if len(xn) == 0 or len(control) == 0:
                continue

            is_copy = np.isclose(xn, yn)
            n_noncopy = int((~is_copy).sum())
            c_emp = is_copy.mean()

            nanrow = dict.fromkeys(["G", "E", "R", "D", "ll", "c_model", "wass_ppc",
                                    "G_lo", "G_hi", "E_lo", "E_hi", "R_lo", "R_hi", "D_lo", "D_hi"], np.nan)
            row = nanrow
            if n_noncopy >= MIN_N:
                G, E, R, D, ll, th = fit_mh(xn, yn, T, control, D_mode=D_MODE, R_mode=R_MODE)
                if np.isfinite(G):
                    row = dict(G=G, E=E, R=R, D=D, ll=ll,
                            c_model=float(np.mean(1 - mh_p_adjust(xn, T, G, E, D))),
                            wass_ppc=ppc_wass(xn, yn, T, G, E, R, D, rng))
                    b = []
                    for _ in range(N_BOOT):
                        i = rng.integers(0, len(xn), len(xn))
                        j = rng.integers(0, len(control), len(control))
                        if (~np.isclose(xn[i], yn[i])).sum() < MIN_N:
                            continue
                        out = fit_mh(xn[i], yn[i], T, control[j], D_mode=D_MODE, R_mode=R_MODE,
                                    starts=[tuple(th)])
                        if np.isfinite(out[0]):
                            b.append(out[:4])
                    b = np.array(b) if len(b) else np.empty((0, 4))
                    for k, name in enumerate(["G", "E", "R", "D"]):
                        lo, hi = safe_pct(b[:, k]) if len(b) else (np.nan, np.nan)
                        row[f"{name}_lo"], row[f"{name}_hi"] = lo, hi
                    row = {**nanrow, **row}

            g, e, r_, d = row["G"], row["E"], row["R"], row["D"]
            mh_fits.append(dict(
                task_id=tid, cond=cond, T=T_raw, d_mode=D_MODE, r_mode=R_MODE, standardized=STANDARDIZE,
                n=len(chain), n_noncopy=n_noncopy, n_control=len(control), c_emp=c_emp,
                c_model=row["c_model"],
                G=g, G_lo=row["G_lo"], G_hi=row["G_hi"],
                E=e, E_lo=row["E_lo"], E_hi=row["E_hi"],
                R=r_, R_lo=row["R_lo"], R_hi=row["R_hi"],
                D=d, D_lo=row["D_lo"], D_hi=row["D_hi"],
                sigma=mh_sigma(d, e, r_),
                at_boundary=bool(np.isfinite(e) and (
                    e < E_MIN + .005 or e > .995 or r_ < R_MIN + .005 or r_ > .995 or g < .005 or g > .995)),
                loglik=row["ll"], wasserstein_ppc=row["wass_ppc"],
            ))

    mh_fits_df = pd.DataFrame(mh_fits)

    df2MH = df.merge(mh_fits_df, how="left", on=["task_id", "cond"])
    df3MH = df2MH.merge(errors, how="left", on=["task_id", "cond", "domain_name"])
    df3MH_task = df3MH.drop_duplicates(["task_id", "cond"])

    cols = [f"{k}{s}" for k in ["G", "E", "D", "R"] for s in ["", "_lo", "_hi"]]
    print(df3MH_task.loc[df3MH_task.cond.isin(["Most recent", "Consensus"])]
        .groupby(["domain_name", "cond"])[cols].mean().round(2).reset_index()
        .sort_values(["cond", "domain_name"]).to_latex(float_format="%.2f").replace("_", " "))

    df3MH_task.to_csv(f"processed_data/simoiu_fitsMH_D{D_MODE}_R{R_MODE}.csv", index=False)

    domainMapper = tasks.drop_duplicates("task_id").set_index("task_id")["domain_name"]
    mh_fits_df["domain"] = mh_fits_df["task_id"].map(domainMapper)
    mh_fits_df.groupby(["cond", "domain"])["E"].describe()

#%%
# ---------------------------------------------------------------- summary stats
ci_fits = pd.read_csv("processed_data/simoiu_fitsCI.csv")
mh_fits = pd.read_csv(f"processed_data/simoiu_fitsMH_D{D_MODE}_R{R_MODE}.csv")


def cross_cond_corr(d, p):
    return d.pivot_table(index="task_id", columns="cond", values=p, aggfunc="first").dropna().corr().iloc[0, 1]


print(f"corr across tasks (Consensus vs Most recent): "
      f"c = {cross_cond_corr(ci_fits, 'c'):.2f}; alpha = {cross_cond_corr(ci_fits, 'alpha'):.2f}")
print(f"corr across tasks (Consensus vs Most recent): "
      f"E = {cross_cond_corr(mh_fits, 'E'):.2f}; G = {cross_cond_corr(mh_fits, 'G'):.2f}")

print(ci_fits.groupby("cond")[["c", "alpha"]].agg(["mean", "std"]).dropna().to_latex(float_format="%.2f"))
print(mh_fits.groupby("cond")[["G", "E"]].agg(["mean", "std"]).dropna().to_latex(float_format="%.2f"))
# %%
