"""Raw Simoiu et al. (2019) data -> processed_data/simoiu_answers_clean.csv"""

# %%
import json
import numpy as np
import pandas as pd
from utils import ANSWERS_CSV, PROC_DIR, RAW_DIR, K_SHORT,DOM_MAPPER, robust_sigma

YEAR_DOMAINS = [
    "car_manufacture_year",
    "book_release_year",
    "construction_years",
    "painting_year",
    "historical_events",
    "movie_year",
]
LOG_DOMAINS = [
    "country_population",
    "energy",
    "retweets",
    "gdp",
] 
LAST_YEAR = 2017  # two-digit answers >= 17 -> 19xx, < 17 -> 20xx
CUE_CONDS = ("Most recent", "Consensus")


def get_bounds(last_year=LAST_YEAR):
    """Plausible range on the CLEANED scale (log10 for LOG_DOMAINS), keyed by ORIGINAL domain name."""
    inf = np.inf
    return {
        "amazon_price": (0, inf),
        "book_release_year": (-500, last_year),
        "calories": (0, inf),
        "car_manufacture_year": (1800, last_year),
        "celeb_age": (18, 100),
        "construction_years": (-500, last_year),
        "country_population": (0, inf),
        "country_size_ratio": (-inf, inf),
        "distance_map": (0, inf),
        "energy": (-inf, inf),
        "gdp": (0, inf),
        "historical_events": (-500, last_year),
        "movie_year": (1850, last_year),
        "object_weight": (0, inf),
        "painting_year": (-500, last_year),
        "prediction_business": (0, 100),
        "prediction_movie_rating": (0, 100),
        "prediction_oscars": (0, 100),
        "prediction_political": (0, 100),
        "retweets": (0, inf),
    }


def to_log10(v):
    v = np.asarray(v, float)
    return np.where(v > 0, np.log10(np.where(v > 0, v, 1.0)), np.nan)


def fix_two_digit_years(y, y_true):
    """'72' -> 1972, '12' -> 2012 (only modern items: true year > 1900). Vectorised; returns (values, changed)."""
    y, y_true = np.asarray(y, float), np.asarray(y_true, float)
    fixed = np.floor(y) + np.where(y >= (LAST_YEAR-2000), 1900.0, 2000.0)
    m = (y >= 10) & (y < 100) & (y_true > 1900)
    return np.where(m, fixed, y), m


def load_raw():
    answers = pd.read_csv(RAW_DIR / "answers.csv")
    tasks = pd.read_csv(RAW_DIR / "tasks.csv")
    domains = pd.read_csv(RAW_DIR / "domains.csv")
    users = pd.read_csv(RAW_DIR / "users.csv").rename(
        columns={"experimental_condition": "cond"}
    )
    tasks = tasks.merge(
        domains[["domain_id", "domain_name", "answer_type", "knowledge_type"]],
        on="domain_id",
        how="left",
        validate="m:1",
    )
    df = answers.merge(
        tasks[
            [
                "task_id",
                "correct_answer",
                "domain_name",
                "answer_type",
                "knowledge_type",
            ]
        ],
        on="task_id",
        how="left",
        validate="m:1",
    ).merge(  
        users[["user_id", "cond"]], on="user_id", how="left", validate="m:1"
    )
    assert len(df) == len(answers)
    df = df[
        (df.task_id != 10752) & (df.answer_type == "open-ended")
    ].copy()  # task 10752 has no correct answer
    df["answer"] = pd.to_numeric(df["answer"], errors="coerce")
    df["correct_answer"] = pd.to_numeric(df["correct_answer"], errors="coerce")
    n_before = len(df)
    df = df.dropna(subset=["answer", "correct_answer"])
    print(
        f"dropped {n_before - len(df)} rows with non-numeric/missing answer; "
        f"{df.duplicated(['user_id', 'task_id']).sum()} duplicated (user, task) pairs"
    )
    df["start_time"] = pd.to_datetime(df["start_time"])
    return df.sort_values(
        ["domain_name", "task_id", "cond", "start_time"], kind="stable"
    ).reset_index(drop=True)


def clean_answers(df):
    y, T = df["answer"].to_numpy(float), df["correct_answer"].to_numpy(float)
    is_year = df["domain_name"].isin(YEAR_DOMAINS).to_numpy()
    is_log = df["domain_name"].isin(LOG_DOMAINS).to_numpy()
    fixed, changed = fix_two_digit_years(y, T)
    df["year_fixed"] = changed & is_year
    y = np.where(is_year, fixed, y)
    df["answer_clean"] = np.where(is_log, to_log10(y), y)
    df["correct_answer_clean"] = np.where(is_log, to_log10(T), T)
    assert np.isfinite(df["correct_answer_clean"]).all()
    print(
        "two-digit years corrected:\n",
        df.loc[df.year_fixed & df.cond.isin(["Control", "Most recent", "Consensus"]), ["cond", "domain_name"]].groupby("domain_name").value_counts().to_string(),
    )
    print(
        "two-digit years corrected: \n",
        df.loc[df.year_fixed & df.cond.isin(["Control", "Most recent", "Consensus"]), "cond"].value_counts().sum(),
        ' of total ', 
        df.loc[is_year & df.cond.isin(["Control", "Most recent", "Consensus"]), "cond"].value_counts().sum()
    )
    df.loc[
        df.year_fixed,
        [
            "user_id",
            "task_id",
            "domain_name",
            "cond",
            "answer",
            "answer_clean",
            "correct_answer",
        ],
    ].to_csv(
        PROC_DIR / "year_fixes.csv", index=False
    )  # check by hand
    return df


def parse_cues(s):
    """cue string -> list of floats; 'Not enough data' / malformed -> []"""
    if not isinstance(s, str):
        return []
    try:
        v = json.loads(s)
    except json.JSONDecodeError:
        return []
    out = []
    for e in (v if isinstance(v, list) else [v]):
        try:
            if np.isfinite(float(e)):
                out.append(float(e))
        except (TypeError, ValueError):
            pass
    return out


def cue_stats(cues, domain, y_true):
    """Signal = median of the cues (Most recent: 3 cues; Consensus: 1 cue). FIX: median BEFORE log, so a
    non-positive cue no longer gets dropped (which turned the median of 3 into the mean of 2).
    """
    cues = parse_cues(cues)
    if domain in YEAR_DOMAINS and cues:
        cues = list(fix_two_digit_years(cues, y_true)[0])
    if not cues:
        return dict(xn=np.nan, cue_min=np.nan, cue_max=np.nan, n_cues=0)
    f = (lambda v: float(to_log10(v))) if domain in LOG_DOMAINS else float
    return dict(
        xn=f(np.median(cues)),
        cue_min=f(min(cues)),
        cue_max=f(max(cues)),
        n_cues=len(cues),
    )


def add_cues(df):
    has = df["cond"].isin(CUE_CONDS)
    stats = df.loc[has].apply(
        lambda r: pd.Series(
            cue_stats(r["cues"], r["domain_name"], r["correct_answer"])
        ),
        axis=1,
    )
    df = df.join(stats)
    df["n_cues"] = df["n_cues"].fillna(0).astype(int)
    return df


def apply_bounds(df):
    bounds = get_bounds(LAST_YEAR)
    print(
        f"last year in data: {LAST_YEAR}; domains without bounds: {set(df.domain_name) - set(bounds)}"
    )
    for dom, (lo, hi) in bounds.items():
        m = (
            (df.domain_name == dom)
            & df["answer_clean"].notna()
            & ~df["answer_clean"].between(lo, hi)
        )
        print(f"outside plausible range: {dom:26s} {m.sum():5d}")
        df.loc[m, "answer_clean"] = np.nan
    return df


def add_control_stats(df):
    ctrl = df[df.cond == "Control"].groupby("task_id")["answer_clean"]
    df["sigma_control"] = df["task_id"].map(
        ctrl.apply(robust_sigma)
    )  # FIX: one sigma instead of three
    df["control_median"] = df["task_id"].map(ctrl.median())
    return df


def check_chain_order(df, cond="Most recent", k=K_SHORT):
    """Is the recorded signal x_n = median of the k previous answers when ordering by start_time?
    In some cases, participants entered entries simultaenousy. 
    If this share is far from 1 the chain order is wrong (or signals are not the previous answers).
    """
    shares = {}
    for tid, g in df[df.cond == cond].groupby("task_id"):
        pred = g["answer_clean"].shift(1).rolling(k, min_periods=k).median()
        ok = (pred.notna() & g["xn"].notna()).to_numpy()
        if ok.any():
            shares[tid] = np.isclose(
                pred.to_numpy()[ok], g["xn"].to_numpy()[ok], rtol=1e-6
            ).mean()
    s = pd.Series(shares)
    print(
        f"[{cond}] signal == median(previous {k} answers): mean {s.mean():.2f}, min {s.min():.2f}"
    )
    return s

#%%

if __name__ == "__main__":
    df = add_control_stats(apply_bounds(add_cues(clean_answers(load_raw()))))
    check_chain_order(df)
    print(
        "share NaN in answer_clean:\n",
        df.groupby("cond")["answer_clean"].apply(lambda s: s.isna().mean()).round(3),
    )
    df.loc[df.domain_name.isin(LOG_DOMAINS), "domain_name"] = (
        "log10_" + df.loc[df.domain_name.isin(LOG_DOMAINS), "domain_name"]
    )
    df["domain_short"] = df.domain_name.replace(DOM_MAPPER)
    df.to_csv(ANSWERS_CSV, index=False)
    print(ANSWERS_CSV)
#%%
# copy_any = ((
#     np.isclose(df.loc[df.cond=="Most recent", "answer_clean"].values, df.loc[df.cond=="Most recent", "xn"].values) + 
#     np.isclose(df.loc[df.cond=="Most recent", "answer_clean"].values, df.loc[df.cond=="Most recent", "cue_min"].values) + 
#     np.isclose(df.loc[df.cond=="Most recent", "answer_clean"].values, df.loc[df.cond=="Most recent", "cue_max"].values))>0).sum()
# copy_mid = np.isclose(df.loc[df.cond=="Most recent", "answer_clean"].values, df.loc[df.cond=="Most recent", "xn"].values).sum()
# copy_lo = np.isclose(df.loc[(df.xn!=df.cue_min) & (df.cond=="Most recent"), "answer_clean"].values, df.loc[(df.xn!=df.cue_min) & (df.cond=="Most recent"), "cue_min"].values).sum() 
# copy_hi = np.isclose(df.loc[(df.xn!=df.cue_max) & (df.cond=="Most recent"), "answer_clean"].values, df.loc[(df.xn!=df.cue_max) & (df.cond=="Most recent"), "cue_max"].values).sum()
# all = df.loc[df.cond=="Most recent", "answer_clean"].count()
# print(f"Copying rates for low,mid,high social signal. Total: {copy_any}. Lo/mid/high: {copy_lo}, {copy_mid}, {copy_hi} -->  {copy_any/all:.2f} of which median responses {copy_mid/copy_any:.2f}--> {copy_lo/all:.2f}, {copy_mid/all:.2f}, {copy_hi/all:.2f}")

# %%
