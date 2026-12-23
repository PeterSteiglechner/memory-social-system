"""Shared constants, paths and the error measures of the manuscript."""
import sys
from pathlib import Path
import numpy as np

RAW_DIR = Path("wisdom-of-crowds-master/data/original")
SIM_DIR, PROC_DIR, FIG_DIR = Path("simData"), Path("processed_data"), Path("figs")
for _d in (SIM_DIR, PROC_DIR, FIG_DIR, FIG_DIR / "fitdiag"):
    _d.mkdir(parents=True, exist_ok=True)

ANSWERS_CSV = PROC_DIR / "simoiu_answers_clean.csv"
FITS_CSV = {m: PROC_DIR / f"simoiu_fits_{m}.csv" for m in ("ci", "mh")}   # FIX: one consistent name

CONDS = ("Most recent", "Consensus")   # (short history, long history)
K_SHORT = 3
AGG = {"median": np.median, "mean": np.mean}

NAMING_CONVENTION = {
    '$c=0.1$, $\\alpha=0.5$': 'average',
    '$c=0.1$, $\\alpha=0.1$': 'stubborn',
    '$c=0.7$, $\\alpha=0.1$': 'exploit',
    '$c=0.7$, $\\alpha=0.5$': 'conform'
}

DOM_MAPPER = {
    'amazon_price': 'AP',
    'book_release_year': 'BY',
    'calories': 'CS',
    'car_manufacture_year': 'CY',
    'celeb_age': 'CA',
    'construction_years': 'BY',
    'log10_country_population': 'PO*',
    'country_size_ratio': 'CS',
    'distance_map': 'DI',
    'log10_energy': 'EN*',
    'log10_gdp': 'GD*',
    'historical_events': 'HY',
    'movie_year': 'MY',
    'object_weight': 'OW',
    'painting_year': 'PY',
    'prediction_business': 'LB',
    'prediction_movie_rating': 'MR',
    'prediction_oscars': 'LO',
    'prediction_political': 'LP',
    'log10_retweets': 'RE*'
    }

SPEC = {
    "ci": dict(params=["c", "alpha"], name="Base model", xlabel=r"copy rate $c$",
               ylabel=r"social weight $\alpha$", contour_xy=(0.47, 0.6), contour_rot=0,
               label=lambda d: r"$c=" + d["c"].map("{:.1f}".format) + r"$, $\alpha=" + d["alpha"].map("{:.1f}".format) + "$"),
    "mh": dict(params=["C", "E"], name="Expertise model", xlabel=r"base copy rate $C$", ylabel=r"expertise $E$",
               contour_xy=(0.05, 0.25), contour_rot=20,
               label=lambda d: r"$C=" + d["C"].map("{:.2f}".format) + r"$, $E=" + d["E"].map("{:.2f}".format) + "$"),
}

COLORS = ["#C7007D", "#E6550D", "#556B2F", "#6A2C70"]


def get_model(default="ci"):
    """'ci' or 'mh' from the command line (ignored inside notebooks/IPython)."""
    m = sys.argv[1] if len(sys.argv) > 1 else default
    return m if m in ("ci", "mh") else default


def sim_path(model, kind, n, task_id=None):
    """kind: 'grid' (phase diagram) | 'examples' (4 configurations, many k)."""
    tag = "" if task_id is None else f"_task{task_id}"
    return SIM_DIR / f"{model}_{kind}{tag}_N{n}.csv"


def memory_sizes(n, kind):
    """History lengths to simulate. FIX: always includes k=n ('all'), also for n < 127."""
    mid = list(range(1, min(n, 100), 2)) if kind == "examples" else [1, 3, 9, 19, 99]
    return sorted({k for k in [0] + mid + [n] if k <= n})


# ------------------------------------------------------------------ errors (manuscript definitions)
def robust_sigma(a):
    """IQR/1.349; falls back to the SD if IQR=0. The ONLY sigma used for normalising errors."""
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if a.size < 2:
        return np.nan
    q1, q3 = np.percentile(a, [25, 75])
    s = (q3 - q1) / 1.349   # https://en.wikipedia.org/wiki/Interquartile_range  IQR ~ 1.349 * s for normal distributions. 
    if s > 0:
        return s
    s = a.std()
    return s if s > 0 else np.nan


def crowd_estimate(y, k, gfunc="median"):
    """x_{N+1}: aggregate of the k most recent estimates (k=0: aggregate of all estimates)."""
    y = np.asarray(y, float)
    return AGG[gfunc](y if k == 0 else y[..., -k:], axis=-1)


def theta_ind(y, T, sigma):
    return np.median(np.abs(np.asarray(y, float) - T), axis=-1) / sigma


def theta_crowd(y, k, T, sigma, gfunc="median"):
    return np.abs(crowd_estimate(y, k, gfunc) - T) / sigma


def theta_woc(y, T, sigma, gfunc="median"):
    return theta_crowd(y, 0, T, sigma, gfunc)


def all_errors(y, k, T, sigma, gfunc="median"):
    """y: (n,) empirical chain or (n_seeds, n) simulations; sigma scalar or (n_seeds,)."""
    return {"relative_error_ind": theta_ind(y, T, sigma),
            "relative_error_woc": theta_woc(y, T, sigma, gfunc),
            "relative_error_crowd": theta_crowd(y, k, T, sigma, gfunc)}