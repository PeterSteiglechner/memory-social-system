"""Expertise-model (Mayer & Heck) fit.  u=(x-T)/s0, v=(y-T)/s0, s0 = D(1-E) (control SD, so D is not free)
copy: v=u w.p. C*[1-erf(u/sqrt2)^2];  else v=(1-E)u + R z.   C <- copy decisions, (E,R) <- regression through
the origin among non-copiers (valid since copying depends on u only).   Needs data_fit.py to have been run? No."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import erf
from scipy.stats import norm, wasserstein_distance
from data_fit import (MIN_NONCOPY, N_BOOT, SEED, domain_table, empirical_errors, fit_all, load_answers,
                      prepare_all, safe_pct)
from utils import FITS_CSV, robust_sigma

SQ2, LAPSE, R_FIXED = np.sqrt(2.0), 1e-3, 0.4


def p_copy(u, C):
    return C * (1.0 - erf(u / SQ2) ** 2)


def _fit_C(u, is_copy):
    w = 1.0 - erf(u / SQ2) ** 2

    def nll(C):
        pc = np.clip(C * w, LAPSE, 1 - LAPSE)
        return -(np.log(pc[is_copy]).sum() + np.log1p(-pc[~is_copy]).sum())

    r = minimize_scalar(nll, bounds=(0, 1), method="bounded")
    return min([(r.x, r.fun), (0.0, nll(0.0)), (1.0, nll(1.0))], key=lambda t: t[1])


def _fit_E_R(u_nc, v_nc):
    sxx = np.sum(u_nc ** 2)
    b_raw = np.sum(u_nc * v_nc) / sxx if sxx > 0 else np.nan        # weight on signal = 1 - E
    b = float(np.clip(b_raw, 0.0, 1.0)) if np.isfinite(b_raw) else np.nan
    R = max(float(np.sqrt(np.mean((v_nc - b * u_nc) ** 2))), 1e-6)  # noise SD = R * s0
    return 1.0 - b, R, b_raw


def _mh_est(x, y, is_copy, ctrl, T, s0=None):
    s0 = robust_sigma(ctrl) if s0 is None else s0
    u, v, nc = (x - T) / s0, (y - T) / s0, ~is_copy
    C, nllC = _fit_C(u, is_copy)
    E, R, b_raw = _fit_E_R(u[nc], v[nc])
    return C, E, R, b_raw, nllC, u, v, s0


def ppc_mh(u, v, C, E, R, rng, n_rep=20):
    out = []
    for _ in range(n_rep):
        cp = rng.random(len(u)) < p_copy(u, C)
        out.append(wasserstein_distance(v, np.where(cp, u, (1 - E) * u + R * rng.standard_normal(len(u)))))
    return float(np.mean(out))


def fit_mh(p, rng=None, n_boot=0):
    x, y, is_copy, ctrl, T = p["x"], p["y"], p["is_copy"], p["ctrl"], p["T"]
    names = ["C", "E", "R_hat"]
    out = {k: np.nan for k in [f"{n}{s}" for n in names for s in ("", "_lo", "_hi")]
           + ["b_raw", "R_robust", "c_model", "loglik", "wasserstein_ppc", "s0", "n_implausible_copies"]}
    out.update(c_emp=is_copy.mean(), at_boundary=False)
    nc = ~is_copy
    if nc.sum() < MIN_NONCOPY:
        return out
    C, E, R, b_raw, nllC, u, v, s0 = _mh_est(x, y, is_copy, ctrl, T, p["s0"])
    resid = v[nc] - (1 - E) * u[nc]
    out.update(C=C, E=E, R_hat=R, b_raw=b_raw, s0=s0,
               R_robust=1.4826 * np.median(np.abs(resid - np.median(resid))),
               c_model=float(np.mean(p_copy(u, C))),
               n_implausible_copies=int((is_copy & (np.abs(u) > 3)).sum()),
               loglik=-nllC + norm.logpdf(v[nc], (1 - E) * u[nc], R).sum(),
               at_boundary=bool(C < .005 or C > .995 or E < .005 or E > .995 or not 0 <= b_raw <= 1))
    if rng is not None:
        out["wasserstein_ppc"] = ppc_mh(u, v, C, E, R, rng)
    if n_boot and rng is not None:
        b = []
        for _ in range(n_boot):
            i, j = rng.integers(0, len(x), len(x)), rng.integers(0, len(ctrl), len(ctrl))
            ic = is_copy[i]
            if (~ic).sum() < MIN_NONCOPY or not np.isfinite(robust_sigma(ctrl[j])):
                continue
            b.append(_mh_est(x[i], y[i], ic, ctrl[j], T)[:3])
        b = np.array(b)
        for k, n_ in enumerate(names):
            out[f"{n_}_lo"], out[f"{n_}_hi"] = safe_pct(b[:, k]) if len(b) else (np.nan, np.nan)
    return out


if __name__ == "__main__":
    df, groups, domain = load_answers()
    PREP = prepare_all(groups, domain, center="truth")      # MH is centred on the truth
    mh = fit_all(fit_mh, PREP, np.random.default_rng(SEED), N_BOOT)
    mh["R_fixed"] = R_FIXED                                # R assumed in the simulations; R_hat = fitted
    fits = mh.merge(empirical_errors(groups, domain), on=["task_id", "cond"], how="left")
    fits.to_csv(FITS_CSV["mh"], index=False)
    print(domain_table(fits, ["C", "C_lo", "C_hi", "E", "E_lo", "E_hi", "R_hat"]))
    print("fits at a parameter boundary:", mh.groupby("cond").at_boundary.mean().round(2).to_dict())