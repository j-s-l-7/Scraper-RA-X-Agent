"""Black-Litterman (01 §6): CAPM prior, neutral-alpha views, Omega, Woodbury posterior, cvxpy optimiser.

Units: everything is an ANNUAL total return (pi, Q, alpha, mu_BL). The views are built on the beta/vol/size/ADV-NEUTRAL
rank so the low-beta tilt of the shipped composite is not fed back as a view (it is already in pi through beta, and in the
optimiser through Sigma). The raw tilted score is never an input here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from sklearn.covariance import OAS, LedoitWolf


# ── covariance ───────────────────────────────────────────────────────────────────────────────────────────────────
def estimate_cov(
    rets: pd.DataFrame, beta: pd.Series, vol: pd.Series, *, min_obs: int = 120, ridge: float = 1e-5, ann: int = 252
) -> tuple[pd.DataFrame, dict[str, Any]]:  # fmt: skip
    """Annual covariance of daily log returns (``rets``: sessions x names, NaN where unlisted).

    Names with >= ``min_obs`` observations: Ledoit-Wolf or OAS (the lower condition number wins) on the common panel.
    Shorter histories get the structured estimate ``beta_i beta_j sigma_m^2`` (+ ``sigma_idio^2`` on the diagonal)."""
    names = list(rets.columns)
    nobs = rets.notna().sum()
    long_ = [n for n in names if nobs[n] >= min_obs]
    short = [n for n in names if n not in long_]
    X = rets[long_].dropna(how="any") if long_ else rets.iloc[:0]
    if len(X) < min_obs:  # not enough common sessions: fill gaps with 0 (documented) rather than dropping names
        X = rets[long_].fillna(0.0)
    diag: dict[str, Any] = {
        "n_names": len(names),
        "n_long": len(long_),
        "n_short_structured": len(short),
        "T": int(len(X)),
    }
    cands = {}
    for nm, est in (("ledoit_wolf", LedoitWolf()), ("oas", OAS())):
        cov = est.fit(X.to_numpy()).covariance_ * ann
        cands[nm] = cov
    conds = {k: float(np.linalg.cond(v)) for k, v in cands.items()}
    pick = min(conds, key=lambda k: conds[k])
    S = pd.DataFrame(0.0, index=names, columns=names)
    S.loc[long_, long_] = cands[pick]
    sig_m2 = (
        float(np.nanmedian(np.diag(cands[pick]) / np.maximum(beta[long_].to_numpy() ** 2, 0.04))) if long_ else 0.04
    )
    sig_m2 = min(max(sig_m2, 0.01), 0.09)  # market variance from the long names, clipped to 10%..30% vol
    if short:
        b = beta.reindex(names).fillna(1.0).to_numpy()
        v = vol.reindex(names).fillna(float(np.nanmedian(vol))).to_numpy() ** 2
        for i, a in enumerate(names):
            for j, c in enumerate(names):
                if a in short or c in short:
                    S.iloc[i, j] = b[i] * b[j] * sig_m2
                if a == c and a in short:
                    S.iloc[i, j] = max(v[i], b[i] ** 2 * sig_m2 * 1.05)
    M = S.to_numpy() + ridge * np.eye(len(names))
    ev = np.linalg.eigvalsh((M + M.T) / 2)
    if ev.min() <= 0:  # structured/blended pieces can be indefinite: shift to PSD
        M += (abs(ev.min()) + 1e-6) * np.eye(len(names))
    diag.update({"estimator": pick, "cond": conds, "T_over_N": round(len(X) / max(len(long_), 1), 2),
                 "eig_max": float(ev.max()), "eig_min": float(ev.min()), "sigma_m2": sig_m2})  # fmt: skip
    return pd.DataFrame(M, index=names, columns=names), diag


# ── prior, views, omega, posterior ───────────────────────────────────────────────────────────────────────────────
def capm_prior(beta: pd.Series, rf: float, erp: float, clip: tuple[float, float] = (0.2, 2.0)) -> pd.Series:
    """pi_i = Rf + beta_i (E[Rm] - Rf): annual total return."""
    return rf + beta.clip(*clip) * erp


def neutral_alpha(neutral_p: pd.Series, sigma: pd.Series, ic: float, cap: float = 0.15) -> pd.Series:
    """Grinold: alpha_i = IC * sigma_i * z_i with z_i = Phi^-1(neutral percentile). Annual, mean ~ 0 over the universe."""
    z = pd.Series(norm.ppf(neutral_p.clip(1e-6, 1 - 1e-6)), index=neutral_p.index)
    return (max(ic, 0.0) * sigma * z).clip(-cap, cap)


def ic_from_oos(oos: pd.DataFrame, anchors: list[Any]) -> float:
    """Mean Spearman(p, excess) over ``anchors`` of a stored OOS frame (columns anchor, p, excess_univ_med)."""
    ics = []
    for a in anchors:
        g = oos[pd.to_datetime(oos["anchor"]) == pd.Timestamp(a)].dropna(subset=["p", "excess_univ_med"])
        if len(g) > 30:
            ics.append(float(spearmanr(g["p"], g["excess_univ_med"])[0]))
    return float(np.mean(ics)) if ics else float("nan")


def omega_diag(
    sigma2: pd.Series, tau: float, c_conf: pd.Series, mode: str, c: float | None = None, band_sd: pd.Series | None = None
) -> pd.Series:  # fmt: skip
    """c1 / c3: ``c * tau * sigma_i^2 / c_i`` (spec / He-Litterman). conformal: variance implied by the 80% band (``band_sd``)."""
    if mode == "conformal":
        if band_sd is None:
            raise ValueError("conformal Omega needs band_sd")
        return (band_sd**2).clip(lower=1e-6)
    cc = {"c1": 1.0, "c3": 3.0}.get(mode, c)
    if cc is None:
        raise ValueError(f"unknown omega mode {mode!r}")
    return cc * tau * sigma2 / c_conf.clip(lower=0.2, upper=1.0)


def apply_rf_penalty(q: pd.Series, p_raw: pd.Series, enabled: bool, threshold: float) -> pd.Series:
    """Digest 20/23 (RF < 18% => negative expected return): when enabled, names with raw percentile < threshold get Q = min(Q, 0)."""
    if not enabled:
        return q
    out = q.copy()
    m = p_raw < threshold
    out[m] = np.minimum(out[m], 0.0)
    return out


def posterior(
    pi: pd.Series, Sigma: pd.DataFrame, q: pd.Series, omega: pd.Series, tau: float
) -> tuple[pd.Series, pd.DataFrame]:
    """P = I. mu = pi + tau S (tau S + Omega)^-1 (Q - pi); Var = [(tau S)^-1 + Omega^-1]^-1 (Woodbury form)."""
    S = Sigma.to_numpy()
    tS = tau * S
    om = np.diag(omega.reindex(pi.index).to_numpy())
    mu = pi.to_numpy() + tS @ np.linalg.solve(tS + om, (q.reindex(pi.index) - pi).to_numpy())
    M = np.linalg.inv(np.linalg.inv(tS) + np.linalg.inv(om))
    return pd.Series(mu, index=pi.index), pd.DataFrame(M, index=pi.index, columns=pi.index)


# ── optimiser ────────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class OptResult:
    w: pd.Series
    status: str
    beta_band_used: float | None
    relaxed: bool


def optimise(
    mu: pd.Series, Sigma: pd.DataFrame, *, lam: float, cap: pd.Series | float, beta: pd.Series | None = None,
    beta_band: float | None = None, vol: pd.Series | None = None, vol_neutral: bool = False,
    w_prev: pd.Series | None = None, kappa: float = 0.0, turnover_cap: float | None = None,
    drop_below: float = 0.0,
) -> OptResult:  # fmt: skip
    """max mu'w - lam/2 w'Sw - kappa |w - w_prev|_1  s.t. sum w = 1, 0 <= w <= cap, |beta'w - 1| <= band, vol'w <= mean(vol).

    The beta band is relaxed in steps (0.15 -> 0.25 -> 0.40 -> off) if infeasible; ``relaxed`` is reported."""
    import cvxpy as cp

    names = list(mu.index)
    n = len(names)
    capv = np.full(n, float(cap)) if np.isscalar(cap) else cap.reindex(names).to_numpy(float)
    S = Sigma.reindex(index=names, columns=names).to_numpy()
    S = (S + S.T) / 2
    L = np.linalg.cholesky(S + 1e-10 * np.eye(n))
    wp = w_prev.reindex(names).fillna(0.0).to_numpy() if w_prev is not None else None
    bands = (
        [beta_band, beta_band and beta_band + 0.10, beta_band and beta_band + 0.25, None]
        if beta is not None and beta_band
        else [None]
    )
    last = ("infeasible", None)
    for k, band in enumerate(bands):
        w = cp.Variable(n)
        obj = mu.to_numpy() @ w - 0.5 * lam * cp.sum_squares(L.T @ w)
        cons = [cp.sum(w) == 1, w >= 0, w <= capv]
        if wp is not None:
            if kappa:
                obj = obj - kappa * cp.norm1(w - wp)
            if turnover_cap is not None:
                cons.append(cp.norm1(w - wp) <= 2 * turnover_cap)
        if band is not None:
            b = beta.reindex(names).to_numpy(float)
            cons += [b @ w <= 1 + band, b @ w >= 1 - band]
        if vol_neutral and vol is not None:
            v = vol.reindex(names).to_numpy(float)
            cons.append(v @ w <= float(np.nanmean(v)))
        prob = cp.Problem(cp.Maximize(obj), cons)
        try:
            prob.solve(solver=cp.CLARABEL)
        except cp.error.SolverError:
            continue
        last = (prob.status, band)
        if prob.status in ("optimal", "optimal_inaccurate") and w.value is not None:
            wv = np.clip(w.value, 0, None)
            if drop_below:
                keep = wv >= drop_below
                if keep.any() and not keep.all():
                    wv = np.where(keep, wv, 0.0)
                    wv = wv / wv.sum()
            return OptResult(pd.Series(wv, index=names), prob.status, band, k > 0)
    return OptResult(pd.Series(np.full(n, 1.0 / n), index=names), f"fallback_ew:{last[0]}", last[1], True)


def port_stats(w: pd.Series, mu: pd.Series, Sigma: pd.DataFrame, beta: pd.Series, rf: float) -> dict[str, float]:
    ww = w.to_numpy()
    m = float(mu.reindex(w.index).to_numpy() @ ww)
    v = float(np.sqrt(ww @ Sigma.reindex(index=w.index, columns=w.index).to_numpy() @ ww))
    b = float(beta.reindex(w.index).to_numpy() @ ww)
    return {"exp_return": m, "vol": v, "beta": b, "sharpe": (m - rf) / v if v > 0 else float("nan"),
            "treynor": (m - rf) / b if b > 0 else float("nan")}  # fmt: skip
