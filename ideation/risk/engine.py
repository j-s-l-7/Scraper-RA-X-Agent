"""Book arithmetic on prices and weights: returns, volatility, loss estimates, liquidity, correlation, tilts.

Pure functions, no database and no clock. A weight is a fraction of capital; what the weights leave over is cash,
which earns nothing and has no risk here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from ideation.portfolio.bl import estimate_cov
from ideation.portfolio.engine import CR

YEAR = 252
LOOKBACK = 3 * YEAR
MIN_BETA_OBS = 60
MIN_CORR_OBS = 120


@dataclass(frozen=True)
class Book:
    name: str
    capital: float
    weights: pd.Series
    """index company_id, fractions of capital."""


@dataclass(frozen=True)
class Returns:
    """Daily simple total returns of the book's names, all sessions of the price panel but the first."""

    dates: pd.DatetimeIndex
    own: pd.DataFrame
    """NaN on a day the name has no price."""
    filled: pd.DataFrame
    """``own`` with the industry group's median return (the market's when the group has none) on the missing days.
    After a hole inside a history the first day back is net of the stand-ins, so the path ends on the real price."""


def daily_returns(levels: np.ndarray) -> np.ndarray:
    """Return against the last price available, so the move across a hole is kept; NaN on the missing days."""
    p = pd.DataFrame(np.asarray(levels, dtype=np.float64))
    return (p / p.ffill().shift() - 1.0).to_numpy()[1:]


def fill(own: np.ndarray, levels: np.ndarray, stand_in: np.ndarray) -> np.ndarray:
    """``stand_in`` on the missing days without counting a hole twice. ``levels`` has one more row than the returns."""
    out = np.where(np.isfinite(own), own, stand_in)
    listed = np.maximum.accumulate(np.isfinite(levels))
    used = 1.0  # what the stand-ins have already moved since the last real price
    for t in range(len(out)):
        if np.isfinite(own[t]):
            out[t] = (1 + own[t]) / used - 1
            used = 1.0
        elif listed[t] and not np.isfinite(levels[t + 1]):
            used *= 1 + stand_in[t]
    return out


def book_returns(base: Any, ids: list[int]) -> Returns:
    """Missing days are never zero: a name with no price moves with the median of its industry group."""
    everyone = daily_returns(base.prices.tr)
    col = {int(c): i for i, c in enumerate(base.prices.company_ids)}
    dates = pd.DatetimeIndex(base.prices.sessions[1:])
    market = pd.DataFrame(everyone).median(axis=1).to_numpy()
    groups = base.table["industry_group"]
    medians: dict[str, np.ndarray] = {}
    own, filled = {}, {}
    for cid in ids:
        r = everyone[:, col[cid]] if cid in col else np.full(len(dates), np.nan)
        g = groups.get(cid)
        stand_in = market
        if isinstance(g, str):
            if g not in medians:
                members = [col[int(c)] for c in groups.index[groups == g] if int(c) in col]
                med = pd.DataFrame(everyone[:, members]).median(axis=1).to_numpy() if members else market
                medians[g] = np.where(np.isfinite(med), med, market)
            stand_in = medians[g]
        own[cid] = r
        levels = base.prices.tr[:, col[cid]] if cid in col else np.full(len(dates) + 1, np.nan)
        filled[cid] = fill(r, np.asarray(levels, dtype=np.float64), stand_in)
    return Returns(dates, pd.DataFrame(own, index=dates), pd.DataFrame(filled, index=dates))


def compounded(r: np.ndarray, h: int) -> np.ndarray:
    """h-day returns of each column over overlapping windows: row i covers days i .. i+h-1."""
    c = np.vstack([np.zeros(r.shape[1]), np.cumsum(np.log1p(np.maximum(r, -0.999)), axis=0)])
    return np.expm1(c[h:] - c[:-h])


def book_moves(filled: pd.DataFrame, w: pd.Series, h: int = 1) -> np.ndarray:
    """Book return, as a fraction of capital, over every h-day window: today's positions held through the window."""
    return compounded(filled.to_numpy(), h) @ w.reindex(filled.columns).to_numpy()


def loss_estimates(moves: np.ndarray, level: float, daily_sd: float, h: int) -> dict[str, float]:
    """Historical and normal value at risk and expected shortfall, as positive losses (fractions of capital).

    The normal figures use the spread of the same series (mean taken as zero), so only the tail shape differs.
    """
    q = float(np.quantile(moves, 1 - level))
    sd = daily_sd * float(np.sqrt(h))
    z = float(norm.ppf(level))
    return {
        "var": -q,
        "es": -float(moves[moves <= q].mean()),
        "normal_var": z * sd,
        "normal_es": float(norm.pdf(z)) / (1 - level) * sd,
    }


def index_returns(moves: pd.Series, bench: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Book and index daily returns on the dates both have: levels are matched first, then differenced."""
    level = (1 + moves).cumprod()
    common = level.index.intersection(bench.index)
    return level.loc[common].pct_change().iloc[1:], bench.loc[common].pct_change().iloc[1:]


def beta_of(r: pd.Series, b: pd.Series) -> float:
    ok = r.notna() & b.notna()
    if ok.sum() < MIN_BETA_OBS or b[ok].var() == 0:
        return float("nan")
    return float(np.cov(r[ok], b[ok])[0, 1] / b[ok].var())


def covariance(
    own: pd.DataFrame, beta: pd.Series, vol: pd.Series, *, min_obs: int, ridge: float
) -> tuple[pd.DataFrame, dict[str, Any]] | None:  # fmt: skip
    """Shrunk yearly covariance of up to three years of log returns; None when no name has enough history.

    Names with ``min_obs`` days share the days they all have, so the newest such listing sets the window
    (``diag["T"]``); names with less get the beta-based estimate."""
    logs = np.log1p(own.iloc[-LOOKBACK:])
    if not (logs.notna().sum() >= min_obs).any():
        return None
    return estimate_cov(logs, beta, vol, min_obs=min_obs, ridge=ridge)


def variance_shares(w: pd.Series, cov: pd.DataFrame) -> pd.Series:
    """Each name's share of the book's variance, w_i (S w)_i / w'S w. Sums to one."""
    x = w.reindex(cov.index).to_numpy()
    part = x * (cov.to_numpy() @ x)
    return pd.Series(part / part.sum(), index=cov.index)


def drawdown(moves: pd.Series) -> tuple[float, pd.Timestamp, pd.Timestamp]:
    """Worst peak-to-trough fall (a negative fraction) with its dates, for daily returns compounded from one.

    The starting level counts as a peak and is dated at the first day."""
    level = np.concatenate([[1.0], np.cumprod(1 + moves.to_numpy())])
    dates = moves.index[:1].append(moves.index)
    fall = level / np.maximum.accumulate(level) - 1
    i = int(np.argmin(fall))
    j = int(np.argmax(level[: i + 1]))
    return float(fall[i]), dates[j], dates[i]


def days_to_sell(w: pd.Series, capital: float, adv20_cr: pd.Series, part: float) -> pd.Series:
    """Days to sell each position taking ``part`` of the 20-day average traded value; NaN when nothing trades."""
    adv = adv20_cr.reindex(w.index).astype(float)
    return (w * capital) / (part * adv.where(adv > 0) * CR)


def sold_in_one_day(w: pd.Series, days: pd.Series) -> float:
    """Share of the invested money that can be sold on the first day; a name that does not trade counts as unsold."""
    first = (1.0 / days).clip(upper=1.0).fillna(0.0)
    return float((w * first).sum() / w.sum())


def correlations(own: pd.DataFrame) -> pd.DataFrame:
    """One-year correlation on the days both names traded (never on stand-in returns)."""
    return own.iloc[-YEAR:].corr(min_periods=MIN_CORR_OBS)


def pairs(corr: pd.DataFrame) -> list[tuple[int, int, float]]:
    """Every pair with a correlation, closest first."""
    ids = list(corr.columns)
    out = [(a, b, float(corr.at[a, b])) for i, a in enumerate(ids) for b in ids[i + 1 :]]
    return sorted((p for p in out if np.isfinite(p[2])), key=lambda p: -p[2])


def clusters(corr: pd.DataFrame, above: float) -> list[list[int]]:
    """Connected components (two names or more) of the graph joining pairs correlated above ``above``."""
    group = {i: {i} for i in corr.columns}
    for a, b, c in pairs(corr):
        if c > above and group[a] is not group[b]:
            merged = group[a] | group[b]
            group.update(dict.fromkeys(merged, merged))
    return [sorted(g) for g in {id(g): g for g in group.values()}.values() if len(g) > 1]


def percentiles(values: pd.Series) -> pd.Series:
    """Percentile in the whole market, 0 to 100 with 50 in the middle."""
    v = values.astype(float).replace([np.inf, -np.inf], np.nan)
    n = v.count()
    return (v.rank() - 0.5) / n * 100 if n else v


def tilt(w: pd.Series, table: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """(weighted percentile, share of invested weight that has the measure) per style."""
    measures = {
        "value": table["np_ttm"] / table["mcap"].where(table["mcap"] > 0),  # losses rank low instead of vanishing
        "quality": table["roe"],
        "momentum": table["ret_12m"],
        "size": table["mcap"],
        "volatility": table["vol_1y"],
    }
    out = {}
    for name, values in measures.items():
        p = percentiles(values).reindex(w.index)
        have = w[p.notna()]
        if len(have) and have.sum() > 0:
            out[name] = (float((p[have.index] * have).sum() / have.sum()), float(have.sum() / w.sum()))
    return out


SIZE_BUCKETS = (("Largest 100", 100), ("101 to 250", 250), ("251 to 500", 500), ("Below 500", np.inf))


def size_bucket(mcap: pd.Series) -> pd.Series:
    """Bucket by rank of market value in the whole table; absent where market value is."""
    rank = mcap.rank(ascending=False, method="first")
    out = pd.Series(None, index=mcap.index, dtype=object)
    low = 0
    for name, high in SIZE_BUCKETS:
        out[(rank > low) & (rank <= high)] = name
        low = high
    return out
