"""Price indicators on daily closes. Pure functions; each has a hand-checked test."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(px: pd.Series, n: int) -> pd.Series:
    return px.rolling(n, min_periods=n).mean()


def ema(px: pd.Series, n: int) -> pd.Series:
    return px.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(px: pd.Series, n: int = 14) -> pd.Series:
    """Relative strength index with Wilder's smoothing."""
    d = px.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    down = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    out = 100 - 100 / (1 + up / down.replace(0, np.nan))
    return out.where(down != 0, 100.0).where(up.notna())


def macd(px: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    line = ema(px, fast) - ema(px, slow)
    sig = line.dropna().ewm(span=signal, adjust=False, min_periods=signal).mean().reindex(px.index)
    return pd.DataFrame({"line": line, "signal": sig, "hist": line - sig})


def bollinger(px: pd.Series, n: int = 20, k: float = 2.0) -> pd.DataFrame:
    """Bands, position inside them (0 lower band, 100 upper band) and their width in percent of the average."""
    mid, sd = sma(px, n), px.rolling(n, min_periods=n).std(ddof=0)
    lo, hi = mid - k * sd, mid + k * sd
    return pd.DataFrame({"lo": lo, "mid": mid, "hi": hi, "pos": 100 * (px - lo) / (hi - lo).replace(0, np.nan),
                         "width": 100 * (hi - lo) / mid})  # fmt: skip


def days_since_cross(a: pd.Series, b: pd.Series) -> tuple[int, str] | None:
    """Sessions since ``a`` last crossed ``b`` and the direction ("up" or "down"); None if it never did."""
    s = np.sign((a - b).dropna())
    s = s[s != 0]
    flip = np.flatnonzero(s.to_numpy()[1:] != s.to_numpy()[:-1])
    if not len(flip):
        return None
    last = int(flip[-1]) + 1
    return len(s) - 1 - last, "up" if s.iloc[last] > 0 else "down"


def ret(px: pd.Series, n: int) -> float | None:
    """Percent change over the last ``n`` sessions."""
    return None if len(px) <= n else float(px.iloc[-1] / px.iloc[-1 - n] - 1) * 100


def drawdown(px: pd.Series) -> tuple[float, object, object]:
    """Largest fall from a peak in percent, with the dates of the peak and the trough."""
    dd = px / px.cummax() - 1
    trough = dd.idxmin()
    return float(dd.min()) * 100, px.loc[:trough].idxmax(), trough


def beta(px: pd.Series, bench: pd.Series, n: int = 252) -> float | None:
    """Slope of daily log returns on the index over the last ``n`` common sessions; needs 80% of them."""
    r = pd.concat([np.log(px).diff(), np.log(bench).diff()], axis=1, keys=["s", "m"]).tail(n).dropna()
    if len(r) < 0.8 * n:
        return None
    c = np.cov(r["s"], r["m"])
    return float(c[0, 1] / c[1, 1])
