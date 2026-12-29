"""Turn the research base and the market frames into one dossier. Pure: no database, clock or file access.

Every sentence names stored facts. A fact whose input is older than its normal lag carries a ``stale`` note, and no
summary rule may use it.
"""

from __future__ import annotations

import calendar
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from ideation.agents.facts import Dossier, Gap, Section, Table, fmt, is_missing
from ideation.market import data as D
from ideation.regime.context import ADV_FLOOR_CR, asof_levels
from ideation.regime.regime import regime_labels
from ideation.text.extract import add_deltas
from ideation.tools.market_hours import HOLIDAY_YEAR, HOLIDAYS_2027

# ── summary thresholds: every number a rule uses, and why ────────────────────────────────────────────────────────
T = {
    "weak_breadth": 40.0,  # share above the 200-day average; the regime's own "Narrow" line
    "broad_breadth": 60.0,  # the regime's own "Broad" line
    "washed_out": 20.0,  # four stocks in five in a downtrend is rare; bounces are sharp but trends are broken
    "stretched": 80.0,  # four stocks in five in an uptrend leaves few new buyers
    "size_gap": 20.0,  # points of share above the 200-day average between the largest and smallest companies
    "divergence": 3.0,  # points over 3 months between the median stock and the Nifty 500 that changes stock picking
    "calm_vix_pct": 33.0,  # bottom third of three years, as in the regime labels
    "stress_vix_pct": 67.0,  # top third of three years
    "stress_vix": 25.0,  # high outright, as in the regime labels
    "soft_breadth_50": 45.0,  # fewer than this above the 50-day average means the short trend is weak
    "flow_cr": 5000.0,  # Rs crore over 20 sessions; smaller sums are noise for the whole market
    "crowded_sector": 75.0,  # share of a group above its 200-day average
    "washed_sector": 25.0,
    "sector_members": 20,  # smaller groups swing too much to name
    "lows_over_highs": 1.5,  # new lows outnumbering new highs by half again
    "growth_shift": 5.0,  # points of change in the share of companies growing profit, quarter on quarter
    "expensive_tail": 25.0,  # share of profitable companies above the high P/E mark
    "crude_3m": 20.0,  # the regime's macro tag
    "rupee_3m": 2.0,  # the regime's macro tag
    "max_sentences": 8,
}
HIGH_PE = 50.0
MIN_COUNT = 8  # medians and shares of fewer companies are noise
TRADED = 0.8  # share of a window's sessions a company must have traded
LOOK = {"1w": 5, "1m": 21, "3m": 63, "6m": 126, "12m": 252}
REL = ("1m", "3m", "6m", "12m")
BUCKETS = (
    ("large", "Largest 100", 0, 100),
    ("mid", "101 to 250", 100, 250),
    ("small", "251 to 500", 250, 500),
    ("rest", "The rest", 500, None),
)
MAX_AGE_SESSIONS = {"index": 2, "regime": 5, "rotation": 5, "fpi_daily": 3}
MAX_AGE_DAYS = {"rate": 7, "fpi_sector": 31, "monthly": 75, "tone": 60}
DAILY_COVERAGE = 0.5  # below this share of sessions reported, a daily flow sum is not shown
PERCENTILE_DAYS, PERCENTILE_MIN = 3 * 365, 500
TONE_WINDOW_DAYS, CALENDAR_DAYS, TOP_EVENTS = 100, 14, 25
TONE_FLAT = 0.005  # a change that prints as 0.00 is neither an improvement nor a fall
NO_PRICE_RETURN = "Index levels are price indices and leave out dividends."


# ── small helpers ────────────────────────────────────────────────────────────────────────────────────────────────
def median(x: pd.Series | np.ndarray, need: int = MIN_COUNT) -> float:
    v = np.asarray(x, dtype=float)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) >= need else float("nan")


def share(x: pd.Series | np.ndarray, need: int = MIN_COUNT) -> float:
    """Percent of true values among the defined ones (NaN means not defined)."""
    v = np.asarray(x, dtype=float)
    v = v[np.isfinite(v)]
    return float(v.mean() * 100) if len(v) >= need else float("nan")


def flag(condition: np.ndarray, *inputs: np.ndarray) -> np.ndarray:
    """1.0 / 0.0 for a comparison, NaN where any input is missing."""
    ok = np.ones(len(condition), dtype=bool)
    for x in inputs:
        ok &= np.isfinite(np.asarray(x, dtype=float))
    return np.where(ok, np.asarray(condition, dtype=float), np.nan)


def sessions_after(sessions: np.ndarray, last: date) -> int:
    """How many price sessions are newer than an input's last date."""
    return int((sessions > np.datetime64(last, "D")).sum())


def stale_note(age: int, limit: int, unit: str) -> str:
    return f"stale: {age} {unit} old" if age > limit else ""


def percentile(values: pd.Series, dates: pd.Series, as_of: date) -> float:
    """Where the latest value sits among the last three years of values (share at or below it)."""
    v = values[dates > as_of - timedelta(days=PERCENTILE_DAYS)].to_numpy(dtype=float)
    v = v[np.isfinite(v)]
    return float((v <= v[-1]).mean() * 100) if len(v) >= PERCENTILE_MIN else float("nan")


def change_since(s: pd.DataFrame, days: int) -> tuple[float, float]:
    """(latest value, value on or before ``days`` earlier than the latest); NaN when the series is shorter."""
    last_day, last = s["date"].iloc[-1], float(s["value"].iloc[-1])
    before = s[s["date"] <= last_day - timedelta(days=days)]
    old = float(before["value"].iloc[-1]) if len(before) else float("nan")
    return last, old


def pct(new: float, old: float) -> float:
    return (new / old - 1) * 100 if old > 0 else float("nan")


def names_list(names: list[str]) -> str:
    if len(names) < 2:
        return "".join(names)
    return "; ".join(names[:-1]) + " and " + names[-1]


def month_text(d: date) -> str:
    return f"{d:%b %Y}"


# ── the price panel on the table's companies ─────────────────────────────────────────────────────────────────────
@dataclass
class Panel:
    sessions: np.ndarray
    ids: np.ndarray
    raw: np.ndarray
    """Adjusted closes without dividends (price return, like the indices), NaN on days not traded."""
    filled: np.ndarray
    bucket: np.ndarray
    """Size bucket key per company; '' when the market value is unknown."""

    def traded(self, window: int) -> np.ndarray:
        """Companies that traded on at least 80% of the last ``window`` sessions and still have a recent price."""
        if len(self.raw) < window:
            return np.zeros(len(self.ids), dtype=bool)
        return (np.isfinite(self.raw[-window:]).mean(axis=0) >= TRADED) & np.isfinite(self.filled[-1])

    def returns(self, k: int) -> np.ndarray:
        if len(self.filled) <= k:
            return np.full(len(self.ids), np.nan)
        r = (self.filled[-1] / self.filled[-1 - k] - 1) * 100
        return np.where(self.traded(k + 1), r, np.nan)


def size_buckets(mcap: pd.Series) -> pd.Series:
    """Bucket key by rank of market value (1 = largest)."""
    rank = mcap.rank(ascending=False, method="first")
    out = pd.Series("", index=mcap.index, dtype=object)
    for key, _, lo, hi in BUCKETS:
        out[(rank > lo) & (rank <= (hi or np.inf))] = key
    return out


def build_panel(base: Any) -> Panel:
    p, table = base.prices, base.table
    col = {int(c): i for i, c in enumerate(p.company_ids)}
    ids = np.array([c for c in table.index if int(c) in col], dtype=int)
    rows = min(len(p.sessions), 300)
    raw = np.asarray(p.px[-rows:], dtype=float)[:, [col[int(c)] for c in ids]]
    filled = pd.DataFrame(raw).ffill(limit=5).to_numpy()
    sessions = np.asarray(p.sessions, dtype="datetime64[D]")[-rows:]
    return Panel(sessions, ids, raw, filled, size_buckets(table["mcap"]).reindex(ids).to_numpy())


def index_levels(series: pd.DataFrame, code: str, sessions: np.ndarray) -> np.ndarray:
    """An index on the price sessions, so that its returns span the same days as the stocks'."""
    s = series[series["code"] == code]
    return asof_levels(s, sessions.astype("int64"), strict=False)


def index_return(level: np.ndarray, k: int) -> float:
    return pct(level[-1], level[-1 - k]) if len(level) > k else float("nan")


# ── indices ──────────────────────────────────────────────────────────────────────────────────────────────────────
KEY_INDICES = {"^NSEI": "n50", "^CRSLDX": "n500", "^NSEMDCP50": "mid", "^NSEBANK": "bank"}


def index_row(series: pd.DataFrame, code: str, sessions: np.ndarray) -> dict[str, Any] | None:
    s = series[series["code"] == code]
    if s.empty:
        return None
    level = index_levels(series, code, sessions)
    last = s["date"].iloc[-1]
    close = float(s["value"].iloc[-1])
    year, long = level[-252:], level[-200:]
    have_year, have_long = np.isfinite(year).sum() >= 200, np.isfinite(long).sum() >= 150
    out: dict[str, Any] = {"date": last, "close": close, "age": sessions_after(sessions, last)}
    out |= {k: index_return(level, n) for k, n in LOOK.items()}
    out["high"] = pct(close, float(np.nanmax(year))) if have_year else float("nan")
    out["ma200"] = pct(close, float(np.nanmean(long))) if have_long else float("nan")
    return out


def indices_section(panel: Panel, data: D.MarketData, as_of: date) -> Section:
    s = Section("indices", "Indices")
    src = "macro.series_daily"
    rows = []
    for code, label in {**D.BENCHMARKS, **D.SECTOR_INDICES}.items():
        r = index_row(data.series, code, panel.sessions)
        if r is None:
            s.gaps.append(Gap(f"indices.{KEY_INDICES.get(code, 'other')}_missing", label, "no index data"))
            continue
        side = "" if is_missing(r["ma200"]) else "above" if r["ma200"] > 0 else "below"
        rows.append([label, r["date"], r["close"], *(r[k] for k in LOOK), r["high"], side])
        key = KEY_INDICES.get(code)
        if not key:
            continue
        note = stale_note(r["age"], MAX_AGE_SESSIONS["index"], "sessions")
        s.add(f"{key}_close", f"{label} close", r["close"], "n", r["date"], src, note)
        for k in LOOK:
            s.add(f"{key}_{k}", f"{label} return, {k}", r[k], "%+", r["date"], src, note)
        s.add(f"{key}_high", f"{label} from the 52-week high", r["high"], "%+", r["date"], src, note)
        s.add(f"{key}_ma200", f"{label} from the 200-day average", r["ma200"], "%+", r["date"], src, note)
    cols = [
        "Index",
        "Last",
        "Close",
        "1 week",
        "1 month",
        "3 months",
        "6 months",
        "12 months",
        "From 52-week high",
        "200-day average",
    ]
    units = ["text", "date", "n", "%+", "%+", "%+", "%+", "%+", "%+", "text"]
    s.tables.append(Table("indices", "Benchmarks and sector indices", cols, rows, units, as_of, src, NO_PRICE_RETURN))
    s.say(
        "The Nifty 50 closed at {indices.n50_close}: {indices.n50_1m} over one month, {indices.n50_12m} over 12 "
        "months, {indices.n50_high} from its 52-week high."
    )
    s.say(
        "The Nifty 500 moved {indices.n500_1m} over one month, the Nifty Midcap 50 {indices.mid_1m} and the Bank "
        "index {indices.bank_1m}."
    )
    return s


# ── breadth ──────────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass
class Breadth:
    """One flag or value per company of the panel; NaN where the company is not counted for that measure."""

    measures: dict[str, np.ndarray]
    n200: np.ndarray


def breadth_measures(panel: Panel, n500: np.ndarray) -> Breadth:
    n = len(panel.ids)
    out: dict[str, np.ndarray] = {}
    last = panel.filled[-1]
    for k in (50, 200):
        ok = panel.traded(k)
        mean = pd.DataFrame(panel.filled[-k:]).mean().to_numpy()
        out[f"above_{k}"] = np.where(ok, flag(last > mean, last, mean), np.nan)
    w = panel.filled[-21:]
    with np.errstate(invalid="ignore"):
        ok = panel.traded(21)
        up = np.where(ok, (np.diff(w, axis=0) > 0).sum(axis=0), 0)
        down = np.where(ok, (np.diff(w, axis=0) < 0).sum(axis=0), 0)
    out["adv"], out["dec"] = up.astype(float), down.astype(float)
    frame = pd.DataFrame(panel.filled)
    top = frame.rolling(252, min_periods=200).max().to_numpy()
    bottom = frame.rolling(252, min_periods=200).min().to_numpy()
    year = panel.traded(252)
    for days in (5, 20):
        raw = panel.raw[-days:]
        with np.errstate(invalid="ignore"):
            out[f"highs_{days}"] = np.where(year, (raw >= top[-days:]).any(axis=0), np.nan)
            out[f"lows_{days}"] = np.where(year, (raw <= bottom[-days:]).any(axis=0), np.nan)
    for label in REL:
        k = LOOK[label]
        r = panel.returns(k)
        idx = index_return(n500, k)
        out[f"rel_{label}"] = r - idx if np.isfinite(idx) else np.full(n, np.nan)
        out[f"beat_{label}"] = flag(out[f"rel_{label}"] > 0, out[f"rel_{label}"])
    return Breadth(out, panel.traded(200))


def breadth_stats(b: Breadth, mask: np.ndarray) -> dict[str, float]:
    m = {k: v[mask] for k, v in b.measures.items()}
    out = {"n": float(b.n200[mask].sum()), "above_50": share(m["above_50"]), "above_200": share(m["above_200"])}
    down = m["dec"].sum()
    out["ad_20"] = float(m["adv"].sum() / down) if down > 0 else float("nan")
    for k in ("highs_5", "lows_5", "highs_20", "lows_20"):
        v = m[k][np.isfinite(m[k])]
        out[k] = float(v.sum()) if len(v) >= MIN_COUNT else float("nan")
    for label in REL:
        out[f"rel_{label}"] = median(m[f"rel_{label}"])
        out[f"beat_{label}"] = share(m[f"beat_{label}"])
    return out


BREADTH_FACTS = (
    ("n", "Companies counted for the 200-day average", "n"),
    ("above_50", "Share above the 50-day average", "%"),
    ("above_200", "Share above the 200-day average", "%"),
    ("ad_20", "Advances to declines, 20 days", "ratio"),
    ("highs_5", "Companies at a 52-week high in the last 5 sessions", "n"),
    ("lows_5", "Companies at a 52-week low in the last 5 sessions", "n"),
    ("highs_20", "Companies at a 52-week high in the last 20 sessions", "n"),
    ("lows_20", "Companies at a 52-week low in the last 20 sessions", "n"),
    *((f"rel_{k}", f"Median stock against the Nifty 500, {k}", "pp+") for k in REL),
    *((f"beat_{k}", f"Share of stocks beating the Nifty 500, {k}", "%") for k in REL),
)


def breadth_section(panel: Panel, b: Breadth, as_of: date) -> Section:
    s = Section("breadth", "Breadth")
    src = "lake prices"
    everyone = np.ones(len(panel.ids), dtype=bool)
    stats = {"all": breadth_stats(b, everyone)}
    stats |= {key: breadth_stats(b, panel.bucket == key) for key, *_ in BUCKETS}
    for key, label, unit in BREADTH_FACTS:
        s.add(key, label, stats["all"][key], unit, as_of, src, reason="too few companies with enough history")
    for key, label, *_ in BUCKETS:
        s.add(f"above_200_{key}", f"Share above the 200-day average, {label}", stats[key]["above_200"], "%", as_of, src)
        s.add(
            f"rel_3m_{key}", f"Median stock against the Nifty 500, 3m, {label}", stats[key]["rel_3m"], "pp+", as_of, src
        )
        for side in ("highs_20", "lows_20"):
            s.add(
                f"{side}_{key}",
                f"52-week {side.split('_')[0]}, 20 sessions, {label}",
                stats[key][side],
                "n",
                as_of,
                src,
            )
    s.add("above_50_large", "Share above the 50-day average, Largest 100", stats["large"]["above_50"], "%", as_of, src)
    names = [("all", "All")] + [(k, lab) for k, lab, *_ in BUCKETS]
    cols = [
        "Size by market value",
        "Companies",
        "Above 50-day",
        "Above 200-day",
        "Advances per decline, 20 days",
        "52-week highs, 5 days",
        "52-week lows, 5 days",
        "52-week highs, 20 days",
        "52-week lows, 20 days",
    ]
    fields = ["n", "above_50", "above_200", "ad_20", "highs_5", "lows_5", "highs_20", "lows_20"]
    s.tables.append(
        Table(
            "breadth_size",
            "Breadth by size",
            cols,
            [[lab, *(stats[k][f] for f in fields)] for k, lab in names],
            ["text", "n", "%", "%", "ratio", "n", "n", "n", "n"],
            as_of,
            src,
            "Counts only companies that traded on at least 80% of the sessions in each window; highs and lows "
            "are closing prices",
        )
    )
    cols = ["Size by market value", *(f"Median, {k}" for k in REL), *(f"Beating, {k}" for k in REL)]
    fields = [*(f"rel_{k}" for k in REL), *(f"beat_{k}" for k in REL)]
    s.tables.append(
        Table(
            "breadth_rel",
            "Stocks against the Nifty 500, price return",
            cols,
            [[lab, *(stats[k][f] for f in fields)] for k, lab in names],
            ["text", *["pp+"] * 4, *["%"] * 4],
            as_of,
            src,
        )
    )
    s.say(
        "Of {breadth.n} companies with enough history, {breadth.above_200} are above their 200-day average and "
        "{breadth.above_50} above their 50-day average."
    )
    s.say(
        "Over the last 20 sessions there were {breadth.ad_20} advancing stock-days for each declining one; "
        "{breadth.highs_20} companies made a 52-week high and {breadth.lows_20} a 52-week low."
    )
    s.say(
        "Over 3 months the median stock's price return minus the Nifty 500's was {breadth.rel_3m}; "
        "{breadth.beat_3m} of stocks beat the index."
    )
    return s


# ── regime ───────────────────────────────────────────────────────────────────────────────────────────────────────
MEANING = (
    "Trend: Up when the Nifty 500 is above its 200-day average and that average is rising, Down when both are the "
    "other way, Transition otherwise.",
    "Volatility: Stressed when India VIX is in the top third of its three-year range or high outright, Calm in the "
    "bottom third, Normal otherwise.",
    "Breadth: Broad when a clear majority of stocks is above the 200-day average, Narrow when well under half is, "
    "Neutral otherwise.",
    "Narrow rally: yes when the trend is up and the index is well ahead of the median stock over six months.",
    "Macro tags flag a fast-weakening rupee, a sharp rise in crude or high consumer inflation. Inflation is not "
    "checked for today because the series is stale.",
)


def tag(value: str | None) -> str | None:
    """The stored booleans are the strings 'true' and 'false'."""
    return None if value is None else "yes" if value == "true" else "no"


def current_vector(panel: Panel, data: D.MarketData, above_200: float, rel_6m: float, as_of: date) -> dict[str, float]:
    """The inputs of the regime labels from today's data (same rules as ``ideation.regime.regime``)."""
    nan = float("nan")
    out = dict.fromkeys(("n500_ma200_gap", "n500_ma200_slope_63d", "vix", "vix_pct_3y", "pct_above_200dma"), nan)
    out |= {"div_6m": nan, "usdinr_3m": nan, "wti_3m": nan, "cpi_yoy": nan}
    out["pct_above_200dma"] = above_200
    out["div_6m"] = -rel_6m  # index return minus the median stock's
    for key, code in (("usdinr_3m", D.USDINR), ("wti_3m", D.CRUDE)):
        x = data.series[data.series["code"] == code]
        if len(x) and (as_of - x["date"].iloc[-1]).days <= MAX_AGE_DAYS["rate"]:
            out[key] = pct(*change_since(x, 91)) / 100
    lv = data.series[data.series["code"] == "^CRSLDX"]["value"].to_numpy(dtype=float)
    if len(lv) > 263:
        sma = pd.Series(lv).rolling(200, min_periods=150).mean().to_numpy()
        out["n500_ma200_gap"] = float(lv[-1] / sma[-1] - 1)
        out["n500_ma200_slope_63d"] = float(sma[-1] / sma[-64] - 1)
    vix = data.series[data.series["code"] == D.INDIA_VIX]
    if len(vix):
        out["vix"] = float(vix["value"].iloc[-1])
        out["vix_pct_3y"] = percentile(vix["value"], vix["date"], as_of)
    return out


def liquid_breadth(panel: Panel, b: Breadth, table: pd.DataFrame) -> tuple[float, float]:
    """Share above the 200-day average and median 6-month return against the index among companies above the model's
    trading floor, so that today's labels are comparable with the stored ones."""
    liquid = table["adv20"].reindex(panel.ids).to_numpy(dtype=float) >= ADV_FLOOR_CR
    return share(b.measures["above_200"][liquid]), median(b.measures["rel_6m"][liquid])


def regime_section(panel: Panel, data: D.MarketData, liquid: tuple[float, float], as_of: date) -> Section:
    s = Section("regime", "Market regime")
    src = "ideation.regime_snapshot"
    above, rel_6m = liquid
    now = current_vector(panel, data, above, rel_6m, as_of)
    labels = regime_labels(now)
    live = "computed here from index and price data"
    for name, label in (("trend", "Trend"), ("vol", "Volatility"), ("breadth", "Breadth")):
        v = labels[name]
        s.add(f"now_{name}", f"{label} now", None if v == "n/a" else v, "text", as_of, live)
    s.add("now_narrow_rally", "Narrow rally now", tag(labels["narrow_rally"]), "text", as_of, live)
    s.add("now_macro", "Macro tags now", labels["macro"] or "none", "text", as_of, live)
    s.add("now_above_200", "Share of liquid stocks above the 200-day average", above, "%", as_of, live)
    s.add("floor", "Daily traded value floor for liquid stocks", ADV_FLOOR_CR, "cr", as_of, "model settings")
    s.add("now_gap", "Nifty 500 from its 200-day average", now["n500_ma200_gap"] * 100, "%+", as_of, live)
    s.add("now_slope", "Change of that average over three months", now["n500_ma200_slope_63d"] * 100, "%+", as_of, live)
    s.add("now_vix_pct", "India VIX position in its three-year range", now["vix_pct_3y"], "%", as_of, live)
    s.say(
        "Now: trend {regime.now_trend}, volatility {regime.now_vol}, breadth {regime.now_breadth}. These are "
        "computed from current data with the model's rules."
    )
    s.say("Narrow rally: {regime.now_narrow_rally}. Macro tags: {regime.now_macro}.")
    s.say(
        "Breadth here is the {regime.now_above_200} of stocks above the 200-day average among those trading at "
        "least {regime.floor} a day."
    )
    s.say(
        "The Nifty 500 is {regime.now_gap} from its 200-day average, which moved {regime.now_slope} over three months."
    )
    s.lines.extend(MEANING)
    stored = data.regime
    if stored.empty:
        s.gaps.append(Gap("regime.stored", "Stored model regime", "no stored regime up to the price date"))
        return s
    head = stored.iloc[0]
    day, metrics, lab = head["as_of"], head["metrics"], head["labels"]
    age = sessions_after(panel.sessions, day)
    note = stale_note(age, MAX_AGE_SESSIONS["regime"], "sessions")
    s.add("date", "Date of the stored regime", day, "date", day, src, note)
    s.add("age", "Sessions since the stored regime", age, "n", day, src, note)
    for name, label in (("trend", "Trend"), ("vol", "Volatility"), ("breadth", "Breadth")):
        v = lab.get(name)
        s.add(name, f"Stored {label.lower()}", None if v in (None, "n/a") else v, "text", day, src, note)
    s.add("narrow_rally", "Stored narrow rally", tag(lab.get("narrow_rally")), "text", day, src, note)
    s.add("macro", "Stored macro tags", lab.get("macro") or "none", "text", day, src, note)
    num = {k: float("nan") if v is None else float(v) for k, v in metrics.items()}
    for key, label, field_, scale, unit in (
        ("gap", "Nifty 500 from its 200-day average", "n500_ma200_gap", 100, "%+"),
        ("slope", "200-day average over three months", "n500_ma200_slope_63d", 100, "%+"),
        ("vix", "India VIX", "vix", 1, "ratio"),
        ("vix_pct", "India VIX position in three-year range", "vix_pct_3y", 1, "%"),
        ("above_200", "Share above the 200-day average", "pct_above_200dma", 1, "%"),
    ):
        s.add(key, label, num.get(field_, float("nan")) * scale, unit, day, src, note)
    s.say(
        "The model's last stored regime, dated {regime.date}, was: trend {regime.trend}, volatility {regime.vol}, "
        "breadth {regime.breadth}, narrow rally {regime.narrow_rally}, macro tags {regime.macro}."
    )
    s.say(
        "Behind it: Nifty 500 {regime.gap} from its 200-day average (average moved {regime.slope}), India VIX "
        "{regime.vix} at the {regime.vix_pct} mark of its range, {regime.above_200} of stocks above the 200-day "
        "average."
    )
    if note:
        s.say(
            "That stored regime is stale: {regime.age} sessions have passed since it, so read the current labels "
            "instead."
        )
    earlier = stored[stored["as_of"] < day]
    if earlier.empty:
        s.gaps.append(Gap("regime.change", "Change since the previous stored date", "only one date is stored"))
        return s
    prev = earlier.iloc[0]
    changed = [
        f"{k} from {prev['labels'].get(k)} to {lab.get(k)}"
        for k in ("trend", "vol", "breadth", "narrow_rally", "macro")
        if prev["labels"].get(k) != lab.get(k)
    ]
    s.add("previous_date", "Previous stored date", prev["as_of"], "date", prev["as_of"], src)
    s.add(
        "changes",
        "Changes since the previous stored date",
        names_list(changed) or "no label changed",
        "text",
        day,
        src,
        note,
    )
    s.say("Between {regime.previous_date} and {regime.date}: {regime.changes}.")
    return s


# ── flows ────────────────────────────────────────────────────────────────────────────────────────────────────────
ROUTES = {"Sub-total": "total", "Stock Exchange": "exchange", "Primary market & others": "primary"}
NOT_SECTORS = ("Sovereign", "Others")


def daily_flows(fpi: pd.DataFrame, sessions: np.ndarray, n: int) -> tuple[dict[str, float], int]:
    """Sums by route over the last ``n`` price sessions, and how many of those sessions the file reports."""
    want = {d.item() for d in sessions[-n:]}
    x = fpi[fpi["date"].isin(want)]
    have = int(x.loc[x["route"] == "Sub-total", "date"].nunique())
    if have < DAILY_COVERAGE * n:
        return {}, have
    total = x.groupby("route")["net_cr"].sum()
    return {key: float(total.get(route, np.nan)) for route, key in ROUTES.items()}, have


def half_month_ends(after: date, to: date) -> list[date]:
    """The 15th and the last day of each month in (after, to]."""
    out = []
    y, m = after.year, after.month
    while date(y, m, 1) <= to:
        for d in (date(y, m, 15), date(y, m, calendar.monthrange(y, m)[1])):
            if after < d <= to:
                out.append(d)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def fortnight_totals(fpi: pd.DataFrame) -> pd.Series:
    """Net equity flow of each fortnight, summed over sectors (not Sovereign). A missing report is recovered from the
    next one's ``net_prev``."""
    x = fpi[fpi["sector"] != "Sovereign"]
    by = x.groupby(["report_date", "measure"])["inr_cr"].sum().unstack()
    if by.empty or "net_curr" not in by:
        return pd.Series(dtype=float)
    out = by["net_curr"].dropna().to_dict()
    for day, row in by.iterrows():
        before = half_month_ends(day - timedelta(days=45), day - timedelta(days=1))[-1]
        if before not in out and not is_missing(row.get("net_prev")):
            out[before] = row["net_prev"]
    return pd.Series(out, dtype=float).sort_index()


def flows_section(panel: Panel, data: D.MarketData, as_of: date) -> Section:
    s = Section("flows", "Foreign equity flows")
    daily, sector = data.fpi_daily, data.fpi_sector
    src = "macro.fpi_flow_daily"
    last = daily["date"].max() if len(daily) else None
    if last is None:
        s.gaps.append(Gap("flows.daily", "Daily foreign flows", "no daily flow data"))
    else:
        note = stale_note(sessions_after(panel.sessions, last), MAX_AGE_SESSIONS["fpi_daily"], "sessions")
        s.add("daily_date", "Latest day of the daily flow data", last, "date", last, src, note)
        for n in (5, 20):
            sums, have = daily_flows(daily, panel.sessions, n)
            s.add(f"s{n}_days", f"Sessions reported of the last {n}", have, "n", last, src, note)
            s.add(f"s{n}_of", f"Sessions in the {n}-session window", n, "n", last, src, note)
            for key, label in (("total", "all"), ("exchange", "on the exchange"), ("primary", "primary market")):
                s.add(
                    f"s{n}_{key}",
                    f"Net foreign equity flow {label}, {n} sessions",
                    sums.get(key, np.nan),
                    "cr",
                    last,
                    src,
                    note,
                    reason="too few of the sessions are reported",
                )
            s.say(
                f"Last {n}-session window: foreign investors' net equity flow was {{flows.s{n}_total}}, of which "
                f"{{flows.s{n}_exchange}} on the exchange and {{flows.s{n}_primary}} in the primary market and "
                f"other routes ({{flows.s{n}_days}} of {{flows.s{n}_of}} sessions reported)."
            )
        if min(s.get("s5_days"), s.get("s20_days") / 4) < 5:
            s.lines.append(
                "The daily file has missing days, so these sums cover only the reported ones and can differ widely "
                "from the full flow. The fortnightly figures are the fuller measure."
            )
    fort = fortnight_totals(sector)
    fsrc = "macro.fpi_sector_fortnightly"
    if fort.empty:
        s.gaps.append(Gap("flows.fortnights", "Fortnightly foreign flows", "no fortnightly data"))
        return s
    end = fort.index[-1]
    note = stale_note((as_of - end).days, MAX_AGE_DAYS["fpi_sector"], "days")
    s.add("sector_date", "Latest fortnight reported", end, "date", end, fsrc, note)
    s.add("fortnight", "Net foreign equity flow, latest fortnight", fort.iloc[-1], "cr", end, fsrc, note)
    last6 = half_month_ends(end - timedelta(days=100), end)[-6:]
    have6 = fort.reindex(last6).dropna()
    s.add(
        "m3",
        "Net foreign equity flow, last three months",
        have6.sum() if len(have6) == 6 else np.nan,
        "cr",
        end,
        fsrc,
        note,
        reason="a fortnight is missing",
    )
    year = half_month_ends(date(as_of.year - 1, 12, 31), end)
    got = fort.reindex(year).dropna()
    if len(got):
        s.add("ytd", "Net foreign equity flow, calendar year", got.sum(), "cr", end, fsrc, note)
        s.add("ytd_have", "Fortnights in the calendar year figure", len(got), "n", end, fsrc, note)
        s.add("ytd_of", "Fortnights ended this calendar year", len(year), "n", end, fsrc, note)
    else:
        s.gaps.append(Gap("flows.ytd", "Calendar year flow", "no fortnight of this year is reported"))
    s.say(
        "From the fortnightly sector file, to {flows.sector_date}: {flows.fortnight} in the latest fortnight, "
        "{flows.m3} over three months and {flows.ytd} in the calendar year ({flows.ytd_have} of {flows.ytd_of} "
        "fortnights available)."
    )
    latest = sector[(sector["report_date"] == end) & (sector["measure"] == "net_curr")]
    by = latest[~latest["sector"].isin(NOT_SECTORS)].groupby("sector")["inr_cr"].sum().sort_values(ascending=False)
    top_in, top_out = by[by > 0].head(5), by[by < 0].sort_values().head(5)
    rows = [["Inflow", k, v] for k, v in top_in.items()] + [["Outflow", k, v] for k, v in top_out.items()]
    s.tables.append(
        Table(
            "flows_sector",
            "Largest sector flows, latest fortnight",
            ["Direction", "Sector", "Net flow"],
            rows,
            ["text", "text", "cr"],
            end,
            fsrc,
        )
    )
    for key, label, x in (("top_in", "Largest sector inflow", top_in), ("top_out", "Largest sector outflow", top_out)):
        if len(x):
            s.add(f"{key}_name", f"{label}: sector", x.index[0], "text", end, fsrc, note)
            s.add(key, label, x.iloc[0], "cr", end, fsrc, note)
    s.say("Largest inflow: {flows.top_in_name} ({flows.top_in}).")
    s.say("Largest outflow: {flows.top_out_name} ({flows.top_out}).")
    return s


# ── rates and macro ──────────────────────────────────────────────────────────────────────────────────────────────
RATES = (
    ("vix", D.INDIA_VIX, "India VIX", "ratio", "points"),
    ("us_vix", D.US_VIX, "US VIX", "ratio", "points"),
    ("us10y", D.US10Y, "US 10-year yield, %", "ratio", "bp"),
    ("inr", D.USDINR, "Rupees per dollar", "ratio", "pct"),
    ("wti", D.CRUDE, "WTI crude, dollars a barrel", "ratio", "pct"),
    ("gold", D.GOLD, "Gold, dollars an ounce", "ratio", "pct"),
)
CHANGE = {"points": ("ratio+", lambda a, b: a - b), "bp": ("bp+", lambda a, b: (a - b) * 100), "pct": ("%+", pct)}
MACRO = (
    ("cpi", D.CPI, "Consumer price inflation, year on year", False),
    ("iip", D.IIP, "Industrial production growth, year on year", False),
    ("wpi", D.WPI, "Wholesale price inflation, year on year", True),
)


def rates_section(data: D.MarketData, as_of: date) -> Section:
    s = Section("rates", "Volatility, rates, currency and commodities")
    src = "macro.series_daily"
    rows = []
    for key, code, label, unit, how in RATES:
        x = data.series[data.series["code"] == code]
        if x.empty:
            s.gaps.append(Gap(f"rates.{key}", label, "no data"))
            continue
        day = x["date"].iloc[-1]
        note = stale_note((as_of - day).days, MAX_AGE_DAYS["rate"], "days")
        cunit, fn = CHANGE[how]
        s.add(key, label, x["value"].iloc[-1], unit, day, src, note)
        moves = []
        for span, days in (("1m", 30), ("3m", 91)):
            new, old = change_since(x, days)
            v = fn(new, old)
            s.add(f"{key}_{span}", f"{label}: change, {span}", v, cunit, day, src, note)
            moves.append("" if is_missing(v) else fmt(v, cunit) + (" pts" if how == "points" else ""))
        p = percentile(x["value"], x["date"], as_of)
        s.add(f"{key}_pct", f"{label}: position in three years", p, "%", day, src, note, reason="under three years")
        rows.append([label, day, float(x["value"].iloc[-1]), *moves, p])
    s.tables.append(
        Table(
            "rates",
            "Levels and changes",
            ["Series", "Last", "Level", "1 month", "3 months", "Position in 3 years"],
            rows,
            ["text", "date", "ratio", "text", "text", "%"],
            as_of,
            src,
            "Position is the share of the last three years' values at or below the latest",
        )
    )
    s.say("India VIX is {rates.vix}, at the {rates.vix_pct} mark of its three-year range.")
    s.say(
        "Rupees per dollar: {rates.inr}, {rates.inr_3m} over 3 months (a fall means a stronger rupee). WTI crude "
        "moved {rates.wti_3m} over the same time and the US 10-year yield {rates.us10y_3m}."
    )
    macro_rows(s, data, as_of)
    return s


def macro_rows(s: Section, data: D.MarketData, as_of: date) -> None:
    """Monthly Indian macro, always with its month; flagged when older than a normal release lag."""
    src = "macro.series_monthly"
    rows = []
    for key, code, label, is_index in MACRO:
        x = data.monthly[data.monthly["code"] == code].sort_values("period")
        if x.empty:
            s.gaps.append(Gap(f"rates.{key}", label, "no data"))
            continue
        month = x["period"].iloc[-1]
        value = float(x["value"].iloc[-1])
        if is_index:
            year_ago = x[x["period"] == month.replace(year=month.year - 1)]["value"]
            value = pct(value, float(year_ago.iloc[0])) if len(year_ago) else float("nan")
        end = date(month.year, month.month, calendar.monthrange(month.year, month.month)[1])
        age = (as_of - end).days
        note = stale_note(age, MAX_AGE_DAYS["monthly"], "days")
        s.add(key, label, value, "%", end, src, note)
        s.add(f"{key}_month", f"{label}: month", month_text(month), "text", end, src, note)
        rows.append([label, month_text(month), value, "stale" if note else "current"])
    s.tables.append(
        Table(
            "macro",
            "Monthly Indian macro (not current where marked stale)",
            ["Series", "Month", "Value", "Status"],
            rows,
            ["text", "text", "%", "text"],
            as_of,
            src,
        )
    )
    for key, words in (
        ("cpi", "Consumer inflation"),
        ("iip", "Industrial production growth"),
        ("wpi", "Wholesale inflation"),
    ):
        f = next((f for f in s.facts if f.key == f"rates.{key}"), None)
        if f is not None and f.note:
            s.say(
                f"{words} was {{rates.{key}}} in {{rates.{key}_month}}, the last month held: stale, not a current "
                f"reading."
            )


# ── quarterly numbers ────────────────────────────────────────────────────────────────────────────────────────────
def month_end(ym: int) -> date:
    y, m = divmod(ym - 1, 12)
    return date(y, m + 1, calendar.monthrange(y, m + 1)[1])


def ym_of(d: date) -> int:
    return d.year * 12 + d.month


def quarterly(facts: pd.DataFrame) -> pd.DataFrame:
    """(company_id, ym) -> rev, np, ebitda. Profit is the one the table uses: without one-offs, then the owners'."""
    x = facts[(facts["kind"] == "Q") & facts["alias"].isin(["rev", "ebitda", "np", "np_own", "np_pe"])]
    ym = np.array([ym_of(d) for d in x["period_end"]], dtype=int)
    w = x.assign(ym=ym).pivot_table(index=["company_id", "ym"], columns="alias", values="value", aggfunc="last")
    w = w.reindex(columns=["rev", "ebitda", "np", "np_own", "np_pe"])
    w["np"] = w["np_pe"].fillna(w["np_own"]).fillna(w["np"])
    return w[["rev", "ebitda", "np"]]


def quarter_metrics(q: pd.DataFrame, ids: pd.Index, lender: pd.Series, ym: int) -> pd.DataFrame:
    """Year-on-year measures of one quarter. Growth from zero or a loss is absent."""

    def at(k: int) -> pd.DataFrame:
        part = q[q.index.get_level_values("ym") == k].droplevel("ym")
        return part.reindex(ids).astype(dict.fromkeys(("rev", "ebitda", "np"), float))  # Decimals and None otherwise

    new, old = at(ym), at(ym - 12)
    out = pd.DataFrame(index=ids)
    for name in ("rev", "np"):
        a, b = new[name].to_numpy(float), old[name].to_numpy(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"{name}_g"] = np.where(b > 0, (a - b) / b * 100, np.nan)
        out[f"{name}_up"] = flag(a > b, a, b)
    with np.errstate(invalid="ignore", divide="ignore"):
        m1 = np.where(new["rev"] > 0, new["ebitda"] / new["rev"] * 100, np.nan)
        m0 = np.where(old["rev"] > 0, old["ebitda"] / old["rev"] * 100, np.nan)
    bank = lender.reindex(ids).fillna(False).to_numpy(dtype=bool)
    out["margin_bp"] = np.where(bank, np.nan, (m1 - m0) * 100)
    out["margin_up"] = flag(out["margin_bp"].to_numpy() > 0, out["margin_bp"].to_numpy())
    out["reported"] = new["np"].notna().to_numpy()
    return out


def quarter_ends(table: pd.DataFrame) -> pd.Series:
    """``q_end`` as plain dates (None when unknown): the base read back from disk holds timestamps."""
    return pd.Series([None if pd.isna(x) else pd.Timestamp(x).date() for x in table["q_end"]], table.index, object)


def latest_quarter(table: pd.DataFrame) -> date | None:
    ends = quarter_ends(table).dropna()
    return ends.mode().max() if len(ends) else None


def results_stats(m: pd.DataFrame) -> dict[str, float]:
    return {
        "n": float(m["reported"].sum()),
        "rev_up": share(m["rev_up"]),
        "np_up": share(m["np_up"]),
        "rev_g": median(m["rev_g"]),
        "np_g": median(m["np_g"]),
        "margin_up": share(m["margin_up"]),
    }


# ── sectors ──────────────────────────────────────────────────────────────────────────────────────────────────────
def sectors_section(base: Any, panel: Panel, data: D.MarketData, q: pd.DataFrame, as_of: date) -> Section:
    s = Section("sectors", "Sectors (industry groups)")
    table = base.table
    end = latest_quarter(table)
    now = table.index[quarter_ends(table) == end] if end else table.index[:0]
    metrics = quarter_metrics(q, now, table["lender"], ym_of(end)) if end else pd.DataFrame()
    above = pd.Series(np.nan, panel.ids)
    mean = pd.DataFrame(panel.filled[-200:]).mean().to_numpy()
    last = panel.filled[-1]
    above[:] = np.where(panel.traded(200), flag(last > mean, last, mean), np.nan)
    rotation = data.rotation
    rot_day, rot_note = None, ""
    if len(rotation):
        rotation = rotation[rotation["run_id"] == rotation["run_id"].max()].set_index("group_code")
        rot_day = rotation["as_of"].iloc[0]
        rot_note = stale_note(sessions_after(panel.sessions, rot_day), MAX_AGE_SESSIONS["rotation"], "sessions")
        s.add(
            "rotation_date",
            "Date of the rotation figures",
            rot_day,
            "date",
            rot_day,
            "ideation.sector_rotation",
            rot_note,
        )
    else:
        s.gaps.append(Gap("sectors.rotation", "Sector rotation", "no stored rotation up to the price date"))
    fpi = data.fpi_sector
    flow_day, flow = None, pd.Series(dtype=float)
    if len(fpi):
        flow_day = fpi["report_date"].max()
        x = fpi[(fpi["report_date"] == flow_day) & (fpi["measure"] == "net_curr")]
        # the FPI sector names are the exchange's industry names, identical to the table's industry groups
        flow = x[~x["sector"].isin(NOT_SECTORS)].groupby("sector")["inr_cr"].sum()
    market_rows, result_rows = [], []
    stats: dict[str, dict[str, float]] = {}
    for group, ids in table.groupby("industry_group").groups.items():
        rot = rotation.loc[group] if rot_day and group in rotation.index else None
        rets = {k: median(table.loc[ids, f"ret_{k}"]) for k in ("1m", "3m", "12m")}
        a200 = share(above.reindex(ids).dropna())
        in_q = metrics.reindex(ids.intersection(now)) if end else None
        res = results_stats(in_q) if in_q is not None else {}
        margin = median(in_q["margin_bp"]) if in_q is not None else float("nan")
        pe = median(table.loc[ids, "pe"])
        market_rows.append(
            [
                group,
                len(ids),
                rot["quadrant"] if rot is not None else None,
                rot["rs_ratio"] if rot is not None else None,
                rot["rs_mom"] if rot is not None else None,
                rets["1m"],
                rets["3m"],
                rets["12m"],
                a200,
                flow.get(group, np.nan),
            ]
        )
        result_rows.append([group, len(ids), pe, res.get("rev_g"), res.get("np_g"), res.get("np_up"), margin])
        stats[group] = {"n": float((above.reindex(ids).notna()).sum()), "above_200": a200, "ret_3m": rets["3m"]}
    market_rows.sort(key=lambda r: -np.nan_to_num(r[6], nan=-1e9))
    order = {r[0]: i for i, r in enumerate(market_rows)}
    result_rows.sort(key=lambda r: order[r[0]])
    note = "Sorted by 3-month return; returns include dividends; blank means fewer than 8 companies or no data"
    if rot_note:
        note += f"; rotation columns are {rot_note} (dated {fmt(rot_day)})"
    cols = [
        "Industry group",
        "Companies",
        "Rotation",
        "Relative strength",
        "Momentum",
        "Median 1 month",
        "Median 3 months",
        "Median 12 months",
        "Above 200-day",
        "Foreign flow, latest fortnight",
    ]
    units = ["text", "n", "text", "ratio", "ratio", "%+", "%+", "%+", "%", "cr"]
    src = "lake prices; ideation.sector_rotation; macro.fpi_sector_fortnightly"
    if flow_day:
        note += f"; foreign flow is for the fortnight to {fmt(flow_day)}"
    s.tables.append(Table("sectors_market", "Price behaviour", cols, market_rows, units, as_of, src, note))
    cols = [
        "Industry group",
        "Companies",
        "Median P/E",
        "Median revenue growth",
        "Median profit growth",
        "Share growing profit",
        "Median margin change",
    ]
    s.tables.append(
        Table(
            "sectors_results",
            "Valuation and latest quarter",
            cols,
            result_rows,
            ["text", "n", "x", "%+", "%+", "%", "bp+"],
            as_of,
            "lake statements and prices",
            "Growth and margin are year on year for companies that reported the latest quarter"
            + (f" (to {fmt(end)})" if end else ""),
        )
    )
    if rot_day and len(rotation):
        for quad in ("Leading", "Lagging", "Improving", "Weakening"):
            got = sorted(rotation.index[rotation["quadrant"] == quad])
            s.add(
                quad.lower(),
                f"Groups in the {quad} quadrant",
                names_list(got) or "none",
                "text",
                rot_day,
                "ideation.sector_rotation",
                rot_note,
            )
    ranked = sorted((v["ret_3m"], g) for g, v in stats.items() if np.isfinite(v["ret_3m"]))
    if len(ranked) >= 2:
        for key, label, (ret, group) in (("best", "Best", ranked[-1]), ("worst", "Worst", ranked[0])):
            s.add(f"{key}_name", f"{label} group over 3 months", group, "text", as_of, "lake prices")
            s.add(f"{key}_3m", f"{label} group's median return, 3 months", ret, "%+", as_of, "lake prices")
    big = {g: v for g, v in stats.items() if v["n"] >= T["sector_members"] and np.isfinite(v["above_200"])}
    crowded = sorted(g for g, v in big.items() if v["above_200"] >= T["crowded_sector"])
    washed = sorted(g for g, v in big.items() if v["above_200"] <= T["washed_sector"])
    for key, label, got in (
        ("crowded", "Groups with most stocks in uptrends", crowded),
        ("washed", "Groups with most stocks in downtrends", washed),
    ):
        if got:
            s.add(key, label, names_list(got), "text", as_of, "lake prices")
    s.say(
        "Over 3 months the highest median stock return was in {sectors.best_name} ({sectors.best_3m}) and the "
        "lowest in {sectors.worst_name} ({sectors.worst_3m})."
    )
    if rot_note:
        s.say(
            "The rotation, relative strength and momentum columns date from {sectors.rotation_date} and are "
            "stale: judge current strength by the return columns."
        )
    else:
        s.say("Leading in rotation: {sectors.leading}. Lagging: {sectors.lagging}.")
    return s


# ── results season ───────────────────────────────────────────────────────────────────────────────────────────────
def results_section(base: Any, q: pd.DataFrame, as_of: date) -> Section:
    s = Section("results", "Results season")
    table = base.table
    end = latest_quarter(table)
    if end is None:
        s.gaps.append(Gap("results.quarter", "Latest quarter", "no quarterly results in the table"))
        return s
    ym = ym_of(end)
    prev_end = month_end(ym - 3)
    ids = table.index[quarter_ends(table) == end]
    cur = quarter_metrics(q, ids, table["lender"], ym)
    prev = quarter_metrics(q, ids, table["lender"], ym - 3)
    bucket = size_buckets(table["mcap"])
    src = "lake statements"
    s.add("quarter", "Latest quarter", end, "date", end, src)
    s.add("previous", "Quarter before", prev_end, "date", prev_end, src)
    stats, before = results_stats(cur), results_stats(prev)
    for key, label, unit in (
        ("n", "Companies that reported", "n"),
        ("rev_up", "Share with growing revenue", "%"),
        ("np_up", "Share with growing profit", "%"),
        ("rev_g", "Median revenue growth", "%+"),
        ("np_g", "Median profit growth", "%+"),
        ("margin_up", "Share with a wider operating margin", "%"),
    ):
        s.add(key, label, stats[key], unit, end, src)
        if key != "n":
            s.add(f"prev_{key}", f"{label}, quarter before", before[key], unit, prev_end, src)
    s.add("np_up_change", "Change in the share growing profit", stats["np_up"] - before["np_up"], "pp+", end, src)
    cols = [
        "Size by market value",
        "Quarter",
        "Companies",
        "Revenue up",
        "Profit up",
        "Median revenue growth",
        "Median profit growth",
        "Margin up",
    ]
    rows = []
    for key, label in [("all", "All")] + [(k, lab) for k, lab, *_ in BUCKETS]:
        for day, m in ((end, cur), (prev_end, prev)):
            x = m if key == "all" else m[bucket.reindex(m.index) == key]
            v = results_stats(x)
            rows.append([label, day, v["n"], v["rev_up"], v["np_up"], v["rev_g"], v["np_g"], v["margin_up"]])
    s.tables.append(
        Table(
            "results_size",
            "Latest quarter against the one before, same companies",
            cols,
            rows,
            ["text", "date", "n", "%", "%", "%+", "%+", "%"],
            end,
            src,
            "Year-on-year changes; growth from a loss is left out of medians; margins exclude lenders; "
            "each share is over the companies with the figures for both years",
        )
    )
    groups = []
    for group, members in table.loc[ids].groupby("industry_group").groups.items():
        x = cur.reindex(members)
        g = median(x["np_g"])
        if np.isfinite(g):
            groups.append((g, group, int(x["np_g"].notna().sum()), int(x["np_up"].notna().sum()), share(x["np_up"])))
    groups.sort(reverse=True)
    k = min(3, len(groups) // 2)
    if k:
        picked = [("Best", *g) for g in groups[:k]] + [("Worst", *g) for g in groups[::-1][:k]]
        s.tables.append(
            Table(
                "results_groups",
                "Industry groups by median profit growth",
                [
                    "",
                    "Industry group",
                    "Median profit growth",
                    "Companies with a growth figure",
                    "Companies compared",
                    "Profit up",
                ],
                [[a, g, v, n, c, u] for a, v, g, n, c, u in picked],
                ["text", "text", "%+", "n", "n", "%"],
                end,
                src,
            )
        )
        s.add("best_groups", "Best groups by profit growth", names_list([g[1] for g in groups[:k]]), "text", end, src)
        s.add(
            "worst_groups",
            "Weakest groups by profit growth",
            names_list([g[1] for g in groups[::-1][:k]]),
            "text",
            end,
            src,
        )
    s.say(
        "For the quarter to {results.quarter}, {results.n} companies have reported: {results.rev_up} grew revenue "
        "and {results.np_up} grew profit, against {results.prev_rev_up} and {results.prev_np_up} a quarter "
        "earlier."
    )
    s.say(
        "Median revenue growth was {results.rev_g} and median profit growth {results.np_g}; {results.margin_up} "
        "widened operating margin."
    )
    s.say("Median profit growth was highest in {results.best_groups}.")
    s.say("It was lowest in {results.worst_groups}.")
    return s


# ── management tone ──────────────────────────────────────────────────────────────────────────────────────────────
def recent_calls(tone: pd.DataFrame, as_of: date) -> pd.DataFrame:
    """Each company's latest call of the last 100 days, with its change against that company's previous call."""
    t = tone[tone["read_ok"] == True]  # noqa: E712
    t = t[t["available_from"].notna()]
    t = t[[a <= as_of for a in t["available_from"]]]
    if t.empty:
        return pd.DataFrame(columns=["company_id", "call_date", "tone_net", "d_tone", "d_guide"])
    t = t.drop_duplicates(["company_id", "doc_date"], keep="last")
    t = add_deltas(t)
    call = [f if not is_missing(f) else d for f, d in zip(t["filed_date"], t["doc_date"], strict=True)]
    t = t.assign(call_date=call)
    t = t[[as_of - timedelta(days=TONE_WINDOW_DAYS) < c <= as_of for c in t["call_date"]]]
    return t.sort_values(["company_id", "call_date"]).drop_duplicates("company_id", keep="last")


def tone_section(base: Any, data: D.MarketData, as_of: date) -> Section:
    s = Section("tone", "Management tone on earnings calls")
    src = "word counts on call transcripts (LEX_V1)"
    s.lines.append("No usable news feed is available, so this pack does not cover news.")
    calls = recent_calls(data.tone, as_of)
    if calls.empty:
        s.gaps.append(Gap("tone.calls", "Call tone", "no transcripts in the last 100 days"))
        return s
    newest = max(calls["call_date"])
    note = stale_note((as_of - newest).days, MAX_AGE_DAYS["tone"], "days")
    s.add("newest", "Newest call", newest, "date", newest, src, note)
    s.add("calls", "Companies with a call in the window", len(calls), "n", newest, src, note)
    s.add("median", "Median net tone", median(calls["tone_net"]), "ratio+", newest, src, note)
    s.add("change", "Median change in net tone", median(calls["d_tone"]), "ratio+", newest, src, note)
    s.add("guide_change", "Median change in guidance tone", median(calls["d_guide"]), "ratio+", newest, src, note)
    end = latest_quarter(base.table)
    if data.tone_built and end:
        s.add("built", "Date the transcript file was built", data.tone_built, "date", data.tone_built, src)
        reported = int((quarter_ends(base.table) == end).sum())
        s.add("reported", "Companies that reported the latest quarter", reported, "n", as_of, "lake statements")
        if (as_of - data.tone_built).days > MAX_AGE_DAYS["rate"]:
            s.say(
                "The transcript file was built on {tone.built} and holds no later calls: these figures cover "
                "{tone.calls} companies, against {tone.reported} that reported the latest quarter."
            )
    group = calls["company_id"].map(base.table["industry_group"])
    rows = []
    for name, x in calls.groupby(group):
        if x["d_tone"].notna().sum() < MIN_COUNT:
            continue
        rows.append([name, len(x), median(x["tone_net"]), median(x["d_tone"]), median(x["d_guide"])])
    rows.sort(key=lambda r: -r[3])
    up = [r for r in rows if r[3] >= TONE_FLAT][:5]
    down = [r for r in rows[::-1] if r[3] <= -TONE_FLAT][:5]
    cols = ["Direction", "Industry group", "Calls", "Median tone", "Change in tone", "Change in guidance"]
    picked = [["Improving", *r] for r in up] + [["Worsening", *r] for r in down]
    s.tables.append(
        Table(
            "tone_groups",
            "Largest changes in tone by industry group",
            cols,
            picked,
            ["text", "text", "n", "ratio+", "ratio+", "ratio+"],
            newest,
            src,
            "Tone runs from -1 to +1; change is against the same company's previous call, 60 to 400 days "
            "earlier; groups with at least 8 companies",
        )
    )
    for key, label, got in (
        ("improving", "Groups with improving tone", up),
        ("worsening", "Groups with worsening tone", down),
    ):
        s.add(key, label, names_list([r[0] for r in got[:3]]) or "none", "text", newest, src, note)
    s.say(
        "Across {tone.calls} companies with a call in the last 100 days, median net tone is {tone.median} and it "
        "moved {tone.change} against each company's previous call (newest call {tone.newest})."
    )
    s.say("Tone improved most in {tone.improving}.")
    s.say("It worsened most in {tone.worsening}.")
    return s


# ── valuation ────────────────────────────────────────────────────────────────────────────────────────────────────
def valuation_universe(table: pd.DataFrame, panel: Panel, as_of: date) -> pd.DataFrame:
    """Companies still trading, with a market value and four recent quarters of profit."""
    end = latest_quarter(table)
    if end is None:
        return table.iloc[:0]
    live = panel.ids[np.isfinite(panel.raw[-5:]).any(axis=0)]
    t = table.loc[table.index.isin(live) & table["mcap"].notna() & table["np_ttm"].notna()]
    return t[[x is not None and x >= month_end(ym_of(end) - 3) for x in quarter_ends(t)]]


def valuation_stats(t: pd.DataFrame) -> dict[str, float]:
    profit = float(t["np_ttm"].sum())
    positive = t[t["np_ttm"] > 0]
    pe = positive["mcap"] / positive["np_ttm"]
    return {
        "n": float(len(t)),
        "agg_pe": float(t["mcap"].sum() / profit) if len(t) >= MIN_COUNT and profit > 0 else float("nan"),
        "median_pe": median(pe),
        "median_pb": median(t["pb"]),
        "high_pe": share(flag(pe.to_numpy() > HIGH_PE, pe.to_numpy())),
        "loss": share(flag(t["np_ttm"].to_numpy() <= 0, t["np_ttm"].to_numpy())),
    }


def valuation_section(base: Any, panel: Panel, as_of: date) -> Section:
    s = Section("valuation", "Valuation")
    table = base.table
    t = valuation_universe(table, panel, as_of)
    src = "lake prices and statements"
    stats = valuation_stats(t)
    total = float(table["mcap"].sum())
    for key, label, unit in (
        ("n", "Companies counted", "n"),
        ("agg_pe", "Aggregate P/E, loss makers included", "x"),
        ("median_pe", "Median P/E of profitable companies", "x"),
        ("median_pb", "Median price to book", "x"),
        ("high_pe", "Share of profitable companies above 50 times earnings", "%"),
        ("loss", "Share of companies making a loss", "%"),
    ):
        s.add(key, label, stats[key], unit, as_of, src)
    s.add("pe_mark", "P/E mark for a very high multiple", HIGH_PE, "x", as_of, "model settings")
    s.add(
        "coverage",
        "Share of total market value counted",
        t["mcap"].sum() / total * 100 if total > 0 else np.nan,
        "%",
        as_of,
        src,
    )
    bucket = size_buckets(table["mcap"]).reindex(t.index)
    cols = [
        "Size by market value",
        "Companies",
        "Aggregate P/E",
        "Median P/E",
        "Median price to book",
        "Above 50 times earnings",
        "Loss makers",
    ]
    fields = ["n", "agg_pe", "median_pe", "median_pb", "high_pe", "loss"]
    rows = []
    for key, label in [("all", "All")] + [(k, lab) for k, lab, *_ in BUCKETS]:
        v = stats if key == "all" else valuation_stats(t[bucket == key])
        rows.append([label, *(v[f] for f in fields)])
    s.tables.append(
        Table(
            "valuation_size",
            "Valuation by size",
            cols,
            rows,
            ["text", "n", "x", "x", "x", "%", "%"],
            as_of,
            src,
            "Profit is the last four quarters without one-off items",
        )
    )
    s.say(
        "Total market value over total last-four-quarter profit, loss makers included, is {valuation.agg_pe} "
        "({valuation.n} companies holding {valuation.coverage} of market value)."
    )
    s.say(
        "The median profitable company trades at {valuation.median_pe} and {valuation.median_pb} book; "
        "{valuation.high_pe} of profitable companies are above {valuation.pe_mark} earnings and "
        "{valuation.loss} of companies make a loss."
    )
    s.lines.append("No history of these figures is held here, so they cannot be called cheap or dear against the past.")
    return s


# ── calendar ─────────────────────────────────────────────────────────────────────────────────────────────────────
def upcoming(events: pd.DataFrame, table: pd.DataFrame, column: str, as_of: date, until: date) -> pd.DataFrame:
    """Events in the window of the largest companies, the earliest one per company, in date order."""
    x = events[[as_of < d <= until for d in events[column]]] if len(events) else events
    x = x.sort_values(column).drop_duplicates("company_id")
    x = x.join(table[["symbol", "name", "mcap"]], on="company_id", how="inner")
    return x.nlargest(TOP_EVENTS, "mcap").sort_values([column, "mcap"], ascending=[True, False])


def calendar_section(base: Any, data: D.MarketData, as_of: date) -> Section:
    s = Section("calendar", "The next two weeks")
    table = base.table
    until = as_of + timedelta(days=CALENDAR_DAYS)
    s.add("until", "End of the window", until, "date", as_of, "calendar")
    s.add("from", "Start of the window", as_of + timedelta(days=1), "date", as_of, "calendar")
    s.say("The window runs from {calendar.from} to {calendar.until}. Result dates are vendor estimates and can move.")
    src = "equity.earnings_event (vendor estimates)"
    results = upcoming(data.earnings, table, "event_date", as_of, until)
    if data.earnings.empty:
        s.gaps.append(Gap("calendar.results", "Result dates", "no future result dates"))
    else:
        s.add("results", "Large companies with an estimated result date in the window", len(results), "n", as_of, src)
        s.say("Estimated result dates in the window, largest companies only: {calendar.results}.")
        big = set(table["mcap"].nlargest(TOP_EVENTS).index)
        later = data.earnings[data.earnings["company_id"].isin(big)]
        if len(later):
            first = min(later["event_date"])
            s.add(
                "first_large", "First estimated result date among the 25 largest companies", first, "date", as_of, src
            )
            s.say("The first estimated result date among the very largest companies is {calendar.first_large}.")
    s.tables.append(
        Table(
            "calendar_results",
            "Estimated result dates",
            ["Date", "Symbol", "Company", "Market value"],
            [[r.event_date, r.symbol, r.name, r.mcap] for r in results.itertuples()],
            ["date", "text", "text", "cr"],
            as_of,
            src,
        )
    )
    src = "equity.corporate_action"
    divs = upcoming(data.dividends, table, "ex_date", as_of, until)
    s.add("dividends", "Large companies going ex-dividend in the window", len(divs), "n", as_of, src)
    s.say("Ex-dividend dates on record in the window, largest companies only: {calendar.dividends}.")
    s.tables.append(
        Table(
            "calendar_dividends",
            "Ex-dividend dates",
            ["Date", "Symbol", "Company", "Dividend a share", "Yield on last close"],
            [
                [
                    r.ex_date,
                    r.symbol,
                    r.name,
                    r.value,
                    r.value / table.at[r.company_id, "close"] * 100 if table.at[r.company_id, "close"] > 0 else np.nan,
                ]
                for r in divs.itertuples()
            ],
            ["date", "text", "text", "inr", "%"],
            as_of,
            src,
        )
    )
    days = sorted(d for d in HOLIDAYS_2027 if as_of < d <= until)
    if days:
        s.add(
            "holidays",
            "Market holidays in the window",
            "; ".join(f"{fmt(d)} ({HOLIDAYS_2027[d]})" for d in days),
            "text",
            as_of,
            "NSE holiday list",
        )
        s.say("Market holidays: {calendar.holidays}.")
    if (as_of + timedelta(days=1)).year < HOLIDAY_YEAR:
        s.say("The holiday list for the rest of this year is not loaded: check holidays before trading.")
    if not days and until.year == HOLIDAY_YEAR:
        s.say("The new year's holiday list has no holiday up to {calendar.until}.")
    return s


# ── summary rules ────────────────────────────────────────────────────────────────────────────────────────────────
def fresh(d: Dossier, *keys: str) -> list[Any] | None:
    """The values of facts, or None when one is missing or stale."""
    out = []
    for k in keys:
        f = next((f for f in d.facts() if f.key == k), None)
        if f is None or f.note.startswith("stale"):
            return None
        out.append(f.value)
    return out


def rule_trend(d: Dossier) -> str | None:
    v = fresh(d, "regime.now_trend")
    if v and v[0] == "Down":
        return (
            "The index trend is down (Nifty 500 {regime.now_gap} from a falling 200-day average): add in stages "
            "rather than all at once."
        )
    if v and v[0] == "Up":
        return (
            "The index trend is up (Nifty 500 {regime.now_gap} from a rising 200-day average): buying with the "
            "trend is supported."
        )
    return None


def rule_breadth(d: Dossier) -> str | None:
    v = fresh(d, "breadth.above_200")
    if not v:
        return None
    sizes = fresh(d, "breadth.above_200_large", "breadth.above_200_rest")
    if sizes:
        large, rest = sizes
        if large - rest >= T["size_gap"] and rest < T["weak_breadth"]:
            return (
                "Breadth splits by size: {breadth.above_200_large} of the largest hundred companies are above their "
                "200-day average against {breadth.above_200_rest} of those ranked below the first five hundred "
                "({breadth.above_200} of all). The weakness is mainly in smaller companies, where each new purchase "
                "needs its own uptrend or a clear reason."
            )
        if rest - large >= T["size_gap"] and large < T["weak_breadth"]:
            return (
                "Breadth splits by size: only {breadth.above_200_large} of the largest hundred companies are above "
                "their 200-day average against {breadth.above_200_rest} of those ranked below the first five "
                "hundred. The weakness is mainly in large companies."
            )
    if v[0] <= T["washed_out"]:
        return (
            "Only {breadth.above_200} of stocks are above their 200-day average, a washed-out market: buy only "
            "businesses you would hold through further falls."
        )
    if v[0] < T["weak_breadth"]:
        return (
            "Only {breadth.above_200} of stocks are above their 200-day average: most are in downtrends, so each "
            "new purchase needs its own uptrend or a clear reason."
        )
    if v[0] >= T["stretched"]:
        return (
            "{breadth.above_200} of stocks are above their 200-day average, a stretched market: avoid chasing "
            "extended prices."
        )
    if v[0] > T["broad_breadth"]:
        return "Participation is broad ({breadth.above_200} above the 200-day average): more stocks are worth a look."
    return None


def rule_divergence(d: Dossier) -> str | None:
    v = fresh(d, "breadth.rel_3m")
    if not v:
        return None
    large = fresh(d, "breadth.rel_3m_large")
    if v[0] <= -T["divergence"]:
        if large and large[0] > -T["divergence"]:
            return (
                "Breadth is narrower than the index among smaller companies: over 3 months the median stock's "
                "return trailed the Nifty 500's (gap {breadth.rel_3m} for all, {breadth.rel_3m_large} for the "
                "largest hundred), so the index level says little about smaller holdings."
            )
        return (
            "Breadth is narrower than the index: over 3 months the median stock's return trailed the Nifty "
            "500's (gap {breadth.rel_3m}), so the index level overstates how most holdings are doing."
        )
    if v[0] >= T["divergence"]:
        return (
            "Over 3 months the median stock's return beat the Nifty 500's (gap {breadth.rel_3m}): gains reach "
            "beyond the largest names, which favours stock picking."
        )
    return None


def rule_volatility(d: Dossier) -> str | None:
    v = fresh(d, "rates.vix", "rates.vix_pct", "breadth.above_50")
    if not v:
        return None
    vix, position, above = v
    if position > T["stress_vix_pct"] or vix > T["stress_vix"]:
        return (
            "India VIX is high for recent years ({rates.vix}, {rates.vix_pct} mark): use smaller position sizes "
            "and wider room for price swings."
        )
    if position < T["calm_vix_pct"] and above < T["soft_breadth_50"]:
        large = " ({breadth.above_50_large} of the largest hundred)" if fresh(d, "breadth.above_50_large") else ""
        return (
            "Volatility is calm (India VIX {rates.vix}) while only {breadth.above_50} of all stocks hold their "
            "50-day average" + large + ": the calm does not reflect the wider market."
        )
    return None


def rule_flows(d: Dossier) -> str | None:
    v = fresh(d, "flows.s20_exchange", "flows.m3")
    if not v or abs(v[0]) < T["flow_cr"]:
        return None
    recent, quarter = v
    head = "Over 20 sessions ({flows.s20_days} reported) foreign investors' exchange flow was {flows.s20_exchange}"
    week = fresh(d, "flows.s5_exchange")
    turn = "; the last 5 sessions ran the other way ({flows.s5_exchange})" if week and week[0] * recent < 0 else ""
    if recent > 0 > quarter:
        tail = " against {flows.m3} over three months: flows have turned up, a support for large companies"
    elif recent < 0 < quarter:
        tail = " against {flows.m3} over three months: flows have turned down, a headwind for large companies"
    elif recent < 0:
        tail = ": sustained foreign selling has been a headwind for large companies"
    else:
        tail = ": foreign buying has been supporting large companies"
    return head + tail + turn + "."


def rule_highs_lows(d: Dossier) -> str | None:
    v = fresh(d, "breadth.highs_20", "breadth.lows_20")
    if not v or v[1] < MIN_COUNT or v[1] <= T["lows_over_highs"] * v[0]:
        return None
    head = "New 52-week lows ({breadth.lows_20}) outnumber new highs ({breadth.highs_20}) over 20 sessions"
    large = fresh(d, "breadth.highs_20_large", "breadth.lows_20_large")
    if large and large[1] <= large[0]:
        return head + (
            ", but not among the largest hundred companies ({breadth.highs_20_large} highs, "
            "{breadth.lows_20_large} lows): wait for a base before buying smaller companies at their lows."
        )
    return head + ": wait for a base before buying companies at their lows."


def rule_sectors(d: Dossier) -> str | None:
    crowded, washed = fresh(d, "sectors.crowded"), fresh(d, "sectors.washed")
    if crowded and washed:
        return (
            "Most stocks in {sectors.crowded} are in uptrends (watch for crowding); most in {sectors.washed} are "
            "in downtrends (do not buy on cheapness alone)."
        )
    if crowded:
        return "Most stocks in {sectors.crowded} are in uptrends: watch for crowding and do not chase."
    if washed:
        return "Most stocks in {sectors.washed} are in downtrends: cheapness alone is no reason to buy there."
    return None


def rule_earnings(d: Dossier) -> str | None:
    v = fresh(d, "results.np_up_change")
    if v and v[0] >= T["growth_shift"]:
        return (
            "Earnings breadth improved: {results.np_up} of companies grew profit, {results.np_up_change} on the "
            "quarter before, which supports buying companies with rising profit."
        )
    if v and v[0] <= -T["growth_shift"]:
        return (
            "Earnings breadth weakened: {results.np_up} of companies grew profit, {results.np_up_change} on the "
            "quarter before, so check each company's latest quarter closely."
        )
    return None


def rule_valuation(d: Dossier) -> str | None:
    v = fresh(d, "valuation.high_pe")
    if v and v[0] >= T["expensive_tail"]:
        return (
            "{valuation.high_pe} of profitable companies trade above {valuation.pe_mark} earnings: a disappointment "
            "can cost a lot there, so ask what growth the price already assumes."
        )
    return None


def rule_macro(d: Dossier) -> str | None:
    crude, rupee = fresh(d, "rates.wti_3m"), fresh(d, "rates.inr_3m")
    if crude and crude[0] > T["crude_3m"]:
        return (
            "Crude rose {rates.wti_3m} in 3 months: check input costs for fuel users, paints, airlines and chemicals."
        )
    if rupee and rupee[0] > T["rupee_3m"]:
        return (
            "The rupee weakened {rates.inr_3m} in 3 months: helpful for exporters, costly for importers and "
            "foreign-currency borrowers."
        )
    return None


RULES: tuple[Callable[[Dossier], str | None], ...] = (
    rule_trend,
    rule_breadth,
    rule_divergence,
    rule_highs_lows,
    rule_volatility,
    rule_flows,
    rule_earnings,
    rule_sectors,
    rule_valuation,
    rule_macro,
)
QUIET = "No market-wide condition crossed a threshold this week: let the single-stock evidence decide."


def summary_section(d: Dossier) -> Section:
    s = Section("summary", "Summary")
    for rule in RULES:
        if len(s.lines) >= T["max_sentences"]:
            break
        text = rule(d)
        if text:
            s.say(text, d)
    if not s.lines:
        s.lines.append(QUIET)
    return s


def build_market(base: Any, data: D.MarketData) -> Dossier:
    """The market dossier as of the base's price date; the summary comes first."""
    as_of = base.as_of
    d = Dossier(company_id=0, symbol="MARKET", name="Indian market", as_of=as_of)
    panel = build_panel(base)
    q = quarterly(base.facts)
    b = breadth_measures(panel, index_levels(data.series, "^CRSLDX", panel.sessions))
    for s in (
        indices_section(panel, data, as_of),
        regime_section(panel, data, liquid_breadth(panel, b, base.table), as_of),
        breadth_section(panel, b, as_of),
        flows_section(panel, data, as_of),
        rates_section(data, as_of),
        sectors_section(base, panel, data, q, as_of),
        results_section(base, q, as_of),
        tone_section(base, data, as_of),
        valuation_section(base, panel, as_of),
        calendar_section(base, data, as_of),
    ):
        d.put(s)
    d.put(summary_section(d))
    d.sections = {"summary": d.sections["summary"], **{k: v for k, v in d.sections.items() if k != "summary"}}
    return d
