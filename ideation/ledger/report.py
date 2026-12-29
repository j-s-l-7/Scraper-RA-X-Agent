"""How the recommendations have done, with the uncertainty stated."""

from __future__ import annotations

from typing import Any

import numpy as np

from ideation.ledger.book import all_with_marks
from ideation.ledger.marks import AGES, cost_pct

MIN_NAMES = 30
MIN_DATES = 8
N_BOOT = 2000
BACKFILL_DAYS = 2


def cluster_bootstrap(values: Any, clusters: Any, *, level: float = 0.9, n_boot: int = N_BOOT, seed: int = 0) -> Any:
    """Interval for the mean, resampling whole clusters (issue dates): names issued together move together.
    None with fewer than two clusters, where resampling would claim zero uncertainty."""
    v = np.asarray(values, dtype=float)
    _, ids = np.unique(np.asarray(clusters).astype(str), return_inverse=True)
    n = int(ids.max()) + 1 if len(ids) else 0
    if n < 2:
        return None
    sums, counts = np.bincount(ids, weights=v), np.bincount(ids)
    pick = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    means = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def stats(excess: list[float], dates: list[Any], side: str) -> dict[str, Any]:
    """Hit rate and excess over the index. An avoid call is right when the name lags."""
    n, n_dates = len(excess), len(set(dates))
    out: dict[str, Any] = {"n": n, "dates": n_dates, "too_early": n < MIN_NAMES or n_dates < MIN_DATES}
    if not n:
        return out
    v = np.asarray(excess, dtype=float)
    hit = (v < 0 if side == "avoid" else v > 0).astype(float)
    out.update(
        hit_rate=float(hit.mean() * 100),
        mean=float(v.mean()),
        median=float(np.median(v)),
        mean_ci=cluster_bootstrap(v, dates),
        hit_ci=cluster_bootstrap(hit * 100, dates),
    )
    return out


def _collect(rows: list[Any], side: str, value: Any) -> dict[str, Any]:
    got = [(value(r), r["as_of"]) for r in rows]
    got = [(float(v), d) for v, d in got if v is not None and np.isfinite(v)]
    return stats([v for v, _ in got], [d for _, d in got], side)


def _net_excess(r: Any) -> float | None:
    if r["net_ret_pct"] is None or r["bench_ret_pct"] is None:
        return None
    return r["net_ret_pct"] - r["bench_ret_pct"]


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Pure part of :func:`summary`: ``rows`` are scored recommendations with their latest mark (None, not NaN)."""
    groups = []
    for horizon, side in sorted({(r["horizon"], r["side"]) for r in rows}):
        g = [r for r in rows if r["horizon"] == horizon and r["side"] == side]
        count = {s: sum(r["status"] == s for r in g) for s in ("open", "closed", "expired", "pending")}
        groups.append(
            {
                "horizon": horizon,
                "side": side,
                "issued": len(g),
                **count,
                "unmarked": sum(r["status"] is None for r in g),
                "flagged": sum(bool(r["flags"]) for r in g),
                "since_entry": _collect(g, side, lambda r: r["excess_pct"]),
                "finished": _collect(
                    [r for r in g if r["status"] in ("closed", "expired")], side, lambda r: r["excess_pct"]
                ),
                "net": _collect(g, side, _net_excess),
                "ages": {
                    a: _collect(g, side, lambda r, a=a: (r["fixed_age"] or {}).get(str(a), {}).get("excess"))
                    for a in AGES
                },
            }
        )
    marked = [r["mark_date"] for r in rows if r["mark_date"] is not None]
    return {
        "n": len(rows),
        "mark_date": max(marked) if marked else None,
        "backfilled": sum((r["recorded_at"] - r["issued_at"]).days >= BACKFILL_DAYS for r in rows),
        "cost_pct": cost_pct(),
        "groups": groups,
    }


def summary(conn: Any) -> dict[str, Any]:
    df = all_with_marks(conn)
    return summarise(df.astype(object).where(df.notna(), None).to_dict("records"))


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{x:+.2f}%"


def _line(label: str, s: dict[str, Any]) -> str:
    if not s["n"]:
        return f"| {label} | 0 | 0 | - | - | - | - | too early |"
    ci = s["mean_ci"]
    hit_ci = s["hit_ci"]
    hit = f"{s['hit_rate']:.0f}%" + (f" ({hit_ci[0]:.0f} to {hit_ci[1]:.0f})" if hit_ci else "")
    span = f"{_pct(ci[0])} to {_pct(ci[1])}" if ci else "not available (one issue date)"
    verdict = "too early" if s["too_early"] else "enough to read"
    return (
        f"| {label} | {s['n']} | {s['dates']} | {hit} | {_pct(s['mean'])} | {_pct(s['median'])} | {span} | {verdict} |"
    )


def render(s: dict[str, Any]) -> str:
    """Markdown. Numbers are always shown; the text says when they cannot yet be judged."""
    out = ["# Recommendation track record", ""]
    if not s["n"]:
        return "\n".join([*out, "Nothing has been recorded yet. It is too early to judge.", ""])
    out += [f"{s['n']} recommendations; prices up to {s['mark_date'] or 'none (not marked yet)'}.", ""]
    if s["backfilled"]:
        out += [
            f"{s['backfilled']} of them were written into the ledger {BACKFILL_DAYS} or more days after they were"
            " issued (seeded from a stored run). Their entry prices follow the same rule, but the ledger itself did"
            " not witness them at the time.",
            "",
        ]
    out += [
        "Excess is the stock's return (splits, bonuses and dividends included) minus the Nifty 500 price index (no"
        " dividends). This flatters long calls and counts against avoid calls by about the index dividend yield.",
        f"Net figures take off a {s['cost_pct']:.2f}% retail round trip; avoid calls are not traded.",
        "For avoid calls a negative excess is the right outcome, and the hit rate counts names that lagged.",
        f"A line with fewer than {MIN_NAMES} scored names or {MIN_DATES} issue dates is marked too early. The 90%"
        " intervals resample whole issue dates; holding periods of different weeks overlap, so the true uncertainty"
        " is wider still.",
        "",
    ]
    for g in s["groups"]:
        out += [
            f"## {g['horizon']} {g['side']}",
            "",
            f"Issued {g['issued']}: open {g['open']}, closed on an exit {g['closed']}, expired {g['expired']},"
            f" pending {g['pending']}, not yet marked {g['unmarked']}. Rows with a price flag: {g['flagged']}.",
            "",
        ]
        lines = [("Since entry (open and finished)", g["since_entry"]), ("Finished only", g["finished"])]
        if g["side"] == "long":
            lines.append(("Since entry, net of cost", g["net"]))
        lines += [(f"After {a} sessions", x) for a, x in g["ages"].items()]
        if all(x["too_early"] for _, x in lines):
            out += ["**It is too early to judge these calls.** The numbers are shown for the record only.", ""]
        out += [
            "| Measure | Names | Issue dates | Hit rate (90%) | Mean excess | Median excess | 90% interval of mean |"
            " Verdict |",
            "|---|---|---|---|---|---|---|---|",
            *[_line(label, x) for label, x in lines],
            "",
        ]
    out += ["Exit-based lines measure the whole process; the fixed-age lines measure the signal alone.", ""]
    return "\n".join(out)
