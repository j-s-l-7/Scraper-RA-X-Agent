"""Walk-forward replay of the live portfolio and single-stock rules on stored out-of-sample predictions (01 §6.10, 03 §D3).

The book and the pick come from the live functions (``engine.compute_bl``, ``engine.build_book``, ``pick.rank_pick``). This
module adds only time: what was held, what it was worth, what the trades cost, and how that compares with chance.

A ``Decision`` holds what was known at an anchor's close; an ``Outcome`` holds what happened next. A book is built from
decisions and from the previous book marked at the anchor, so no later price can reach it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from ideation.eval.bootstrap import percentile_ci, stationary_indices
from ideation.portfolio import alloc, bl, engine, pick
from ideation.portfolio import costs as cm
from ideation.report.portfolio import _mdd, buy_rate, metrics

LAST_DATE = date(2025, 6, 30)
"""No price or outcome after this date may enter: later June anchors are the sealed holdout."""
PAISA = 0.01
MAX_DOUBLINGS = 10
BISECTIONS = 3


@dataclass(frozen=True)
class Decision:
    """Known at the anchor's close. ``pool``: every name passing the live hard filters (index company_id, live candidate
    columns); ``shortlist``: the live candidate list; ``ideas``: the 1Y long list; ``rets``: daily log returns."""

    anchor: date
    pool: pd.DataFrame
    shortlist: list[int]
    ideas: list[int]
    rets: pd.DataFrame
    ic_raw: float
    ic_from: list[str]


@dataclass(frozen=True)
class Outcome:
    """``growth``: value at each mark (rows) of Rs 1 put into each company (columns) at the entry close. ``months`` are the
    month-end marks, the last one being the next anchor; ``swap`` is the session on which the next book replaces this one."""

    anchor: date
    entry: date
    months: list[date]
    swap: date | None
    growth: pd.DataFrame
    universe: list[int]

    def __post_init__(self) -> None:
        late = [d for d in [self.entry, *self.months, *([self.swap] if self.swap else []), *self.growth.index] if d > LAST_DATE]
        if late:
            raise ValueError(f"mark after {LAST_DATE} (sealed holdout): {late[:3]}")


@dataclass
class Trade:
    bought: float
    sold: float
    cost: float
    turnover: float
    """One-way: max(bought, sold) / capital."""


@dataclass
class Walk:
    monthly: pd.DataFrame
    """Index month end; columns net, gross."""
    rows: list[dict[str, Any]] = field(default_factory=list)


Weigher = Callable[[int, "pd.Series | None"], "tuple[pd.Series, dict[str, Any]]"]


def ic_at(oos: pd.DataFrame, t: date, label_end: dict[date, date], fallback: float) -> tuple[float, list[str]]:
    """Mean rank correlation of the counted anchors whose one-year outcome had ended by ``t``; the fallback when none had."""
    done = sorted(a for a, end in label_end.items() if a < t and end <= t)
    ic = bl.ic_from_oos(oos, done) if done else float("nan")
    return (fallback, []) if np.isnan(ic) else (ic, [str(a) for a in done])


# ── accounting ───────────────────────────────────────────────────────────────────────────────────────────────────
def settle(old: pd.Series | None, new: pd.Series, capital: float, costs: dict[str, Any] | None) -> Trade:
    """Rupee trades that turn holdings ``old`` into ``new``: costs are paid on the increments, not on the whole book."""
    if old is None or old.empty:
        d = new
    else:
        ids = old.index.union(new.index)
        d = new.reindex(ids).fillna(0.0) - old.reindex(ids).fillna(0.0)
    v = d.to_numpy(float)
    buys, sells = v[v > PAISA], -v[v < -PAISA]
    cost = 0.0
    if costs is not None:
        cost = sum(cm.buy_cost(float(x), costs) for x in buys) + sum(cm.sell_cost(float(x), costs) for x in sells)
    return Trade(float(buys.sum()), float(sells.sum()), float(cost), max(float(buys.sum()), float(sells.sum())) / capital)


def exit_reserve(old: pd.Series | None, costs: dict[str, Any] | None) -> float:
    """Upper bound of the sell costs of the previous book, kept out of the new book's budget so cash cannot go negative."""
    return 0.0 if old is None or costs is None else float(sum(cm.sell_cost(float(x), costs) for x in old))


def walk(outcomes: list[Outcome], weigh: Weigher, capital: float, costs: dict[str, Any] | None) -> Walk:
    """Chain the books of successive anchors into monthly returns. Every rebalance starts from the tier's ``capital``.

    A book is bought at its entry close and kept until the next book's entry close, so no session is skipped. The previous
    book reaches ``weigh`` as rupee holdings marked at the anchor and scaled to the tier. Cash earns nothing."""
    net_level = gross_level = 1.0
    net, gross, months, rows = [1.0], [1.0], [], []
    old: pd.Series | None = None
    for j, out in enumerate(outcomes):
        new, info = weigh(j, old)
        t = settle(old, new, capital, costs)
        cash = capital - float(new.sum()) - t.cost
        if cash < -PAISA:
            raise ValueError(f"{out.anchor}: overspent by Rs {-cash:.2f}")
        g = out.growth[new.index].to_numpy(float)
        if np.isnan(g).any():
            raise ValueError(f"{out.anchor}: a held name has no return")
        stock = pd.Series(g @ new.to_numpy(float), index=out.growth.index)
        value = cash + stock
        end = out.months[-1]
        net += [net_level * float(value[m]) / capital for m in out.months]
        gross += [gross_level * float(value[m] + t.cost) / capital for m in out.months]
        months += out.months
        rows.append({"anchor": out.anchor, "names": len(new), "invested": float(new.sum()), "cash": cash, "cost": t.cost,
                     "bought": t.bought, "sold": t.sold, "turnover": t.turnover if old is not None else None,
                     "carried": 0 if old is None else len(new.index.intersection(old.index)), **info})  # fmt: skip
        held = new * out.growth.loc[end, new.index].astype(float)
        old = held[held > PAISA] * capital / float(value[end])
        if out.swap is not None:
            net_level *= float(value[out.swap]) / capital
            gross_level *= float(value[out.swap] + t.cost) / capital
    net[-1] *= 1.0 - exit_reserve(old, costs) / capital  # everything is sold at the last mark
    df = pd.DataFrame({"net": np.diff(net) / net[:-1], "gross": np.diff(gross) / gross[:-1]}, index=months)
    return Walk(df, rows)


# ── books ────────────────────────────────────────────────────────────────────────────────────────────────────────
def bl_weigher(decisions: list[Decision], capital: float, prof: dict[str, Any], cfg: dict[str, Any], costs: dict[str, Any], *,
               views: bool) -> Weigher:  # fmt: skip
    """The live book at each anchor. ``views=False`` sets the information coefficient to 0, i.e. Q = pi.

    Candidates are the live shortlist plus previous holdings that still pass the filters (01 §6.1). The live second solve does
    not carry the turnover cap, so when the integer book exceeds it the same function is called again with a larger turnover
    penalty: doubled until the cap holds, then bisected towards the smallest penalty that respects it."""
    o = cfg["optimiser"]

    def weigh(j: int, old: pd.Series | None) -> tuple[pd.Series, dict[str, Any]]:
        dec = decisions[j]
        keep = [] if old is None else [i for i in old.index if i in dec.pool.index]
        frame = dec.pool.loc[sorted({*dec.shortlist, *keep})]
        ic = max(dec.ic_raw, 0.0) * cfg["bl"]["ic_retention"] if views else 0.0
        inp = engine.compute_bl(frame, dec.rets[frame.index], cfg, ic=ic)
        budget = capital - exit_reserve(old, costs)
        w_prev = None if old is None else old / capital

        def attempt(mult: float) -> tuple[float, float, dict[str, Any]]:
            c = {**cfg, "optimiser": {**o, "kappa_oneway": o["kappa_oneway"] * mult}}
            book = engine.build_book(inp, budget, prof, c, costs, w_prev=w_prev)
            return settle(old, book["holdings"]["amount"], capital, costs).turnover, mult, book

        first = best = attempt(1.0)
        cap = o["turnover_cap"]
        if old is not None and first[0] > cap:
            best = _smallest_passing(attempt, first, cap)
        book = best[2]
        info = {"ic_used": ic, "ic_from": dec.ic_from, "candidates": len(frame), "pool": len(dec.pool), "k": book["k"],
                "turnover_live_rule": None if old is None else first[0], "penalty_multiplier": best[1],
                "cap_met": old is None or best[0] <= cap, "beta": book["beta"], "eff_n": book["eff_n"],
                "opt_status": book["opt_status"], "alloc_status": book["alloc_status"],
                "forced_sells": 0 if old is None else len(old) - len(keep)}  # fmt: skip
        return book["holdings"]["amount"].astype(float), info

    return weigh


def _smallest_passing(attempt: Callable[[float], tuple[float, float, dict]], first: tuple, cap: float) -> tuple:
    """Doubling then bisection on the penalty. When nothing passes, the attempt with the least turnover."""
    tried, lo = [first], 1.0
    for _ in range(MAX_DOUBLINGS):
        tried.append(attempt(tried[-1][1] * 2))
        if tried[-1][0] <= cap:
            break
        lo = tried[-1][1]
    else:
        return min(tried, key=lambda r: r[0])
    best = tried[-1]
    for _ in range(BISECTIONS):
        r = attempt(float(np.sqrt(lo * best[1])))
        if r[0] <= cap:
            best = r
        else:
            lo = r[1]
    return best


def equal_weigher(members: list[list[int]], capital: float) -> Weigher:
    """Equal rupees in every member at each anchor, fractional shares (benchmarks, no costs)."""
    return lambda j, _old: (pd.Series(capital / len(members[j]), index=members[j]), {})


def lot_bounds(price: np.ndarray, capital: float, cap: float, ticket: float) -> tuple[np.ndarray, np.ndarray]:
    """Fewest and most shares of each name that respect the minimum ticket and the per-name cap (none when lo > hi)."""
    return np.ceil(ticket / price - 1e-9), np.floor(cap * capital / price + 1e-9)


def equal_lots(price: np.ndarray, budget: float, lo: np.ndarray, hi: np.ndarray, rate: float) -> np.ndarray:
    """Integer shares nearest to equal rupees within ``[lo, hi]`` and the budget. Stands in for the integer programme, which
    is too slow for thousands of random books; same target, same limits."""
    target = budget / (len(price) * (1 + rate))
    n = np.clip(np.round(target / price), lo, hi)
    while float((n * price).sum()) * (1 + rate) > budget:
        over = np.where(n > lo, n * price - target, -np.inf)
        i = int(np.argmax(over))
        if np.isinf(over[i]):  # every position is at its minimum: drop the largest
            i = int(np.argmax(n * price))
            n[i] = 0
        else:
            n[i] -= 1
    return n


def random_weigher(decisions: list[Decision], shape: list[tuple[int, int]], capital: float, prof: dict[str, Any], cfg: dict[str, Any],
                   costs: dict[str, Any], rng: np.random.Generator) -> Weigher:  # fmt: skip
    """Random names, equal weight. ``shape`` gives (names, names carried over) of the model's book at each anchor, so the
    random book is as concentrated and trades as many names as the model's."""
    ticket, rate = cm.min_ticket(costs), buy_rate(costs)
    k = alloc.cardinality(capital, prof["target_names"], ticket)
    cap = alloc.effective_cap(prof["cap"], capital, ticket, k, cfg["optimiser"]["cap_slack"])
    pools = []
    for d in decisions:
        price = d.pool["price"].to_numpy(float)
        lo, hi = lot_bounds(price, capital, cap, ticket)
        ok = lo <= hi
        pools.append(pd.DataFrame({"price": price, "lo": lo, "hi": hi}, index=d.pool.index)[ok])

    def weigh(j: int, old: pd.Series | None) -> tuple[pd.Series, dict[str, Any]]:
        p, (n, carried) = pools[j], shape[j]
        ids = p.index.to_numpy()
        same = np.empty(0, dtype=ids.dtype)
        if old is not None and carried:
            still = np.intersect1d(old.index.to_numpy(), ids)
            same = rng.choice(still, size=min(carried, len(still)), replace=False)
        fresh = rng.choice(np.setdiff1d(ids, same), size=n - len(same), replace=False)
        q = p.loc[np.concatenate([same, fresh])]
        price = q["price"].to_numpy()
        shares = equal_lots(price, capital - exit_reserve(old, costs), q["lo"].to_numpy(), q["hi"].to_numpy(), rate)
        a = pd.Series(shares * price, index=q.index)
        return a[a > 0], {}

    return weigh


def random_books(decisions: list[Decision], outcomes: list[Outcome], shape: list[tuple[int, int]], capital: float, prof: dict[str, Any],
                 cfg: dict[str, Any], costs: dict[str, Any], *, draws: int, seed: int) -> np.ndarray:  # fmt: skip
    """Net monthly returns, draws x months."""
    out = []
    for d in range(draws):
        w = random_weigher(decisions, shape, capital, prof, cfg, costs, np.random.default_rng([seed, d]))
        out.append(walk(outcomes, w, capital, costs).monthly["net"].to_numpy())
    return np.array(out)


# ── statistics ───────────────────────────────────────────────────────────────────────────────────────────────────
def cagr(r: np.ndarray) -> np.ndarray:
    return np.prod(1 + r, axis=-1) ** (12 / r.shape[-1]) - 1


def sharpe(r: np.ndarray, rf: float) -> np.ndarray:
    return (r.mean(axis=-1) - rf / 12) / r.std(axis=-1, ddof=1) * np.sqrt(12)


def _ir(active: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):  # a benchmark against itself has no information ratio
        return active.mean(axis=-1) / active.std(axis=-1, ddof=1) * np.sqrt(12)


@dataclass(frozen=True)
class Resampler:
    """One set of resampled months shared by every series, so differences between books are paired."""

    idx: np.ndarray

    @classmethod
    def build(cls, months: int, block: float, draws: int, seed: int) -> Resampler:
        return cls(stationary_indices(months, block, draws, np.random.default_rng(seed)))

    def ci(self, stat: Callable[[np.ndarray], np.ndarray], r: pd.Series) -> list[float]:
        draws = stat(r.to_numpy(float)[self.idx])
        return [float("nan")] * 2 if np.isnan(draws).all() else list(percentile_ci(draws, 0.90))

    def cagr_diff(self, a: pd.Series, b: pd.Series) -> dict[str, Any]:
        """CAGR(a) − CAGR(b) with its 90% interval and the share of resamples above zero."""
        x, y = a.to_numpy(float), b.to_numpy(float)
        d = cagr(x[self.idx]) - cagr(y[self.idx])
        return {"diff": float(cagr(x) - cagr(y)), "ci90": list(percentile_ci(d, 0.90)), "p_gt0": float((d > 0).mean())}


def book_stats(w: Walk, n500: pd.Series, ew: pd.Series, rf: float, rs: Resampler) -> dict[str, Any]:
    """The metric set of 01 §6.10. Turnover averages the rebalances only: the first purchase and final sale are not turnover,
    though their costs are in the net returns."""
    net = w.monthly["net"]
    turns = [r["turnover"] for r in w.rows if r["turnover"] is not None]
    turn = float(np.mean(turns)) if turns else 0.0
    m = metrics(net, n500, ew, turn / 12, rf, n_boot=1)
    return {
        "months": m["months"], "cagr": m["CAGR"], "vol": m["vol"], "sharpe": m["Sharpe"], "sortino": m["Sortino"], "treynor": m["Treynor"],
        "beta": m["beta"], "ir_n500": m["IR vs N500"], "ir_ew": m["IR vs EW"], "max_dd": m["max DD"], "turnover": turn,
        "m2": rf + m["Sharpe"] * float(n500.std(ddof=1) * np.sqrt(12)), "cagr_gross": float(cagr(w.monthly["gross"].to_numpy())),
        "cost_drag": float(cagr(w.monthly["gross"].to_numpy())) - m["CAGR"],
        "cagr_ci90": rs.ci(cagr, net), "sharpe_ci90": rs.ci(lambda r: sharpe(r, rf), net), "max_dd_ci90": rs.ci(_mdd, net),
        "ir_n500_ci90": rs.ci(_ir, net - n500), "ir_ew_ci90": rs.ci(_ir, net - ew),
        "clears_sharpe_2": m["Sharpe"] > 2, "clears_dd_15": m["max DD"] > -0.15,
    }  # fmt: skip


def null_position(net: pd.Series, null: np.ndarray, rf: float) -> dict[str, Any]:
    """Where the book sits among the random books (percent of random books it beats)."""
    r = net.to_numpy(float)
    out: dict[str, Any] = {"draws": len(null)}
    for name, mine, theirs in (("cagr", cagr(r), cagr(null)), ("sharpe", sharpe(r, rf), sharpe(null, rf))):
        lo, mid, hi = np.quantile(theirs, [0.05, 0.5, 0.95])
        out[name] = {"pct": float((theirs < mine).mean() * 100), "p5": float(lo), "p50": float(mid), "p95": float(hi)}
    return out


# ── single-stock pick ────────────────────────────────────────────────────────────────────────────────────────────
def net_return(price: float, capital: float, ret: float, costs: dict[str, Any]) -> float:
    """Return on the rupees actually paid (shares plus buy costs) after selling a year later. Idle cash is left out: counting
    it would make a single stock look safer than it is."""
    paid = pick.max_shares(price, capital, costs) * price
    end = paid * (1 + ret)
    return (end - cm.sell_cost(end, costs)) / (paid + cm.buy_cost(paid, costs)) - 1


def ranked_picks(dec: Decision, capital: float, cfg: dict[str, Any], costs: dict[str, Any]) -> pd.DataFrame:
    """The live ranking. A name counts as Medium conviction when it is on the idea list and its score percentile reaches
    ``pick_eligible_p``; live, every name off the list is Low."""
    fr = dec.pool.loc[sorted(dec.shortlist)]
    good = fr.index.isin(dec.ideas) & (fr["p_raw"] >= cfg["backtest"]["pick_eligible_p"])
    fr = fr.assign(conviction=np.where(good, "Medium", "Low"))
    ic = max(dec.ic_raw, 0.0) * cfg["bl"]["ic_retention"]
    inp = engine.compute_bl(fr, dec.rets[fr.index], cfg, ic=ic)
    return pick.rank_pick(fr, inp, capital, cfg, costs, cfg["bl"]["rf"])


def chance_pool(dec: Decision, capital: float, cfg: dict[str, Any], costs: dict[str, Any]) -> pd.DataFrame:
    """Names passing every eligibility rule that does not come from the model: liquid, unflagged, affordable."""
    fr = dec.pool.assign(conviction="Medium")
    return fr[pick.eligible(fr, capital, cfg["pick"], costs)]


def distribution(x: np.ndarray | list[float]) -> dict[str, Any]:
    v = np.asarray(x, float)
    lo, mid, hi = np.quantile(v, [0.1, 0.5, 0.9])
    return {"n": len(v), "median": float(mid), "mean": float(v.mean()), "p10": float(lo), "p90": float(hi),
            "p_loss": float((v < 0).mean()), "p_lt_m20": float((v < -0.20).mean())}  # fmt: skip


def pick_replay(decisions: list[Decision], returns: list[pd.Series], n500: list[float], capital: float, cfg: dict[str, Any],
                costs: dict[str, Any], *, top: int = 10) -> dict[str, Any]:  # fmt: skip
    """The pick at every anchor, the pooled outcomes of the rule's ``top`` names, and the same for random eligible stocks.
    ``returns``: one-year total return by company_id; ``n500``: index price return over the same year."""
    b = cfg["backtest"]
    anchors, pooled, chance, sets = [], [], [], []
    for dec, ret, idx in zip(decisions, returns, n500, strict=True):
        ranked = ranked_picks(dec, capital, cfg, costs).head(top)
        got = [net_return(float(r.price), capital, float(ret[i]), costs) for i, r in ranked.iterrows()]
        el = chance_pool(dec, capital, cfg, costs)
        all_ = np.array([net_return(float(p), capital, float(ret[i]), costs) for i, p in el["price"].items()])
        rng = np.random.default_rng([b["seed"], dec.anchor.year, int(capital)])
        draw = all_[rng.integers(0, len(all_), b["null_draws"])]
        pooled += got
        chance.append(draw)
        order = rng.random((b["null_draws"], len(all_))).argsort(axis=1)[:, : len(got)]
        sets.append(all_[order])
        row = {"anchor": dec.anchor, "n_top": len(got), "n_random_pool": len(all_), "n500_ret": idx, "random_median": float(np.median(draw))}
        if got:
            r = ranked.iloc[0]
            row |= {"symbol": r["symbol"], "shares": int(r["shares"]), "invested": float(r["invested"]), "cash_left": float(r["cash_left"]),
                    "gross_ret": float(ret[ranked.index[0]]), "net_ret": got[0], "top_median": float(np.median(got))}  # fmt: skip
        anchors.append(row)
    meds = np.median(np.concatenate(sets, axis=1), axis=1)
    top_dist, picks = distribution(pooled), distribution([r["net_ret"] for r in anchors if "net_ret" in r])
    null = distribution(np.concatenate(chance))
    return {"anchors": anchors, "picks": picks, "top": top_dist, "null": null, "top_n": top,
            "median_vs_random_sets": {"sets": len(meds), "pct": float((meds < top_dist["median"]).mean() * 100),
                                      "p5": float(np.quantile(meds, 0.05)), "p95": float(np.quantile(meds, 0.95))}}  # fmt: skip
