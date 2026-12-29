"""``ideation portfolio --capital C --profile P`` and ``ideation pick --capital C [--horizon 1y]`` (03 §D1, D3).

Live path: latest ok ``predict`` run + latest ``ideas`` run -> candidates (neutral rank) -> BL -> book / pick -> markdown +
``ideation.portfolio`` rows. Idempotent via ``run_key`` over (kind, as_of, snapshot, config hash, capital, profile, Omega, RF penalty,
predict run, previous portfolio)."""

from __future__ import annotations

import sys
import time
from typing import Annotated, Any

import numpy as np
import pandas as pd
import typer
from rich.console import Console

from ideation.config import get_settings, load_methodology

portfolio_app = typer.Typer(
    invoke_without_command=True, no_args_is_help=False, help="Black-Litterman model portfolio by capital tier (P7)."
)
pick_app = typer.Typer(
    invoke_without_command=True, no_args_is_help=False, help="Single-stock pick for small capital (P7)."
)
console = Console(width=None if sys.stdout.isatty() else 200)
CAPITALS = (10_000, 100_000, 1_000_000)
PICK_CAPITALS = (1_000, 5_000, 10_000)


def _threads() -> None:
    import os

    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "4"


def prepare(conn: Any, settings: Any, cfg: dict[str, Any], *, omega: str | None, rf_penalty: bool | None):
    """Shared live inputs. Returns (meta, frame, rets, inp, ideas, pred_run, pstats, ic)."""
    from ideation.portfolio import engine
    from ideation.portfolio import live as L
    from ideation.predict.persist import read_predictions

    meth = load_methodology()
    ideas_cfg = meth.data["ideas"]
    found = latest_predict(conn)
    if found is None:
        console.print("[red]no ok predict run: run `ideation predict` first[/red]")
        raise typer.Exit(1)
    pred_run, as_of, pstats = found
    pred = read_predictions(conn, pred_run, "1Y")
    if pred.empty:
        console.print("[red]the predict run has no 1Y rows[/red]")
        raise typer.Exit(1)
    ideas = L.latest_ideas_1y(conn)
    cand = L.candidates(pred, cfg, ideas_cfg, ideas_longs=[int(c) for c in ideas["company_id"]])
    ic_raw, trial_id, ic_anchors = L.trial_ic(conn, "1Y-june", "P1_COMP_EW")
    ic_n = max(ic_raw, 0.0) * cfg["bl"]["ic_retention"]
    store = predicted_store(settings, pstats)
    view = store.as_of(as_of, record=False)
    rets = L.log_returns(view, cfg["bl"]["cov_sessions"], [int(s) for s in cand["security_id"]])
    rets.columns = [int(cand.index[cand["security_id"] == c][0]) for c in rets.columns]
    cand = cand[cand.index.isin(rets.columns)]
    inp = engine.compute_bl(cand, rets, cfg, ic=ic_n, omega_mode=omega, rf_penalty=rf_penalty)
    meta = {"as_of": str(as_of), "snap_id": pstats.get("snap_id"), "predict_run": pred_run, "ic_raw": ic_raw, "ic_neutral": ic_n,
            "ic_note": f"mean OOS IC {ic_raw:.4f} of P1_COMP_EW over {len(ic_anchors)} counted unsealed anchors x retention {cfg['bl']['ic_retention']}",
            "omega_mode": inp.params["omega_mode"], "rf_penalty": inp.params["rf_penalty"], "mean_view_weight": float(inp.view_weight.mean()),
            "trial_id": trial_id, "cov": inp.cov_diag, "n_candidates": len(cand)}  # fmt: skip
    return meta, cand, rets, inp, ideas, pred_run, pstats, as_of


def predicted_store(settings: Any, pstats: dict[str, Any]) -> Any:
    """The snapshot the predict run scored. A newer snapshot may exist by now; mixing the two would pair old scores with
    new security ids and prices."""
    from ideation.pit.contract import PitStore

    return PitStore(settings.data_dir / "snapshots" / str(pstats["snap_id"]), mode="live")


def latest_predict(conn: Any):
    from ideation.ideas.persist import latest_predict_run

    return latest_predict_run(conn)


@portfolio_app.callback(invoke_without_command=True)
def portfolio_cmd(
    capital: Annotated[int, typer.Option(help="10000 | 100000 | 1000000 (any positive amount works)")] = 1_000_000,
    profile: Annotated[str, typer.Option(help="conservative | balanced | growth | aggressive")] = "",
    omega: Annotated[str, typer.Option(help="c1 | c3 | conformal (default from config/profiles.yaml)")] = "",
    rf_penalty: Annotated[
        bool | None, typer.Option("--rf-penalty/--no-rf-penalty", help="Digest 20/23 flag, default off.")
    ] = None,
    force: Annotated[bool, typer.Option("--force", help="Recompute even if an identical run succeeded.")] = False,
) -> None:
    _threads()
    from ideation.db.writer import Writer
    from ideation.logs import setup_logging
    from ideation.portfolio import engine, persist, render
    from ideation.portfolio.config import load_costs, load_profiles
    from ideation.portfolio.config import profile as get_profile
    from ideation.runs import RunRegistry

    settings = get_settings()
    setup_logging(settings.logs_dir, settings.log_level, console=False)
    if capital <= 0:
        raise typer.BadParameter("capital must be positive")
    cfg, costs = load_profiles(), load_costs()
    prof = get_profile(cfg, profile or cfg["default_profile"])
    meth = load_methodology()
    t0 = time.perf_counter()
    with Writer.from_settings(settings).connect() as conn:
        found = latest_predict(conn)
        if found is None:
            console.print("[red]no ok predict run: run `ideation predict` first[/red]")
            raise typer.Exit(1)
        pred_run, as_of, pstats = found
        prev = persist.previous_portfolio(conn, capital, prof["name"], "1Y", as_of)
        params = {"capital": capital, "profile": prof["name"], "omega": omega or cfg["bl"]["omega_mode"],
                  "rf_penalty": cfg["bl"]["rf_penalty"] if rf_penalty is None else bool(rf_penalty), "predict_run": pred_run,
                  "prev_portfolio": prev[0] if prev else None}  # fmt: skip
        with RunRegistry(conn).track("portfolio", config_hash=meth.config_hash, as_of=as_of, snap_id=pstats.get("snap_id"),
                                     params=params, force=force) as run:  # fmt: skip
            if run.skipped:
                console.print(f"skipped: identical portfolio run {run.record.stats} already ok (use --force)")
                return
            meta, cand, rets, inp, _ideas, _, pstats, as_of = prepare(
                conn, settings, cfg, omega=omega or None, rf_penalty=rf_penalty
            )
            book = engine.build_book(inp, capital, prof, cfg, costs, w_prev=prev[1] if prev else None)
            sens = engine.view_sensitivity(cand, rets, cfg, meta["ic_neutral"], prof)
            meta.update({"capital": capital, "profile": prof["name"], "run_id": run.run_id, "dp": costs["dp_charge_per_scrip_sell_inr"],
                         "target_names": prof["target_names"], "profile_cap": prof["cap"], "tactical_sleeve": prof["tactical_sleeve"]})  # fmt: skip
            md = render.render_portfolio(book, meta, sens)
            out = settings.data_dir / "reports" / str(as_of) / f"portfolio_{capital}_{prof['name']}.md"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(md, encoding="utf-8")
            h = book["holdings"]
            metrics = persist.jsonable({
                "label": "unpromoted model, weak signal", "k": book["k"], "cap_eff": book["cap_eff"], "min_ticket": book["min_ticket"],
                "invested": book["invested"], "cash": book["cash"], "buy_costs": book["buy_costs"], "round_trip_cost": book["round_trip_cost"],
                "round_trip_pct": book["round_trip_pct"], "exp_return": book["exp_return"], "vol": book["vol"], "beta": book["beta"],
                "eff_n": book["eff_n"], "n_names": book["n_names"], "diversification": book["diversification"],
                "sector_warnings": book["sector_warnings"], "notes": book["notes"], "opt_status": book["opt_status"],
                "alloc_status": book["alloc_status"],
                "positions": h[["symbol", "shares", "price", "amount", "weight"]].reset_index().to_dict("records"),
            })  # fmt: skip
            pparams = persist.jsonable({**params, "ic_neutral": meta["ic_neutral"], "ic_raw": meta["ic_raw"], "cov": meta["cov"],
                                        "mean_view_weight": meta["mean_view_weight"], "report": str(out)})  # fmt: skip
            pid = persist.write_portfolio(conn, run.run_id, as_of, prof["name"], "1Y", capital, pparams, metrics, h,
                                          prev[0] if prev else None, prev[1] if prev else None)  # fmt: skip
            run.stats.update({"portfolio_id": pid, "n_names": book["n_names"], "cash_pct": book["cash_pct"], "report": str(out),
                              "seconds": round(time.perf_counter() - t0, 1)})  # fmt: skip
    console.print(f"[green]portfolio ok[/green] run {run.run_id} id {pid}: {book['n_names']} names, cash {book['cash_pct']:.1%}, "
                  f"eff N {book['eff_n']:.1f}, round trip {book['round_trip_pct']:.2%}\n  {out}")  # fmt: skip


@pick_app.callback(invoke_without_command=True)
def pick_cmd(
    capital: Annotated[int, typer.Option(help="1000 | 5000 | 10000 (any positive amount works)")] = 5_000,
    horizon: Annotated[str, typer.Option(help="1y (the tactical pick is not part of D3)")] = "1y",
    omega: Annotated[str, typer.Option(help="c1 | c3 | conformal")] = "",
    rf_penalty: Annotated[bool | None, typer.Option("--rf-penalty/--no-rf-penalty")] = None,
    force: Annotated[bool, typer.Option("--force")] = False,
) -> None:
    _threads()
    from ideation.db.writer import Writer
    from ideation.logs import setup_logging
    from ideation.portfolio import live as L
    from ideation.portfolio import persist, render
    from ideation.portfolio import pick as pk
    from ideation.portfolio.config import load_costs, load_profiles
    from ideation.runs import RunRegistry

    if horizon.lower() != "1y":
        raise typer.BadParameter("only --horizon 1y is defined for the pick (03 §D3)")
    settings = get_settings()
    setup_logging(settings.logs_dir, settings.log_level, console=False)
    cfg, costs = load_profiles(), load_costs()
    meth = load_methodology()
    t0 = time.perf_counter()
    with Writer.from_settings(settings).connect() as conn:
        found = latest_predict(conn)
        if found is None:
            console.print("[red]no ok predict run: run `ideation predict` first[/red]")
            raise typer.Exit(1)
        pred_run, as_of, pstats = found
        params = {"capital": capital, "horizon": "1y", "omega": omega or cfg["bl"]["omega_mode"],
                  "rf_penalty": cfg["bl"]["rf_penalty"] if rf_penalty is None else bool(rf_penalty), "predict_run": pred_run}  # fmt: skip
        with RunRegistry(conn).track("pick", config_hash=meth.config_hash, as_of=as_of, snap_id=pstats.get("snap_id"), params=params,
                                     force=force) as run:  # fmt: skip
            if run.skipped:
                console.print(f"skipped: identical pick run {run.record.stats} already ok (use --force)")
                return
            meta, cand, _rets, inp, ideas, _, pstats, as_of = prepare(
                conn, settings, cfg, omega=omega or None, rf_penalty=rf_penalty
            )
            fr = cand.join(ideas.set_index("company_id")[["conviction", "lo", "alpha", "hi", "risks", "invalidation", "thesis"]]
                           .rename(columns={"flags": "iflags"}), how="left")  # fmt: skip
            fr["conviction"] = fr["conviction"].fillna("Low")
            ranked = pk.rank_pick(fr, inp, capital, cfg, costs, cfg["bl"]["rf"])
            nrun = cfg["pick"]["runners_up"]
            rows = []
            for cid, r in ranked.head(1 + nrun).iterrows():
                x = fr.loc[cid]
                th = x["thesis"] if isinstance(x["thesis"], dict) else {}
                risks = list(x["risks"]) if x["risks"] is not None else []
                inval = list(x["invalidation"]) if x["invalidation"] is not None else []
                rows.append({**r.to_dict(), "company_id": int(cid), "group": x["group"], "conviction": x["conviction"], "lo": float(x["lo"]),
                             "hi": float(x["hi"]), "hit_rate": f"{th.get('hit_rate_decile', float('nan')):.0%}" if th.get("hit_rate_decile") else "n/a",
                             "risk": risks[0] if risks else "none flagged", "invalidation": inval[0] if inval else "n/a"})  # fmt: skip
            diag = pd.DataFrame()
            if len(ranked):
                d = ranked.sort_values("alpha_per_sigma", ascending=False).head(5)
                diag = pd.DataFrame({"Symbol": d["symbol"], "alpha/sigma": d["alpha_per_sigma"].map(lambda x: f"{x:.2f}"),
                                     "(mu-Rf)/sigma": d["score"].map(lambda x: f"{x:.2f}"), "beta": d["beta"].map(lambda x: f"{x:.2f}"),
                                     "BL rank": d["rank"]})  # fmt: skip
            store = predicted_store(settings, pstats)
            etf = pk.etf_alternative(
                L.etf_quotes(store.as_of(as_of, record=False), cfg["pick"]["etf_symbols"]), capital, cfg["pick"], costs
            )
            res = {"rows": rows, "diag": diag, "etf": etf, "concentration_warning": pk.CONCENTRATION_WARNING,
                   "backtest": persist.latest_pick_backtest(conn, capital)}  # fmt: skip
            meta.update({"capital": capital, "run_id": run.run_id, "rf": cfg["bl"]["rf"]})
            md = render.render_pick(res, meta)
            out = settings.data_dir / "reports" / str(as_of) / f"pick_{capital}.md"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(md, encoding="utf-8")
            pid = None
            if rows:
                top = rows[0]
                hold = pd.DataFrame({"symbol": [top["symbol"]], "weight": [top["invested"] / capital], "pi": [float(inp.pi.loc[top["company_id"]])],
                                     "q": [float(inp.q.loc[top["company_id"]])], "omega": [float(inp.omega.loc[top["company_id"]])],
                                     "mu_bl": [top["mu_bl"]], "cap": [1.0]}, index=[top["company_id"]])  # fmt: skip
                metrics = persist.jsonable({"label": "unpromoted model, weak signal; single-stock concentration", "pick": rows[0],
                                            "runners_up": rows[1:], "etf": etf})  # fmt: skip
                pid = persist.write_portfolio(conn, run.run_id, as_of, "pick", "1Y", capital, persist.jsonable({**params, "report": str(out)}),
                                              metrics, hold, None, None)  # fmt: skip
            run.stats.update({"portfolio_id": pid, "pick": rows[0]["symbol"] if rows else None, "report": str(out),
                              "seconds": round(time.perf_counter() - t0, 1)})  # fmt: skip
    console.print(
        f"[green]pick ok[/green] run {run.run_id}: "
        + (", ".join(f"{r['symbol']} x{int(r['shares'])}" for r in rows) or "no eligible stock")
        + f"\n  {out}"
    )


_ = np
