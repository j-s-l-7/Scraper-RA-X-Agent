# ruff: noqa: E501
"""The foreign agents: each reads its own company's daily prices and volumes and compares it with its trade worldwide.
Together they say how an industry is doing outside India, which can hold back a purchase here. Nothing in this module is
tested as a signal, and there are no accounts or filings behind it, so it never argues for a purchase."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROWS = 300
MOST_FALLING = 0.5
"""the foreign agents of an industry warn when more than half of those with a view are falling"""
FEWEST = 20
PEERS: dict[str, tuple[str, ...]] = {
    "Automobile and Auto Components": ("Auto Manufacturers", "Auto Parts", "Recreational Vehicles"),
    "Capital Goods": ("Specialty Industrial Machinery", "Electrical Equipment & Parts", "Aerospace & Defense", "Metal Fabrication", "Farm & Heavy Construction Machinery", "Tools & Accessories"),
    "Chemicals": ("Chemicals", "Specialty Chemicals", "Agricultural Inputs"),
    "Construction": ("Engineering & Construction", "Infrastructure Operations"),
    "Construction Materials": ("Building Materials",),
    "Consumer Durables": ("Furnishings, Fixtures & Appliances", "Consumer Electronics", "Building Products & Equipment", "Footwear & Accessories", "Luxury Goods"),
    "Consumer Services": ("Restaurants", "Lodging", "Internet Retail", "Specialty Retail", "Travel Services", "Apparel Retail", "Resorts & Casinos", "Discount Stores", "Leisure"),
    "Fast Moving Consumer Goods": ("Packaged Foods", "Household & Personal Products", "Tobacco", "Beverages—Non-Alcoholic", "Beverages—Brewers", "Beverages—Wineries & Distilleries", "Farm Products", "Confectioners"),
    "Financial Services": ("Banks—Regional", "Banks—Diversified", "Credit Services", "Asset Management", "Capital Markets", "Insurance—Life", "Insurance—Diversified", "Insurance—Property & Casualty", "Financial Data & Stock Exchanges", "Mortgage Finance"),
    "Forest Materials": ("Paper & Paper Products", "Lumber & Wood Production"),
    "Healthcare": ("Drug Manufacturers—General", "Drug Manufacturers—Specialty & Generic", "Medical Care Facilities", "Diagnostics & Research", "Medical Devices", "Medical Instruments & Supplies", "Biotechnology"),
    "Information Technology": ("Information Technology Services", "Software—Application", "Software—Infrastructure"),
    "Media, Entertainment & Publication": ("Entertainment", "Broadcasting", "Advertising Agencies", "Publishing"),
    "Metals & Mining": ("Steel", "Aluminum", "Copper", "Other Industrial Metals & Mining", "Coking Coal"),
    "Oil, Gas & Consumable Fuels": ("Oil & Gas Integrated", "Oil & Gas E&P", "Oil & Gas Refining & Marketing", "Oil & Gas Midstream", "Thermal Coal"),
    "Power": ("Utilities—Regulated Electric", "Utilities—Independent Power Producers", "Utilities—Renewable", "Utilities—Diversified"),
    "Realty": ("Real Estate—Development", "Real Estate—Diversified", "Residential Construction"),
    "Services": ("Integrated Freight & Logistics", "Marine Shipping", "Airports & Air Services", "Specialty Business Services", "Trucking", "Airlines", "Railroads"),
    "Telecommunication": ("Telecom Services", "Communication Equipment"),
    "Textiles": ("Textile Manufacturing", "Apparel Manufacturing"),
}  # fmt: skip


def one(px: np.ndarray, vol: np.ndarray) -> dict[str, Any]:
    """The study of one share: trend, momentum, risk, and what changed in the last week."""
    n = len(px)
    if n < 60 or not np.isfinite(px).all() or (px <= 0).any():
        return {"stance": "no view", "reason": "too little price history"}
    ret = np.diff(np.log(px))
    last, s50 = px[-1], px[-50:].mean()
    s200 = px[-200:].mean() if n >= 200 else np.nan
    year = px[-min(n, 252) :]
    up, down = np.clip(np.diff(px[-15:]), 0, None).sum(), -np.clip(np.diff(px[-15:]), None, 0).sum()
    sd = ret[-126:].std(ddof=1)
    f = {"ret_1w": last / px[-6] - 1, "ret_1m": last / px[-22] - 1, "ret_3m": last / px[-min(n, 64)] - 1, "ret_12m": last / px[-253] - 1 if n >= 253 else np.nan,
         "gap50": last / s50 - 1, "gap200": last / s200 - 1, "off_high": last / year.max() - 1, "vol": sd * np.sqrt(252),
         "rsi": 100 * up / (up + down) if up + down else 50.0, "volume": vol[-5:].mean() / vol[-65:-5].mean() if n >= 65 and vol[-65:-5].mean() > 0 else np.nan}  # fmt: skip
    long = f["gap200"] if np.isfinite(f["gap200"]) else f["ret_3m"]
    rising, falling = f["gap50"] > 0 and long > 0, f["gap50"] < 0 and long < 0
    stance = "rising" if rising else "falling" if falling else "mixed"
    why = f"{100 * f['gap50']:+.0f}% from its 50-day and {100 * long:+.0f}% from its {'200-day average' if np.isfinite(f['gap200']) else 'price three months ago'}, {-100 * f['off_high']:.0f}% under its high"
    if sd > 0 and abs(np.log(last / px[-6])) > 2.5 * sd * np.sqrt(5):
        why += f"; an unusual week ({100 * f['ret_1w']:+.0f}%)"
    return {**f, "stance": stance, "reason": why}


def _read(job: tuple[str, list[tuple[str, str]]]) -> list[dict[str, Any]]:
    import warnings

    import pyarrow.parquet as pq

    warnings.filterwarnings("ignore")
    out = []
    for iso, sym in job[1]:
        try:
            t = pq.ParquetFile(Path(job[0]) / iso / f"{sym}.parquet")
            groups = list(range(t.num_row_groups))[-2:]
            d = t.read_row_groups(groups, columns=["date", "adj_close", "volume"]).to_pandas().dropna(subset=["adj_close"]).tail(ROWS)
            out.append({"symbol": sym, "read_to": str(d["date"].iloc[-1]), **one(d["adj_close"].to_numpy(float), d["volume"].fillna(0).to_numpy(float))})
        except (OSError, ValueError, IndexError, KeyError) as exc:
            out.append({"symbol": sym, "stance": "no view", "reason": f"its prices could not be read ({type(exc).__name__})"})
    return out


def study(folder: Path, roster: pd.DataFrame, workers: int = 4) -> pd.DataFrame:
    """Every foreign agent's own study, then its place within its industry worldwide."""
    if roster.empty:
        return roster.assign(stance=[], reason=[], industry=[])
    pairs = list(zip(roster["iso3"], roster["symbol"], strict=True))
    jobs = [(str(folder / "prices"), pairs[i : i + 200]) for i in range(0, len(pairs), 200)]
    with ProcessPoolExecutor(workers) as pool:
        got = pd.DataFrame([r for part in pool.map(_read, jobs) for r in part])
    d = roster.merge(got.drop_duplicates("symbol"), on="symbol", suffixes=("_month", ""))
    kinds = pd.read_parquet(folder / "classification.parquet", columns=["symbol", "sector", "industry"]).drop_duplicates("symbol")
    d = d.merge(kinds, on="symbol", how="left").assign(industry=lambda x: x["industry"].fillna("Unclassified"))
    place = d.groupby("industry")["ret_3m"].rank(pct=True)
    many = d.groupby("industry")["symbol"].transform("size") >= FEWEST
    note = [f"; ahead of {100 * p:.0f}% of its industry worldwide over three months" if m and np.isfinite(p) and s != "no view" else "" for p, m, s in zip(place, many, d["stance"], strict=True)]
    return d.assign(reason=d["reason"] + pd.Series(note, index=d.index))


def votes(d: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Per Indian industry group: how many foreign agents of the same trade have a view, and the share falling and rising."""
    out = {}
    for group, kinds in PEERS.items():
        x = d[d["industry"].isin(kinds) & (d["stance"] != "no view")] if len(d) else d
        if len(x) >= FEWEST:
            falling, rising = float((x["stance"] == "falling").mean()), float((x["stance"] == "rising").mean())
            out[group] = {"agents": len(x), "falling": falling, "rising": rising, "warns": falling > MOST_FALLING}
    return out


def home_votes(table: pd.DataFrame, verdicts: dict[int, str], liquid: pd.Series, least_up: float = 0.35) -> dict[str, dict[str, Any]]:
    """Per industry group in India: the agents' own votes. The group warns when fewer than 35% of its shares are above
    their 200-day average (the tested rule), or when more than half of its agents call the evidence cautious."""
    t = table[liquid]
    out = {}
    for group, x in t.groupby("industry_group"):
        v = [verdicts.get(int(i)) for i in x.index]  # type: ignore[call-overload]
        said = [y for y in v if y]
        up, cautious = float((x["sma200_gap"] > 0).mean()), said.count("cautious") / len(said) if said else 0.0
        out[str(group)] = {"agents": len(x), "above200": up, "cautious": cautious, "warns": len(x) >= 5 and (up < least_up or cautious > 0.5)}
    return out


def crowd(group: str, home: dict[str, Any], world: dict[str, Any]) -> tuple[str, ...]:
    out = []
    if (h := home.get(group)) and h["warns"]:
        out.append(f"only {100 * h['above200']:.0f}% of {group} shares in India are above their 200-day average" if h["above200"] < 0.35 else f"the evidence is cautious for {100 * h['cautious']:.0f}% of {group} companies in India")
    if (w := world.get(group)) and w["warns"]:
        out.append(f"{100 * w['falling']:.0f}% of the same trade abroad is falling ({w['agents']} companies)")
    return tuple(out)
