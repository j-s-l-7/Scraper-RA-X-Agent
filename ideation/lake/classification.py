"""Industry labels from the industry code, for rows whose label names slipped a level.

Screener's company page used to list four classification links (broad sector, sector, broad industry, industry). Since
December 2026 it lists only the last two, and the scraper assigns names by position, so a re-scraped company gets its
*industry* in ``sector`` and its *sub-industry* in ``industry_group`` (281 of 2,618 companies in the 2026-12-24
snapshot). ``industry_code`` is still right and its prefixes encode every level: ``IN07 02 03 001`` = sector, group,
industry, sub-industry. The first two levels are small closed lists, so they are constants here (taken from the
2026-11-05 research snapshot, where each prefix had exactly one name).

They live in code, not in ``config/``: every YAML there is hashed into ``config_hash``, and this is a data repair, not
a methodology choice.
"""

from __future__ import annotations

import logging

import pandas as pd

log = logging.getLogger("ideation.lake")

SECTORS = {
    "IN01": "Commodities", "IN02": "Consumer Discretionary", "IN03": "Energy", "IN04": "Fast Moving Consumer Goods",
    "IN05": "Financial Services", "IN06": "Healthcare", "IN07": "Industrials", "IN08": "Information Technology",
    "IN09": "Services", "IN10": "Telecommunication", "IN11": "Utilities", "IN12": "Diversified",
}  # fmt: skip
GROUPS = {
    "IN0101": "Chemicals", "IN0102": "Construction Materials", "IN0103": "Metals & Mining",
    "IN0104": "Forest Materials", "IN0201": "Automobile and Auto Components", "IN0202": "Consumer Durables",
    "IN0203": "Textiles", "IN0204": "Media, Entertainment & Publication", "IN0205": "Realty",
    "IN0206": "Consumer Services", "IN0301": "Oil, Gas & Consumable Fuels", "IN0401": "Fast Moving Consumer Goods",
    "IN0501": "Financial Services", "IN0601": "Healthcare", "IN0701": "Construction", "IN0702": "Capital Goods",
    "IN0801": "Information Technology", "IN0901": "Services", "IN1001": "Telecommunication", "IN1101": "Power",
    "IN1102": "Utilities", "IN1201": "Diversified",
}  # fmt: skip
LABEL_COLUMNS = ("sector", "industry_group", "industry", "sub_industry", "industry_code")


def repair_classification(df: pd.DataFrame) -> pd.DataFrame:
    """Put shifted labels back on their level. Returns ``df`` itself when nothing is shifted.

    A row is shifted when its sector or group disagrees with its own code. Its raw ``sector`` is then the industry and
    its raw ``industry_group`` the sub-industry (the stored ``industry``/``sub_industry`` may be stale, because the
    scraper keeps the old value when the page has none). Rows with an unknown code prefix are left alone and logged.
    """
    if not set(LABEL_COLUMNS) <= set(df.columns) or df.empty:
        return df
    code = df["industry_code"].astype("string")
    sector, group = code.str[:4].map(SECTORS), code.str[:6].map(GROUPS)
    known = (sector.notna() & group.notna()).to_numpy(dtype=bool)
    unknown = int((code.notna().to_numpy(dtype=bool) & ~known).sum())
    if unknown:
        log.warning("classification: %d rows with an unknown industry code were left unchanged", unknown)
    differs = (df["sector"].astype("string") != sector) | (df["industry_group"].astype("string") != group)
    shifted = known & differs.fillna(True).to_numpy(dtype=bool)
    if not shifted.any():
        return df
    out = df.copy()
    # Only a row that carries two names can move them down; an empty label is just filled from the code.
    move = shifted & df["sector"].notna().to_numpy(dtype=bool) & df["industry_group"].notna().to_numpy(dtype=bool)
    out.loc[move, "industry"] = df.loc[move, "sector"]
    out.loc[move, "sub_industry"] = df.loc[move, "industry_group"]
    out.loc[shifted, "sector"] = sector[shifted].astype(object).to_numpy()
    out.loc[shifted, "industry_group"] = group[shifted].astype(object).to_numpy()
    log.info("classification: %d shifted rows repaired from their industry code", int(shifted.sum()))
    return out
