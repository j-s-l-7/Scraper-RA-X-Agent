"""Loaders for ``config/profiles.yaml`` and ``config/costs.yaml`` (the MS3 costs file is reused, keys only added)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from ideation.config import REPO_ROOT

UNPROMOTED = (
    "MODEL STATE: no model was promoted (05 §10.3). The shipped 1Y signal is the equal-weight composite P1_COMP_EW; "
    "its information content is weak (IC about 0.03, flat calibration, decile hit rates 47-54%). Views here are small "
    "and wide by construction; the portfolio is mostly the CAPM prior with a risk-aware tilt. Not investment advice."
)


def load_profiles(config_dir: Path | None = None) -> dict[str, Any]:
    return yaml.safe_load(((config_dir or REPO_ROOT / "config") / "profiles.yaml").read_text())


def load_costs(config_dir: Path | None = None) -> dict[str, Any]:
    return yaml.safe_load(((config_dir or REPO_ROOT / "config") / "costs.yaml").read_text())


def profile(cfg: dict[str, Any], name: str) -> dict[str, Any]:
    key = name.lower()
    if key not in cfg["profiles"]:
        raise ValueError(f"unknown profile {name!r}; choose from {sorted(cfg['profiles'])}")
    return {"name": key, **cfg["profiles"][key]}
