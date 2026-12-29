"""Beta / vol / size / ADV-neutral percentile (MS2 diagnostics), shared by the live predict path and the P7 backtest."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from ideation.rank.percentile import percentile
from ideation.tactical.diagnostics import residualize

BV = ["beta_252", "rvol_63", "idio_vol"]
BVLS = [*BV, "ln_mcap", "ln_adv"]


def neutral_ranks(p: pd.Series, controls: pd.DataFrame) -> pd.DataFrame:
    """Percentile of the score after removing its cross-sectional dependence on risk controls (MS2 diagnostics).

    ``z = Φ⁻¹(p)`` is regressed on [beta_252, rvol_63, idio_vol] (BV) and additionally [ln mcap, ln ADV63] (BVLS) with
    an intercept; the percentile of each residual is the neutral rank. Missing controls take the cross-sectional
    median (``diagnostics._xs_residual``). The calibrated alpha is NEVER fitted on these ranks (they carry no OOS
    calibration); they exist so that downstream BL can build views on the neutral alpha."""
    df = controls.copy()
    df["anchor"] = 0
    df["ln_mcap"] = np.log(df["mcap_pit_cr"].where(df["mcap_pit_cr"] > 0))
    df["ln_adv"] = np.log(df["adv63_lakh"].where(df["adv63_lakh"] > 0))
    df["z"] = norm.ppf(p.clip(1e-6, 1 - 1e-6).to_numpy())
    out = pd.DataFrame(index=df.index)
    out["neutral_p_bv"] = percentile(residualize(df, "z", BV, wins=False))
    out["neutral_p_bvls"] = percentile(residualize(df, "z", BVLS, wins=False))
    return out
