"""Baseline forecasts. Each returns a DataFrame indexed by issue time t with columns
t0 (forecast of Dst for hour t) and t1 (forecast for hour t+1), plus a missing_input flag.

What is known at issue time t, as in MagNet: Dst up to hour t-1, solar wind up to t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# O'Brien and McPherron (2000), JGR 105(A4), 7707
OM_B = 7.26    # nT per sqrt(nPa), pressure correction
OM_C = 11.0    # nT
OM_A = -4.4    # nT/h per mV/m, injection
OM_EC = 0.49   # mV/m, injection cutoff


def persistence(dst: pd.Series) -> pd.DataFrame:
    """Both horizons equal the latest observed hour, Dst(t-1)."""
    last = dst.shift(1)
    return pd.DataFrame({"t0": last, "t1": last, "missing_input": last.isna()})


def om_rates(dst_star, vbs):
    """dDst*/dt (nT/h) from the O'Brien-McPherron equation."""
    q = np.where(vbs > OM_EC, OM_A * (vbs - OM_EC), 0.0)
    tau = 2.40 * np.exp(9.74 / (4.69 + vbs))
    return q - dst_star / tau


def obrien_mcpherron(dst: pd.Series, omni: pd.DataFrame) -> pd.DataFrame:
    """Start from the latest observed Dst(t-1), step the equation forward one hour at a
    time with the OMNI hourly driver of hour t-1, held fixed for the second step.

    VBs = V * Bs in mV/m, with Bs = -Bz when Bz < 0 (GSM), else 0.
    Dst* = Dst - b*sqrt(Pdyn) + c. Pressure gaps up to 3 hours are filled forward.
    If the driver is missing, the forecast falls back to persistence and the hour is flagged.
    """
    sw = omni.reindex(dst.index)
    bs = np.clip(-sw["bz_gsm"], 0, None)
    vbs = (sw["speed"] * bs * 1e-3).shift(1)            # hour t-1
    p = sw["pressure"].ffill(limit=3).shift(1)
    d_last = dst.shift(1)
    star = d_last - OM_B * np.sqrt(p) + OM_C
    star0 = star + om_rates(star, vbs)                   # Dst* at hour t
    star1 = star0 + om_rates(star0, vbs)                 # Dst* at hour t+1
    corr = OM_B * np.sqrt(p) - OM_C
    out = pd.DataFrame({"t0": star0 + corr, "t1": star1 + corr})
    missing = vbs.isna() | p.isna()
    out.loc[missing, ["t0", "t1"]] = np.column_stack([d_last[missing], d_last[missing]])
    out["missing_input"] = missing
    return out
