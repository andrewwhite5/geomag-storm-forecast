"""Read the raw files from data/raw/ into tidy pandas tables (UTC timestamps).

Time convention: every hourly value is stamped at the START of its hour, so the
Kyoto value in column "1" (00-01 UT) is stamped 00:00. OMNI uses the same convention.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"


def kyoto_dst() -> pd.Series:
    """Provisional hourly Dst (nT) from the Kyoto WDC-format monthly files."""
    times, vals = [], []
    for f in sorted((RAW / "kyoto").glob("dst*.for.request")):
        for line in f.read_text().splitlines():
            if not line.startswith("DST"):
                continue
            year = int(line[14:16] + line[3:5])
            day = pd.Timestamp(year=year, month=int(line[5:7]), day=int(line[8:10]))
            base = int(line[16:20])
            for h in range(24):
                v = int(line[20 + 4 * h:24 + 4 * h])
                times.append(day + pd.Timedelta(hours=h))
                vals.append(np.nan if v == 9999 else base * 100 + v)
    return pd.Series(vals, index=pd.DatetimeIndex(times, name="time"), name="dst").sort_index()


def _doy_time(df: pd.DataFrame, minute: bool) -> pd.DatetimeIndex:
    t = pd.to_datetime(df["year"].astype(str), format="%Y") + pd.to_timedelta(df["doy"] - 1, "D") \
        + pd.to_timedelta(df["hour"], "h")
    if minute:
        t = t + pd.to_timedelta(df["minute"], "min")
    return pd.DatetimeIndex(t, name="time")


def omni_hourly() -> pd.DataFrame:
    """OMNI2 hourly: Bz GSM (nT), density (cm^-3), speed (km/s), dynamic pressure (nPa), Dst."""
    cols = {0: "year", 1: "doy", 2: "hour", 16: "bz_gsm", 23: "density", 24: "speed",
            28: "pressure", 40: "omni_dst"}
    fills = {"bz_gsm": 999.9, "density": 999.9, "speed": 9999.0, "pressure": 99.99, "omni_dst": 99999}
    parts = []
    for f in sorted((RAW / "omni").glob("omni2_*.dat")):
        d = pd.read_csv(f, sep=r"\s+", header=None, usecols=list(cols)).rename(columns=cols)
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d.index = _doy_time(d, minute=False)
    d = d.drop(columns=["year", "doy", "hour"])
    for c, fill in fills.items():
        d.loc[d[c] >= fill, c] = np.nan
    return d


def omni_minute(years=None) -> pd.DataFrame:
    """OMNI HRO 1-minute data with MagNet's column names.

    MagNet's bt is the field magnitude, and its bx_gsm equals bx_gse. Temperature in K.
    """
    cols = {0: "year", 1: "doy", 2: "hour", 3: "minute", 13: "bt", 14: "bx_gsm", 15: "by_gse", 16: "bz_gse", 17: "by_gsm",
            18: "bz_gsm", 21: "speed", 25: "density", 26: "temperature"}
    fills = {"bt": 9999.99, "bx_gsm": 9999.99, "by_gse": 9999.99, "bz_gse": 9999.99, "by_gsm": 9999.99, "bz_gsm": 9999.99,
             "speed": 99999.9, "density": 999.99, "temperature": 9999999.0}
    parts = []
    for f in sorted((RAW / "omni").glob("omni_min*.asc")):
        if years and int(f.stem[-4:]) not in years:
            continue
        d = pd.read_csv(f, sep=r"\s+", header=None, usecols=list(cols)).rename(columns=cols)
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d.index = _doy_time(d, minute=True)
    d = d.drop(columns=["year", "doy", "hour", "minute"])
    for c, fill in fills.items():
        d.loc[d[c] >= fill, c] = np.nan
    return d.astype(np.float32)


def smoothed_sunspots() -> pd.Series:
    """SILSO 13-month smoothed sunspot number by month (month start). Missing months dropped."""
    d = pd.read_csv(RAW / "silso" / "SN_ms_tot_V2.0.csv", sep=";", header=None,
                    usecols=[0, 1, 3], names=["year", "month", "ssn"])
    d = d[d["ssn"] >= 0]
    idx = pd.to_datetime(dict(year=d["year"], month=d["month"], day=1))
    return pd.Series(d["ssn"].to_numpy(), index=pd.DatetimeIndex(idx, name="time"), name="smoothed_ssn")
