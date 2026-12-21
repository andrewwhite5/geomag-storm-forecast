"""Archived real-time satellite data (DSCOVR and ACE) for the storm windows, on MagNet's columns.

The models were trained on this kind of data: stamped when the satellite measured it, and not
cleaned up afterwards. OMNI differs in both ways. Rules are in the README ("Live satellite test").

Download with: uv run python -m geomag_storm_forecast.live
"""

from __future__ import annotations

import gzip
import io
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.io import netcdf_file

from geomag_storm_forecast.data import RAW, ROOT

NOAA = "https://archive.data.noaa.gov/satellite-spaceweather"
ACE = "https://sohoftp.nascom.nasa.gov/sdb/goes/ace/daily"
FOLDER = RAW / "live"
FIELD = ["bt", "bx_gse", "by_gse", "bz_gse", "bx_gsm", "by_gsm", "bz_gsm"]
PLASMA = ["speed", "density", "temperature"]
MIN_GOOD = 30  # unflagged minutes an hour needs, for field and for plasma, to use a satellite


def days(storms: pd.DataFrame) -> pd.DatetimeIndex:
    """Each storm window plus the 8 days before it (model input) and 1 day after."""
    out = pd.DatetimeIndex([])
    for s in storms.itertuples():
        out = out.union(pd.date_range(s.window_start.floor("D") - pd.Timedelta(days=8),
                                      s.window_end.floor("D") + pd.Timedelta(days=1)))
    return out


def _get(url: str) -> bytes | None:
    for i in range(4):
        try:
            return urllib.request.urlopen(url, timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            err = e
        except OSError as e:
            err = e
        time.sleep(1 + i)
    raise err


def download(storms: pd.DataFrame) -> None:
    want = {d.strftime("%Y%m%d") for d in days(storms)}
    months = sorted({(p, f"{d[:4]}/{d[4:6]}/") for d in want for p in ("FC/f1m/", "MAG/m1m/")})

    def listing(q):
        x = _get(f"{NOAA}?list-type=2&max-keys=1000&prefix=" + urllib.parse.quote("DSCOVR/DSCOVR/" + q[0] + q[1]))
        return re.findall(r"<Key>(.*?)</Key>", x.decode())

    with ThreadPoolExecutor(8) as ex:
        keys = sorted(k for found in ex.map(listing, months) for k in found)
    latest = {}
    for k in keys:  # the last processing of each day wins
        m = re.search(r"oe_(\w\dm)_dscovr_s(\d{8})", k)
        if m and m[2] in want:
            latest[m[1], m[2]] = k
    jobs = [(f"{NOAA}/{k}", FOLDER / "dscovr" / k.split("/")[-1]) for k in latest.values()]
    jobs += [(f"{ACE}/{d}_ace_{k}_1m.txt", FOLDER / "ace" / f"{d}_ace_{k}_1m.txt") for d in want for k in ("swepam", "mag")]

    def fetch(job):
        url, dest = job
        if not dest.exists() and (b := _get(url)) is not None:
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_suffix(".part")
            part.write_bytes(b)
            os.replace(part, dest)

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(fetch, jobs))


def _read_dscovr(path) -> pd.DataFrame:
    raw = netcdf_file(io.BytesIO(gzip.decompress(path.read_bytes())), mmap=False).variables
    names = {c: c for c in FIELD} if "_m1m_" in path.name else {c: f"proton_{c}" for c in PLASMA}
    d = pd.DataFrame({c: raw[v].data.astype(float) for c, v in names.items()},
                     index=pd.to_datetime(raw["time"].data.astype("int64"), unit="ms").floor("min"))
    d = d.where(d > -9000)
    d["good"] = raw["overall_quality"].data == 0
    return d


def _read_ace(path) -> pd.DataFrame:
    r = [x.split() for x in path.read_text().splitlines() if x.startswith("20")]
    cols = {"bx_gsm": 7, "by_gsm": 8, "bz_gsm": 9, "bt": 10} if "_mag_" in path.name else \
        {"density": 7, "speed": 8, "temperature": 9}
    d = pd.DataFrame({c: [float(x[i]) for x in r] for c, i in cols.items()},
                     index=pd.to_datetime([x[0] + x[1] + x[2] + x[3] for x in r], format="%Y%m%d%H%M"))
    d = d.where(d > -900)
    d["good"] = [x[6] == "0" for x in r]
    return d


def gsm_angle(t: pd.DatetimeIndex) -> np.ndarray:
    """Angle between the GSE and GSM z axes (Hapgood 1992), from the date and the tilt of Earth's magnetic pole."""
    mjd = np.asarray((t - pd.Timestamp("1858-11-17")) / pd.Timedelta(days=1))
    day = np.floor(mjd)
    c, h = (day - 51544.5) / 36525, (mjd - day) * 24
    spin, tilt = np.radians(100.461 + 36000.770 * c + 15.04107 * h), np.radians(23.439 - 0.013 * c)
    m = np.radians(357.528 + 35999.050 * c + 0.04107 * h)
    sun = np.radians(280.460 + 36000.772 * c + 0.04107 * h + (1.915 - 0.0048 * c) * np.sin(m) + 0.020 * np.sin(2 * m))
    lat, lon = np.radians(80.75), np.radians(-72.7)  # north geomagnetic pole, early 2020s
    x, y, z = np.cos(lat) * np.cos(lon + spin), np.cos(lat) * np.sin(lon + spin), np.sin(lat)
    y1, z1 = np.cos(tilt) * y + np.sin(tilt) * z, -np.sin(tilt) * y + np.cos(tilt) * z
    return np.arctan2(-np.sin(sun) * x + np.cos(sun) * y1, z1)


def satellites() -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """(field, plasma) per satellite, each with a "good" column (unflagged and present)."""
    out = {}
    for name, read, pats in (("dscovr", _read_dscovr, ("*_m1m_*", "*_f1m_*")), ("ace", _read_ace, ("*_mag_*", "*_swepam_*"))):
        parts = []
        for pat in pats:
            d = pd.concat([read(f) for f in sorted((FOLDER / name).glob(pat))]).sort_index()
            d = d[~d.index.duplicated()]
            d["good"] &= d.drop(columns="good").notna().all(axis=1)
            parts.append(d)
        out[name] = tuple(parts)
    f = out["ace"][0]
    a = gsm_angle(f.index)
    f["bx_gse"], f["by_gse"], f["bz_gse"] = f["bx_gsm"], np.cos(a) * f["by_gsm"] + np.sin(a) * f["bz_gsm"], \
        -np.sin(a) * f["by_gsm"] + np.cos(a) * f["bz_gsm"]
    return out


def combined(strict: bool = False) -> pd.DataFrame:
    """One satellite per UTC hour, on a full 1-minute grid (hours without data are missing).

    DSCOVR if the hour has at least MIN_GOOD unflagged minutes of both field and plasma, else ACE
    if it does, else the one with more unflagged minutes in its weaker instrument (ties: DSCOVR).
    strict=True also drops every flagged minute. Column "satellite" says which was used.
    """
    sat = satellites()
    tables, good = {}, {}
    grid = pd.date_range(min(p.index[0] for v in sat.values() for p in v).floor("D"),
                         max(p.index[-1] for v in sat.values() for p in v).ceil("D"), freq="min", inclusive="left")
    for name, (f, p) in sat.items():
        gf, gp = (x["good"].reindex(grid, fill_value=False).astype(bool) for x in (f, p))
        f, p = f[FIELD].reindex(grid), p[PLASMA].reindex(grid)
        if strict:
            f, p = f.where(gf), p.where(gp)
        tables[name] = pd.concat([f, p], axis=1)
        hour = grid.floor("h")
        good[name] = np.minimum(gf.groupby(hour).transform("sum"), gp.groupby(hour).transform("sum")).to_numpy()
    use_ace = (good["dscovr"] < MIN_GOOD) & (good["ace"] > good["dscovr"])
    out = tables["dscovr"].copy()
    out[use_ace] = tables["ace"][out.columns][use_ace]
    out["satellite"] = np.where(use_ace, "ace", "dscovr")
    out["good_minutes"] = np.where(use_ace, good["ace"], good["dscovr"])
    out.index.name = "time"
    return out


def main() -> None:
    storms = pd.read_csv(ROOT / "results" / "storm_list.csv", parse_dates=["min_time", "window_start", "window_end"])
    download(storms)


if __name__ == "__main__":
    main()
