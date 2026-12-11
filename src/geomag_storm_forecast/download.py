"""Download the raw data this project uses.

Run with:  uv run python -m geomag_storm_forecast.download

Everything lands in data/raw/ (not committed). A small manifest with the
download date and file checksums is written to results/data_manifest.json,
which IS committed, because provisional Dst can be revised later.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
MANIFEST = ROOT / "results" / "data_manifest.json"

MAGNET_DATA = {  # Zenodo 10.5281/zenodo.8197443
    "public.zip": ("https://zenodo.org/api/records/8197443/files/public.zip/content",
                   "3f9b3ef7fa405dc67ab0f7b50a1736f9"),
    "private.zip": ("https://zenodo.org/api/records/8197443/files/private.zip/content",
                    "ed5cdc66cf63608490e00e3166180811"),
}
MAGNET_CODE = (  # Zenodo 10.5281/zenodo.8329880
    "https://zenodo.org/api/records/8329881/files/magnet-geomagnetic-field-1.0.zip/content",
    "e7e6c9785ba7d00c28ba587840a0f21e",
)
KYOTO_PROVISIONAL = "https://wdc.kugi.kyoto-u.ac.jp/dst_provisional/{yyyymm}/dst{yymm}.for.request"
OMNI_MIN = "https://spdf.gsfc.nasa.gov/pub/data/omni/high_res_omni/omni_min{year}.asc"
OMNI_HOUR = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{year}.dat"

SILSO_SMOOTHED = "https://www.sidc.be/SILSO/INFO/snmstotcsv.php"  # 13-month smoothed sunspot number

FIRST_YEAR = 2021


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path, force: bool = False) -> bool:
    """Download url to dest. Returns False if the server says 404."""
    if dest.exists() and not force:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise
    tmp.replace(dest)
    print("downloaded", dest.relative_to(ROOT))
    return True


def get_magnet() -> None:
    for name, (url, checksum) in MAGNET_DATA.items():
        dest = RAW / "magnet_data" / name
        fetch(url, dest)
        assert md5(dest) == checksum, f"checksum mismatch for {name}"
        out = dest.with_suffix("")
        if not out.exists():
            zipfile.ZipFile(dest).extractall(out)
    dest = RAW / "magnet_code" / "code.zip"
    fetch(MAGNET_CODE[0], dest)
    assert md5(dest) == MAGNET_CODE[1], "checksum mismatch for MagNet code"
    if not (RAW / "magnet_code" / "code").exists():
        zipfile.ZipFile(dest).extractall(RAW / "magnet_code" / "code")


def get_kyoto(today: dt.date) -> list[str]:
    """Provisional Dst, one file per month. Always re-downloaded (values can be revised)."""
    months = []
    y, m = FIRST_YEAR, 1
    while (y, m) <= (today.year, today.month):
        yyyymm = f"{y}{m:02d}"
        url = KYOTO_PROVISIONAL.format(yyyymm=yyyymm, yymm=yyyymm[2:])
        if fetch(url, RAW / "kyoto" / f"dst{yyyymm[2:]}.for.request", force=True):
            months.append(yyyymm)
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return months


def get_omni(today: dt.date) -> None:
    # The current year's file grows as OMNI catches up, so always refresh it.
    # 1-minute data starts a year early: the CNN needs 7 days of lead-in before 2021-01-01.
    for year in range(FIRST_YEAR - 1, today.year + 1):
        force = year >= today.year - 1
        if year >= FIRST_YEAR:
            fetch(OMNI_HOUR.format(year=year), RAW / "omni" / f"omni2_{year}.dat", force=force)
        fetch(OMNI_MIN.format(year=year), RAW / "omni" / f"omni_min{year}.asc", force=force)


def main() -> None:
    today = dt.datetime.now(dt.timezone.utc).date()
    get_magnet()
    months = get_kyoto(today)
    get_omni(today)
    fetch(SILSO_SMOOTHED, RAW / "silso" / "SN_ms_tot_V2.0.csv", force=True)
    files = sorted(p for p in (RAW / "kyoto").glob("*") if p.is_file()) + sorted(
        p for p in (RAW / "omni").glob("*") if p.is_file()
    ) + [RAW / "silso" / "SN_ms_tot_V2.0.csv"]
    MANIFEST.parent.mkdir(exist_ok=True)
    MANIFEST.write_text(json.dumps({
        "downloaded_utc": today.isoformat(),
        "kyoto_provisional_months": [months[0], months[-1]] if months else [],
        "files": {p.relative_to(RAW).as_posix(): md5(p) for p in files},
    }, indent=1) + "\n")
    print(f"Kyoto provisional Dst: {months[0]} to {months[-1]}")


if __name__ == "__main__":
    main()
