"""Build the storm list from provisional Dst with the fixed rule in the README.

Run with:  uv run python -m geomag_storm_forecast.storms

Rule, as implemented:
  1. Every unbroken run of hours with Dst <= -100 nT is a candidate; its time is the
     hour of its lowest Dst (the first such hour if there is a tie).
  2. Going through candidates in time order, a candidate whose minimum is less than 72
     hours after the current storm's minimum joins that storm. The storm keeps the lower
     of the two minima (and its time).
  3. Window: 24 hours before the minimum to 72 hours after it.
"""

from __future__ import annotations

import pandas as pd

from geomag_storm_forecast.data import ROOT, kyoto_dst

THRESHOLD, MERGE_H, BEFORE_H, AFTER_H = -100, 72, 24, 72


def storm_list(dst: pd.Series) -> pd.DataFrame:
    below = dst <= THRESHOLD
    run_id = (below != below.shift()).cumsum()[below]
    cands = [(g.idxmin(), g.min()) for _, g in dst[below].groupby(run_id)]
    storms: list[list] = []
    for t, v in cands:
        if storms and (t - storms[-1][0]) < pd.Timedelta(hours=MERGE_H):
            if v < storms[-1][1]:
                storms[-1][0], storms[-1][1] = t, v
            storms[-1][2] += 1
        else:
            storms.append([t, v, 1])
    df = pd.DataFrame(storms, columns=["min_time", "min_dst", "n_runs_merged"])
    df["window_start"] = df["min_time"] - pd.Timedelta(hours=BEFORE_H)
    df["window_end"] = df["min_time"] + pd.Timedelta(hours=AFTER_H)
    df.insert(0, "storm_id", [t.strftime("S%Y%m%d") for t in df["min_time"]])
    return df


def main() -> None:
    dst = kyoto_dst()
    df = storm_list(dst)
    out = ROOT / "results" / "storm_list.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False, date_format="%Y-%m-%d %H:%M")
    print(df.to_string(index=False))
    print(f"\n{len(df)} storms, Dst {dst.index.min():%Y-%m-%d} to {dst.index.max():%Y-%m-%d}")


if __name__ == "__main__":
    main()
