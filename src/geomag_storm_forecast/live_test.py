"""Rerun the trained models on archived real-time satellite data for the 27 storms. Rules are in the README.

Run with:
  uv run python -m geomag_storm_forecast.live                          # download the data
  uv run python -m geomag_storm_forecast.live_test --run second_place  # forecasts, one model at a time
  uv run python -m geomag_storm_forecast.live_test --score             # compare, once all three have run
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from geomag_storm_forecast import data, evaluate, lag_test, live
from geomag_storm_forecast.data import ROOT

FOLDERS = {"first_place": "bilstm", "second_place": "cnn2", "tutorial_lstm": "lstm"}
INPUTS = ["omni", "omni_unshifted", "live", "live_strict"]
MARGIN = pd.Timedelta(hours=6)  # extra hours around each window, so forecasts can be moved in the lag check
# storms where DSCOVR has data for fewer than 88% of minutes on the peak day and the day before
PATCHY = ["S20250101", "S20250930", "S20251106", "S20251112", "S20260120", "S20260704"]
SEEDS = range(5)


def storm_table() -> pd.DataFrame:
    return pd.read_csv(evaluate.RESULTS / "storm_list.csv", parse_dates=["min_time", "window_start", "window_end"])


def path(model: str, seed: int, kind: str):
    return ROOT / "models" / FOLDERS[model] / f"seed{seed}" / f"{kind}_forecasts.csv"


def run(model: str) -> None:
    from geomag_storm_forecast.models import bilstm, cnn2, lstm

    storms = storm_table()
    folder = ROOT / "models" / FOLDERS[model]
    for kind in ("live", "live_strict"):
        sw = live.combined(strict=kind == "live_strict").drop(columns=["satellite", "good_minutes"])
        t0 = sw.index[0]
        issue = pd.DatetimeIndex([])
        for s in storms.itertuples():
            issue = issue.union(pd.date_range(s.window_start - MARGIN, s.window_end + MARGIN, freq="h"))
        times = pd.Series(issue - t0)
        ss = data.smoothed_sunspots()
        ss = pd.DataFrame({"timedelta": ss.index - t0, "smoothed_ssn": ss.to_numpy()})
        for c in ("gse", "gsm"):
            x, y, z = (sw[f"b{a}_{c}"] for a in "xyz")
            sw[f"phi_{c}"] = np.degrees(np.arctan2(y, x)) % 360
            sw[f"theta_{c}"] = np.degrees(np.arctan2(z, np.hypot(x, y)))
        sw = sw.reset_index(drop=True)
        sw["timedelta"] = pd.timedelta_range(pd.Timedelta(0), periods=len(sw), freq="1min")
        sw["period"] = "live"
        if model == "second_place":
            norm = pd.read_csv(folder / "norm_df.csv", index_col=0)
        else:
            m = bilstm if model == "first_place" else lstm
            prep = pd.read_csv(folder / ("prep.csv" if model == "first_place" else "scaler.csv"), index_col=0)
            x = m.windows(m.hourly(sw).loc["live"], ss, times, prep)
        for seed in SEEDS:
            if model == "second_place":
                p = cnn2.predict_period(sw, ss, times, cnn2.load_ensemble(folder / f"seed{seed}"), norm)[["t0", "t1"]].to_numpy()
            else:
                p = m.predict(m.load(folder / f"seed{seed}"), x)
            pd.DataFrame({"t0": p[:, 0], "t1": p[:, 1]}, index=pd.DatetimeIndex(issue, name="time")).to_csv(path(model, seed, kind))
            print("ready:", model, kind, "seed", seed, flush=True)


def score() -> None:
    dst, storms = data.kyoto_dst(), storm_table()
    f = {(m, k, s): evaluate.by_target(pd.read_csv(path(m, s, k), index_col=0, parse_dates=True)[["t0", "t1"]])
         for m in FOLDERS for k in INPUTS for s in SEEDS}
    hours = pd.DatetimeIndex([])
    for s in storms.itertuples():
        hours = hours.union(pd.date_range(s.window_start, s.window_end, freq="h"))
    hours = hours.intersection(dst.dropna().index)
    for x in f.values():
        for s in lag_test.SHIFTS:
            hours = hours.intersection(x.dropna().index - pd.Timedelta(hours=s))
    low = hours[dst[hours] <= -100]
    good_storms = storms[~storms["storm_id"].isin(PATCHY)]
    out = {"hours": len(hours), "storm_hours": len(low), "patchy_storms": PATCHY, "models": {}, "first_vs_second_place": {}}
    table = {}
    for k in INPUTS:
        for m in FOLDERS:
            r = {}
            for label, h in (("windows", hours), ("dst<=-100", low)):
                c = np.mean([lag_test.curve(f[m, k, s], dst, h) for s in SEEDS], axis=0)
                r[label] = {"rmse": round(float(c[list(lag_test.SHIFTS).index(0)]), 2), "lag_h": round(lag_test.lag(c), 2)}
            ps = evaluate.per_storm(dst, {str(s): f[m, k, s] for s in SEEDS}, storms)
            ps = ps[ps["horizon"] == "t+1"]
            size = ps.assign(size=ps["peak_error"].abs()).groupby("storm_id")["size"].mean()
            r["t1_abs_peak_error"] = round(float(size.mean()), 1)
            table[f"{m}_{k}"] = size.round(1)
            out["models"].setdefault(k, {})[m] = r
            print(k, m, json.dumps(r))
        named = {f"{FOLDERS[m]}_seed{s}": f[m, k, s] for m in ("first_place", "second_place") for s in SEEDS}
        for label, st in (("all_27", storms), ("good_dscovr_21", good_storms)):
            r = evaluate.main_measure(evaluate.per_storm(dst, named, st), list(SEEDS), new="bilstm", base="cnn2",
                                      names=("second_place", "first_place"))["t+1"]
            r["first_place_closer"] = r.pop("storms_improved")
            lo, hi = r["ci95"]
            r["clear_difference"] = bool(lo > 0 or hi < 0)
            del r["clear_improvement"]
            out["first_vs_second_place"].setdefault(k, {})[label] = r
            print(k, label, json.dumps(r))
    # how much data each storm had, from 24 hours before the peak to the peak
    sat = live.combined()
    strict = live.combined(strict=True)["speed"]
    rows = []
    for s in storms.itertuples():
        w = sat[s.min_time - pd.Timedelta(hours=24):s.min_time]
        rows.append({"storm_id": s.storm_id, "min_dst": s.min_dst, "ace_pct": round(100 * (w["satellite"] == "ace").mean()),
                     "plasma_pct": round(100 * w["speed"].notna().mean()), "field_pct": round(100 * w["bz_gsm"].notna().mean()),
                     "unflagged_plasma_pct": round(100 * strict[w.index].notna().mean())})
    pd.DataFrame(rows).set_index("storm_id").join(pd.DataFrame(table)).to_csv(evaluate.RESULTS / "live_test_per_storm.csv")
    (evaluate.RESULTS / "live_test.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=list(FOLDERS))
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    if a.run:
        run(a.run)
    if a.score:
        score()
