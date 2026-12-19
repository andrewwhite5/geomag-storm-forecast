"""Score forecasts on 2021 onward with the metrics fixed in the README.

Run with:
  uv run python -m geomag_storm_forecast.evaluate                      # baselines only
  uv run python -m geomag_storm_forecast.evaluate --cnn2 0 1 2 3 4     # plus CNN seeds, for the
      original and (if tuning chose one) the storm-focused version, scored together
  uv run python -m geomag_storm_forecast.evaluate --cnn2 0 1 2 3 4 --lstm 0 1 2 3 4 --bilstm 0 1 2 3 4    # all models

Forecasts are lined up by target hour: for target hour T, the "t0" forecast was issued
at T and the "t+1" forecast at T-1. RMSE pools both horizons, as MagNet did.
Only hours where every model has a forecast and truth exists are scored.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from geomag_storm_forecast import baselines, data
from geomag_storm_forecast.data import ROOT

RESULTS = ROOT / "results"
MODELS = ROOT / "models" / "cnn2"
TUNING = RESULTS / "storm_version_tuning.json"


def cnn2_forecasts(dst: pd.Series, seed: int, storm_weight: int = 1, undo_shift: bool = False) -> pd.DataFrame:
    """2nd place CNN driven by OMNI 1-minute data. Cached per seed."""
    folder = MODELS if storm_weight == 1 else MODELS.with_name(f"cnn2_storm{storm_weight}")
    cache = folder / f"seed{seed}" / ("omni_unshifted_forecasts.csv" if undo_shift else "omni_forecasts.csv")
    if cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    from geomag_storm_forecast.models import cnn2

    sw = data.omni_minute(undo_shift=undo_shift)
    t0 = sw.index[0]
    sw = sw.reset_index(drop=True)
    sw.insert(0, "timedelta", pd.timedelta_range(pd.Timedelta(0), periods=len(sw), freq="1min"))
    # Sunspots: the smoothed number for the month of t, or the latest one published
    # if that month has none yet (SILSO's smoothed values lag about 6 months).
    ss = data.smoothed_sunspots()
    ss = pd.DataFrame({"timedelta": ss.index - t0, "smoothed_ssn": ss.to_numpy()})
    times = pd.Series(dst.index[dst.index >= t0 + pd.Timedelta("7D")] - t0)
    norm = pd.read_csv(MODELS / "norm_df.csv", index_col=0)
    pred = cnn2.predict_period(sw, ss, times, cnn2.load_ensemble(folder / f"seed{seed}"), norm)
    out = pd.DataFrame({"t0": pred["t0"].to_numpy(), "t1": pred["t1"].to_numpy()},
                       index=pd.DatetimeIndex(t0 + pred["timedelta"], name="time"))
    # missing input: no valid plasma or field data in the last hour before t
    last_hour = sw.set_index(t0 + sw["timedelta"])[["bt", "speed"]].notna().all(axis=1)
    ok = last_hour.astype(float).rolling(60).max().shift(1).reindex(out.index)
    out["missing_input"] = ~(ok > 0)
    out.to_csv(cache)
    return out


def lstm_forecasts(dst: pd.Series, seed: int, undo_shift: bool = False) -> pd.DataFrame:
    """Tutorial LSTM driven by OMNI 1-minute data. Cached per seed."""
    folder = ROOT / "models" / "lstm"
    cache = folder / f"seed{seed}" / ("omni_unshifted_forecasts.csv" if undo_shift else "omni_forecasts.csv")
    if cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    from geomag_storm_forecast.models import lstm

    sw = data.omni_minute(undo_shift=undo_shift)
    t0 = sw.index[0]
    sw["bx_gse"] = sw["bx_gsm"]  # the x axis is the same in both systems
    ok = sw[["bt", "speed"]].notna().all(axis=1).astype(float).rolling(60).max().shift(1)
    sw = sw.reset_index(drop=True)
    sw["timedelta"] = pd.timedelta_range(pd.Timedelta(0), periods=len(sw), freq="1min")
    sw["period"] = "omni"
    ss = data.smoothed_sunspots()
    ss = pd.DataFrame({"timedelta": ss.index - t0, "smoothed_ssn": ss.to_numpy()})
    times = pd.Series(dst.index[dst.index >= t0 + pd.Timedelta("7D")] - t0)
    x = lstm.windows(lstm.hourly(sw).loc["omni"], ss, times, pd.read_csv(folder / "scaler.csv", index_col=0))
    p = lstm.predict(lstm.load(folder / f"seed{seed}"), x)
    out = pd.DataFrame({"t0": p[:, 0], "t1": p[:, 1]}, index=pd.DatetimeIndex(t0 + times, name="time"))
    out["missing_input"] = ~(ok.reindex(out.index) > 0)
    out.to_csv(cache)
    return out


def bilstm_forecasts(dst: pd.Series, seed: int, undo_shift: bool = False) -> pd.DataFrame:
    """1st place model driven by OMNI 1-minute data. Cached per seed.

    OMNI has no field angles, so they are computed from the field components. On the MagNet
    data this reproduces its own angle columns to about 0.1 degrees.
    """
    folder = ROOT / "models" / "bilstm"
    cache = folder / f"seed{seed}" / ("omni_unshifted_forecasts.csv" if undo_shift else "omni_forecasts.csv")
    if cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    from geomag_storm_forecast.models import bilstm

    sw = data.omni_minute(undo_shift=undo_shift)
    t0 = sw.index[0]
    sw["bx_gse"] = sw["bx_gsm"]  # the x axis is the same in both systems
    for c in ("gse", "gsm"):
        x, y, z = (sw[f"b{a}_{c}"].astype(float) for a in "xyz")
        sw[f"phi_{c}"] = np.degrees(np.arctan2(y, x)) % 360
        sw[f"theta_{c}"] = np.degrees(np.arctan2(z, np.hypot(x, y)))
    ok = sw[["bt", "speed"]].notna().all(axis=1).astype(float).rolling(60).max().shift(1)
    sw = sw.reset_index(drop=True)
    sw["timedelta"] = pd.timedelta_range(pd.Timedelta(0), periods=len(sw), freq="1min")
    sw["period"] = "omni"
    ss = data.smoothed_sunspots()
    ss = pd.DataFrame({"timedelta": ss.index - t0, "smoothed_ssn": ss.to_numpy()})
    times = pd.Series(dst.index[dst.index >= t0 + pd.Timedelta("7D")] - t0)
    x = bilstm.windows(bilstm.hourly(sw).loc["omni"], ss, times, pd.read_csv(folder / "prep.csv", index_col=0))
    p = bilstm.predict(bilstm.load(folder / f"seed{seed}"), x)
    out = pd.DataFrame({"t0": p[:, 0], "t1": p[:, 1]}, index=pd.DatetimeIndex(t0 + times, name="time"))
    out["missing_input"] = ~(ok.reindex(out.index) > 0)
    out.to_csv(cache)
    return out


def by_target(f: pd.DataFrame) -> pd.DataFrame:
    """Re-index forecasts by target hour: f0(T) = t0 issued at T, f1(T) = t1 issued at T-1."""
    return pd.DataFrame({"f0": f["t0"], "f1": f["t1"].shift(1, freq="h")}).sort_index()


def rmse(err) -> float:
    err = np.asarray(err, dtype=float)
    return float(np.sqrt(np.mean(err**2))) if len(err) else float("nan")


def overall(obs: pd.Series, fc: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = {}
    pers = fc["persistence"]
    for name, f in fc.items():
        r = {}
        for label, mask in [("all", obs.notna()), ("quiet_dst>-50", obs > -50), ("dst<=-50", obs <= -50), ("dst<=-100", obs <= -100)]:
            e = pd.concat([f["f0"] - obs, f["f1"] - obs])[pd.concat([mask, mask])]
            ep = pd.concat([pers["f0"] - obs, pers["f1"] - obs])[pd.concat([mask, mask])]
            r[f"rmse_{label}"] = rmse(e)
            r[f"skill_{label}"] = 1 - np.mean(e**2) / np.mean(ep**2) if name != "persistence" else 0.0
            r[f"n_{label}"] = int(mask.sum())
        r["rmse_t0_all"], r["rmse_t1_all"] = rmse(f["f0"] - obs), rmse(f["f1"] - obs)
        rows[name] = r
    return pd.DataFrame(rows).T


def per_storm(obs: pd.Series, fc: dict[str, pd.DataFrame], storms: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in storms.itertuples():
        o = obs[s.window_start:s.window_end]
        for name, f in fc.items():
            for h in ("f0", "f1"):
                p = f[h].reindex(o.index)
                ok = p.notna() & o.notna()
                rows.append({
                    "storm_id": s.storm_id, "obs_min": o.min(), "model": name,
                    "horizon": "t0" if h == "f0" else "t+1",
                    "forecast_min": p[ok].min(),
                    "peak_error": p[ok].min() - o[ok].min(),
                    "timing_error_h": (p[ok].idxmin() - o[ok].idxmin()) / pd.Timedelta("1h"),
                    "rmse_window": rmse((p - o)[ok]),
                    "n_hours": int(ok.sum()),
                })
    return pd.DataFrame(rows)


def main_measure(ps: pd.DataFrame, seeds: list[int], new: str = "cnn2_storm", base: str = "cnn2",
                 names: tuple[str, str] = ("original", "storm_focused")) -> dict:
    """README main measure: |peak error| per storm averaged over seeds, new model minus
    base model, with a 95% bootstrap interval that resamples storms. Both horizons; t+1 is the main one."""
    out = {}
    for hz, g in ps.groupby("horizon"):
        a = g.assign(size=g["peak_error"].abs()).pivot(index="storm_id", columns="model", values="size")
        orig = a[[f"{base}_seed{s}" for s in seeds]].mean(axis=1)
        storm = a[[f"{new}_seed{s}" for s in seeds]].mean(axis=1)
        d = (storm - orig).to_numpy()
        rng = np.random.default_rng(0)
        boot = d[rng.integers(0, len(d), (10000, len(d)))].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out[hz] = {names[0]: float(orig.mean()), names[1]: float(storm.mean()), "difference": float(d.mean()),
                   "ci95": [float(lo), float(hi)], "storms": len(d), "storms_improved": int((d < 0).sum()),
                   "clear_improvement": bool(d.mean() < 0 and hi < 0)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnn2", type=int, nargs="*", default=[])
    ap.add_argument("--lstm", type=int, nargs="*", default=[])
    ap.add_argument("--bilstm", type=int, nargs="*", default=[])
    args = ap.parse_args()

    dst = data.kyoto_dst()
    omni = data.omni_hourly()
    raw = {"persistence": baselines.persistence(dst), "obrien_mcpherron": baselines.obrien_mcpherron(dst, omni)}
    for seed in args.cnn2:
        raw[f"cnn2_seed{seed}"] = cnn2_forecasts(dst, seed)
    weight = json.loads(TUNING.read_text())["chosen_weight"] if args.cnn2 and TUNING.exists() else None
    if weight:
        for seed in args.cnn2:
            raw[f"cnn2_storm_seed{seed}"] = cnn2_forecasts(dst, seed, weight)
    for seed in args.lstm:
        raw[f"lstm_seed{seed}"] = lstm_forecasts(dst, seed)
    for seed in args.bilstm:
        raw[f"bilstm_seed{seed}"] = bilstm_forecasts(dst, seed)
    missing = {k: int(v["missing_input"].reindex(dst.index).fillna(True).sum()) for k, v in raw.items()}
    fc = {k: by_target(v).reindex(dst.index) for k, v in raw.items()}
    if args.cnn2:  # ensemble mean over seeds is reported alongside each seed
        cols = [fc[f"cnn2_seed{s}"] for s in args.cnn2]
        fc["cnn2_seed_mean"] = sum(cols) / len(cols)
    if args.lstm:
        cols = [fc[f"lstm_seed{s}"] for s in args.lstm]
        fc["lstm_seed_mean"] = sum(cols) / len(cols)
    if args.bilstm:
        cols = [fc[f"bilstm_seed{s}"] for s in args.bilstm]
        fc["bilstm_seed_mean"] = sum(cols) / len(cols)
    if weight:
        cols = [fc[f"cnn2_storm_seed{s}"] for s in args.cnn2]
        fc["cnn2_storm_seed_mean"] = sum(cols) / len(cols)

    # common scoring set: truth present and every model has both horizons
    ok = dst.notna()
    for f in fc.values():
        ok &= f["f0"].notna() & f["f1"].notna()
    obs = dst.where(ok)
    fc = {k: v.where(ok, np.nan) for k, v in fc.items()}

    storms = pd.read_csv(RESULTS / "storm_list.csv", parse_dates=["min_time", "window_start", "window_end"])
    o = overall(obs.dropna(), {k: v.loc[ok] for k, v in fc.items()})
    ps = per_storm(obs, fc, storms)
    tag = "all_models" if args.lstm or args.bilstm else "with_cnn2" if args.cnn2 else "baselines"
    o.to_csv(RESULTS / f"overall_{tag}.csv", float_format="%.4f")
    ps.to_csv(RESULTS / f"per_storm_{tag}.csv", index=False, float_format="%.3f")
    if weight:
        m = {"storm_weight": weight, **main_measure(ps, args.cnn2)}
        (RESULTS / "storm_version_result.json").write_text(json.dumps(m, indent=1) + "\n")
        print(json.dumps(m, indent=1))
    if args.bilstm and args.bilstm == args.cnn2:
        m = main_measure(ps, args.cnn2, "bilstm", "cnn2", ("second_place", "first_place"))
        (RESULTS / "first_vs_second_place.json").write_text(json.dumps(m, indent=1) + "\n")
        print(json.dumps(m, indent=1))
    (RESULTS / f"run_info_{tag}.json").write_text(json.dumps({
        "scored_from": str(obs.first_valid_index()), "scored_to": str(obs.last_valid_index()),
        "hours_scored": int(ok.sum()), "hours_missing_input": missing,
    }, indent=1) + "\n")
    print(o.round(3).to_string())
    print(ps.groupby(["model", "horizon"])[["peak_error", "timing_error_h", "rmse_window"]].agg(
        lambda x: np.sqrt(np.mean(np.square(x)))).round(2).to_string())
    print(json.dumps(missing))


if __name__ == "__main__":
    main()
