"""DrivenData's tutorial LSTM for MagNet, rewritten for current TensorFlow/Keras.

Source: "How to Predict Disturbances in the Geomagnetic Field with LSTMs" (15 Dec 2020),
https://drivendata.co/blog/model-geomagnetic-field-benchmark/

The code shown in the post today differs from the run that produced its printed results.
This follows the run. See "Tutorial LSTM" in the README.

Input: 32 hours of hourly means and standard deviations of 7 solar wind columns, plus the
smoothed sunspot number. Output: Dst now (t0) and one hour ahead (t+1), from one model.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import tensorflow as tf

THREADS = int(os.environ.get("GEOMAG_THREADS", "0"))  # caps CPU cores, as in cnn2.py
if THREADS:
    tf.config.threading.set_intra_op_parallelism_threads(THREADS)
    tf.config.threading.set_inter_op_parallelism_threads(2)

FEATURES = ["bt", "temperature", "bx_gse", "by_gse", "bz_gse", "speed", "density"]
XCOLS = [f"{c}_mean" for c in FEATURES] + [f"{c}_std" for c in FEATURES] + ["smoothed_ssn"]
TIMESTEPS, BATCH, EPOCHS, UNITS, DROPOUT = 32, 32, 20, 512, 0.4
TEST_PER_PERIOD = 6000
WINDOW_H = 7 * 24
FALLBACK = -12.0  # the tutorial's answer when the model returns NaN or infinity


def load_split(folder: Path):
    """Read one MagNet split. Returns solar wind, dst, sunspots."""
    sw = pd.read_csv(folder / "solar_wind.csv", usecols=["period", "timedelta"] + FEATURES)
    dst, ss = pd.read_csv(folder / "dst_labels.csv"), pd.read_csv(folder / "sunspots.csv")
    for d in (sw, dst, ss):
        d["timedelta"] = pd.to_timedelta(d["timedelta"])
    return sw, dst, ss


def hourly(sw: pd.DataFrame) -> pd.DataFrame:
    """Hourly mean and standard deviation, indexed by (period, hour start)."""
    h = sw.groupby(["period", sw["timedelta"].dt.floor("h")])[FEATURES].agg(["mean", "std"])
    h.columns = ["_".join(c) for c in h.columns]
    return h


def prepare_training(sw, dst, ss):
    """Tutorial preprocessing. Returns (features + t0, t1 per hour, scaler table).

    As in the tutorial, the scaler is fitted on all of the public data, including the
    tutorial's own test hours, and gaps are filled by interpolation.
    """
    h = hourly(sw).join(ss.set_index(["period", "timedelta"]))[XCOLS]
    scaler = pd.DataFrame({"mean": h.mean(), "std": h.std(ddof=0)})
    x = (h - scaler["mean"]) / scaler["std"]
    x["smoothed_ssn"] = x["smoothed_ssn"].ffill()
    x = x.interpolate()
    label = dst.set_index(["period", "timedelta"])["dst"]
    x["t0"], x["t1"] = label, label.groupby("period").shift(-1)
    return x, scaler


def split(table: pd.DataFrame):
    """Last 6,000 hours of each period are the tutorial's test set; the rest is training."""
    test = table.groupby("period").tail(TEST_PER_PERIOD)
    return table[~table.index.isin(test.index)], test


def dataset(table: pd.DataFrame):
    """Windows of 32 hours ending just before t, in time order, never crossing periods."""
    out = None
    for _, p in table.groupby("period"):
        ds = keras.utils.timeseries_dataset_from_array(
            p[XCOLS].to_numpy(np.float32)[:-TIMESTEPS], p[["t0", "t1"]].to_numpy(np.float32)[TIMESTEPS:],
            TIMESTEPS, batch_size=BATCH)
        out = ds if out is None else out.concatenate(ds)
    return out


def build_model() -> keras.Model:
    m = keras.Sequential([
        keras.layers.Input((TIMESTEPS, len(XCOLS))),
        keras.layers.LSTM(UNITS, dropout=DROPOUT),
        keras.layers.Dense(2),
    ])
    m.compile(loss="mean_squared_error", optimizer="adam")
    return m


def train(table: pd.DataFrame, out_dir: Path, seed: int) -> float:
    """Train one model. Returns RMSE on the tutorial's own test hours."""
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    tr, te = split(table)
    m = build_model()
    hist = m.fit(dataset(tr), epochs=EPOCHS, shuffle=False, verbose=2)
    rmse = float(m.evaluate(dataset(te), verbose=0)) ** 0.5
    out_dir.mkdir(parents=True, exist_ok=True)
    m.save_weights(out_dir / "model.weights.h5")
    (out_dir / "train_info.json").write_text(json.dumps({"tutorial_test_rmse": rmse, "train_loss": hist.history["loss"]}))
    return rmse


def load(out_dir: Path) -> keras.Model:
    m = build_model()
    m.load_weights(out_dir / "model.weights.h5")
    return m


def _fill(col: np.ndarray) -> np.ndarray:
    """Interpolate gaps inside one 7-day window; hold the last value after it. As predict_dst()."""
    ok = np.flatnonzero(~np.isnan(col))
    if len(ok) == 0:
        return col
    out = np.interp(np.arange(len(col)), ok, col[ok])
    out[: ok[0]] = np.nan
    return out


def windows(h: pd.DataFrame, ss: pd.DataFrame, times: pd.Series, scaler: pd.DataFrame) -> np.ndarray:
    """Model inputs for each forecast time t (whole hours from the period's start).

    Uses only data from t-7 days up to t, and the latest sunspot number at or before t.
    h: hourly() output for one period, indexed by hour start.
    """
    last = times.max()
    h = h.reindex(pd.timedelta_range(pd.Timedelta(0), last, freq="h"))
    x = ((h[XCOLS[:-1]] - scaler["mean"][XCOLS[:-1]]) / scaler["std"][XCOLS[:-1]]).to_numpy()
    s = pd.merge_asof(pd.DataFrame({"timedelta": times.to_numpy()}), ss[["timedelta", "smoothed_ssn"]].sort_values("timedelta"), on="timedelta")
    s = ((s["smoothed_ssn"] - scaler.loc["smoothed_ssn", "mean"]) / scaler.loc["smoothed_ssn", "std"]).to_numpy()
    out = np.empty((len(times), TIMESTEPS, len(XCOLS)), np.float32)
    for i, e in enumerate((times / pd.Timedelta("1h")).astype(int)):
        w = x[e - WINDOW_H:e]
        if np.isnan(w[-TIMESTEPS:]).any():
            w = np.column_stack([_fill(w[:, j]) for j in range(w.shape[1])])
        out[i, :, :-1], out[i, :, -1] = w[-TIMESTEPS:], s[i]
    return out


def predict(m: keras.Model, x: np.ndarray) -> np.ndarray:
    p = m.predict(x, batch_size=512, verbose=0)
    return np.where(np.isfinite(p), p, FALLBACK)
