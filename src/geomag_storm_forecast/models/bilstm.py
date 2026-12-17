"""The 1st place MagNet model (by Ammar Ali), rewritten for current TensorFlow/Keras.

Source: 1st_Place/ in the winners' code, doi:10.5281/zenodo.8329880 (MIT). It keeps the
code that produced the winning entry. See "1st place model" in the README.

Input: 128 hours of hourly means and standard deviations of 14 solar wind columns, plus the
smoothed sunspot number. Output: Dst now (t0) and one hour ahead (t+1), from one model.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import tensorflow as tf

THREADS = int(os.environ.get("GEOMAG_THREADS", "0"))  # caps CPU cores, as in cnn2.py
if THREADS:
    tf.config.threading.set_intra_op_parallelism_threads(THREADS)
    tf.config.threading.set_inter_op_parallelism_threads(2)

FEATURES = ["bt", "temperature", "bx_gse", "by_gse", "bz_gse", "phi_gse", "theta_gse",
            "bx_gsm", "by_gsm", "bz_gsm", "phi_gsm", "theta_gsm", "speed", "density"]
XCOLS = [f"{c}_mean" for c in FEATURES] + [f"{c}_std" for c in FEATURES] + ["smoothed_ssn"]
# Scaled values the winner's saved imputer.pkl puts into gaps ("most frequent" per column, in the
# order mean, std for each feature, then sunspots). Copied, because recomputing them gives other
# values for about half of the columns: which value is most frequent depends on rounding in the
# last digit, and that differs between software versions.
FILL = dict(zip([f"{c}_{a}" for c in FEATURES for a in ("mean", "std")] + ["smoothed_ssn"], [
    -0.8317975392015857, -0.9017344682878077, -0.5276431543790762, -0.7016408299669485,
    -0.7605380930784728, -1.2006521813742985, -0.667158789742422, -1.0275917917689632,
    0.25085176555641775, -1.1457368327225002, -0.85673666045111, -0.9168920873404044,
    -0.31163130432687064, -1.6392284516564513, 0.38556245682918755, -1.217799740000578,
    -0.6307097681913977, -1.0697448305026964, -0.5758339179855912, -0.757868963249096,
    -0.8227166941638592, -0.7408430592019337, -0.2569744092303507, -1.5075473441526828,
    -1.2133179759189867, -0.9184951810736066, -0.8201445581491759, -0.5560828437515177,
    -0.9201047916720476,
]))
TIMESTEPS, BATCH, EPOCHS, UNITS, LEARNING_RATE = 128, 128, 30, 384, 1e-4
TEST_PER_PERIOD, VAL_PER_PERIOD = 6000, 10000
LR_FACTOR, LR_PATIENCE, MIN_LR, MIN_DELTA = 0.3, 4, 1e-10, 1e-4  # ReduceLROnPlateau settings
FALLBACK, LOWEST, HIGHEST = -11.0, -2000.0, 500.0  # limits in the winner's predict_dst()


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
    """Winner's preprocessing. Returns (features + t0, t1 per hour, table of mean, std, fill).

    As in the original, scaling uses all of the public data. Gaps get the winner's values (FILL).
    """
    h = hourly(sw).join(ss.set_index(["period", "timedelta"]))[XCOLS]
    prep = pd.DataFrame({"mean": h.mean(), "std": h.std(ddof=0)})
    x = (h - prep["mean"]) / prep["std"]
    x["smoothed_ssn"] = x["smoothed_ssn"].ffill()
    prep["fill"] = pd.Series(FILL)
    x = x.fillna(prep["fill"])
    label = dst.set_index(["period", "timedelta"])["dst"]
    x["t0"], x["t1"] = label, label.groupby("period").shift(-1)
    return x, prep


def split(table: pd.DataFrame):
    """Winner's split: (train, validation, own test) hours.

    Validation is the first 10,000 hours of each period and contains the winner's own test
    hours, the first 6,000. The competition's test file is separate from all of these.
    """
    val = table.groupby("period").head(VAL_PER_PERIOD)
    return table[~table.index.isin(val.index)], val, table.groupby("period").head(TEST_PER_PERIOD)


def dataset(table: pd.DataFrame):
    """Windows of 128 hours ending just before t, in time order, never crossing periods."""
    out = None
    for _, p in table.groupby("period"):
        ds = keras.utils.timeseries_dataset_from_array(
            p[XCOLS].to_numpy(np.float32)[:-TIMESTEPS], p[["t0", "t1"]].to_numpy(np.float32)[TIMESTEPS:],
            TIMESTEPS, batch_size=BATCH)
        out = ds if out is None else out.concatenate(ds)
    return out


def build_model(units: int = UNITS) -> keras.Model:
    """Two-way LSTM, then a two-way GRU three times as wide, then linear dense layers."""
    L = keras.layers
    m = keras.Sequential([
        L.Input((TIMESTEPS, len(XCOLS))),
        L.Bidirectional(L.LSTM(units, return_sequences=True)),
        L.Bidirectional(L.GRU(units * 3, return_sequences=True)),
        L.Flatten(),
        L.Dense(96), L.Dense(128), L.Dense(64), L.Dense(2),
    ])
    # jit_compile=False allows the fast GPU kernels, and is also faster on a CPU
    m.compile(loss="mean_squared_error", optimizer=keras.optimizers.Adam(LEARNING_RATE), jit_compile=False)
    return m


def new_state() -> dict:
    return {"epoch": 0, "lr": LEARNING_RATE, "best_val": None, "plateau_best": None, "wait": 0, "history": []}


def after_epoch(state: dict, loss: float, val: float) -> bool:
    """Record one epoch and update the learning rate as ReduceLROnPlateau does.

    Returns True if this is the best validation loss so far. Written out here, because the
    Keras callback forgets its count when training is interrupted and resumed.
    """
    state["epoch"] += 1
    state["history"].append({"loss": loss, "val_loss": val, "lr": state["lr"]})
    if state["plateau_best"] is None or val < state["plateau_best"] - MIN_DELTA:
        state["plateau_best"], state["wait"] = val, 0
    else:
        state["wait"] += 1
        if state["wait"] >= LR_PATIENCE:
            state["lr"], state["wait"] = max(state["lr"] * LR_FACTOR, MIN_LR), 0
    best = state["best_val"] is None or val < state["best_val"]
    if best:
        state["best_val"], state["best_epoch"] = val, state["epoch"]
    return best


FILES = ("last.keras", "best.npz")


def _save_weights(m: keras.Model, path: Path) -> None:
    np.savez(path, *m.get_weights())


def _load_weights(m: keras.Model, path: Path) -> None:
    with np.load(path) as z:
        m.set_weights([z[f"arr_{i}"] for i in range(len(z.files))])


def _wipe(p: Path) -> None:
    """Empty a file before deleting it, so it takes no space in Google Drive's bin."""
    if p.exists():
        p.write_bytes(b"")
        p.unlink()


def save_checkpoint(work: Path, slots: list[Path], state: dict) -> None:
    """Copy the local files to the older of two slots. state.json goes last and marks it complete."""
    slot = min(slots, key=lambda s: (_read_state(s) or {"epoch": -1})["epoch"])
    slot.mkdir(parents=True, exist_ok=True)
    (slot / "state.json").write_text("")
    for f in FILES:
        shutil.copyfile(work / f, slot / f)
    sizes = {f: (work / f).stat().st_size for f in FILES}
    (slot / "state.json").write_text(json.dumps({**state, "sizes": sizes}))


def _read_state(slot: Path) -> dict | None:
    """State of a complete checkpoint, or None if it is missing or was cut off."""
    try:
        s = json.loads((slot / "state.json").read_text())
        return s if all((slot / f).stat().st_size == n for f, n in s["sizes"].items()) else None
    except (OSError, ValueError, KeyError):
        return None


def train(table: pd.DataFrame, out_dir: Path, seed: int, epochs: int = EPOCHS, units: int = UNITS,
          save_minutes: float = 30) -> dict:
    """Train one model, or continue an interrupted one, and keep the epoch with the best validation loss.

    out_dir may be slow or remote (Google Drive). Work happens in a local folder that is copied
    to out_dir every save_minutes. Returns the training record.
    """
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    tr, va, te = (dataset(t) for t in split(table))
    out_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="bilstm_"))
    slots = [out_dir / "checkpoint_a", out_dir / "checkpoint_b"]
    done = [(s, st) for s in slots if (st := _read_state(s))]
    if done:
        slot, state = max(done, key=lambda d: d[1]["epoch"])
        for f in FILES:
            shutil.copyfile(slot / f, work / f)
        m = keras.models.load_model(work / "last.keras")
        print(f"seed {seed}: continuing after pass {state['epoch']} of {epochs}", flush=True)
    else:
        m, state = build_model(units), new_state()
    saved = time.time()
    while state["epoch"] < epochs:
        t = time.time()
        m.optimizer.learning_rate.assign(state["lr"])
        loss = float(m.fit(tr, epochs=1, shuffle=False, verbose=0).history["loss"][0])
        val = float(m.evaluate(va, verbose=0))
        if not np.isfinite(loss + val):
            raise RuntimeError(f"seed {seed}: training broke down in pass {state['epoch'] + 1} (loss {loss}, validation {val})")
        if after_epoch(state, loss, val):
            _save_weights(m, work / "best.npz")
        print(f"seed {seed}: pass {state['epoch']}/{epochs}, loss {loss:.1f}, validation {val:.1f}, "
              f"{(time.time() - t) / 60:.1f} min", flush=True)
        if state["epoch"] < epochs and time.time() - saved >= save_minutes * 60:
            m.save(work / "last.keras")
            try:
                save_checkpoint(work, slots, state)
                print(f"seed {seed}: progress saved", flush=True)
            except OSError as e:  # for example a full Drive: keep training, but say so
                print(f"WARNING: progress could not be saved ({e}). Training continues.", flush=True)
            saved = time.time()
    _load_weights(m, work / "best.npz")
    info = {"best_epoch": state["best_epoch"], "best_val_loss": state["best_val"],
            "own_test_rmse": float(m.evaluate(te, verbose=0)) ** 0.5, "units": units, "history": state["history"]}
    shutil.copyfile(work / "best.npz", out_dir / "model.npz")
    (out_dir / "train_info.json").write_text(json.dumps(info, indent=1) + "\n")  # marks the seed as trained
    for s in slots:
        for f in (*FILES, "state.json"):
            _wipe(s / f)
        if s.exists():
            shutil.rmtree(s, ignore_errors=True)
    shutil.rmtree(work, ignore_errors=True)
    return info


def load(out_dir: Path, units: int = UNITS) -> keras.Model:
    m = build_model(units)
    _load_weights(m, out_dir / "model.npz")
    return m


def windows(h: pd.DataFrame, ss: pd.DataFrame, times: pd.Series, prep: pd.DataFrame) -> np.ndarray:
    """Model inputs for each forecast time t (whole hours from the period's start, at least 128).

    Uses only data from the 128 hours before t, and the latest sunspot number at or before t.
    h: hourly() output for one period, indexed by hour start.
    """
    h = h.reindex(pd.timedelta_range(pd.Timedelta(0), times.max(), freq="h"))
    c = XCOLS[:-1]
    x = ((h[c] - prep["mean"][c]) / prep["std"][c]).fillna(prep["fill"][c]).to_numpy(np.float32)
    s = pd.merge_asof(pd.DataFrame({"timedelta": times.to_numpy()}),
                      ss[["timedelta", "smoothed_ssn"]].sort_values("timedelta"), on="timedelta")
    s = ((s["smoothed_ssn"] - prep.loc["smoothed_ssn", "mean"]) / prep.loc["smoothed_ssn", "std"]).to_numpy()
    out = np.empty((len(times), TIMESTEPS, len(XCOLS)), np.float32)
    for i, e in enumerate((times / pd.Timedelta("1h")).astype(int)):
        out[i, :, :-1], out[i, :, -1] = x[e - TIMESTEPS:e], s[i]
    return out


def predict(m: keras.Model, x: np.ndarray) -> np.ndarray:
    p = m.predict(x, batch_size=256, verbose=0)
    return np.clip(np.where(np.isfinite(p), p, FALLBACK), LOWEST, HIGHEST)
