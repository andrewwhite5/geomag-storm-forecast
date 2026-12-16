"""2nd place MagNet model (Belinda Trotta), ported to TensorFlow 2.22 / Keras 3 and pandas 3.

Original: drivendataorg/magnet-geomagnetic-field, 2nd_Place/train.py and predict.py (MIT).

The port keeps the original's behaviour, quirks included, so the port check is fair.
What changed, and why:
  * pandas 3 removed fillna(method=...): replaced by .ffill() / .bfill().
  * Keras 3: tf.keras.utils.Sequence -> keras.utils.PyDataset; weight files must end in
    .weights.h5; layers are rebuilt per model instead of reusing one graph after
    clear_session().
  * The original drew random initial weights once and gave all 10 models those same
    weights. Kept, but the draw now comes from a seed, so runs can be repeated.
  * The 5 CV folds come from np.random.seed(4) as in the original. The seed argument
    changes the initial weights and the batch order only.
  * Unused code paths (test_mode holdout, satellite positions, a timedelta shift that
    nothing reads) are dropped.
  * Prediction: the original predict_dst() is called once per hour with 7 days of data.
    predict_period() does the same windows, the same per-window filling and scaling,
    but batches many hours into one model call.

Inputs: 7 days of 1-minute solar wind, averaged to 10-minute steps (1008 steps x 13
features: mean and std of bt, density, speed, bx/by/bz GSM, plus smoothed sunspot number).
Output: Dst now (t0) and one hour ahead (t+1), each the mean of 5 models.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import keras  # noqa: E402
import tensorflow as tf  # noqa: E402

# CPU use: GEOMAG_THREADS caps how many cores TensorFlow and the prediction workers use
# (default: all). Fewer threads = slower but leaves the PC free for other things.
THREADS = int(os.environ.get("GEOMAG_THREADS", "0")) or None
if THREADS:
    tf.config.threading.set_intra_op_parallelism_threads(THREADS)
    tf.config.threading.set_inter_op_parallelism_threads(2)

WINDOW = 6 * 24 * 7  # 1008 ten-minute steps = 7 days
N_FEATURES = 13
FEATS = ["bt", "density", "speed", "bx_gsm", "by_gsm", "bz_gsm", "smoothed_ssn"]
SHORT = [c for c in FEATS if c != "smoothed_ssn"]
NEW_COLS = [c + s for s in ["_mean", "_std"] for c in SHORT]
TRAIN_PERIODS = ["train_a", "train_b", "train_c"]
EPOCHS, LR, BS, N_SLICES = 2, 0.00025, 32, 5
STORM_DST = -50  # nT; only used when storm_weight is above 1


# ---------------------------------------------------------------- model

def build_model() -> keras.Model:
    L = keras.layers
    inputs = L.Input((WINDOW, N_FEATURES))
    conv1 = L.Conv1D(50, kernel_size=6, strides=3, activation="relu")(inputs)
    trim1 = L.Cropping1D((5, 0))(conv1)
    conv2 = L.Conv1D(50, kernel_size=6, strides=3, activation="relu")(trim1)
    trim2 = L.Cropping1D((1, 0))(conv2)
    conv3 = L.Conv1D(30, kernel_size=6, strides=3, activation="relu")(trim2)
    trim3 = L.Cropping1D((5, 0))(conv3)
    conv4 = L.Conv1D(30, kernel_size=6, strides=3, activation="relu")(trim3)
    conv5 = L.Conv1D(30, kernel_size=9, strides=9, activation="relu")(conv4)
    # last time step of each earlier conv layer, as skip connections
    comb1 = L.Concatenate(axis=2)([
        conv5,
        L.Cropping1D((334, 0))(conv1),
        L.Cropping1D((108, 0))(conv2),
        L.Cropping1D((34, 0))(conv3),
        L.Cropping1D((8, 0))(conv4),
    ])
    dense = L.Dense(50, activation="relu")(comb1)
    output = L.Flatten()(L.Dense(1)(dense))
    return keras.Model(inputs, output)


class DataGen(keras.utils.PyDataset):
    """Each sample is the 1008 rows ending at an index, labelled with y at that index.

    storm_weight=1 is the original: every hour once per epoch, shuffled. Above 1 (not in the
    original), each epoch draws the same number of samples at random with replacement, and an
    hour whose target is at or below STORM_DST is storm_weight times as likely to be drawn.
    """

    def __init__(self, x, y, batch_size, valid_inds, shuffle=True, rng=None, storm_weight=1):
        super().__init__()
        self.x, self.y, self.batch_size = x, y, batch_size
        self.valid_inds = np.copy(valid_inds)
        self.shuffle, self.rng = shuffle, rng or np.random.default_rng(0)
        self.pool = self.p = None
        if storm_weight != 1:
            self.pool = np.copy(valid_inds)
            w = np.where(y[self.pool] <= STORM_DST, float(storm_weight), 1.0)
            self.p = w / w.sum()
        if shuffle:
            self._reorder()

    def _reorder(self):
        if self.pool is None:
            self.rng.shuffle(self.valid_inds)
        else:
            self.valid_inds = self.rng.choice(self.pool, size=len(self.pool), p=self.p)

    def __len__(self):
        return int(np.ceil(len(self.valid_inds) / self.batch_size))

    def __getitem__(self, idx):
        ends = self.valid_inds[idx * self.batch_size:(idx + 1) * self.batch_size]
        x = np.stack([self.x[i - WINDOW + 1:i + 1] for i in ends]).astype(np.float32)
        return x, self.y[ends].astype(np.float32)

    def on_epoch_end(self):
        if self.shuffle:
            self._reorder()


# ---------------------------------------------------------------- data

def load_split(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read one MagNet split (public/ or private/). Returns solar, dst, sunspots."""
    usecols = ["period", "timedelta", "temperature"] + SHORT
    solar = pd.read_csv(folder / "solar_wind.csv", usecols=usecols)
    dst = pd.read_csv(folder / "dst_labels.csv")
    sunspots = pd.read_csv(folder / "sunspots.csv")
    for df in (solar, dst, sunspots):
        df["timedelta"] = pd.to_timedelta(df["timedelta"])
    return solar, dst, sunspots


def prepare_training(solar, dst, sunspots, out_norm: Path) -> pd.DataFrame:
    """train.py's preprocessing, step for step. Returns 10-minute rows with features."""
    sunspots = sunspots.sort_values(["period", "timedelta"]).copy()
    sunspots["month"] = np.arange(len(sunspots))

    solar["days"] = solar["timedelta"].dt.days
    sunspots["days"] = sunspots["timedelta"].dt.days
    solar = solar.merge(sunspots[["period", "days", "smoothed_ssn", "month"]], "left", ["period", "days"])
    solar = solar.drop(columns="days")
    solar = solar.merge(dst, "left", ["period", "timedelta"])
    solar = solar.sort_values(["period", "timedelta"]).reset_index(drop=True)

    # bad plasma data: excluded from training targets, filled for inputs
    solar["bad_data"] = solar["temperature"] < 1
    solar.loc[solar["bad_data"], ["temperature", "speed", "density"]] = np.nan
    solar["train_exclude"] = 0.0
    for p in TRAIN_PERIODS:
        cur = solar["period"] == p
        solar.loc[cur, "train_exclude"] = (
            solar.loc[cur, "bad_data"].astype(float).rolling(60 * 24 * 7).max().to_numpy()
        )

    solar["month"] = solar["month"].ffill()
    for p in TRAIN_PERIODS:
        cur = solar["period"] == p
        solar.loc[cur, "smoothed_ssn"] = solar.loc[cur, "smoothed_ssn"].ffill().bfill()
        # as in the original, this rolling mean runs over the whole table each time
        roll = solar[SHORT].rolling(window=20, min_periods=5).mean().interpolate("linear")
        solar.loc[cur, SHORT] = solar.loc[cur, SHORT].fillna(roll[cur])
        solar.loc[cur, SHORT] = solar.loc[cur, SHORT].ffill().bfill()

    norm = solar[FEATS].median().to_frame("median")
    norm["lq"] = solar[FEATS].quantile(0.25)
    norm["uq"] = solar[FEATS].quantile(0.75)
    norm["iqr"] = norm["uq"] - norm["lq"]
    out_norm.parent.mkdir(parents=True, exist_ok=True)
    norm.to_csv(out_norm)
    solar[FEATS] = (solar[FEATS] - norm["median"]) / norm["iqr"]

    solar["dst_interp"] = solar["dst"].interpolate(method="linear")
    solar["dst_shift"] = solar["dst_interp"].shift(-60).ffill()

    # 10-minute mean and std. The column names here mislabel the values (pandas puts
    # mean and std side by side per column); the original does the same in train and
    # predict, so the model still sees consistent inputs.
    agg = np.zeros((len(solar), len(NEW_COLS)))
    for p in TRAIN_PERIODS:
        cur = (solar["period"] == p).to_numpy()
        a = solar.loc[cur, SHORT].rolling(window=10, min_periods=1).agg(["mean", "std"])
        agg[cur] = a.ffill().bfill().to_numpy()
    solar[NEW_COLS] = agg

    cols = NEW_COLS + ["smoothed_ssn"]
    assert solar[cols + ["dst_interp", "dst_shift"]].isna().sum().sum() == 0
    solar = solar.iloc[10::10].reset_index(drop=True)
    solar["month"] = solar["month"].astype(int)
    return solar[["period", "timedelta", "month", "train_exclude", "dst_interp", "dst_shift"] + cols]


def fold_indices(solar: pd.DataFrame):
    """The original's 5 month-based CV folds (fixed by np.random.seed(4))."""
    valid_bool = solar.index % 6 == 0
    valid_ind = np.concatenate([
        solar.index[(solar["period"] == p) & valid_bool].to_numpy()[24 * 7:] for p in TRAIN_PERIODS
    ])
    non_exclude = solar.index[~solar["train_exclude"].astype(bool)].to_numpy()
    months = np.sort(solar["month"].unique())
    np.random.seed(0)  # the original drew holdout months here (unused when test_mode=False)
    np.random.seed(4)
    np.random.shuffle(months)
    k = len(months) // N_SLICES
    folds = []
    for s in range(N_SLICES):
        leave_out = months[s * k:(s + 1) * k]
        in_leave = solar["month"].isin(leave_out).to_numpy()
        train_ind = np.intersect1d(np.intersect1d(valid_ind, solar.index[valid_bool & ~in_leave]), non_exclude)
        test_ind = np.intersect1d(valid_ind, solar.index[valid_bool & in_leave])
        folds.append((train_ind, test_ind))
    return folds


def train(solar: pd.DataFrame, out_dir: Path, seed: int, storm_weight: float = 1) -> dict:
    """Train the 10 models (5 for t0, 5 for t+1). Returns fold scores."""
    out_dir.mkdir(parents=True, exist_ok=True)
    x = solar[NEW_COLS + ["smoothed_ssn"]].to_numpy(np.float32)
    y_t0 = solar["dst_interp"].to_numpy(np.float32)
    y_t1 = solar["dst_shift"].to_numpy(np.float32)
    keras.utils.set_random_seed(seed)
    initial_weights = build_model().get_weights()
    rng = np.random.default_rng(seed)
    scores = {"fold_rmse_t0": []}
    for s, (train_ind, test_ind) in enumerate(fold_indices(solar)):
        for name, y in (("t", y_t0), ("t_plus_one", y_t1)):
            keras.backend.clear_session()
            model = build_model()
            model.compile(loss="mse", optimizer=keras.optimizers.Adam(learning_rate=LR),
                          metrics=[keras.metrics.RootMeanSquaredError()])
            model.set_weights(initial_weights)
            val = DataGen(x, y, BS, test_ind, shuffle=False) if name == "t" else None
            hist = model.fit(DataGen(x, y, BS, train_ind, rng=rng, storm_weight=storm_weight), validation_data=val,
                             epochs=EPOCHS, verbose=2)
            model.save_weights(out_dir / f"model_{name}_{s}.weights.h5")
            if name == "t":
                scores["fold_rmse_t0"].append(float(hist.history["val_root_mean_squared_error"][-1]))
            print(f"seed {seed} fold {s} {name} done", flush=True)
    return scores


# ---------------------------------------------------------------- prediction

def _window_features(args):
    """predict_dst()'s preprocessing for one 7-day window. Returns (1008, 13)."""
    win, ssn, norm = args
    solar = pd.DataFrame(win, columns=["temperature"] + SHORT)
    solar["smoothed_ssn"] = ssn
    solar.loc[solar["temperature"] < 1, ["temperature", "speed", "density"]] = np.nan
    roll = solar[FEATS].rolling(window=20, min_periods=5).mean().interpolate("linear")
    solar[FEATS] = solar[FEATS].fillna(roll).ffill().bfill()
    for c in FEATS:
        solar[c] = solar[c].fillna(norm.loc[c, "median"])
    solar[FEATS] = (solar[FEATS] - norm["median"]) / norm["iqr"]
    agg = solar[SHORT].rolling(window=10, min_periods=1).agg(["mean", "std"]).ffill().bfill().to_numpy()
    feats = np.column_stack([agg, solar["smoothed_ssn"].to_numpy()])
    return feats[-24 * 60 * 7 + 9::10].astype(np.float32)


def load_ensemble(model_dir: Path):
    models = {}
    for name in ("t", "t_plus_one"):
        models[name] = []
        for i in range(N_SLICES):
            m = build_model()
            m.load_weights(model_dir / f"model_{name}_{i}.weights.h5")
            models[name].append(m)
    return models


def predict_period(solar: pd.DataFrame, sunspots: pd.DataFrame, times: pd.Series,
                   models, norm: pd.DataFrame, workers: int | None = None, chunk: int = 2000) -> pd.DataFrame:
    """Forecast t0 and t+1 for each time in `times` (one period), as the competition did:
    the input is solar wind from t-7 days to t-1 minute, and the latest sunspot number at or before t."""
    sw = solar.set_index("timedelta").sort_index()[["temperature"] + SHORT]
    # the competition sliced by label; put the data on a full 1-minute grid so a
    # missing row shows as NaN, as it would there
    grid = pd.timedelta_range(sw.index.min(), sw.index.max(), freq="1min")
    sw = sw.reindex(grid)
    arr = sw.to_numpy(np.float64)
    start = sw.index[0]
    ss = sunspots.sort_values("timedelta")
    ssn_at = ss["smoothed_ssn"].to_numpy()[np.searchsorted(ss["timedelta"].to_numpy(), times.to_numpy(), side="right") - 1]
    pos = ((times - start) // pd.Timedelta("1min")).to_numpy()
    assert (pos - 7 * 24 * 60 >= 0).all()
    out = []
    with ProcessPoolExecutor(workers or THREADS or 8) as ex:
        for c in range(0, len(times), chunk):
            jobs = [(arr[p - 7 * 24 * 60:p], s, norm) for p, s in zip(pos[c:c + chunk], ssn_at[c:c + chunk])]
            X = np.stack(list(ex.map(_window_features, jobs, chunksize=50)))
            pt0 = np.mean([m.predict(X, batch_size=512, verbose=0).ravel() for m in models["t"]], axis=0)
            pt1 = np.mean([m.predict(X, batch_size=512, verbose=0).ravel() for m in models["t_plus_one"]], axis=0)
            out.append(np.column_stack([pt0, pt1]))
            print(f"  predicted {min(c + chunk, len(times))}/{len(times)}", flush=True)
    pred = np.clip(np.concatenate(out), -2000, 500)
    return pd.DataFrame({"timedelta": times.to_numpy(), "t0": pred[:, 0], "t1": pred[:, 1]})
