"""Train the 1st place model on MagNet data and check it against its published score.

Made for Google Colab (notebooks/train_1st_place_colab.ipynb), but runs anywhere:
    uv run python -m geomag_storm_forecast.port_check_bilstm --seeds 0

Scored on the competition's test file (published RMSE 11.131 nT on the private leaderboard).
Finished seeds are skipped and interrupted ones continue, so the same command restarts a run.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import tensorflow as tf

from geomag_storm_forecast.data import ROOT
from geomag_storm_forecast.models import bilstm

MAGNET = ROOT / "data" / "raw" / "magnet_data"
TARGET, LIMIT = 11.131, 0.05


def competition_inputs(prep):
    """Inputs and truth for every scored hour of the competition test file."""
    sw, dst, ss = bilstm.load_split(MAGNET / "private" / "private")
    h = bilstm.hourly(sw)
    xs, ys = [], []
    for period, lab in dst.groupby("period"):
        lab = lab.sort_values("timedelta")
        t = lab.loc[lab["timedelta"] >= pd.Timedelta("7D"), "timedelta"].iloc[:-1].reset_index(drop=True)
        truth = lab.set_index("timedelta")["dst"]
        xs.append(bilstm.windows(h.loc[period], ss[ss["period"] == period], t, prep))
        ys.append(np.column_stack([truth.reindex(t), truth.reindex(t + pd.Timedelta("1h"))]))
    return np.concatenate(xs), np.concatenate(ys)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "bilstm", help="folder for models and scores")
    ap.add_argument("--save-minutes", type=float, default=30)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    print("reading the data (a few minutes)", flush=True)
    table, prep = bilstm.prepare_training(*bilstm.load_split(MAGNET / "public" / "public"))
    prep.to_csv(args.out / "prep.csv")
    x, y = competition_inputs(prep)
    gpus = [tf.config.experimental.get_device_details(g).get("device_name", "GPU") for g in tf.config.list_physical_devices("GPU")]
    machine = {"device": gpus[0] if gpus else "CPU", "tensorflow": tf.__version__, "keras": keras.__version__,
               "python": platform.python_version()}
    print(machine, flush=True)
    for seed in args.seeds:
        d = args.out / f"seed{seed}"
        if (d / "score.json").exists():
            print(f"seed {seed}: already finished", flush=True)
            continue
        if (d / "train_info.json").exists():
            info = json.loads((d / "train_info.json").read_text())
        else:
            info = bilstm.train(table, d, seed, save_minutes=args.save_minutes)
        p = bilstm.predict(bilstm.load(d), x)
        rmse = float(np.sqrt(np.nanmean((p - y) ** 2)))
        np.save(d / "competition_forecasts.npy", p)
        (d / "score.json").write_text(json.dumps({
            "competition_test_rmse": rmse, "competition_hours": len(y), "own_test_rmse": info["own_test_rmse"],
            "best_val_loss": info["best_val_loss"], "best_epoch": info["best_epoch"], "finished_on": machine}, indent=1) + "\n")
        print(f"seed {seed}: competition file {rmse:.2f} nT (published {TARGET})", flush=True)

    scores = {p.parent.name.removeprefix("seed"): json.loads(p.read_text()) for p in sorted(args.out.glob("seed*/score.json"))}
    v = [s["competition_test_rmse"] for s in scores.values()]
    if not v:
        return
    res = {"target_rmse": TARGET, "seeds": scores, "mean_rmse": float(np.mean(v)),
           "sd_rmse": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
           "within_5pct": abs(float(np.mean(v)) / TARGET - 1) <= LIMIT}
    (args.out / "port_check_bilstm.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"{len(v)} of 5 seeds finished, average {res['mean_rmse']:.2f} nT", flush=True)


if __name__ == "__main__":
    main()
