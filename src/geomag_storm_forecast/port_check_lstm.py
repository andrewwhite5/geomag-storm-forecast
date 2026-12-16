"""Train the tutorial LSTM on MagNet data and check it against its published score.

Run with:  uv run python -m geomag_storm_forecast.port_check_lstm --seeds 0 1 2 3 4

The check uses the tutorial's own test hours (published RMSE 14.24 nT). The score on the
competition's test file is reported too, without a pass mark (see the README).
Finished seeds are skipped, so the same command restarts an interrupted run.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from geomag_storm_forecast.data import ROOT
from geomag_storm_forecast.models import lstm

MAGNET = ROOT / "data" / "raw" / "magnet_data"
MODELS = ROOT / "models" / "lstm"
OUT = ROOT / "results" / "port_check_lstm.json"
TARGET, LIMIT = 14.24, 0.05


def competition_inputs(scaler):
    """Inputs and truth for every scored hour of the competition test file."""
    sw, dst, ss = lstm.load_split(MAGNET / "private" / "private")
    h = lstm.hourly(sw)
    xs, ys = [], []
    for period, lab in dst.groupby("period"):
        lab = lab.sort_values("timedelta")
        t = lab.loc[lab["timedelta"] >= pd.Timedelta("7D"), "timedelta"].iloc[:-1].reset_index(drop=True)
        truth = lab.set_index("timedelta")["dst"]
        xs.append(lstm.windows(h.loc[period], ss[ss["period"] == period], t, scaler))
        ys.append(np.column_stack([truth.reindex(t), truth.reindex(t + pd.Timedelta("1h"))]))
    return np.concatenate(xs), np.concatenate(ys)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = ap.parse_args()

    MODELS.mkdir(parents=True, exist_ok=True)
    table, scaler = lstm.prepare_training(*lstm.load_split(MAGNET / "public" / "public"))
    scaler.to_csv(MODELS / "scaler.csv")
    x, y = competition_inputs(scaler)
    res = json.loads(OUT.read_text()) if OUT.exists() else {"target_rmse": TARGET, "seeds": {}}
    for seed in args.seeds:
        if str(seed) in res["seeds"]:
            continue
        print(f"seed {seed}: training", flush=True)
        r = lstm.train(table, MODELS / f"seed{seed}", seed)
        err = lstm.predict(lstm.load(MODELS / f"seed{seed}"), x) - y
        comp = float(np.sqrt(np.nanmean(err**2)))
        res["seeds"][str(seed)] = {"tutorial_test_rmse": r, "competition_test_rmse": comp, "competition_hours": len(y)}
        v = [s["tutorial_test_rmse"] for s in res["seeds"].values()]
        res["mean_rmse"], res["sd_rmse"] = float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        res["within_5pct"] = abs(res["mean_rmse"] / TARGET - 1) <= LIMIT
        res["mean_competition_rmse"] = float(np.mean([s["competition_test_rmse"] for s in res["seeds"].values()]))
        OUT.write_text(json.dumps(res, indent=1) + "\n")
        print(f"seed {seed}: tutorial test {r:.2f} (published {TARGET}), competition file {comp:.2f}", flush=True)


if __name__ == "__main__":
    main()
