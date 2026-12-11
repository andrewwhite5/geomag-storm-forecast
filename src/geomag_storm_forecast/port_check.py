"""Port check for the 2nd place CNN: retrain on MagNet public data, score on the private test set.

Run with:  uv run python -m geomag_storm_forecast.port_check --seeds 0 1 2 3 4

Scoring copies the competition harness (drivendataorg/noaa-runtime, data/main.py):
  * every hourly label from 7 days into each test period, except the period's last hour;
  * the forecast for time t sees solar wind from t-7 days to t-1 minute;
  * RMSE pools the t0 and t+1 forecasts (truth for t+1 is the Dst at t+1 hour).
The published private-test RMSE for the top four was 11.1 to 11.5 nT; 2nd place 11.25 nT.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from geomag_storm_forecast.models import cnn2

ROOT = Path(__file__).resolve().parents[2]
MAGNET = ROOT / "data" / "raw" / "magnet_data"
CACHE = ROOT / "data" / "processed" / "cnn2_train.pkl"
MODELS = ROOT / "models" / "cnn2"
RESULTS = ROOT / "results"
TARGET_RMSE = 11.25


def training_table() -> pd.DataFrame:
    if CACHE.exists():
        return pd.read_pickle(CACHE)
    print("preparing training data (a few minutes, done once)...", flush=True)
    solar, dst, ss = cnn2.load_split(MAGNET / "public" / "public")
    table = cnn2.prepare_training(solar, dst, ss, MODELS / "norm_df.csv")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    table.to_pickle(CACHE)
    return table


def score(model_dir: Path, norm: pd.DataFrame, private) -> dict:
    solar, dst, ss = private
    models = cnn2.load_ensemble(model_dir)
    rows = []
    for period, lab in dst.groupby("period"):
        lab = lab.sort_values("timedelta").reset_index(drop=True)
        scored = lab[lab["timedelta"] >= pd.Timedelta("7 days")].iloc[:-1]
        print(f" {period}: {len(scored)} hours", flush=True)
        pred = cnn2.predict_period(solar[solar["period"] == period], ss[ss["period"] == period],
                                   scored["timedelta"].reset_index(drop=True), models, norm)
        truth = lab.set_index("timedelta")["dst"]
        pred["y0"] = truth.reindex(pred["timedelta"]).to_numpy()
        pred["y1"] = truth.reindex(pred["timedelta"] + pd.Timedelta("1h")).to_numpy()
        pred["period"] = period
        rows.append(pred)
    p = pd.concat(rows, ignore_index=True)
    err = np.concatenate([p["t0"] - p["y0"], p["t1"] - p["y1"]])
    err = err[~np.isnan(err)]
    return {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "rmse_t0": float(np.sqrt(np.nanmean((p["t0"] - p["y0"]) ** 2))),
        "rmse_t1": float(np.sqrt(np.nanmean((p["t1"] - p["y1"]) ** 2))),
        "n_hours": int(len(p)),
    }, p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    table = training_table()
    norm = pd.read_csv(MODELS / "norm_df.csv", index_col=0)
    private = cnn2.load_split(MAGNET / "private" / "private")
    out_file = RESULTS / "port_check_cnn2.json"
    results = json.loads(out_file.read_text()) if out_file.exists() else {"target_rmse": TARGET_RMSE, "seeds": {}}
    for seed in args.seeds:
        model_dir = MODELS / f"seed{seed}"
        info = {}
        if not args.skip_train:
            info.update(cnn2.train(table, model_dir, seed))
        s, pred = score(model_dir, norm, private)
        info.update(s)
        pred.to_csv(model_dir / "private_test_predictions.csv", index=False)
        print(f"seed {seed}: private test RMSE {s['rmse']:.2f} nT (target {TARGET_RMSE})", flush=True)
        results["seeds"][str(seed)] = info
        r = [v["rmse"] for v in results["seeds"].values()]
        results["mean_rmse"], results["sd_rmse"] = float(np.mean(r)), float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
        results["within_5pct"] = abs(results["mean_rmse"] - TARGET_RMSE) / TARGET_RMSE <= 0.05
        RESULTS.mkdir(exist_ok=True)
        out_file.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
