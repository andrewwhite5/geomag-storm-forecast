"""Train and score the 2nd place author's UNMODIFIED code in its original software versions.

Run with:  uv run python scripts/original_code/run_original.py --runs 2 3 4 5

Needs data/work/orig2/.venv (Python 3.8, see requirements.txt next to this file).
The author's code does not seed its initial weights, so each run is a fresh draw.
Finished steps are skipped, so an interrupted batch can be restarted with the same command.
Results: results/original_code_check.json.
"""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "data" / "work"
MAGNET = ROOT / "data" / "raw" / "magnet_data"
CODE = ROOT / "data" / "raw" / "magnet_code" / "code" / "magnet-geomagnetic-field-1.0" / "2nd_Place"
PY38 = WORK / "orig2" / ".venv" / "Scripts" / "python.exe"
SCORER = Path(__file__).with_name("score_original.py")
OUT = ROOT / "results" / "original_code_check.json"
CHUNKS = 4


def folder(run: int) -> Path:
    return WORK / ("orig2" if run == 1 else f"orig2_run{run}")  # run 1 predates this script


def run_once(run: int) -> None:
    d = folder(run)
    (d / "data").mkdir(parents=True, exist_ok=True)
    for f in ("train.py", "predict.py"):
        shutil.copy(CODE / f, d / f)
    for f in (MAGNET / "public" / "public").glob("*.csv"):
        if not (d / "data" / f.name).exists():
            os.link(f, d / "data" / f.name)
    if not (d / "TRAINED").exists():
        print(f"run {run}: training", flush=True)
        with open(d / "train.log", "w") as log:
            subprocess.run([PY38, "-u", "train.py"], cwd=d, stdout=log, stderr=subprocess.STDOUT, check=True)
        (d / "TRAINED").touch()
    todo = [c for c in range(CHUNKS) if not (d / f"orig_preds_{c}.csv").exists()]
    print(f"run {run}: scoring parts {todo}", flush=True)
    procs = []
    for c in todo:
        log = open(d / f"score{c}.log", "w")
        procs.append(subprocess.Popen(
            [PY38, "-u", SCORER, str(c), str(CHUNKS), str(MAGNET / "private" / "private")],
            cwd=d, stdout=log, stderr=subprocess.STDOUT))
    if any([p.wait() for p in procs]):
        raise RuntimeError(f"run {run}: scoring failed, see {d}")


def summarise() -> None:
    lab = pd.read_csv(MAGNET / "private" / "private" / "dst_labels.csv")
    lab["timedelta"] = pd.to_timedelta(lab["timedelta"])
    truth = lab.set_index(["period", "timedelta"])["dst"]
    runs = {}
    for run in range(1, 100):
        parts = [folder(run) / f"orig_preds_{c}.csv" for c in range(CHUNKS)]
        if not all(p.exists() for p in parts):
            continue
        p = pd.concat([pd.read_csv(f) for f in parts])
        t = pd.to_timedelta(p["timedelta"])
        err = [p[c].to_numpy() - truth.reindex(pd.MultiIndex.from_arrays([p["period"], t + pd.Timedelta(hours=h)])).to_numpy()
               for h, c in enumerate(("t0", "t1"))]
        runs[str(run)] = {"rmse": float(np.sqrt(np.nanmean(np.square(np.concatenate(err))))), "n_hours": len(p)}
    r = [v["rmse"] for v in runs.values()]
    port = json.loads((ROOT / "results" / "port_check_cnn2.json").read_text())["mean_rmse"]
    out = {"runs": runs, "mean_rmse": float(np.mean(r)), "sd_rmse": float(np.std(r, ddof=1)) if len(r) > 1 else None,
           "port_mean_rmse": port, "port_vs_original_pct": float(100 * (port / np.mean(r) - 1))}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, nargs="*", default=[])
    for n in ap.parse_args().runs:
        run_once(n)
        summarise()
    summarise()
