"""Build the storm-focused version of the 2nd place CNN. The plan is in the README.

Run with:  uv run python -m geomag_storm_forecast.storm_version

Uses only the MagNet training data (public.zip). Nothing here reads 2021 onward.
  1. Train each storm weight with seeds 0-2. Weight 1 is the original (already trained).
  2. Score every model on the months it did not see (its own fold), pooled over the 5 folds.
  3. Apply the README's fixed rule to choose a weight, or none.
  4. Train the chosen weight with seeds 3-4 and record file checksums ("locked").
Finished steps are skipped, so the same command restarts an interrupted run.
"""

import hashlib
import json

import numpy as np
import pandas as pd

from geomag_storm_forecast.data import ROOT
from geomag_storm_forecast.models import cnn2
from geomag_storm_forecast.port_check import training_table

WEIGHTS = (3, 10, 30)
TUNING_SEEDS, FINAL_SEEDS = (0, 1, 2), (0, 1, 2, 3, 4)
MAX_ALL_HOURS_LOSS = 1.10
OUT = ROOT / "results" / "storm_version_tuning.json"


def model_dir(weight: int, seed: int):
    return ROOT / "models" / ("cnn2" if weight == 1 else f"cnn2_storm{weight}") / f"seed{seed}"


def ensure_trained(table, weight: int, seed: int) -> None:
    d = model_dir(weight, seed)
    if weight == 1 or (d / "TRAINED").exists():
        return
    print(f"training storm weight {weight}, seed {seed}", flush=True)
    cnn2.train(table, d, seed, storm_weight=weight)
    (d / "TRAINED").touch()


def held_out(table, weight: int, seed: int) -> dict:
    """RMSE on held-out months, pooling folds and both horizons."""
    cache = model_dir(weight, seed) / "held_out.json"
    if cache.exists():
        return json.loads(cache.read_text())
    x = table[cnn2.NEW_COLS + ["smoothed_ssn"]].to_numpy(np.float32)
    ys = {"t": table["dst_interp"].to_numpy(np.float32), "t_plus_one": table["dst_shift"].to_numpy(np.float32)}
    obs, err = [], []
    for s, (_, test_ind) in enumerate(cnn2.fold_indices(table)):
        for name, y in ys.items():
            m = cnn2.build_model()
            m.load_weights(model_dir(weight, seed) / f"model_{name}_{s}.weights.h5")
            p = m.predict(cnn2.DataGen(x, y, 512, test_ind, shuffle=False), verbose=0).ravel()
            obs.append(y[test_ind])
            err.append(p - y[test_ind])
    obs, err = np.concatenate(obs).astype(float), np.concatenate(err).astype(float)
    out = {}
    for label, mask in (("all", obs > -1e9), ("quiet_above_-50", obs > -50), ("dst<=-50", obs <= -50), ("dst<=-100", obs <= -100)):
        out[f"rmse_{label}"] = float(np.sqrt(np.mean(err[mask] ** 2)))
        out[f"bias_{label}"] = float(np.mean(err[mask]))
        out[f"n_{label}"] = int(mask.sum())
    cache.write_text(json.dumps(out))
    print(f"weight {weight} seed {seed}: all {out['rmse_all']:.2f}, <=-100 {out['rmse_dst<=-100']:.2f}", flush=True)
    return out


def choose(mean: dict) -> int | None:
    """Lowest storm error among weights that beat the original on storms and stay within 10% overall."""
    ok = [w for w in WEIGHTS
          if mean[w]["rmse_all"] <= MAX_ALL_HOURS_LOSS * mean[1]["rmse_all"]
          and mean[w]["rmse_dst<=-100"] < mean[1]["rmse_dst<=-100"]]
    return min(ok, key=lambda w: mean[w]["rmse_dst<=-100"]) if ok else None


def main() -> None:
    table = training_table()
    scores = {}
    for w in (1, *WEIGHTS):
        scores[w] = []
        for seed in TUNING_SEEDS:
            ensure_trained(table, w, seed)
            scores[w].append(held_out(table, w, seed))
    mean = {w: pd.DataFrame(v).mean().to_dict() for w, v in scores.items()}
    best = choose(mean)
    result = {"tuning_seeds": TUNING_SEEDS, "chosen_weight": best, "mean_by_weight": mean, "by_seed": scores}
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print("chosen weight:", best, flush=True)
    if best is None:
        return
    for seed in FINAL_SEEDS:
        ensure_trained(table, best, seed)
    result["locked_model_md5"] = {
        f"{n}/seed{seed}/{f.name}": hashlib.md5(f.read_bytes()).hexdigest()
        for n, w in (("original", 1), ("storm", best)) for seed in FINAL_SEEDS
        for f in sorted(model_dir(w, seed).glob("*.weights.h5"))}
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print("locked", flush=True)


if __name__ == "__main__":
    main()
