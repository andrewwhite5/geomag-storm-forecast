"""Does OMNI's time shift cause the hour of lag on 2021 onward? Rules are in the README.

Reruns the trained models (no retraining) with OMNI's per-minute time shift undone, and
compares how late the forecasts run with and without it.

Run with: uv run python -m geomag_storm_forecast.lag_test
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from geomag_storm_forecast import data, evaluate

MODELS = {"first_place": evaluate.bilstm_forecasts, "second_place": evaluate.cnn2_forecasts,
          "tutorial_lstm": evaluate.lstm_forecasts}
SHIFTS = range(-3, 5)  # hours the forecasts are moved earlier


def curve(f: pd.DataFrame, dst: pd.Series, hours: pd.Index) -> list[float]:
    """RMSE (t0 and t+1 pooled) over fixed truth hours, for forecasts moved earlier by each shift."""
    out = []
    for s in SHIFTS:
        moved = f.copy()
        moved.index = moved.index - pd.Timedelta(hours=s)
        out.append(evaluate.rmse((moved.reindex(hours).sub(dst[hours], axis=0)).to_numpy()))
    return out


def lag(rmse: np.ndarray) -> float:
    """Shift (h) with the lowest RMSE, from a parabola through the best whole hour and its neighbours."""
    i = int(np.argmin(rmse))
    a, b, c = rmse[i - 1], rmse[i], rmse[i + 1]
    return float(list(SHIFTS)[i] + 0.5 * (a - c) / (a - 2 * b + c))


def main() -> None:
    dst = data.kyoto_dst()
    storms = pd.read_csv(evaluate.RESULTS / "storm_list.csv", parse_dates=["min_time", "window_start", "window_end"])
    fc = {}
    for name, fn in MODELS.items():
        for undo in (False, True):
            for seed in range(5):
                fc[name, undo, seed] = fn(dst, seed, undo_shift=undo)
                print("ready:", name, "undone" if undo else "as published", "seed", seed, flush=True)
    # the same truth hours everywhere: inside every forecast at every shift
    hours = dst.dropna().index
    by_target = {k: evaluate.by_target(f[["t0", "t1"]]).dropna() for k, f in fc.items()}
    for f in by_target.values():
        for s in SHIFTS:
            hours = hours.intersection(f.index - pd.Timedelta(hours=s))
    out = {"hours": len(hours), "storm_hours": int((dst[hours] <= -100).sum())}
    for name in MODELS:
        for undo in (False, True):
            r = {}
            for label, h in (("all", hours), ("dst<=-100", hours[dst[hours] <= -100])):
                c = np.mean([curve(by_target[name, undo, s], dst, h) for s in range(5)], axis=0)
                r[label] = {"rmse": round(float(c[list(SHIFTS).index(0)]), 2), "lag_h": round(lag(c), 2),
                            "rmse_by_shift": dict(zip(map(str, SHIFTS), c.round(2).tolist()))}
            ps = evaluate.per_storm(dst, {str(s): by_target[name, undo, s] for s in range(5)}, storms)
            ps = ps[ps["horizon"] == "t+1"]
            r["t1_abs_peak_error"] = round(float(ps["peak_error"].abs().mean()), 1)
            r["t1_peak_hours_late"] = round(float(ps["timing_error_h"].mean()), 2)
            r["missing_input_hours"] = int(fc[name, undo, 0]["missing_input"].reindex(hours).sum())
            out.setdefault(name, {})["shift_undone" if undo else "as_published"] = r
            print(name, "undone" if undo else "as published", json.dumps(r), flush=True)
    # the pre-set 1st vs 2nd place measure, with and without the shift (added after the first run)
    out["first_vs_second_place"] = {}
    for undo in (False, True):
        named = {f"{m}_seed{s}": by_target[n, undo, s] for n, m in (("first_place", "bilstm"), ("second_place", "cnn2"))
                 for s in range(5)}
        r = evaluate.main_measure(evaluate.per_storm(dst, named, storms), list(range(5)), new="bilstm", base="cnn2",
                                  names=("second_place", "first_place"))
        out["first_vs_second_place"]["shift_undone" if undo else "as_published"] = r
        print("1st vs 2nd", "undone" if undo else "as published", json.dumps(r["t+1"]), flush=True)
    (evaluate.RESULTS / "lag_test.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
