"""Reference check: score the ORIGINAL 2nd place code (TF 2.4, Python 3.8) on the MagNet
private test set, calling its own predict_dst() hour by hour like the competition harness
(drivendataorg/noaa-runtime data/main.py). Usage: python score_orig.py CHUNK N_CHUNKS PRIVATE_DIR"""
import os
import sys

import pandas as pd
import tensorflow as tf

tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(1)
sys.path.insert(0, os.getcwd())  # the run folder holds the author's predict.py and models
from predict import predict_dst  # noqa: E402  (loads the 10 trained models)

chunk, n_chunks, private = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
sw = pd.read_csv(private + "/solar_wind.csv")
dst = pd.read_csv(private + "/dst_labels.csv")
ss = pd.read_csv(private + "/sunspots.csv")
for d in (sw, dst, ss):
    d["timedelta"] = pd.to_timedelta(d["timedelta"])
sw = sw.set_index(["period", "timedelta"]).sort_index()
ss = ss.set_index(["period", "timedelta"]).sort_index()

jobs = []
for period, lab in dst.groupby("period"):
    lab = lab.sort_values("timedelta")
    for t in lab.loc[lab.timedelta >= pd.Timedelta("7 days"), "timedelta"].iloc[:-1]:
        jobs.append((period, t))
jobs = jobs[chunk::n_chunks]

out = []
for k, (period, t) in enumerate(jobs):
    sub = sw.loc[period]
    win = sub[t - pd.Timedelta("7 days"): t - pd.Timedelta("1 minute")].reset_index()
    ssn = ss.loc[period].loc[:t].smoothed_ssn[-1]
    p0, p1 = predict_dst(win, None, ssn)
    out.append((period, t, p0, p1))
    if k % 1000 == 0:
        print(chunk, k, len(jobs), flush=True)
pd.DataFrame(out, columns=["period", "timedelta", "t0", "t1"]).to_csv(f"orig_preds_{chunk}.csv", index=False)
