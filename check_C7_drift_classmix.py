"""
Class-mix reference for the within-run drift of the static source (check on
aci.py, C7).

aci.py measures how much the static source-calibrated Mondrian coverage moves
between consecutive blocks of the time-ordered target stream, against a
reference that permutes the covered indicator within each run. That reference
removes within-class drift and changes of class mix over the run at once.
Under Mondrian CP a change of class mix alone leaves every per-class coverage
unchanged but still moves the block marginal, so the two are separated here:

  perm_run        covered indicator permuted within the run (aci.py's
                  reference)
  perm_run_class  permuted within (run, class): keeps the class mix of every
                  block and removes within-class time structure
  mix_only        deterministic: sum_k share_k(block) * coverage_k(run)

Static source Mondrian (Table 1 thresholds) at alpha = 0.1 under convention
(I) (+inf where a class threshold is unattainable), target ordered by
(event_time, gravityspy_id), blocks of 2,000 stream points restarted at each
run boundary, tail blocks with fewer than 1,000 points dropped (as in aci.py).
Axes: H1 -> L1, O3a -> O3b, O1 -> O2.

Usage (from the repo root):
    python3 check_C7_drift_classmix.py --data data/analysis_clean.pkl
Output: <results>/rev_C7V_drift_classmix.csv, one row per (axis, target run).
"""
import argparse
import math
import os
import sys

import numpy as np
import pandas as pd

from cp_shift import CLASSES_22

ALPHA, BLOCK, MIN_N = 0.1, 2000, 1000
CL = list(CLASSES_22)
K = len(CL)
EXPECTED_AGREE_ROWS = {"analysis.pkl": 166768, "analysis_clean.pkl": 150661}
OUT_NAME = "rev_C7V_drift_classmix.csv"
AXES = {"h1_to_l1": ("ifo", "H1", "L1"),
        "o3a_to_o3b": ("run", "O3a", "O3b"),
        "o1_to_o2": ("run", "O1", "O2")}


def load(data, ds_labels, expect):
    cols = ["gravityspy_id", "ifo", "run", "event_time", "vol_label",
            "vol_votes", "vol_frac"] + CL
    df = pd.read_pickle(data)[cols]
    ds = pd.read_pickle(ds_labels)[["gravityspy_id", "ds_label22",
                                    "ds_scoreable"]]
    d = df.merge(ds, on="gravityspy_id", how="inner")
    d = d[d.vol_label.isin(CL) & d.ds_scoreable.astype(bool)
          & (d.vol_label == d.ds_label22) & (d.vol_votes >= 5)
          & (d.vol_frac >= 0.8)].copy()
    print("agreement rows", len(d), d.groupby("ifo").size().to_dict())
    if expect and len(d) != expect:
        sys.exit(f"agreement subset has {len(d):,} rows, expected {expect:,} "
                 f"for {data} (--expect-rows). Stopping.")
    d["y"] = d.vol_label.map({c: i for i, c in enumerate(CL)}).astype(int)
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/analysis_clean.pkl")
    ap.add_argument("--ds-labels", default="data/ds_labels.pkl")
    ap.add_argument("--results", default="results",
                    help="output directory")
    ap.add_argument("--perms", type=int, default=200,
                    help="permutations per (axis, run) for each reference")
    ap.add_argument("--seed", type=int, default=4242,
                    help="permutation seed (one stream for all axes)")
    ap.add_argument("--expect-rows", type=int, default=-1,
                    help="required agreement-subset size; -1 (default) picks "
                         "it from the --data file name, 0 disables the check")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace an existing output file")
    args = ap.parse_args()

    out_path = os.path.join(args.results, OUT_NAME)
    if os.path.exists(out_path) and not args.overwrite:
        sys.exit(f"{out_path} exists; pass --overwrite to replace it. "
                 "Stopping.")
    expect = args.expect_rows
    if expect < 0:
        expect = EXPECTED_AGREE_ROWS.get(os.path.basename(args.data), 0)
    d = load(args.data, args.ds_labels, expect)
    NPERM, SEED = args.perms, args.seed

    rng = np.random.default_rng(SEED)
    rows = []
    for ax, (col, s, t) in AXES.items():
        src = d[d[col] == s]
        tgt = d[d[col] == t].sort_values(["event_time", "gravityspy_id"],
                                         kind="mergesort")
        sy = src.y.to_numpy()
        s_true = 1 - src[CL].to_numpy(float)[np.arange(len(sy)), sy]
        q = np.full(K, np.inf)          # (I): +inf where unattainable
        for k in range(K):
            v = np.sort(s_true[sy == k])
            j = math.ceil((len(v) + 1) * (1 - ALPHA))
            if len(v) and j <= len(v):
                q[k] = v[j - 1]
        y = tgt.y.to_numpy()
        covI = (1 - tgt[CL].to_numpy(float)[np.arange(len(y)), y]) <= q[y]
        runs = tgt.run.to_numpy()
        for rv in pd.unique(runs):
            idx = np.flatnonzero(runs == rv)
            if not np.all(np.diff(idx) == 1):
                sys.exit(f"{ax}: run {rv} is not contiguous in the time-"
                         "ordered stream. Stopping.")
            bl = [np.arange(i, min(i + BLOCK, len(idx)))
                  for i in range(0, len(idx), BLOCK)]
            bl = [b for b in bl if len(b) >= MIN_N]
            yr, cr = y[idx], covI[idx].astype(float)
            cov_k = np.array([cr[yr == k].mean() if (yr == k).any() else 0.0
                              for k in range(K)])
            obs = np.array([cr[b].mean() for b in bl])
            mix = np.array([cov_k[yr[b]].mean() for b in bl])
            p1, p2 = [], []
            cls_idx = [np.flatnonzero(yr == k) for k in range(K)]
            for _ in range(NPERM):
                c1 = rng.permutation(cr)
                c2 = cr.copy()
                for ii in cls_idx:
                    if len(ii) > 1:
                        c2[ii] = rng.permutation(cr[ii])
                v1 = np.array([c1[b].mean() for b in bl])
                v2 = np.array([c2[b].mean() for b in bl])
                p1.append(v1.max() - v1.min())
                p2.append(v2.max() - v2.min())
            p1, p2 = np.array(p1), np.array(p2)
            r = {"axis": ax, "segment": rv, "n_points": len(idx),
                 "n_blocks_full": len(bl), "coverage_segment": cr.mean(),
                 "block_cov_min": obs.min(), "block_cov_max": obs.max(),
                 "block_cov_range": obs.max() - obs.min(),
                 "perm_run_range_mean": p1.mean(),
                 "perm_run_range_p95": np.quantile(p1, 0.95),
                 "perm_run_class_range_mean": p2.mean(),
                 "perm_run_class_range_p95": np.quantile(p2, 0.95),
                 "frac_perm_run_class_ge_obs":
                     (p2 >= obs.max() - obs.min()).mean(),
                 "mix_only_range": mix.max() - mix.min(),
                 "corr_obs_mix_only": (np.corrcoef(obs, mix)[0, 1]
                                       if len(bl) > 2 else np.nan),
                 "n_perm": NPERM, "perm_seed": SEED}
            rows.append(r)
            print({k: (round(float(v), 4) if isinstance(v, float) else v)
                   for k, v in r.items()})
    out = pd.DataFrame(rows)
    os.makedirs(args.results, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"wrote {out_path} ({len(out)} rows)")


if __name__ == "__main__":
    main()
