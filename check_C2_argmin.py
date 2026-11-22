"""
How often is each class the worst one? Bootstrap argmin frequencies of the
per-class Mondrian coverage (check on multiplicity.py, C2).

On each shift axis of the cleaned agreement subset (calibrate on every source
row, test on every target row, alpha = 0.1, A(x, y) = 1 - f_y(x)), the family
is the classes with a finite source threshold, >= 500 calibration and >= 500
test points, Koi_Fish excluded: the headline rule. Each bootstrap replicate
resamples every family class's calibration points within the class and the
target as a whole, recomputes the class thresholds and per-class coverage,
and records which family class has the lowest coverage. The output is the
fraction of replicates in which each family class is that argmin.

The RNG is re-seeded at the start of every axis, so an axis's frequencies do
not depend on which axes ran before it.

Usage (from the repo root):
    python3 check_C2_argmin.py --data data/analysis_clean.pkl
Output: <results>/rev_C2V_argmin.csv, one row per (axis, family class).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

from cp_shift import CLASSES_22

K = len(CLASSES_22)
LEVEL = 0.9                      # 1 - alpha, alpha = 0.1
MIN_N = 500
EXCLUDE = "Koi_Fish"
EXPECTED_AGREE_ROWS = {"analysis.pkl": 166768, "analysis_clean.pkl": 150661}
OUT_NAME = "rev_C2V_argmin.csv"
AXES = (("ifo", "H1", "L1"), ("ifo", "L1", "H1"), ("run", "O3a", "O3b"),
        ("run", "O1", "O2"))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/analysis_clean.pkl")
    ap.add_argument("--ds-labels", default="data/ds_labels.pkl")
    ap.add_argument("--results", default="results",
                    help="output directory")
    ap.add_argument("--boot", type=int, default=2000,
                    help="bootstrap replicates per axis")
    ap.add_argument("--seed", type=int, default=12345,
                    help="bootstrap seed, re-used at the start of every axis")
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
    df = pd.read_pickle(args.data)
    ds = pd.read_pickle(args.ds_labels)[["gravityspy_id", "ds_label22",
                                         "ds_scoreable"]]
    df = df.merge(ds, on="gravityspy_id")
    df = df[df.ds_scoreable.astype(bool) & (df.vol_label == df.ds_label22)
            & (df.vol_votes >= 5) & (df.vol_frac >= 0.8)
            & df.vol_label.isin(CLASSES_22)]
    expect = args.expect_rows
    if expect < 0:
        expect = EXPECTED_AGREE_ROWS.get(os.path.basename(args.data), 0)
    if expect and len(df) != expect:
        sys.exit(f"agreement subset has {len(df):,} rows, expected {expect:,} "
                 f"for {args.data} (--expect-rows). Stopping.")
    print(f"agreement subset: {len(df):,} rows")

    ci = {c: i for i, c in enumerate(CLASSES_22)}
    B = args.boot

    def nc(f):
        y = f.vol_label.map(ci).to_numpy(int)
        return 1 - f[CLASSES_22].to_numpy(float)[np.arange(len(y)), y], y

    rows = []
    for col, a, b in AXES:
        cal, test = df[df[col] == a], df[df[col] == b]
        cn, cy = nc(cal)
        tn, ty = nc(test)
        ncal = np.bincount(cy, minlength=K)
        nte = np.bincount(ty, minlength=K)
        j = np.ceil((ncal + 1) * LEVEL).astype(int)
        fin = (ncal > 0) & (j <= ncal)
        fam = np.flatnonzero(fin & (ncal >= MIN_N) & (nte >= MIN_N)
                             & (np.array(CLASSES_22) != EXCLUDE))
        rng = np.random.default_rng(args.seed)
        cs = [cn[cy == k] for k in range(K)]
        win = np.zeros(K, int)
        for _ in range(B):
            q = np.full(K, np.nan)
            for k in fam:
                s = cs[k][rng.integers(0, ncal[k], ncal[k])]
                q[k] = np.partition(s, j[k] - 1)[j[k] - 1]
            t = rng.integers(0, len(ty), len(ty))
            yy = ty[t]
            with np.errstate(invalid="ignore"):
                h = tn[t] <= q[yy]
            cov = (np.bincount(yy, weights=h, minlength=K)
                   / np.maximum(np.bincount(yy, minlength=K), 1))
            win[fam[np.argmin(cov[fam])]] += 1
        print(f"{a}->{b}", {CLASSES_22[k]: round(win[k] / B, 3)
                            for k in fam if win[k]})
        for k in fam:
            rows.append({"axis": col, "source": a, "target": b,
                         "class": CLASSES_22[k], "n_cal": int(ncal[k]),
                         "n_test": int(nte[k]), "n_argmin": int(win[k]),
                         "frac_argmin": win[k] / B, "n_boot": B,
                         "seed": args.seed, "family_min_n": MIN_N,
                         "family_excluded": EXCLUDE})
    out = pd.DataFrame(rows)
    os.makedirs(args.results, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"wrote {out_path} ({len(out)} rows)")


if __name__ == "__main__":
    main()
