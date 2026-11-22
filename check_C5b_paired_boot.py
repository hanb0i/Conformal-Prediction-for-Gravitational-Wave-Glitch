"""
Paired bootstrap of weighted-minus-unweighted Mondrian coverage on H1 -> L1.

Check on weighted_sensitivity.py (C5b). The weighted estimator is the
default density-ratio model used in the paper: a cross-fitted
HistGradientBoosting domain classifier (weighted_cp.domain_weights, 3 shuffled
folds) on the 22 log-scores plus the physical covariates with q_value left
out. Its weights are estimated once and then held FIXED.

Both weightings, unit weights (plain Mondrian) and the estimated ones, are
bootstrapped with weighted_sensitivity.boot_fixed_weights using the same seed.
Its draws depend only on class sizes and the seed, so every replicate resamples
the same calibration and target points for both weightings (common random
numbers), and the per-replicate difference gives a paired percentile interval.
Weight-estimation noise is not included, so these intervals are if anything
too narrow.

Classes: the 'common' support set of weighted_sensitivity.support_masks
(>= 500 calibration and >= 500 target points, Koi_Fish excluded), plus the
minimum over that set. alpha = 0.1, convention (I): a class with no finite
weighted threshold at a test point is in that point's set.

Usage (from the repo root):
    python3 check_C5b_paired_boot.py --data data/analysis_clean.pkl
Output: <results>/rev_C5bV_paired_boot.csv, one row per common class plus a
'min_over_common' row.
"""
import argparse
import contextlib
import io
import os
import sys

import numpy as np
import pandas as pd

import weighted_sensitivity as W
from weighted_cp import build_design, domain_weights

ALPHA = 0.1
OUT_NAME = "rev_C5bV_paired_boot.csv"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/analysis_clean.pkl")
    ap.add_argument("--ds-labels", default="data/ds_labels.pkl")
    ap.add_argument("--results", default="results",
                    help="output directory")
    ap.add_argument("--boot", type=int, default=500,
                    help="bootstrap replicates")
    ap.add_argument("--seed", type=int, default=0,
                    help="seed of the domain classifier and of the bootstrap")
    ap.add_argument("--expect-rows", type=int, default=-1,
                    help="required agreement-subset size; -1 (default) picks "
                         "it from the --data file name, 0 disables the check")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace an existing output file")
    args = ap.parse_args()

    out = os.path.join(args.results, OUT_NAME)
    if os.path.exists(out) and not args.overwrite:
        sys.exit(f"{out} exists; pass --overwrite to replace it. Stopping.")

    # The revised paper's headline rule excludes Koi_Fish only.
    W.DAGGER = {"Koi_Fish"}
    with contextlib.redirect_stdout(io.StringIO()):
        df = W.load_agree(args.data, args.ds_labels)
    expect = args.expect_rows
    if expect < 0:
        expect = W.EXPECTED_AGREE_ROWS.get(os.path.basename(args.data), 0)
    if expect and len(df) != expect:
        sys.exit(f"agreement subset has {len(df):,} rows, expected {expect:,} "
                 f"for {args.data} (--expect-rows). Stopping.")
    print(f"agreement subset: {len(df):,} rows")

    src, tgt = df[df.ifo == "H1"], df[df.ifo == "L1"]
    ss, sy = W.arrays(src)
    ts, ty = W.arrays(tgt)
    wm = W.WeightedMondrian(ss, sy, ts, ty, ALPHA)
    common, _ = W.support_masks(wm.n_cal, wm.n_test)
    cls = list(np.flatnonzero(common))
    names = [W.CLASSES_22[k] for k in cls]
    phys = [c for c in W.PHYS if c != "q_value"]
    with contextlib.redirect_stdout(io.StringIO()):
        Xs, Xt, _ = build_design(src, tgt, "both", phys)
    ws, wt, acc = domain_weights(Xs, Xt, args.seed, "gbm", cv=3, shuffle=True)
    print("domain classifier accuracy", round(acc, 4))

    B = args.boot
    bu, _ = W.boot_fixed_weights(wm, np.ones(len(sy)), np.ones(len(ty)), cls,
                                 ALPHA, B, args.seed)
    bp, _ = W.boot_fixed_weights(wm, ws, wt, cls, ALPHA, B, args.seed)
    ru = wm.evaluate(np.ones(len(sy)), np.ones(len(ty)))
    rp = wm.evaluate(ws, wt)

    rows = []
    for j, n in enumerate(names + ["min_over_common"]):
        if n == "min_over_common":
            u0, p0 = ru["cov_inf"][cls].min(), rp["cov_inf"][cls].min()
            bu_, bp_ = bu.min(1), bp.min(1)
        else:
            u0, p0 = ru["cov_inf"][cls[j]], rp["cov_inf"][cls[j]]
            bu_, bp_ = bu[:, j], bp[:, j]
        d = bp_ - bu_
        rows.append({
            "class": n, "cov_unweighted_I": u0, "cov_paper_noq_I": p0,
            "diff": p0 - u0,
            "diff_lo": np.percentile(d, 2.5), "diff_hi": np.percentile(d, 97.5),
            "frac_boot_diff_le0": float((d <= 0).mean()),
            "unw_lo": np.percentile(bu_, 2.5), "unw_hi": np.percentile(bu_, 97.5),
            "paper_lo": np.percentile(bp_, 2.5),
            "paper_hi": np.percentile(bp_, 97.5),
            "n_boot": B, "seed": args.seed,
            "weights": ("fixed (weighted_cp.domain_weights gbm, both minus "
                        f"q_value, seed {args.seed})"),
            "convention": "I"})
    res = pd.DataFrame(rows)
    with pd.option_context("display.width", 200):
        print(res[["class", "cov_unweighted_I", "cov_paper_noq_I", "diff",
                   "diff_lo", "diff_hi", "frac_boot_diff_le0"]]
              .round(4).to_string(index=False))
    os.makedirs(args.results, exist_ok=True)
    res.to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
