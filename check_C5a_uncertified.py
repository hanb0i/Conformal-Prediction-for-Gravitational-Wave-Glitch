"""
Which classes are the uncertified labels of weighted CP under convention (I)?
(Check on the weighted_cp.py grid, C5a.)

For each of the 16 seed-0 configurations of run_all.sh stage 21 (four axes x
scores/gbm, both/gbm, physical/gbm, scores/logistic; q_value excluded), the
label-free weights are rebuilt through weighted_cp's own functions
(load_table, split_axis, build_design, domain_weights; same seed). Then, for
every class k, the script reports the fraction of target points at which
class k has no finite weighted threshold. Class k is unattainable at x iff
w(x) > alpha/(1-alpha) * W_k, with W_k the class-k total calibration weight;
the same set is read off weighted_cp.weighted_threshold_matrix and the two
must agree. Under (I) those classes enter the set as uncertified labels, so
the per-class fractions sum to the run's mean_unattainable_classes. The script
stops unless the domain AUC and that sum equal the grid run's
(results/rev_C5a_run_<key>_<features>_<clf>_s0.csv) to 1e-12. The unweighted
(source) and oracle (target half) thresholds are reported as 0/1 per class.

The summary splits each configuration's uncertified labels per point into
those from classes with fewer than 500 source calibration points and those
from the axis's headline set (results/rev_C5a_headline_class.csv).

Usage (from the repo root; needs stage 21's outputs):
    python3 check_C5a_uncertified.py --data data/analysis_clean.pkl
Outputs: <out-dir>/rev_C5a_uncertified_classes.csv (one row per configuration
and class) and <out-dir>/rev_C5a_uncertified_summary.csv (one row per
configuration).
"""
import argparse
import io
import os
import sys

import numpy as np
import pandas as pd

import weighted_cp as W
from cp_shift import CLASSES_22, MEASURES, mondrian_quantiles

ALPHA = 0.1
SEED = 0
K = len(CLASSES_22)
EXPECTED_AGREE_ROWS = {"analysis.pkl": 166768, "analysis_clean.pkl": 150661}
# (features, clf) outer, axis inner: the order of the output rows.
CONFIGS = [("scores", "gbm"), ("both", "gbm"), ("physical", "gbm"),
           ("scores", "logistic")]
AXES = [("ifo", "H1", "L1", "h1l1"), ("ifo", "L1", "H1", "l1h1"),
        ("run", "O3a", "O3b", "o3ao3b"), ("run", "O1", "O2", "o1o2")]
OUT_CLASSES = "rev_C5a_uncertified_classes.csv"
OUT_SUMMARY = "rev_C5a_uncertified_summary.csv"


def one_config(df, axis, src_n, tgt_n, feats, clf, seed, runcsv):
    """Per-class uncertified fractions for one grid configuration."""
    measure = MEASURES["baseline"]
    phys = [c for c in W.PHYS if c != "q_value"]
    src, tgt = W.split_axis(df, axis, src_n, tgt_n)
    idx = {c: i for i, c in enumerate(CLASSES_22)}
    ys = src.truth.map(idx).to_numpy(int)
    yt = tgt.truth.map(idx).to_numpy(int)
    Ss = src[CLASSES_22].to_numpy(float)
    St = tgt[CLASSES_22].to_numpy(float)
    Xs, Xt, _ = W.build_design(src, tgt, feats, phys)
    ws, wt, acc = W.domain_weights(Xs, Xt, seed, clf, shuffle=True)
    auc = W.domain_auc(ws, wt)

    T = W.weighted_threshold_matrix(Ss, ys, ws, wt, ALPHA, measure)
    Wk = np.bincount(ys, weights=ws, minlength=K)
    cf = wt[:, None] > ALPHA / (1 - ALPHA) * Wk[None, :]
    nan = np.isnan(T)
    dis = int((cf != nan).sum())

    run = pd.read_csv(runcsv)
    r = run[(run.test_set == "full") & (run.unattainable == "include")
            & (run.method == "weighted_labelfree")].iloc[0]
    tot = float(nan.sum(axis=1).mean())
    print(f"{src_n}->{tgt_n} {feats}/{clf} seed {seed}: AUC {auc:.4f} "
          f"(grid {r.domain_clf_auc:.4f}); mean uncertified {tot:.6f} (grid "
          f"{r.mean_unattainable_classes:.6f}); closed-form vs matrix "
          f"disagreements {dis}")
    if (abs(auc - r.domain_clf_auc) > 1e-12
            or abs(tot - r.mean_unattainable_classes) > 1e-12):
        sys.exit(f"does not reproduce the grid run {runcsv}. Stopping.")
    if dis:
        sys.exit("closed-form unattainability disagrees with the threshold "
                 "matrix. Stopping.")

    q_src, _ = mondrian_quantiles(Ss, ys, K, ALPHA, measure)
    perm = np.random.default_rng(seed).permutation(len(tgt))
    half = len(tgt) // 2
    q_or, _ = mondrian_quantiles(St[perm[:half]], yt[perm[:half]], K, ALPHA,
                                 measure)
    rows = []
    for k, c in enumerate(CLASSES_22):
        rows.append({"axis": axis, "source": src_n, "target": tgt_n,
                     "features": feats, "clf": clf, "seed": seed, "class": c,
                     "n_cal_source": int((ys == k).sum()),
                     "n_cal_oracle": int((yt[perm[:half]] == k).sum()),
                     "n_target": int((yt == k).sum()),
                     "W_k": float(Wk[k]),
                     "W_k_share": float(Wk[k] / Wk.sum()),
                     "frac_target_pts_uncertified_weighted":
                         float(nan[:, k].mean()),
                     "uncertified_unweighted": bool(np.isnan(q_src[k])),
                     "uncertified_oracle": bool(np.isnan(q_or[k]))})
    out = pd.DataFrame(rows)
    top = out.sort_values("frac_target_pts_uncertified_weighted",
                          ascending=False)
    print(top[["class", "n_cal_source", "n_target", "W_k_share",
               "frac_target_pts_uncertified_weighted",
               "uncertified_unweighted", "uncertified_oracle"]]
          .head(12).round(4).to_string(index=False))
    return out


def summarise(d, head):
    """Share of the (I) uncertified labels from small classes and from the
    headline set of each axis."""
    if d.duplicated(["source", "target", "features", "clf", "seed",
                     "class"]).any():
        sys.exit("duplicate rows. Stopping.")
    hs = {(r.source, r.target): set(r.headline_set.split(","))
          for r in head.itertuples()}
    d["in_headline_set"] = [c in hs[(s, t)] for c, s, t
                            in zip(d["class"], d.source, d.target)]
    rows = []
    for k, g in d.groupby(["source", "target", "features", "clf", "seed"],
                          sort=False):
        f = g.frac_target_pts_uncertified_weighted
        rows.append(dict(
            zip(["source", "target", "features", "clf", "seed"], k),
            uncertified_per_point=f.sum(),
            from_classes_ncal_lt500=f[g.n_cal_source < 500].sum(),
            from_headline_set=f[g.in_headline_set].sum(),
            n_classes_uncertified_unweighted=int(
                g.uncertified_unweighted.sum()),
            n_classes_uncertified_oracle=int(g.uncertified_oracle.sum())))
    return d, pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/analysis_clean.pkl")
    ap.add_argument("--ds-labels", default="data/ds_labels.pkl")
    ap.add_argument("--results", default="results",
                    help="directory holding stage 21's rev_C5a_run_*.csv and "
                         "rev_C5a_headline_class.csv")
    ap.add_argument("--run-prefix", default="rev_C5a_run",
                    help="stem of the grid run files in --results")
    ap.add_argument("--out-dir", default=None,
                    help="output directory (default: --results)")
    ap.add_argument("--expect-rows", type=int, default=-1,
                    help="required agreement-subset size; -1 (default) picks "
                         "it from the --data file name, 0 disables the check")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace existing output files")
    args = ap.parse_args()

    out_dir = args.results if args.out_dir is None else args.out_dir
    out_cls = os.path.join(out_dir, OUT_CLASSES)
    out_sum = os.path.join(out_dir, OUT_SUMMARY)
    for p in (out_cls, out_sum):
        if os.path.exists(p) and not args.overwrite:
            sys.exit(f"{p} exists; pass --overwrite to replace it. Stopping.")
    head_csv = os.path.join(args.results, "rev_C5a_headline_class.csv")
    runs = {}
    for feats, clf in CONFIGS:
        for axis, s, t, key in AXES:
            p = os.path.join(args.results,
                             f"{args.run_prefix}_{key}_{feats}_{clf}_s{SEED}.csv")
            runs[(feats, clf, key)] = p
    missing = [p for p in list(runs.values()) + [head_csv]
               if not os.path.exists(p)]
    if missing:
        sys.exit(f"missing inputs (run stage 21 first): {missing}. Stopping.")

    df = W.load_table(args.data, "agree", 5, 0.8, args.ds_labels)
    expect = args.expect_rows
    if expect < 0:
        expect = EXPECTED_AGREE_ROWS.get(os.path.basename(args.data), 0)
    if expect and len(df) != expect:
        sys.exit(f"agreement subset has {len(df):,} rows, expected {expect:,} "
                 f"for {args.data} (--expect-rows). Stopping.")

    # Per-configuration tables go through one CSV text buffer, header once,
    # and are read back from it, so the summary sees exactly the values a
    # per-configuration CSV file would hold.
    buf = io.StringIO()
    first = True
    for feats, clf in CONFIGS:
        for axis, s, t, key in AXES:
            out = one_config(df, axis, s, t, feats, clf, SEED,
                             runs[(feats, clf, key)])
            out.to_csv(buf, header=first, index=False)
            first = False
    buf.seek(0)
    d = pd.read_csv(buf)
    d, summ = summarise(d, pd.read_csv(head_csv))
    os.makedirs(out_dir, exist_ok=True)
    d.to_csv(out_cls, index=False)
    summ.to_csv(out_sum, index=False)
    print(f"wrote {out_cls} ({len(d)} rows) and {out_sum} ({len(summ)} rows)")


if __name__ == "__main__":
    main()
