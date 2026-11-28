"""
Two standard baselines, on the agreement subset of cp_shift.py: label-shift
reweighted CP (Podkopaev & Ramdas 2021), given the large H1/L1 class-prior
differences, and clustered class-conditional CP (Ding et al. 2023), for rare
and emerging classes with small target budgets. This script runs both.

Part 1 -- label-shift conformal prediction  (--part labelshift)
----------------------------------------------------------------
Podkopaev & Ramdas (UAI 2021) reweight calibration points by
w(y) = pi_t(y) / pi_s(y). The threshold for CANDIDATE label y is the weighted
(1-alpha) quantile of
    sum_i  w(Y_i) delta_{S_i}  +  w(y) delta_{+inf},
normalised, so it depends on y but not on x. pi_t is estimated by black-box
shift estimation (unregularised BBSE, Lipton, Wang & Smola 2018):
C[i,j] = P_s(yhat=i, y=j)
from argmax predictions on labelled source, mu[i] = P_t(yhat=i) from argmax
predictions on UNLABELLED target, w = C^{-1} mu (least squares over the classes
present in the source, negatives clipped to 0, then renormalised). An oracle
uses the true target prior. Classify-and-count (target argmax frequencies) is
added as a stable comparator, because BBSE can be numerically unstable
(classes with very few source points make C ill-conditioned); it separates
"the estimator failed" from "reweighting by the prior cannot help".

Both are applied to (i) standard marginal split CP and (ii) Mondrian CP. In
Mondrian CP every calibration point that sets class k's threshold has
Y_i = k, so all of them carry the same weight w(k), and so does the test
point evaluated at candidate k. The normalised weights are then exactly
1/(n_k+1) -- the unweighted Mondrian weights -- for any w(k) in (0, inf).
A label-shift correction therefore CANNOT move a Mondrian threshold. The
script checks this numerically rather than asserting it.

Two direct checks of the pure-label-shift assumption are also written to
bbse_error.csv / bbse_priors.csv: (a) the total-variation distance between
source and target P(yhat | y) per class (>= 500 points on both sides), with a
permutation null (--tv-perm domain-label permutations); (b) the label-shift
identity E_t[1{A <= q_y} | y in supp(pi_s)] = sum_i w(Y_i) 1{S_i <= q_{Y_i}} /
sum_i w(Y_i) with oracle w, for the unweighted marginal, oracle-weighted
marginal and Mondrian thresholds (columns lsid_*).

Part 2 -- clustered conformal prediction under target label budgets
--------------------------------------------------------------------
(--part clustered)  Ding, Angelopoulos, Bates, Jordan & Tibshirani (NeurIPS
2023), "Class-conditional conformal prediction with many classes": embed each
class by quantiles of its calibration nonconformity scores, k-means the
embeddings, and calibrate one threshold per cluster; classes too rare to
embed go to a "null" cluster that uses the standard (marginal) threshold over
all calibration data. Implementation details followed are listed at
clustered_cp(). Evaluated under target-only label budgets n, replicating
transfer_curve.py's per-seed pool/test split exactly (same RNG, same
consumption order), so test sets and the n-point target samples are the ones
behind the paper's transfer curve; the target-only Mondrian rows (and the
test-set and calibration-draw digests) are checked against transfer_curve.py's
own CSVs, results/<--tc-prefix><tag>.csv, and the run stops on any mismatch.
Also run calibrated on the source alone (n = 0). Methods: mondrian (every
convention is a column), mondrian_nullfb (Mondrian with the null-cluster
fallback, i.e. clustered CP with singleton clusters), standard, clustered
(the cluster-count rule, nmin over all
classes), clustered_nonrare (variant: nmin over classes with n_y >= n_alpha),
clustered_M{2,4,8} (fixed cluster count, so that clustering happens whatever
M the heuristic picks on this long-tailed prior).

Part 3 -- exchangeable sanity check  (--part sanity)
-----------------------------------------------------
Pooled random split, balanced calibration of n_avg points per class: does the
clustered-CP implementation sit between standard and classwise CP, as Ding et
al. report, when there is no shift?

Conventions for a label with NO FINITE threshold (as in the paper;
see evaluate_sets). Quantiles are never clamped. A label has no finite
threshold when its split-CP quantile is unattainable (Mondrian:
ceil((n_k+1)(1-alpha)) > n_k, stored as NaN) or its weighted quantile is
unattainable / its label-shift weight is infinite (stored as +inf). Every
method is evaluated under
  (I) infinite  PRIMARY: the label is in every prediction set (standard split
                CP and weighted CP theory). Set size is reported as certified
                labels (finite threshold) + uncertified labels (included only
                through an infinite threshold).
  (R) refuse    the label is never in a set; its points count as misses
                (inclusive marginal).
  (S) served    (R) sets, those points dropped from the denominator. Reference
                only, never used to compare methods.
plus `frac_no_finite`, the fraction of test points whose TRUE class has no
finite threshold. Every comparison uses one convention on both sides.
`mondrian_nullfb` is a different METHOD, not a convention: Mondrian whose
classes without a finite threshold take the standard (pooled) threshold.

Data path: exactly cp_shift.py --truth agree --min-votes 5 --min-frac 0.8.
On data/analysis_clean.pkl (clean_sample.py: classifier training glitches and
re-uploads removed) this is 150,661 rows; on the uncleaned
data/analysis.pkl it is 166,768. The expected count follows --data (or
--expect-rows). Defaults alpha = 0.1, A(x,y) = 1 - f_y(x).

Outputs are results/rev_<TAG>_*.csv and <figs>/<TAG>_*.png/.pdf with
TAG = --out-tag (default C8). Earlier output files (TAG = E4a) were produced
by an earlier version of this script with different columns and are never
overwritten (--out-tag E4a is refused).

Usage (cleaned table, output tag C8):
    python3 baselines.py --data data/analysis_clean.pkl --out-tag C8 \\
        --tc-prefix rev_C8_tc_ --part all --seed 0 --bootstrap 200
"""

import argparse
import copy
import hashlib
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cp_shift import CLASSES_22, mondrian_quantiles, coverage, avg_set_size

K = len(CLASSES_22)
IDX = {c: i for i, c in enumerate(CLASSES_22)}
KOI = IDX["Koi_Fish"]          # excluded from the Table-1 worst class

# (key, column, source, target). Same four configurations as cp_shift.py.
AXES = [("h1_to_l1", "ifo", "H1", "L1"),
        ("l1_to_h1", "ifo", "L1", "H1"),
        ("o3a_to_o3b", "run", "O3a", "O3b"),
        ("o1_to_o2", "run", "O1", "O2")]
AXIS_LABEL = {"h1_to_l1": "H1→L1", "l1_to_h1": "L1→H1",
              "o3a_to_o3b": "O3a→O3b", "o1_to_o2": "O1→O2"}

# Copied from transfer_curve.py (copied rather than imported, so a later
# edit there cannot change the RNG consumption order
# this script must replicate). Every grid point is drawn, in this order, even
# when it is not evaluated, so rng.choice calls line up with transfer_curve.py.
TC_GRID = [0, 25, 50, 100, 200, 400, 800, 1600, 3200, 6400, 12800, 25600, 51200]
# transfer_curve.py --truth agree CSV tags; the file is
# <results>/<--tc-prefix><tag>.csv (uncleaned-table run: transfer_curve_agree.csv ...)
TC_TAG = {"h1_to_l1": "agree", "l1_to_h1": "agree_reverse",
          "o3a_to_o3b": "agree_o3a_o3b", "o1_to_o2": "agree_o1_o2"}

# Expected agreement-subset size at --min-votes 5 --min-frac 0.8, by --data.
EXPECT_ROWS = {"analysis.pkl": 166_768, "analysis_clean.pkl": 150_661}

# Classes always reported per axis in the paper, besides the
# headline worst class found afresh by the Table-1 rule. 1080Lines and
# None_of_the_Above are added because the fallback discussion turns on them.
NAMED = {"h1_to_l1": ["Blip", "Power_Line", "None_of_the_Above"],
         "l1_to_h1": ["Whistle", "1080Lines", "None_of_the_Above"],
         "o3a_to_o3b": ["Low_Frequency_Lines", "None_of_the_Above"],
         "o1_to_o2": ["Low_Frequency_Burst", "1080Lines", "None_of_the_Above"]}

EMBED_LEVELS = [0.5, 0.6, 0.7, 0.8, 0.9]     # Ding et al. embedding levels


def out_path(args, name):
    """results/rev_<TAG>_<name>."""
    return os.path.join(args.results, f"rev_{args.out_tag}_{name}")


def digest(ids):
    """transfer_curve._digest, copied: order-independent short digest."""
    blob = "\n".join(sorted(map(str, ids))).encode()
    return hashlib.sha1(blob).hexdigest()[:16]


# ------------------------------------------------------------------ data

def load_agree(args):
    """
    The cp_shift.py --truth agree code path, step for step, with the same
    printed row counts. Copied (not called) because cp_shift.main() runs every
    experiment; the order of operations is identical so the row ORDER is too.
    """
    df = pd.read_pickle(args.data)
    print(f"rows in analysis table: {len(df):,}")
    ds = pd.read_pickle(args.ds_labels)
    need = ["gravityspy_id", "ds_label22", "ds_conf22", "ds_scoreable"]
    miss = [c for c in need if c not in ds.columns]
    if miss:
        sys.exit(f"{args.ds_labels} missing columns {miss}. Stopping.")
    n0 = len(df)
    df = df.merge(ds[need], on="gravityspy_id", how="inner")
    print(f"joined DS labels: {len(df):,} of {n0:,} rows matched")
    n1 = len(df)
    df = df[df.ds_scoreable]
    print(f"dropped {n1 - len(df):,} rows whose DS argmax has no score column")
    n3 = len(df)
    df = df[df.vol_label == df.ds_label22].copy()
    print(f"dropped {n3 - len(df):,} rows where plurality and DS disagree; "
          f"{len(df):,} remain")
    sel = df.vol_label.notna()
    print(f"rows with vol_label: {int(sel.sum()):,}")
    df = df[sel].copy()
    n0 = len(df)
    df = df[df.vol_votes >= args.min_votes]
    print(f"dropped {n0 - len(df):,} rows with < {args.min_votes} volunteer votes")
    n2 = len(df)
    df = df[df.vol_frac >= args.min_frac]
    print(f"dropped {n2 - len(df):,} rows with plurality fraction "
          f"< {args.min_frac}")
    inx = df.vol_label.isin(CLASSES_22)
    print(f"dropped {int((~inx).sum()):,} rows whose vol_label has no score "
          "column")
    df = df[inx].copy()
    df["truth"] = df.vol_label
    print(f"usable rows: {len(df):,}   classes present: {df.truth.nunique()}")
    print("  by detector: " + ", ".join(
        f"{k} {v:,}" for k, v in df.groupby("ifo").size().items()))
    print("  by run: " + ", ".join(
        f"{k} {v:,}" for k, v in df.groupby("run").size().items()))
    expect = args.expect_rows
    if expect is None and args.min_votes == 5 and args.min_frac == 0.8:
        expect = EXPECT_ROWS.get(os.path.basename(args.data))
    if expect is not None and len(df) != expect:
        sys.exit(f"expected the {expect:,}-row agreement subset for "
                 f"{args.data}, got {len(df):,}. Stopping.")
    if expect is None:
        print("  (no expected row count for this --data; pass --expect-rows "
              "to check one)")
    return df


def load_tc_order(args):
    """
    transfer_curve.py --truth agree applies the same filters in a different
    order. Its row order is what its RNG permutes, so the two orders are
    compared explicitly before any test set is claimed to be identical.
    """
    df = pd.read_pickle(args.data)
    df = df[df.vol_label.notna() & df.vol_label.isin(CLASSES_22)]
    ds = pd.read_pickle(args.ds_labels)
    df = df.merge(ds[["gravityspy_id", "ds_label22", "ds_scoreable"]],
                  on="gravityspy_id", how="inner")
    df = df[df.ds_scoreable & (df.vol_label == df.ds_label22)]
    df = df[(df.vol_votes >= args.min_votes) & (df.vol_frac >= args.min_frac)]
    return df.gravityspy_id.to_numpy()


def arrays(d):
    s = d[CLASSES_22].to_numpy(float)
    y = d.truth.map(IDX).to_numpy(int)
    return s, y


# ------------------------------------------------------ conformal primitives

def n_alpha(alpha):
    """Smallest n with ceil((n+1)(1-alpha)) <= n: fewest points with a finite
    conformal quantile. 9 at alpha = 0.1."""
    n = 1
    while np.ceil((n + 1) * (1 - alpha)) > n:
        n += 1
    return n


def conformal_q(nc, alpha):
    """Split-conformal quantile of a 1-D array; NaN if unattainable."""
    n = len(nc)
    if n == 0:
        return np.nan
    j = int(np.ceil((n + 1) * (1 - alpha)))
    if j > n:
        return np.nan
    return float(np.partition(nc, j - 1)[j - 1])


def true_nc(s, y):
    """A(x, y_true) = 1 - f_{y_true}(x), one value per row."""
    return 1.0 - s[np.arange(len(y)), y]


def weighted_threshold(sorted_s, cum_w, w_test, alpha, rtol):
    """
    Tibshirani et al. (2019) eq. 3 / Podkopaev & Ramdas (2021): smallest
    s_(j) with cum_w[j] >= (1-alpha)(W + w_test), W = cum_w[-1]; +inf if no
    such j or w_test = +inf. `rtol` is a relative tolerance on the
    comparison: summing n equal floats need not equal n times that float, and
    without it the boundary case (n+1)(1-alpha) in Z can move one order
    statistic purely through rounding. Both rtol = 0 and rtol > 0 are run.
    """
    if np.isinf(w_test):
        return np.inf
    W = cum_w[-1]
    t = (1 - alpha) * (W + w_test) * (1 - rtol)
    j = int(np.searchsorted(cum_w, t, side="left"))
    return float(sorted_s[j]) if j < len(sorted_s) else np.inf


# ------------------------------------------------------------- evaluation

def _conv_stats(dev, ok, tag):
    """Worst class, # classes > 5pp low and CovGap over the classes `ok`."""
    if not ok.any():
        return {f"worst_dev_{tag}": np.nan, f"worst_class_{tag}": "",
                f"n_below_5pp_{tag}": 0, f"covgap_pp_{tag}": np.nan,
                f"n_classes_eval_{tag}": 0}
    i = np.flatnonzero(ok)
    j = int(i[np.argmin(dev[i])])
    return {f"worst_dev_{tag}": float(dev[j]),
            f"worst_class_{tag}": CLASSES_22[j],
            f"n_below_5pp_{tag}": int((dev[i] < -0.05).sum()),
            f"covgap_pp_{tag}": float(100 * np.abs(dev[i]).mean()),
            f"n_classes_eval_{tag}": int(len(i))}


def evaluate_sets(test_s, test_y, q, alpha, n_cal_k=None, min_support=30,
                  null_mask=None):
    """
    Evaluate per-candidate-label thresholds q (length 22) under the three
    conventions for a label with NO FINITE threshold. q[k] is NaN when the
    split-CP quantile is unattainable (ceil((n_k+1)(1-alpha)) > n_k) and +inf
    when a weighted quantile is unattainable or the label-shift weight is
    infinite. Finite thresholds are used as they are; nothing is clamped.

      (I) infinite  PRIMARY. The label is in EVERY prediction set, so its
                    points are covered. set_size_I = set_size_cert (labels
                    with a finite threshold and A <= q) + set_size_uncert
                    (number of labels with no finite threshold, each of which
                    is in every set).
      (R) refuse    the label is never in a set; its points are misses
                    (inclusive marginal). set_size_R = set_size_cert.
      (S) served    the (R) sets, with points whose TRUE label has no finite
                    threshold dropped from the denominator. Reference only.
    Covered means A(x,y) <= q_y (non-strict, as in cp_shift.coverage).
    Per-class summaries (worst class, # classes > 5pp low, CovGap = mean
    |coverage - (1-alpha)| in pp) use classes with >= min_support test
    points. A class with no finite threshold has coverage 1 under (I), 0
    under (R), and is left out under (S).
    null_mask: optional bool (22,), classes calibrated only by the pooled
    ("null cluster") threshold; reported as frac_test_null.
    Returns (summary dict, per-class coverage (I), per-class coverage (R),
    test support).
    """
    q = np.asarray(q, float)
    if np.isneginf(q).any():
        sys.exit("a threshold of -inf was passed to evaluate_sets. Stopping.")
    A = 1.0 - test_s
    fin = np.isfinite(q)
    nofin = ~fin
    qf = np.where(fin, q, -np.inf)
    in_cert = A <= qf[None, :]                 # certified labels in the set
    n = len(test_y)
    hit_cert = in_cert[np.arange(n), test_y]
    nofin_pt = nofin[test_y]
    hit_I = hit_cert | nofin_pt
    support = np.bincount(test_y, minlength=K)
    hits = np.bincount(test_y, weights=hit_cert, minlength=K)
    present = support > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        cond_fin = np.where(present & fin, hits / np.maximum(support, 1),
                            np.nan)
    cond_I = np.where(present & nofin, 1.0, cond_fin)
    cond_R = np.where(present & nofin, 0.0, cond_fin)
    target = 1 - alpha
    big = support >= min_support
    n_cert = in_cert.sum(axis=1)
    n_uncert = int(nofin.sum())
    out = {
        "marginal_I": float(hit_I.mean()),
        "marginal_R": float(hit_cert.mean()),
        "marginal_S": float(hit_cert[~nofin_pt].mean()) if (~nofin_pt).any()
        else np.nan,
        "frac_no_finite": float(nofin_pt.mean()),
        "n_no_finite_test": int(nofin_pt.sum()),
        "n_classes_no_finite": n_uncert,
        "n_classes_no_finite_present": int((nofin & present).sum()),
        "n_classes_no_finite_nan": int(np.isnan(q).sum()),
        "n_classes_no_finite_inf": int(np.isposinf(q).sum()),
        "set_size_I": float(n_cert.mean()) + n_uncert,
        "set_size_cert": float(n_cert.mean()),
        "set_size_uncert": float(n_uncert),
        "frac_empty_I": float(((n_cert + n_uncert) == 0).mean()),
        "frac_empty_R": float((n_cert == 0).mean()),
    }
    out.update(_conv_stats(cond_I - target, big & present, "I"))
    xk = big & present
    xk[KOI] = False
    s = _conv_stats(cond_I - target, xk, "I")
    out["worst_dev_I_xkoi"] = s["worst_dev_I"]
    out["worst_class_I_xkoi"] = s["worst_class_I"]
    out.update(_conv_stats(cond_R - target, big & present, "R"))
    out.update(_conv_stats(cond_fin - target, big & present & fin, "S"))
    if null_mask is not None:
        null_mask = np.asarray(null_mask, bool)
        out["n_classes_null"] = int(null_mask.sum())
        out["frac_test_null"] = float(null_mask[test_y].mean())
    if n_cal_k is not None:
        # Table-1 rule (headline worst class): >= 500 calibration and >= 500
        # test points, Koi_Fish excluded, coverage under (I).
        t1 = present & (support >= 500) & (np.asarray(n_cal_k) >= 500)
        t1[KOI] = False
        if t1.any():
            j = int(np.flatnonzero(t1)[np.argmin(cond_I[t1])])
            out["t1_worst_cov_I"] = float(cond_I[j])
            out["t1_worst_class"] = CLASSES_22[j]
        else:
            out["t1_worst_cov_I"], out["t1_worst_class"] = np.nan, ""
        out["t1_n_classes"] = int(t1.sum())
        out["t1_n_no_finite"] = int((t1 & nofin).sum())
    return out, cond_I, cond_R, support


# ===================================================== part 1: label shift

def bbse(src_pred, src_y, tgt_pred):
    """
    Unregularised black-box shift estimation (Lipton et al. 2018; no RLLS-
    style regularisation or class merging is tried). C[i,j] = P_s(yhat=i,
    y=j), mu[i] = P_t(yhat=i), solve C w = mu for w = pi_t/pi_s. Columns of
    classes absent from the source are dropped (their ratio is undefined and
    BBSE assumes supp(pi_t) within supp(pi_s)), the 22 x K_present system is
    solved by least squares (= C^{-1} mu when square and full rank), negative
    entries are clipped to 0 and pi_t renormalised. Source-absent classes get
    w = 0, which is BBSE's support assumption made explicit.
    """
    ns = len(src_y)
    C = np.zeros((K, K))
    np.add.at(C, (src_pred, src_y), 1.0)
    C /= ns
    mu = np.bincount(tgt_pred, minlength=K) / len(tgt_pred)
    pi_s = np.bincount(src_y, minlength=K) / ns
    present = pi_s > 0
    Cp = C[:, present]
    wp, *_ = np.linalg.lstsq(Cp, mu, rcond=None)
    resid = float(np.linalg.norm(Cp @ wp - mu))
    n_neg = int((wp < 0).sum())
    wp = np.clip(wp, 0.0, None)
    pi_t = np.zeros(K)
    pi_t[present] = wp * pi_s[present]
    mass = pi_t.sum()
    pi_t /= mass
    w = np.zeros(K)
    w[present] = pi_t[present] / pi_s[present]
    sv = np.linalg.svd(Cp, compute_uv=False)
    info = {"cond_C": float(sv[0] / sv[-1]) if sv[-1] > 0 else np.inf,
            "n_neg_clipped": n_neg, "lstsq_resid": resid,
            "mass_before_renorm": float(mass),
            "n_src_absent": int((~present).sum())}
    return w, pi_t, mu, info


def ratio_weights(pi_t, pi_s):
    """w = pi_t/pi_s; x/0 = +inf for x > 0, 0/0 = 0."""
    w = np.zeros(K)
    pos = pi_s > 0
    w[pos] = pi_t[pos] / pi_s[pos]
    w[(~pos) & (pi_t > 0)] = np.inf
    return w


def oracle_weights(src_y, tgt_y):
    """Oracle label-shift weights from the TRUE target prior."""
    pi_s = np.bincount(src_y, minlength=K) / len(src_y)
    pi_t = np.bincount(tgt_y, minlength=K) / len(tgt_y)
    return ratio_weights(pi_t, pi_s), pi_t


def cc_weights(src_y, tgt_pred):
    """
    Classify-and-count (Forman 2008): pi_t estimated by the distribution of
    argmax predictions on unlabelled target. Not a consistent estimator
    under label shift (it ignores the confusion matrix), but it is stable
    where BBSE may not be. Unlike BBSE it does estimate mass for
    source-absent classes, which then get w = +inf.
    """
    pi_s = np.bincount(src_y, minlength=K) / len(src_y)
    pi_cc = np.bincount(tgt_pred, minlength=K) / len(tgt_pred)
    return ratio_weights(pi_cc, pi_s)


def ls_marginal_q(cal_nc, cal_y, w, alpha, rtol):
    """Label-shift weighted MARGINAL CP: one threshold per candidate label."""
    order = np.argsort(cal_nc, kind="stable")
    s = cal_nc[order]
    cw = np.cumsum(w[cal_y][order])
    return np.array([weighted_threshold(s, cw, w[y], alpha, rtol)
                     for y in range(K)])


def marginal_q(cal_nc, alpha):
    """Standard (unweighted) marginal split CP: one threshold for all labels."""
    return np.full(K, conformal_q(cal_nc, alpha))


def ls_mondrian_q(cal_nc, cal_y, w, alpha, rtol):
    """
    Label-shift weighted MONDRIAN CP: per class k, the generic weighted
    quantile of class-k calibration scores (all weight w(k)) with test weight
    w(k). Unattainable (+inf) is mapped to NaN, the Mondrian no-clamp
    convention, so it is comparable with cp_shift.mondrian_quantiles. If
    w(k) = 0 the normalised weights are 0/0 and the weighted quantile is
    undefined; the unweighted quantile is used and the class is counted.
    """
    q = np.full(K, np.nan)
    n_zero_w = 0
    for k in range(K):
        sub = np.sort(cal_nc[cal_y == k])
        if len(sub) == 0:
            continue                      # no calibration data: unservable
        wk = w[k]
        if wk == 0 or not np.isfinite(wk):
            n_zero_w += int(wk == 0)
            q[k] = conformal_q(sub, alpha)
            continue
        cw = np.cumsum(np.full(len(sub), wk))
        t = weighted_threshold(sub, cw, wk, alpha, rtol)
        q[k] = np.nan if np.isinf(t) else t
    return q, n_zero_w


def tv_permutation(a_src, a_tgt, B, prng):
    """
    Permutation null for the total-variation distance between two empirical
    distributions of argmax predictions (one class, source vs target): domain
    labels are permuted B times. Returns (observed TV, p-value with the +1
    correction, 95th percentile of the null).
    """
    ns = len(a_src)
    a = np.concatenate([a_src, a_tgt])
    nt = len(a) - ns

    def tv(x, z):
        return 0.5 * np.abs(np.bincount(x, minlength=K) / len(x)
                            - np.bincount(z, minlength=K) / len(z)).sum()
    obs = tv(a_src, a_tgt)
    null = np.empty(B)
    for b in range(B):
        perm = prng.permutation(len(a))
        null[b] = tv(a[perm[:ns]], a[perm[ns:ns + nt]])
    return obs, (1 + int((null >= obs - 1e-15).sum())) / (B + 1), \
        float(np.percentile(null, 95))


def labelshift_axis(key, src, tgt, args, rng, ai=0):
    """All label-shift rows for one axis (calibrate on all source, test on all
    target, exactly as cp_shift.py)."""
    cal_s, cal_y = arrays(src)
    te_s, te_y = arrays(tgt)
    cal_nc = true_nc(cal_s, cal_y)
    src_pred = cal_s.argmax(axis=1)
    tgt_pred = te_s.argmax(axis=1)
    n_cal_k = np.bincount(cal_y, minlength=K)
    alpha = args.alpha

    w_b, pi_b, pi_cc, binfo = bbse(src_pred, cal_y, tgt_pred)
    w_o, pi_t = oracle_weights(cal_y, te_y)
    w_c = cc_weights(cal_y, tgt_pred)
    pi_s = n_cal_k / len(cal_y)

    # ---- prior table + BBSE error, and the label-shift assumption itself:
    # under pure label shift P(yhat | y) is identical in both domains.
    prior_rows = []
    for k in range(K):
        ms, mt = cal_y == k, te_y == k
        ps = np.bincount(src_pred[ms], minlength=K) / max(ms.sum(), 1)
        pt = np.bincount(tgt_pred[mt], minlength=K) / max(mt.sum(), 1)
        prior_rows.append({
            "axis": key, "class": CLASSES_22[k], "n_src": int(ms.sum()),
            "n_tgt": int(mt.sum()), "pi_src": pi_s[k], "pi_tgt_true": pi_t[k],
            "pi_tgt_bbse": pi_b[k], "pi_tgt_classify_count": pi_cc[k],
            "w_true": w_o[k], "w_bbse": w_b[k], "w_classify_count": w_c[k],
            "recall_src": ps[k] if ms.any() else np.nan,
            "recall_tgt": pt[k] if mt.any() else np.nan,
            "tv_P_yhat_given_y": 0.5 * np.abs(ps - pt).sum()
            if (ms.any() and mt.any()) else np.nan})
    pr = pd.DataFrame(prior_rows)
    both = (pr.n_src >= 500) & (pr.n_tgt >= 500)
    # Is the TV distance more than sampling noise? Permutation null per class
    # with >= 500 points on both sides (separate RNG stream).
    prng = np.random.default_rng([args.seed, 5, ai])
    pr["tv_perm_p"], pr["tv_null_q95"] = np.nan, np.nan
    for k in np.flatnonzero(both.to_numpy()):
        obs, pv, q95 = tv_permutation(src_pred[cal_y == k],
                                      tgt_pred[te_y == k], args.tv_perm, prng)
        assert np.isclose(obs, pr.loc[k, "tv_P_yhat_given_y"])
        pr.loc[k, ["tv_perm_p", "tv_null_q95"]] = pv, q95
    err = {"axis": key,
           "l1_bbse": float(np.abs(pi_b - pi_t).sum()),
           "max_abs_bbse": float(np.abs(pi_b - pi_t).max()),
           "argmax_max_abs_bbse": CLASSES_22[int(np.abs(pi_b - pi_t).argmax())],
           "l1_classify_count": float(np.abs(pi_cc - pi_t).sum()),
           "l1_no_correction": float(np.abs(pi_s - pi_t).sum()),
           "tgt_mass_on_src_absent": float(pi_t[n_cal_k == 0].sum()),
           "w_rel_err_l2_src_present": float(
               np.linalg.norm((w_b - w_o)[n_cal_k > 0])
               / np.linalg.norm(w_o[n_cal_k > 0])),
           "max_tv_P_yhat_given_y_500": float(pr.loc[both,
                                               "tv_P_yhat_given_y"].max()),
           "argmax_tv_500": pr.loc[both].sort_values(
               "tv_P_yhat_given_y").iloc[-1]["class"] if both.any() else "",
           "max_abs_recall_diff_500": float(
               (pr.loc[both, "recall_src"] - pr.loc[both, "recall_tgt"])
               .abs().max()),
           "n_classes_500": int(both.sum()),
           "n_classes_500_tv_p_lt_0.01": int((pr.loc[both, "tv_perm_p"]
                                               < 0.01).sum()),
           "tv_null_q95_at_argmax": float(pr.loc[both].sort_values(
               "tv_P_yhat_given_y").iloc[-1]["tv_null_q95"])
           if both.any() else np.nan,
           "tv_perm_p_at_argmax": float(pr.loc[both].sort_values(
               "tv_P_yhat_given_y").iloc[-1]["tv_perm_p"])
           if both.any() else np.nan,
           "tv_perm_B": args.tv_perm,
           **binfo}
    # Kish effective sample size of the calibration weights w(Y_i). A class
    # with source-absent support has no calibration points, so inf weights
    # never enter. Weight concentration on a handful of points is what lets a
    # few glitches set a marginal label-shift threshold.
    for wname, w in (("oracle", w_o), ("bbse", w_b), ("cc", w_c)):
        wi = w[cal_y]
        err[f"kish_ess_{wname}"] = float(wi.sum() ** 2 / (wi ** 2).sum())
        err[f"kish_ess_frac_{wname}"] = err[f"kish_ess_{wname}"] / len(cal_y)

    # ---- thresholds
    rtol = args.rtol
    q_mond, _ = mondrian_quantiles(cal_s, cal_y, K, alpha)
    variants = {
        "marginal_unweighted": marginal_q(cal_nc, alpha),
        "marginal_ls_bbse": ls_marginal_q(cal_nc, cal_y, w_b, alpha, rtol),
        "marginal_ls_oracle": ls_marginal_q(cal_nc, cal_y, w_o, alpha, rtol),
        "marginal_ls_cc": ls_marginal_q(cal_nc, cal_y, w_c, alpha, rtol),
        # (I), (R) and (S) are columns of every row (evaluate_sets), so the
        # infinite-threshold Mondrian needs no separate method.
        "mondrian_unweighted": q_mond,
        # A different METHOD: Ding et al.'s null-cluster fallback applied to
        # Mondrian (classes without a finite threshold take the standard one)
        "mondrian_nullfb": np.where(np.isnan(q_mond),
                                    conformal_q(cal_nc, alpha), q_mond),
    }
    null_masks = {"marginal_unweighted": np.ones(K, bool),
                  "mondrian_unweighted": np.zeros(K, bool),
                  "mondrian_nullfb": np.isnan(q_mond)}
    inv_rows = []
    for wname, w in (("bbse", w_b), ("oracle", w_o), ("cc", w_c)):
        for tol in (0.0, rtol):
            qw, nz = ls_mondrian_q(cal_nc, cal_y, w, alpha, tol)
            fin = ~np.isnan(qw) & ~np.isnan(q_mond)
            inv_rows.append({
                "axis": key, "weights": wname, "rtol": tol,
                "max_abs_dq": float(np.abs(qw[fin] - q_mond[fin]).max())
                if fin.any() else 0.0,
                "n_classes_q_differs": int((qw[fin] != q_mond[fin]).sum()),
                "n_classes_nan_pattern_differs": int(
                    (np.isnan(qw) != np.isnan(q_mond)).sum()),
                "n_classes_w_zero_fallback": nz,
                "n_classes_finite": int(fin.sum())})
            if tol == rtol:
                variants[f"mondrian_ls_{wname}"] = qw

    # Label-shift identity: for ANY fixed per-label threshold q, pure label
    # shift implies  E_t[1{A(x,y) <= q_y} | y in supp(pi_s)]
    #             =  sum_i w(Y_i) 1{S_i <= q_{Y_i}} / sum_i w(Y_i)   (oracle w).
    # Compare the two sides (no CI; the source side is noisy when the oracle
    # weights are concentrated, see kish_ess_oracle).
    te_nc = true_nc(te_s, te_y)
    sup_t = (n_cal_k > 0)[te_y]
    wi = w_o[cal_y]
    for nm in ("marginal_unweighted", "marginal_ls_oracle",
               "mondrian_unweighted"):
        qv = variants[nm]
        qf = np.where(np.isnan(qv), -np.inf, qv)     # NaN never covers
        fin_s = np.isfinite(qv)[cal_y] | np.isposinf(qv)[cal_y]
        fin_t = np.isfinite(qv)[te_y] | np.isposinf(qv)[te_y]
        hs = cal_nc <= qf[cal_y]
        ht = te_nc <= qf[te_y]
        m_s, m_t = fin_s, sup_t & fin_t
        err[f"lsid_src_weighted_cov_{nm}"] = float(
            (wi * hs)[m_s].sum() / wi[m_s].sum())
        err[f"lsid_tgt_cov_{nm}"] = float(ht[m_t].mean())
        err[f"lsid_tgt_frac_used_{nm}"] = float(m_t.mean())

    rows, pc_rows = [], []
    for name, q in variants.items():
        ev, cI, cR, sup = evaluate_sets(te_s, te_y, q, alpha, n_cal_k,
                                        args.min_support,
                                        null_masks.get(name))
        ev.update({"axis": key, "method": name, "cal_set": "full",
                   "n_cal": len(cal_y), "n_test": len(te_y)})
        rows.append(ev)
        for k in range(K):
            pc_rows.append({"axis": key, "method": name, "class": CLASSES_22[k],
                            "n_cal": int(n_cal_k[k]), "n_test": int(sup[k]),
                            "threshold": q[k],
                            "finite_threshold": bool(np.isfinite(q[k])),
                            "coverage_I": cI[k], "coverage_R": cR[k],
                            "w_bbse": w_b[k], "w_true": w_o[k],
                            "w_classify_count": w_c[k]})

    # cp_shift.py cross-check for the Mondrian row (must match the Table-1
    # code path): (S) = coverage()'s `marginal`, (R) = its `marginal_all`,
    # set_size_cert = avg_set_size, and the no-threshold count.
    cond_c, marg_c, _, excl_c, marg_all_c = coverage(te_s, te_y, q_mond, K)
    mr = [r for r in rows if r["method"] == "mondrian_unweighted"][0]
    if not (np.isclose(marg_c, mr["marginal_S"])
            and np.isclose(marg_all_c, mr["marginal_R"])
            and np.isclose(avg_set_size(te_s, q_mond), mr["set_size_cert"])
            and excl_c == mr["n_no_finite_test"]
            and np.isclose(mr["marginal_I"],
                           mr["marginal_R"] + mr["frac_no_finite"])):
        sys.exit(f"{key}: evaluate_sets disagrees with cp_shift.coverage. "
                 "Stopping.")

    # ---- robustness: BBSE confusion matrix on a random half of the source,
    # calibration on the other half (no double use of source points).
    perm = rng.permutation(len(cal_y))
    a, b = perm[: len(perm) // 2], perm[len(perm) // 2:]
    w_bh, _, _, _ = bbse(src_pred[a], cal_y[a], tgt_pred)
    nb = cal_nc[b]
    w_oh, _ = oracle_weights(cal_y[b], te_y)
    for name, q in (("marginal_unweighted", marginal_q(nb, alpha)),
                    ("marginal_ls_bbse",
                     ls_marginal_q(nb, cal_y[b], w_bh, alpha, rtol)),
                    ("marginal_ls_oracle",
                     ls_marginal_q(nb, cal_y[b], w_oh, alpha, rtol)),
                    ("marginal_ls_cc",
                     ls_marginal_q(nb, cal_y[b], cc_weights(cal_y[b], tgt_pred),
                                   alpha, rtol))):
        ev, _, _, _ = evaluate_sets(te_s, te_y, q, alpha,
                                    np.bincount(cal_y[b], minlength=K),
                                    args.min_support)
        ev.update({"axis": key, "method": name, "cal_set": "half_split",
                   "n_cal": len(b), "n_test": len(te_y)})
        rows.append(ev)

    # ---- bootstrap (resample source and target): the four marginal-CP
    # variants and (unweighted, hence any-weight) Mondrian, under (I) and (R).
    boot = labelshift_bootstrap(cal_s, cal_y, te_s, te_y, args, rng)
    return rows, pc_rows, pr, err, inv_rows, boot


BOOT_NAMES = ["marginal_unweighted", "marginal_ls_bbse", "marginal_ls_oracle",
              "marginal_ls_cc", "mondrian_unweighted"]


def labelshift_bootstrap(cal_s, cal_y, te_s, te_y, args, rng):
    """
    Percentile bootstrap: source and target resampled i.i.d. with
    replacement, weights (BBSE, oracle, CC) and thresholds recomputed in every
    replicate. Reports marginal coverage under (I) and (R), set size (I),
    CovGap (I; classes with >= min_support points in the resampled target),
    the change from unweighted marginal CP, and CovGap minus Mondrian's.
    """
    B, alpha, rtol = args.bootstrap, args.alpha, args.rtol
    if B <= 0:
        return {}
    cal_nc_all = true_nc(cal_s, cal_y)
    src_pred_all = cal_s.argmax(axis=1)
    tgt_pred_all = te_s.argmax(axis=1)
    A_te = 1.0 - te_s
    nc_te = true_nc(te_s, te_y)
    names = BOOT_NAMES
    M = len(names)
    covI, covR, size, gap = (np.full((B, M), np.nan) for _ in range(4))
    l1 = np.full(B, np.nan)
    ns, nt = len(cal_y), len(te_y)
    for b in range(B):
        i = rng.integers(0, ns, ns)
        j = rng.integers(0, nt, nt)
        cy, cnc = cal_y[i], cal_nc_all[i]
        ty = te_y[j]
        w_b, pi_b, _, _ = bbse(src_pred_all[i], cy, tgt_pred_all[j])
        w_o, pi_t = oracle_weights(cy, ty)
        l1[b] = np.abs(pi_b - pi_t).sum()
        w_c = cc_weights(cy, tgt_pred_all[j])
        q_m, _ = mondrian_quantiles(cal_s[i], cy, K, alpha)
        qs = [marginal_q(cnc, alpha), ls_marginal_q(cnc, cy, w_b, alpha, rtol),
              ls_marginal_q(cnc, cy, w_o, alpha, rtol),
              ls_marginal_q(cnc, cy, w_c, alpha, rtol), q_m]
        sup = np.bincount(ty, minlength=K)
        big = sup >= args.min_support
        ncj, Aj = nc_te[j], A_te[j]
        for m, q in enumerate(qs):
            fin = np.isfinite(q)
            qf = np.where(fin, q, -np.inf)
            hc = ncj <= qf[ty]
            hI = hc | ~fin[ty]
            covI[b, m], covR[b, m] = hI.mean(), hc.mean()
            size[b, m] = (Aj <= qf[None, :]).sum(axis=1).mean() + (~fin).sum()
            cI = np.bincount(ty, weights=hI, minlength=K) / np.maximum(sup, 1)
            gap[b, m] = 100 * np.abs(cI[big] - (1 - alpha)).mean()
    pc = lambda v: tuple(np.percentile(v, [2.5, 97.5]))   # noqa: E731
    out = {}
    for m, nm in enumerate(names):
        out[nm] = {"marginal_I_ci": pc(covI[:, m]),
                   "marginal_R_ci": pc(covR[:, m]),
                   "set_size_I_ci": pc(size[:, m]),
                   "covgap_pp_I_ci": pc(gap[:, m])}
        if 0 < m < 4:
            out[nm]["diff_I_vs_unweighted_ci"] = pc(covI[:, m] - covI[:, 0])
            out[nm]["diff_R_vs_unweighted_ci"] = pc(covR[:, m] - covR[:, 0])
        if m < 4:
            out[nm]["covgap_I_minus_mondrian_ci"] = pc(gap[:, m] - gap[:, 4])
    out["l1_bbse_ci"] = pc(l1)
    return out


def run_labelshift(df, args):
    print(f"\n{'=' * 80}\nPART 1: label-shift CP (Podkopaev & Ramdas 2021)\n"
          f"{'=' * 80}")
    all_rows, all_pc, all_pr, all_err, all_inv = [], [], [], [], []
    for ai, (key, col, a, b) in enumerate(AXES):
        src, tgt = df[df[col] == a], df[df[col] == b]
        print(f"\n--- {AXIS_LABEL[key]}: source {len(src):,}  target "
              f"{len(tgt):,}")
        rng = np.random.default_rng([args.seed, 1, ai])
        rows, pc, pr, err, inv, boot = labelshift_axis(key, src, tgt, args, rng,
                                                       ai)
        for r in rows:
            if r["cal_set"] == "full" and r["method"] in boot:
                for nm, (lo, hi) in boot[r["method"]].items():
                    stem = nm[:-3]                    # drop "_ci"
                    r[f"{stem}_ci_lo"], r[f"{stem}_ci_hi"] = lo, hi
        if "l1_bbse_ci" in boot:
            err["l1_bbse_ci_lo"], err["l1_bbse_ci_hi"] = boot["l1_bbse_ci"]
        err["bootstrap"] = args.bootstrap
        all_rows += rows
        all_pc += pc
        all_pr.append(pr)
        all_err.append(err)
        all_inv += inv
        unw = [r for r in rows if r["method"] == "marginal_unweighted"
               and r["cal_set"] == "full"][0]
        mon = [r for r in rows if r["method"] == "mondrian_unweighted"][0]
        print(f"  Mondrian headline worst class (Table-1 rule, ≥500 cal and "
              f"≥500 test, Koi_Fish excluded): {mon['t1_worst_class']} "
              f"{mon['t1_worst_cov_I']:.4f}")
        for r in rows:
            if r["cal_set"] != "full":
                continue
            print(f"  {r['method']:<22} (I) marg {r['marginal_I']:.4f} "
                  f"(Δ vs unweighted marginal CP "
                  f"{r['marginal_I'] - unw['marginal_I']:+.4f})  (R) "
                  f"{r['marginal_R']:.4f}  no-finite {100 * r['frac_no_finite']:.2f}%"
                  f"  set(I) {r['set_size_I']:.3f} = {r['set_size_cert']:.3f} "
                  f"cert + {r['set_size_uncert']:.0f} uncert  "
                  f"worst(I,≥30) {r['worst_dev_I']:+.3f} {r['worst_class_I']}  "
                  f">5pp(I) {r['n_below_5pp_I']}  CovGap(I) "
                  f"{r['covgap_pp_I']:.2f}pp  (R) {r['covgap_pp_R']:.2f}pp")
        print(f"  unregularised BBSE: L1 err {err['l1_bbse']:.4f} (no correction "
              f"{err['l1_no_correction']:.4f}, classify-count "
              f"{err['l1_classify_count']:.4f}); cond(C) {err['cond_C']:.3g}; "
              f"max TV P(yhat|y) src vs tgt {err['max_tv_P_yhat_given_y_500']:.3f}"
              f" ({err['argmax_tv_500']}; permutation p "
              f"{err['tv_perm_p_at_argmax']:.4f}, null 95th pct "
              f"{err['tv_null_q95_at_argmax']:.3f}); classes with p < 0.01: "
              f"{err['n_classes_500_tv_p_lt_0.01']} of {err['n_classes_500']}")
        for nm in ("marginal_unweighted", "marginal_ls_oracle",
                   "mondrian_unweighted"):
            print(f"  label-shift identity [{nm}]: oracle-weighted source "
                  f"coverage {err[f'lsid_src_weighted_cov_{nm}']:.4f} vs target "
                  f"coverage {err[f'lsid_tgt_cov_{nm}']:.4f} (target points "
                  f"used {100 * err[f'lsid_tgt_frac_used_{nm}']:.1f}%)")
        for r in inv:
            print(f"  Mondrian invariance [{r['weights']}, rtol {r['rtol']:g}]: "
                  f"max|Δq| {r['max_abs_dq']:.3g}, classes differing "
                  f"{r['n_classes_q_differs']}, NaN pattern differs "
                  f"{r['n_classes_nan_pattern_differs']}, w=0 fallback "
                  f"{r['n_classes_w_zero_fallback']}")

    summ = pd.DataFrame(all_rows)
    pcdf = pd.DataFrame(all_pc)
    summ.to_csv(out_path(args, "labelshift_summary.csv"), index=False)
    pcdf.to_csv(out_path(args, "labelshift_perclass.csv"), index=False)
    pd.concat(all_pr).to_csv(out_path(args, "bbse_priors.csv"), index=False)
    pd.DataFrame(all_err).to_csv(out_path(args, "bbse_error.csv"), index=False)
    pd.DataFrame(all_inv).to_csv(out_path(args, "mondrian_invariance.csv"),
                                 index=False)
    named = named_classes(summ, pcdf)
    named.to_csv(out_path(args, "labelshift_named.csv"), index=False)
    print("\n" + named.round(4).to_string(index=False))
    print(f"\nWrote {out_path(args, 'labelshift_summary.csv')}, "
          "labelshift_perclass, labelshift_named, bbse_priors, bbse_error, "
          "mondrian_invariance")


def named_classes(summ, pcdf):
    """Per-class coverage, every full-source method, for the headline worst
    class (Table-1 rule on unweighted Mondrian, found afresh) and the classes
    always reported (NAMED)."""
    out = []
    for key, *_ in AXES:
        mon = summ[(summ.axis == key) & (summ.method == "mondrian_unweighted")]
        worst = mon.t1_worst_class.iloc[0]
        roles = {worst: "headline worst (Table-1 rule, Mondrian)"}
        for c in NAMED[key]:
            roles.setdefault(c, "always reported")
        g = pcdf[(pcdf.axis == key) & pcdf["class"].isin(roles)]
        for _, r in g.iterrows():
            out.append({"axis": key, "class": r["class"],
                        "role": roles[r["class"]], "method": r.method,
                        "n_cal": r.n_cal, "n_test": r.n_test,
                        "finite_threshold": r.finite_threshold,
                        "threshold": r.threshold, "coverage_I": r.coverage_I,
                        "coverage_R": r.coverage_R})
    return pd.DataFrame(out)


# ======================================================= part 2: clustered

def clustered_cp(cal_nc, cal_y, alpha, u, M_fixed=None, nmin_rule="nonrare",
                 kmeans_seed=0):
    """
    Clustered conformal prediction, Ding et al. (NeurIPS 2023), Secs. 2.1-2.2 and 3.1,
    App. B.4, and the reference implementation (github.com/tiffanyding/
    class-conditional-conformal, utils/conformal_utils.py: cluster_conformal_prediction,
    get_rare_classes, get_clustering_parameters), both read against this code.

      1. Rare classes go to the NULL cluster. As in the paper (Sec. 2.2) and the
         reference code, "rare" is judged on the clustering split D1: a class with
         fewer than n_alpha = min{n : ceil((n+1)(1-alpha)) <= n} points in D1
         (9 at alpha = 0.1), including none, is null. (The count heuristic in
         step 2 uses counts over the whole calibration set.)
      2. Heuristic, nmin_rule="ding" (paper Sec. 3.1 and the reference code): with
         n_min = min over ALL classes of n_y (zero counts included),
         n~ = max(n_min, n_alpha), K' = #{y : n_y >= n~},
             gamma = K' / (75 + K'),   M = floor(gamma n~ / 2).
         nmin_rule="nonrare" is a variant: n_min = count of the rarest
         non-rare class (n_y >= n_alpha), K' = number of non-rare classes,
             n_clustering = floor(n_min K' / (75 + K')),
             M = floor(n_clustering / 2),   gamma = n_clustering / n_min.
         The two differ only when a class has fewer than n_alpha points.
         M_fixed overrides M (gamma = K'/(75+K'), the same fraction formula).
      3. Each calibration point goes to the clustering split D1 with
         probability gamma (u < gamma, u ~ U(0,1) supplied by the caller), the
         rest to D2.
      4. Embedding of class y: np.quantile of its D1 nonconformity scores at
         levels {0.5, 0.6, 0.7, 0.8, 0.9} U {1 - alpha}. A class with fewer than
         n_alpha D1 points (step 1) goes to the null cluster (counted as
         unembeddable if it had n_alpha points overall). As in the reference code,
         clustering is skipped (all classes null) unless there are more
         embeddable classes than M.
      5. k-means with M clusters (n_init = 10), sample_weight = sqrt(D1 class
         count).
      6. One conformal quantile per cluster from the D2 points whose label
         is in it; if unattainable, the cluster falls back to the null
         quantile. Null quantile = standard split-CP quantile over ALL of D2.
    Deviations from the reference, both in clustered CP's favour: (i) if M < 2
    there is nothing to cluster, and no data is held out (gamma_used = 0), i.e.
    standard split CP on all calibration data (the reference still holds out D1
    and calibrates on D2 only); (ii) a cluster whose quantile is unattainable
    on D2 takes the null quantile (the reference leaves it infinite).
    """
    counts = np.bincount(cal_y, minlength=K)
    na = n_alpha(alpha)
    nonrare = counts >= na
    Kp = int(nonrare.sum())
    info = {"n_alpha": na, "K_nonrare": Kp, "n_rare": int(K - Kp)}
    if Kp == 0:
        n_min, n_clust, M, gamma = 0, 0, 0, 0.0
    elif M_fixed is None:
        if nmin_rule == "nonrare":
            n_min = int(counts[nonrare].min())
            Kh = Kp
        elif nmin_rule == "ding":
            n_min = int(max(counts.min(), na))
            Kh = int((counts >= n_min).sum())
        else:
            raise ValueError(nmin_rule)
        n_clust = int(np.floor(n_min * Kh / (75 + Kh)))
        M = n_clust // 2
        gamma = n_clust / n_min if nmin_rule == "nonrare" else Kh / (75 + Kh)
    else:
        n_min, n_clust = int(counts[nonrare].min()), np.nan
        M = int(M_fixed)
        gamma = Kp / (75 + Kp)
    info.update({"n_min": n_min, "n_clustering": n_clust, "M_heuristic": M,
                 "gamma": gamma})

    cluster = np.full(K, -1)
    if M < 2 or Kp < 2:
        null_q = conformal_q(cal_nc, alpha)
        info.update({"M_used": 0, "gamma_used": 0.0, "n_null": K,
                     "n_nonrare_unembeddable": 0, "n_cal_D2": len(cal_y),
                     "n_clusters_fallback_null": 0})
        return np.full(K, null_q), cluster, info

    d1 = u < gamma
    c1 = np.bincount(cal_y[d1], minlength=K)
    emb = np.flatnonzero(c1 >= na)
    levels = sorted(set(EMBED_LEVELS + [round(1 - alpha, 10)]))
    nc1, y1 = cal_nc[d1], cal_y[d1]
    E = np.array([np.quantile(nc1[y1 == k], levels) for k in emb])
    M_used = M if len(emb) > M else 0
    if M_used >= 2:
        from sklearn.cluster import KMeans
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")     # duplicate embeddings
            km = KMeans(n_clusters=M_used, n_init=10,
                        random_state=kmeans_seed).fit(
                E, sample_weight=np.sqrt(c1[emb]))
        cluster[emb] = km.labels_
    d2 = ~d1
    nc2, y2 = cal_nc[d2], cal_y[d2]
    null_q = conformal_q(nc2, alpha)
    q = np.full(K, null_q)
    n_fb = 0
    for c in np.unique(cluster[cluster >= 0]):
        qc = conformal_q(nc2[cluster[y2] == c], alpha)
        if np.isnan(qc):
            qc, n_fb = null_q, n_fb + 1
        q[cluster == c] = qc
    info.update({"M_used": int(len(np.unique(cluster[cluster >= 0]))),
                 "gamma_used": gamma, "n_null": int((cluster < 0).sum()),
                 "n_nonrare_unembeddable": int(Kp - len(emb)),
                 "n_cal_D2": int(d2.sum()), "n_clusters_fallback_null": n_fb})
    return q, cluster, info


def methods_for(cal_s, cal_y, alpha, u, args):
    """
    Every calibration method in the budget comparison, on one cal set:
    name -> (thresholds, cluster per class or None, info). cluster = -1 marks
    a class calibrated only by the pooled (null-cluster / standard)
    threshold; standard CP is all -1, Mondrian None (every class its own).
    The (I)/(R)/(S) conventions are applied in evaluate_sets, so there is no
    separate infinite-threshold Mondrian method.
    """
    nc = true_nc(cal_s, cal_y)
    out = {}
    q_m, _ = mondrian_quantiles(cal_s, cal_y, K, alpha)
    out["mondrian"] = (q_m, None, {})
    q_std = marginal_q(nc, alpha)
    out["standard"] = (q_std, np.full(K, -1), {})
    # Mondrian with Ding et al.'s null-cluster fallback: a class too rare for
    # its own quantile (n_k < n_alpha, exactly the Mondrian NaN condition)
    # gets the standard threshold over all calibration data. This is
    # clustered CP with every non-rare class its own cluster (no D1 split is
    # needed, since singleton clusters require no embedding). A different
    # method, not a convention: it has no class without a finite threshold.
    out["mondrian_nullfb"] = (np.where(np.isnan(q_m), q_std, q_m),
                              np.where(np.isnan(q_m), -1, np.arange(K)), {})
    out["clustered"] = clustered_cp(nc, cal_y, alpha, u, None, "ding",
                                    args.seed)
    out["clustered_nonrare"] = clustered_cp(nc, cal_y, alpha, u, None,
                                            "nonrare", args.seed)
    for m in args.fixed_M:
        out[f"clustered_M{m}"] = clustered_cp(nc, cal_y, alpha, u, m,
                                              "nonrare", args.seed)
    return out


def run_clustered(df, args):
    print(f"\n{'=' * 80}\nPART 2: clustered CP (Ding et al. 2023) under target "
          f"label budgets\n{'=' * 80}")
    tc_ids = load_tc_order(args)
    alpha = args.alpha
    rows, pc_rows, chk_rows = [], [], []
    headline = {}
    for ai, (key, col, a, b) in enumerate(AXES):
        if key not in args.budget_axes:
            continue
        src, tgt = df[df[col] == a], df[df[col] == b]
        # The transfer_curve.py target frame must be the same rows in the same
        # order, or "identical test sets" is false.
        # (pandas isin hashes; np.isin on object strings sorts and is ~60 s)
        tc_tgt_ids = tc_ids[pd.Series(tc_ids).isin(
            set(tgt.gravityspy_id)).to_numpy()]
        same = (len(tc_tgt_ids) == len(tgt)
                and (tc_tgt_ids == tgt.gravityspy_id.to_numpy()).all())
        print(f"\n--- {AXIS_LABEL[key]}: source {len(src):,}  target "
              f"{len(tgt):,}  target row order identical to "
              f"transfer_curve.py: {same}")
        if not same:
            sys.exit("Row order differs from transfer_curve.py; test sets "
                     "would not be identical. Stopping.")
        src_s, src_y = arrays(src)
        tgt_ids = tgt.gravityspy_id.to_numpy()
        # headline worst class (Table-1 rule) of full-source Mondrian on the
        # full target, found afresh: the per-class budget table reports it
        q_full, nk_full = mondrian_quantiles(src_s, src_y, K, alpha)
        ts_full, ty_full = arrays(tgt)
        ev_full, *_ = evaluate_sets(ts_full, ty_full, q_full, alpha, nk_full,
                                    args.min_support)
        headline[key] = ev_full["t1_worst_class"]
        print(f"  headline worst class (full-source Mondrian, >=500 cal and "
              f">=500 test, Koi_Fish excluded): {headline[key]} "
              f"{ev_full['t1_worst_cov_I']:.4f}")
        for seed in range(args.seeds):
            # ---- transfer_curve.py, verbatim RNG consumption
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(tgt))
            half = len(tgt) // 2
            pool, test = tgt.iloc[perm[:half]], tgt.iloc[perm[half:]]
            assert not set(pool.gravityspy_id) & set(test.gravityspy_id)
            pool_s, pool_y = arrays(pool)
            test_s, test_y = arrays(test)
            test_hash = digest(tgt_ids[perm[half:]])
            pool_ids = tgt_ids[perm[:half]]
            takes = {}
            for n in TC_GRID:
                if n > len(pool):
                    continue
                takes[n] = (rng.choice(len(pool), size=n, replace=False) if n
                            else np.array([], dtype=int))
            # ---- evaluate: source only (n = 0), then target-only budgets
            cfgs = [("source_only", 0, src_s, src_y, "")]
            for n in args.budgets:
                if n not in takes:
                    print(f"  budget {n} exceeds the pool ({len(pool):,}); "
                          "skipped")
                    continue
                t = takes[n]
                cfgs.append(("target_only", n, pool_s[t], pool_y[t],
                             digest(pool_ids[t])))
            for regime, n, cs, cy, cal_hash in cfgs:
                # clustering split RNG: separate stream, never touches `rng`
                u = np.random.default_rng(
                    [args.seed, 2, ai, seed, n]).random(len(cy))
                n_cal_k = np.bincount(cy, minlength=K)
                for meth, (q, cluster, info) in methods_for(
                        cs, cy, alpha, u, args).items():
                    nm = (cluster < 0) if cluster is not None else \
                        np.zeros(K, bool)
                    ev, cI, cR, sup = evaluate_sets(test_s, test_y, q, alpha,
                                                    n_cal_k, args.min_support,
                                                    nm)
                    base = {"axis": key, "regime": regime, "n_target": n,
                            "seed": seed, "method": meth, "n_cal": len(cy),
                            "n_test": len(test_y), "test_hash": test_hash,
                            "cal_target_hash": cal_hash}
                    rows.append({**base, **ev, **info})
                    for k in range(K):
                        pc_rows.append({**base, "class": CLASSES_22[k],
                                        "n_cal_k": int(n_cal_k[k]),
                                        "n_test_k": int(sup[k]),
                                        "threshold": q[k],
                                        "finite_threshold":
                                            bool(np.isfinite(q[k])),
                                        "coverage_I": cI[k],
                                        "coverage_R": cR[k],
                                        "cluster": (int(cluster[k])
                                                    if cluster is not None
                                                    else np.nan)})
                    if meth == "mondrian":
                        # cross-check vs cp_shift.coverage + avg_set_size
                        _, mg, _, ex, mall = coverage(test_s, test_y, q, K)
                        ss = avg_set_size(test_s, q)
                        if not (np.isclose(mg, ev["marginal_S"],
                                           equal_nan=True)
                                and np.isclose(mall, ev["marginal_R"])
                                and ex == ev["n_no_finite_test"]
                                and np.isclose(0.0 if np.isnan(ss) else ss,
                                               ev["set_size_cert"])):
                            sys.exit("evaluate_sets disagrees with "
                                     "cp_shift.coverage. Stopping.")
            print(f"  seed {seed} done (pool {len(pool):,}, test {len(test):,}, "
                  f"test hash {test_hash})")
        chk_rows += replication_check(key, pd.DataFrame(
            [r for r in rows if r["axis"] == key]), args)

    res = pd.DataFrame(rows)
    res.to_csv(out_path(args, "budget_runs.csv"), index=False)
    pcdf = pd.DataFrame(pc_rows)
    pcdf.to_csv(out_path(args, "budget_perclass.csv"), index=False)
    named = budget_named(pcdf, headline)
    named.to_csv(out_path(args, "budget_named.csv"), index=False)
    chk = pd.DataFrame(chk_rows)
    chk.to_csv(out_path(args, "replication_check.csv"), index=False)

    agg = res.groupby(["axis", "regime", "n_target", "method"])[
        [m for m in BUDGET_METRICS if m in res.columns]].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg = agg.reset_index()
    # seeds in which clustering actually happened (M_used >= 2)
    nclu = (res.assign(clustered_seed=res.M_used.fillna(0) >= 2)
            .groupby(["axis", "regime", "n_target", "method"])
            .clustered_seed.sum().rename("n_seeds_M_used_ge2").reset_index())
    agg = agg.merge(nclu, on=["axis", "regime", "n_target", "method"])
    agg.to_csv(out_path(args, "budget_agg.csv"), index=False)

    crit = budget_criterion(res, args)
    crit.to_csv(out_path(args, "budget_criterion.csv"), index=False)

    show = ["axis", "regime", "n_target", "method", "marginal_I_mean",
            "marginal_R_mean", "frac_no_finite_mean", "worst_dev_I_mean",
            "n_below_5pp_I_mean", "covgap_pp_I_mean", "set_size_I_mean",
            "set_size_cert_mean", "M_used_mean"]
    with pd.option_context("display.width", 250):
        print("\n" + agg[show].round(4).to_string(index=False))
        print("\nBudget criterion:\n" + crit.to_string(index=False))
        if len(chk):
            print("\nReplication vs transfer_curve.py:\n"
                  + chk.to_string(index=False))
    print(f"\nWrote {out_path(args, 'budget_runs.csv')}, budget_agg, "
          "budget_perclass, budget_criterion, replication_check")
    return res, crit


def run_clustered_streams(df, args):
    """
    Repeat the clustered part for --streams auxiliary RNG streams (--seed,
    --seed + 1, ...). The pool/test splits and the n-point target draws are
    identical in every stream (they use seeds 0..--seeds-1); only the
    clustering split and the k-means initialisation change. Each stream's
    files are results/rev_<TAG>_s<stream>_*; the per-stream smallest budgets
    and the count of runs in which clustering happened are collected in
    results/rev_<TAG>_nC_streams.csv and rev_<TAG>_M_used_streams.csv.
    """
    base_tag, base_seed = args.out_tag, args.seed
    crits, mus = [], []
    for s in range(args.streams):
        a = copy.copy(args)
        a.seed, a.out_tag = base_seed + s, f"{base_tag}_s{s}"
        res, crit = run_clustered(df, a)
        crits.append(crit.assign(stream=a.seed))
        t = res[res.regime == "target_only"].assign(
            clustered_run=lambda d: d.M_used.fillna(0) >= 2)
        mus.append(t.groupby(["method", "axis", "n_target"]).agg(
            n_runs=("seed", "size"),
            n_runs_M_used_ge2=("clustered_run", "sum"),
            M_used_max=("M_used", "max")).reset_index().assign(stream=a.seed))
    keep = ["stream", "axis", "method", "nA", "nC", "nC_stable", "nB_I",
            "nB_R", "max_n_tested"]
    nc = pd.concat(crits, ignore_index=True)[keep]
    p = os.path.join(args.results, f"rev_{base_tag}_nC_streams.csv")
    nc.to_csv(p, index=False)
    mu = pd.concat(mus, ignore_index=True)
    p2 = os.path.join(args.results, f"rev_{base_tag}_M_used_streams.csv")
    mu.to_csv(p2, index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print("\nSmallest budget with CovGap (I) <= 5 pp (nC), per stream:\n"
              + nc[nc.method.isin(["clustered_M8", "mondrian",
                                   "mondrian_nullfb"])]
              .pivot_table(index=["axis", "method"], columns="stream",
                           values="nC", dropna=False).to_string())
        print("\nRuns with clustering (M_used >= 2), per stream and method:\n"
              + mu.groupby(["method", "stream"]).n_runs_M_used_ge2.sum()
              .unstack().to_string())
    print(f"Wrote {p}, {p2}")


def budget_named(pcdf, headline):
    """Seed-mean per-class coverage in the budget runs for the headline worst
    class of each axis and the classes always reported (NAMED). A class with
    no finite threshold in a seed counts as covered under (I) and as missed
    under (R) in that seed."""
    out = []
    for key, cls in headline.items():
        roles = {cls: "headline worst (Table-1 rule, full-source Mondrian)"}
        for c in NAMED[key]:
            roles.setdefault(c, "always reported")
        g = pcdf[(pcdf.axis == key) & pcdf["class"].isin(roles)]
        a = (g.groupby(["axis", "regime", "n_target", "method", "class"])
             .agg(coverage_I_mean=("coverage_I", "mean"),
                  coverage_I_sd=("coverage_I", "std"),
                  coverage_R_mean=("coverage_R", "mean"),
                  frac_seeds_finite=("finite_threshold", "mean"),
                  n_cal_k_mean=("n_cal_k", "mean"),
                  n_test_k_mean=("n_test_k", "mean"),
                  n_seeds=("seed", "nunique")).reset_index())
        a["role"] = a["class"].map(roles)
        out.append(a)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


BUDGET_METRICS = [
    "marginal_I", "marginal_R", "marginal_S", "frac_no_finite",
    "n_classes_no_finite", "worst_dev_I", "worst_dev_I_xkoi", "n_below_5pp_I",
    "covgap_pp_I", "n_classes_eval_I", "worst_dev_R", "n_below_5pp_R",
    "covgap_pp_R", "worst_dev_S", "n_below_5pp_S", "covgap_pp_S",
    "n_classes_eval_S", "set_size_I", "set_size_cert", "set_size_uncert",
    "frac_empty_I", "frac_test_null", "n_classes_null", "M_used",
    "M_heuristic", "gamma_used", "n_null", "n_min"]


# (transfer_curve.py column, this script's column) pairs that must agree.
# transfer_curve's `set_size` is NaN when no class has a finite threshold;
# set_size_cert is 0 there, so NaN is read as 0.
REPL_COLS = [("marginal", "marginal_S"), ("marginal_all", "marginal_R"),
             ("marginal_inf", "marginal_I"), ("worst_dev", "worst_dev_S"),
             ("n_below_5pp", "n_below_5pp_S"), ("worst_dev_all", "worst_dev_R"),
             ("n_below_5pp_all", "n_below_5pp_R"),
             ("worst_dev_inf", "worst_dev_I"),
             ("n_below_5pp_inf", "n_below_5pp_I"),
             ("unservable_frac", "frac_no_finite"),
             ("set_size", "set_size_cert"), ("set_size_inf", "set_size_I")]


def replication_check(key, res, args):
    """
    Target-only Mondrian here vs target_only in transfer_curve.py's CSV
    (<results>/<--tc-prefix><tag>.csv), and source-only Mondrian vs augmented
    at n = 0: every metric in REPL_COLS to 1e-9, and the test-set and
    calibration-draw digests exactly. Stops on any mismatch, and when the
    file is absent unless --allow-no-tc is given.
    """
    fname = f"{args.tc_prefix}{TC_TAG[key]}.csv"
    path = os.path.join(args.results, fname)
    if not os.path.exists(path):
        if args.allow_no_tc:
            print(f"  {path} absent; replication check SKIPPED (--allow-no-tc)")
            return []
        sys.exit(f"{path} absent. Run transfer_curve.py --truth agree with "
                 f"--prefix {args.tc_prefix} on the same --data first, or pass "
                 "--allow-no-tc. Stopping.")
    tc = pd.read_csv(path, keep_default_na=True,
                     dtype={"test_hash": str, "cal_target_hash": str})
    mine = res[res.method == "mondrian"]
    out, n_missing = [], 0
    for _, r in mine.iterrows():
        strat = "augmented" if r.regime == "source_only" else "target_only"
        t = tc[(tc.strategy == strat) & (tc.n_target == r.n_target)
               & (tc.seed == r.seed)]
        if len(t) != 1:
            n_missing += 1
            continue
        t = t.iloc[0]
        row = {"axis": key, "regime": r.regime, "n_target": r.n_target,
               "seed": r.seed}
        for ct, cm in REPL_COLS:
            a, b = t[ct], r[cm]
            if ct == "set_size" and pd.isna(a):
                a = 0.0
            row[f"d_{cm}"] = (0.0 if (pd.isna(a) and pd.isna(b))
                              else abs(float(a) - float(b)))
        th = "" if pd.isna(t.cal_target_hash) else str(t.cal_target_hash)
        row["test_hash_equal"] = str(t.test_hash) == r.test_hash
        row["cal_hash_equal"] = th == r.cal_target_hash
        out.append(row)
    if not out:
        sys.exit(f"{path}: no (strategy, n, seed) row matched. Stopping.")
    o = pd.DataFrame(out)
    dcols = [c for c in o.columns if c.startswith("d_")]
    mx = o[dcols].max()
    ok_hash = bool(o.test_hash_equal.all() and o.cal_hash_equal.all())
    print(f"  replication vs {fname} ({len(o)} rows, {n_missing} of mine not "
          f"in the file): max abs diff {mx.max():.2g}; digests equal: {ok_hash}")
    if mx.max() > 1e-9 or not ok_hash:
        print(o[(o[dcols].max(axis=1) > 1e-9) | ~o.test_hash_equal
                | ~o.cal_hash_equal].to_string(index=False))
        sys.exit("Mondrian here disagrees with transfer_curve.py, or the test "
                 "sets / target draws differ. Stopping.")
    return [{"axis": key, "file": fname, "n_rows_compared": len(o),
             "n_rows_not_in_file": n_missing,
             "all_digests_equal": ok_hash, "max_abs_diff_any": float(mx.max()),
             **mx.to_dict()}]


def budget_criterion(res, args):
    """
    Smallest target budget n meeting each criterion, per axis and method, on
    seed means (and, for A, in every seed). Every criterion requires
    frac_no_finite (test points whose true class has no finite threshold) to
    be at most 1%, so convention (I) cannot pass by putting a label in every
    set. Per-class quantities are under (I), classes with >= 30 test points.
      A        worst class within 5 pp (worst_dev_I >= -0.05)
      A_xkoi   the same with Koi_Fish left out
      C        CovGap(I) <= 5 pp
      B_I      marginal_I >= 1 - alpha
      B_R      marginal_R >= 1 - alpha (refusal counted as a miss)
      B_S      marginal_S >= 1 - alpha: served-only, the earlier n*
               definition. Reference only, never a comparison.
    "Smallest n" is the smallest tested n that meets the criterion; the
    column `*_stable` is the smallest n from which it holds at every larger
    tested n.
    """
    t = res[res.regime == "target_only"]
    lim = 0.01
    rows = []
    for (axis, meth), g in t.groupby(["axis", "method"]):
        m = g.groupby("n_target").agg(
            nofin=("frac_no_finite", "mean"), worst=("worst_dev_I", "mean"),
            worst_xk=("worst_dev_I_xkoi", "mean"),
            gap=("covgap_pp_I", "mean"), mI=("marginal_I", "mean"),
            mR=("marginal_R", "mean"), mS=("marginal_S", "mean"))
        crits = {"A": (m.nofin <= lim) & (m.worst >= -0.05),
                 "A_xkoi": (m.nofin <= lim) & (m.worst_xk >= -0.05),
                 "C": (m.nofin <= lim) & (m.gap <= 5.0),
                 "B_I": (m.nofin <= lim) & (m.mI >= 1 - args.alpha),
                 "B_R": (m.nofin <= lim) & (m.mR >= 1 - args.alpha),
                 "B_S": (m.nofin <= lim) & (m.mS >= 1 - args.alpha)}
        A_all = g.assign(ok=(g.frac_no_finite <= lim)
                         & (g.worst_dev_I >= -0.05)).groupby("n_target").ok.all()
        row = {"axis": axis, "method": meth}
        for c, ok in crits.items():
            ns = ok.index[ok.to_numpy()]
            row[f"n{c}"] = int(ns.min()) if len(ns) else np.nan
            okv = ok.to_numpy()
            stable = [int(n) for i, n in enumerate(ok.index) if okv[i:].all()]
            row[f"n{c}_stable"] = min(stable) if stable else np.nan
        row["nA_all_seeds"] = (int(A_all.index[A_all.to_numpy()].min())
                               if A_all.any() else np.nan)
        row["max_n_tested"] = int(m.index.max())
        rows.append(row)
    return pd.DataFrame(rows)


# ============================================ part 3: exchangeable sanity

def run_sanity(df, args):
    """
    Does this clustered-CP implementation reproduce Ding et al.'s qualitative
    result in the setting it was designed for? Exchangeable data (pooled
    random 50/50 split of the agreement subset, no shift) and a BALANCED
    calibration set of n_avg points per class (all available if fewer), test
    on the other half. Ding et al. report that clustered CP sits between
    standard CP (small sets, poor class-conditional coverage) and classwise
    CP (good coverage, huge sets at small n) in the low-data regime.
    """
    print(f"\n{'=' * 80}\nPART 3: exchangeable sanity check of clustered CP\n"
          f"{'=' * 80}")
    alpha = args.alpha
    y_all = df.truth.map(IDX).to_numpy(int)
    s_all = df[CLASSES_22].to_numpy(float)
    rows = []
    for seed in range(args.seeds):
        rng = np.random.default_rng([args.seed, 3, seed])
        perm = rng.permutation(len(df))
        half = len(df) // 2
        cal_i, te_i = perm[:half], perm[half:]
        test_s, test_y = s_all[te_i], y_all[te_i]
        for n_avg in args.sanity_navg:
            take = np.concatenate([
                rng.choice(cal_i[y_all[cal_i] == k],
                           size=min(n_avg, int((y_all[cal_i] == k).sum())),
                           replace=False) for k in range(K)])
            cs, cy = s_all[take], y_all[take]
            u = np.random.default_rng([args.seed, 4, seed, n_avg]).random(len(cy))
            n_cal_k = np.bincount(cy, minlength=K)
            for meth, (q, cluster, info) in methods_for(cs, cy, alpha, u,
                                                        args).items():
                nm = (cluster < 0) if cluster is not None else \
                    np.zeros(K, bool)
                ev, _, _, _ = evaluate_sets(test_s, test_y, q, alpha, n_cal_k,
                                            args.min_support, nm)
                rows.append({"n_avg": n_avg, "seed": seed, "method": meth,
                             "n_cal": len(cy), **ev, **info})
        print(f"  seed {seed} done (cal pool {len(cal_i):,}, test {len(te_i):,})")
    res = pd.DataFrame(rows)
    res.to_csv(out_path(args, "sanity_exchangeable.csv"), index=False)
    cols = ["marginal_I", "marginal_R", "frac_no_finite", "worst_dev_I",
            "n_below_5pp_I", "covgap_pp_I", "set_size_I", "set_size_cert",
            "set_size_uncert", "M_used"]
    agg = res.groupby(["n_avg", "method"])[cols].mean().reset_index()
    agg.to_csv(out_path(args, "sanity_exchangeable_agg.csv"), index=False)
    with pd.option_context("display.width", 250):
        print(agg.round(4).to_string(index=False))
    print(f"\nWrote {out_path(args, 'sanity_exchangeable.csv')}, "
          "sanity_exchangeable_agg")


# ================================================================ figures

# dataviz reference palette, categorical slots 1-5 in fixed order; each
# series also carries its own marker or line style, so hue is never the only
# identity cue.
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]


def make_figures(args):
    """Two figures from this tag's CSVs; every quantity under convention (I)
    unless the legend says otherwise."""
    os.makedirs(args.figs, exist_ok=True)
    agg = pd.read_csv(out_path(args, "budget_agg.csv"))
    meths = [("mondrian", "target-only Mondrian", PAL[0], "o", "-", True),
             ("mondrian_nullfb", "Mondrian + null-cluster fallback", PAL[1],
              "P", "-", True),
             ("standard", "standard (marginal) split CP", PAL[2], "^", "-",
              True),
             ("clustered", "clustered CP, Ding et al. cluster-count rule", PAL[3], "v",
              "--", False),
             ("clustered_M8", "clustered CP, forced M = 8", PAL[4], "D", "-",
              True)]
    panels = [("marginal_I", "marginal coverage (I)"),
              ("worst_dev_I", "worst-class deviation (I)\n(classes ≥ 30 test)"),
              ("covgap_pp_I", "CovGap (I), pp\n(classes ≥ 30 test)"),
              ("frac_no_finite", "fraction of test points whose\nclass has "
               "no finite threshold"),
              ("set_size_I", "mean set size (I), log\n(certified + uncertified)")]
    axes_keys = [k for k, *_ in AXES if k in agg.axis.unique()]
    fig, axs = plt.subplots(len(axes_keys), len(panels),
                            figsize=(3.0 * len(panels), 2.5 * len(axes_keys)),
                            squeeze=False)
    for i, ak in enumerate(axes_keys):
        for j, (met, ylab) in enumerate(panels):
            ax = axs[i, j]
            for mk, lab, colr, mkr, ls, filled in meths:
                g = agg[(agg.axis == ak) & (agg.method == mk)
                        & (agg.regime == "target_only")].sort_values("n_target")
                if g.empty:
                    continue
                ax.plot(g.n_target, g[f"{met}_mean"], ls, color=colr,
                        marker=mkr, ms=5 if filled else 7, lw=1.6,
                        mfc=colr if filled else "none", label=lab)
                if met == "set_size_I" and mk == "mondrian":
                    ax.plot(g.n_target, g["set_size_cert_mean"], ":",
                            color=colr, marker=mkr, ms=4, mfc="none", lw=1.2,
                            label="target-only Mondrian, certified labels only")
            if met == "marginal_I":
                ax.axhline(1 - args.alpha, color="#52514e", lw=0.8)
            if met == "worst_dev_I":
                ax.axhline(0, color="#52514e", lw=0.8)
                ax.axhline(-0.05, color="#52514e", lw=0.8, ls="--")
            if met == "frac_no_finite":
                ax.axhline(0.01, color="#52514e", lw=0.8, ls="--")
            if met == "set_size_I":
                ax.set_yscale("log")
            ax.set_xscale("log")
            ax.grid(alpha=0.25, lw=0.5)
            ax.tick_params(labelsize=7)
            if i == 0:
                ax.set_title(ylab, fontsize=8.5)
            if j == 0:
                ax.set_ylabel(AXIS_LABEL[ak], fontsize=9)
            if i == len(axes_keys) - 1:
                ax.set_xlabel("target labels n", fontsize=8)
    h, lab = axs[0, -1].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=7.5,
               frameon=False)
    fig.suptitle(f"Target-only calibration under a label budget (α = "
                 f"{args.alpha}, {args.seeds} seeds, seed means; (I): a class "
                 "with no finite threshold is in every set)", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    for ext in ("png", "pdf"):
        p = os.path.join(args.figs, f"{args.out_tag}_budget_curves.{ext}")
        fig.savefig(p, dpi=170)
        print(f"Wrote {p}")
    plt.close(fig)

    # label-shift: marginal coverage and CovGap of marginal CP, unweighted vs
    # label-shift weighted, against Mondrian (any weights), all under (I);
    # Mondrian under (R) is drawn as a hollow marker on its bar.
    path = out_path(args, "labelshift_summary.csv")
    if not os.path.exists(path):
        return
    ls = pd.read_csv(path)
    ls = ls[ls.cal_set == "full"]
    ms = [("mondrian_unweighted", "Mondrian (identical under any label-shift "
           "weights)", PAL[0]),
          ("marginal_unweighted", "marginal CP, unweighted", PAL[1]),
          ("marginal_ls_cc", "marginal CP, label-shift (classify-and-count)",
           PAL[2]),
          ("marginal_ls_oracle", "marginal CP, label-shift (oracle prior)",
           PAL[3]),
          ("marginal_ls_bbse", "marginal CP, label-shift (unregularised BBSE)",
           PAL[4])]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    order = [a for a, *_ in AXES]
    xs = np.arange(len(AXES))
    wdt = 0.16
    for m, (mk, lab, colr) in enumerate(ms):
        g = ls[ls.method == mk].set_index("axis").reindex(order)
        x = xs + (m - 2) * wdt
        for ax, col in ((axs[0], "marginal_I"), (axs[1], "covgap_pp_I")):
            ax.bar(x, g[col], wdt * 0.88, color=colr, label=lab)
            lo, hi = f"{col}_ci_lo", f"{col}_ci_hi"
            if lo in g and g[lo].notna().any():
                # percentile interval drawn as is (it need not contain the
                # point estimate, so no yerr arithmetic)
                ax.vlines(x, g[lo], g[hi], color="#0b0b0b", lw=0.8)
        if mk == "mondrian_unweighted":
            axs[0].plot(x, g.marginal_R, "o", mfc="none", mec="#0b0b0b",
                        ms=6, label="Mondrian, refusal counted as a miss (R)")
    axs[0].axhline(1 - args.alpha, color="#52514e", lw=0.8)
    lo_y = min(0.6, float(np.nanmin(ls.marginal_R)) - 0.02)
    axs[0].set_ylim(lo_y, 1.0)
    axs[0].set_ylabel("marginal coverage (I), all target points", fontsize=8)
    axs[1].set_ylabel("CovGap (I), pp, classes ≥ 30 test", fontsize=8)
    for ax in axs:
        ax.set_xticks(xs)
        ax.set_xticklabels([AXIS_LABEL[a] for a in order], fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", alpha=0.25, lw=0.5)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3,
               fontsize=7, frameon=False)
    fig.suptitle(f"Label-shift reweighting (Podkopaev & Ramdas 2021), α = "
                 f"{args.alpha}, calibrate on all source, test on all target; "
                 "95% bootstrap CIs", fontsize=9)
    fig.tight_layout(rect=(0, 0.13, 1, 0.94))
    for ext in ("png", "pdf"):
        p = os.path.join(args.figs, f"{args.out_tag}_labelshift.{ext}")
        fig.savefig(p, dpi=170)
        print(f"Wrote {p}")
    plt.close(fig)


# =================================================================== main

def main():
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", default="all",
                    choices=["labelshift", "clustered", "sanity", "figures",
                             "all"])
    ap.add_argument("--data", default="data/analysis_clean.pkl")
    ap.add_argument("--ds-labels", default="data/ds_labels.pkl")
    ap.add_argument("--results", default="results")
    ap.add_argument("--figs", default="figs_rev")
    ap.add_argument("--min-votes", type=int, default=5)
    ap.add_argument("--min-frac", type=float, default=0.8)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--min-support", type=int, default=30,
                    help="test support for worst class / CovGap")
    ap.add_argument("--seed", type=int, default=0,
                    help="seeds the auxiliary RNG streams (bootstrap, BBSE "
                         "half split, clustering split, k-means). The "
                         "transfer-curve pool/test split uses seeds "
                         "0..--seeds-1 exactly as transfer_curve.py does.")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--streams", type=int, default=1,
                    help="--part clustered only: number of auxiliary RNG "
                         "streams (--seed, --seed+1, ...) to run")
    ap.add_argument("--budgets", default="100,200,400,800,1600,3200,6400,12800",
                    help="target-label budgets; 6400 and 12800 extend the "
                         "requested grid (both are transfer_curve.py GRID "
                         "points, so the RNG draws stay aligned)")
    ap.add_argument("--budget-axes", default="h1_to_l1,l1_to_h1,o1_to_o2")
    ap.add_argument("--fixed-M", default="2,4,8",
                    help="fixed cluster counts run alongside the heuristic")
    ap.add_argument("--bootstrap", type=int, default=200,
                    help="label-shift bootstrap replicates (source and target "
                         "both resampled); 0 disables")
    ap.add_argument("--sanity-navg", default="10,20,30,50,100",
                    help="per-class calibration sizes for --part sanity")
    ap.add_argument("--rtol", type=float, default=1e-12,
                    help="relative tolerance in weighted_threshold")
    ap.add_argument("--tv-perm", type=int, default=1000,
                    help="permutations for the P(yhat|y) TV null")
    ap.add_argument("--expect-rows", type=int, default=None,
                    help="stop unless the agreement subset has this many rows "
                         "(default: looked up from the --data file name at "
                         "--min-votes 5 --min-frac 0.8)")
    ap.add_argument("--out-tag", default="C8",
                    help="outputs are results/rev_<TAG>_*.csv and "
                         "<figs>/<TAG>_*; E4a (earlier outputs) is refused")
    ap.add_argument("--tc-prefix", default="rev_C8_tc_",
                    help="transfer_curve.py --prefix of the CSVs the budget "
                         "replication check compares against")
    ap.add_argument("--allow-no-tc", action="store_true",
                    help="skip (rather than stop on) a missing transfer_curve "
                         "CSV")
    args = ap.parse_args()
    if args.out_tag == "E4a":
        sys.exit("--out-tag E4a would overwrite earlier output files. Stopping.")
    args.budgets = [int(x) for x in args.budgets.split(",") if x]
    args.budget_axes = [x for x in args.budget_axes.split(",") if x]
    args.fixed_M = [int(x) for x in args.fixed_M.split(",") if x]
    args.sanity_navg = [int(x) for x in args.sanity_navg.split(",") if x]
    bad = [a for a in args.budget_axes if a not in dict((k, 1) for k, *_ in AXES)]
    if bad:
        sys.exit(f"unknown --budget-axes {bad}")

    print(f"seed = {args.seed}   alpha = {args.alpha}   part = {args.part}")
    os.makedirs(args.results, exist_ok=True)
    if args.part in ("labelshift", "clustered", "sanity", "all"):
        df = load_agree(args)
    if args.part in ("labelshift", "all"):
        run_labelshift(df, args)
    if args.part in ("clustered", "all"):
        if args.streams <= 1:
            run_clustered(df, args)
        else:
            run_clustered_streams(df, args)
    if args.part in ("sanity", "all"):
        run_sanity(df, args)
    if args.part in ("figures", "all"):
        make_figures(args)


if __name__ == "__main__":
    main()
