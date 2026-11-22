"""
Does weighted conformal prediction repair the detector shift?

Tibshirani, Barber, Candes & Ramdas (2019) show that under covariate shift --
P_target(x) != P_source(x) with P(y|x) unchanged -- split conformal regains
validity if calibration scores are reweighted by the likelihood ratio
w(x) = dP_target(x)/dP_source(x). This is the principled method that ought to
fix what Figure 1 shows, so the paper has to test it.

Four estimators, all Mondrian (one threshold per true class):

  unweighted   calibrate on source, no weights. The broken baseline.
  weighted     calibrate on source, weights from a source-vs-target domain
               classifier. Uses NO target labels, so this is the deployable
               version. --features selects what the density-ratio estimator
               sees: the 22 log-scores (default), the physical trigger
               metadata, or both; --clf selects logistic vs boosted trees.
  weighted_cc  as above but the domain classifier is fitted WITHIN each class,
               which is the ratio weighted Mondrian CP actually requires. It
               needs target labels, so it is not deployable -- it is the
               ceiling on what better weight estimation could buy.
  oracle       calibrate on a held-out half of the target itself. The ceiling
               full stop, and what the transfer curve converges to.

Weighted quantile (Tibshirani et al. eq. 3): with calibration scores s_i,
weights w_i, and a test point of weight w_test, the threshold is the smallest
s_(j) with cumsum_j >= (1-alpha) * (sum_i w_i + w_test). If no such j exists
the set is everything -- infinite threshold, trivially covered. Note the
threshold depends on the test point, so it is computed per point rather than
once per class.

Usage:
    python weighted_cp.py --min-votes 5 --min-frac 0.8

Revision additions (ML4PS reviews XpHa, Hrqi)
---------------------------------------------
All opt-in. With none of the flags below, the script, its output files and
every function other scripts import behave exactly as before.

  --truth {vol,agree}   vol (default) is the volunteer plurality with the vote
                        filters and no Dawid-Skene join: the label set behind
                        every weighted-CP number in the submitted paper.
                        agree is the agreement subset of cp_shift.py --truth
                        agree, loaded by the same filter sequence, so its
                        unweighted rows reproduce Table 1.
  --axis {ifo,run}      which column defines source/target, mirroring
                        transfer_curve.py: --axis run --source O3a --target O3b.
  --unattainable {refuse,include,both}
                        ONE rule for a threshold that cannot be attained,
                        applied identically to all four methods:
                          refuse   the class is left out of that point's set,
                                   and the point is a miss if it is the class
                                   the point really belongs to.
                          include  the threshold is +inf, so the class is in
                                   that point's set (trivially covered).
                        'both' evaluates the same fitted weights under each.
                        If the flag is not given, the old per-method
                        behaviour is kept, and it does not follow one rule
                        (line numbers are for weighted_cp.py at commit
                        1d97cc9 and cp_shift.py as committed):
                          unweighted, oracle_target: REFUSE. q[k] stays NaN
                            (cp_shift.py:108-112); coverage() skips the class
                            (cp_shift.py:135-136); `marginal` drops those
                            points (cp_shift.py:150-151), `marginal_all`
                            counts them as misses (cp_shift.py:152);
                            avg_set_size never puts the class in a set
                            (cp_shift.py:158-161). Called at
                            weighted_cp.py:467-476 and 534-549.
                          weighted_labelfree, weighted_classcond: INCLUDE.
                            q = +inf (weighted_cp.py:273-276), so the point
                            counts as covered (278-280) and the class is in
                            the set (weighted_avg_set_size, 306-309). EXCEPT
                            that a class with zero calibration points is
                            skipped (264-265, 298-300), which makes it a miss
                            that is never in any set: REFUSE for that case
                            only. `marginal` is the mean over all points (283)
                            and `marginal_all` is copied from it (459).
                        With the flag set, every method's rows carry
                        marginal_all (the convention's mean over all points),
                        marginal_served (unservable points excluded; the same
                        under both rules), the unservable fraction, and the
                        mean set size under that rule. All four methods are
                        scored on two test sets: 'full' (the whole target
                        for the three source-calibrated methods, comparable
                        with Table 1) and 'half' (all four methods on the
                        oracle's held-out half, so they share the same test
                        points). The oracle is also swept over a fine alpha
                        grid, and for each method the oracle alpha whose
                        realised marginal matches that method's is reported
                        with the set-size ratio.

    python3 weighted_cp.py --truth agree --axis run --source O1 --target O2 \\
        --features scores --clf gbm --unattainable both \\
        --out-prefix rev_E3a_run --tag o1o2_scores_gbm

Clean-sample round (C5a; additive, only on the --unattainable path)
------------------------------------------------------------------
  --expect-rows N       stop unless the filtered sample has N rows (150661
                        for --truth agree --data data/analysis_clean.pkl).
  --headline-min-n 500  the headline worst-class set: classes with >= 500
                        source and >= 500 target points, --artifact-classes
                        (Koi_Fish) excluded; *_headline columns.
  New columns: avg_set_size_certified / avg_set_size_uncertified (labels
  with a finite threshold / labels present only through an infinite one; they
  sum to avg_set_size), frac_target_unattainable_every_class_closed_form
  (w(x) > alpha/(1-alpha) * max_k W_k, cross-checked against the threshold
  matrix), match_valid and set_size_ratio_matched_valid (NaN unless the
  same-rule oracle match is within MATCH_TOL = 0.005), and data /
  exclude_phys / phys_cols for provenance. In the convention names of the
  revised paper: include = (I), refuse = (R), marginal_served = (S).

    python3 weighted_cp.py --data data/analysis_clean.pkl --truth agree \\
        --expect-rows 150661 --axis ifo --source H1 --target L1 \\
        --features both --clf gbm --exclude-phys q_value --unattainable both \\
        --seed 0 --out-prefix rev_C5a_run --tag h1l1_both_gbm_s0
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from cp_shift import (CLASSES_22, MEASURES, mondrian_quantiles, coverage,
                      avg_set_size)

# Physical trigger metadata, carried through by build_dataset.py. These describe
# the glitch itself rather than the classifier's opinion of it, so they are a
# plausibly much stronger basis for a source-vs-target density ratio than the
# score vector. All seven are positive-definite quantities in principle; that is
# CHECKED at runtime rather than assumed (see build_physical_block).
PHYS = ["snr", "peak_frequency", "duration", "bandwidth", "central_freq",
        "q_value", "amplitude"]

# `channel` and `event_time` are deliberately NOT candidates for the design
# matrix. `event_time` is a GPS timestamp that separates observing runs exactly
# and would leak in the temporal experiments. `channel` is checked at runtime
# (report_excluded_metadata) because if it carried the interferometer prefix it
# would identify the detector exactly -- a perfect domain classifier gives
# degenerate infinite weights and answers nothing.
EXCLUDED_META = ["channel", "event_time"]


def features(scores):
    """Log-scores are the natural scale for a softmax vector."""
    return np.log(np.clip(scores, 1e-12, None))


def report_excluded_metadata(src, tgt, source, target):
    """Print the evidence for excluding `channel` and `event_time`."""
    print("\nExcluded metadata (never entered the design matrix):")
    for name, d in ((source, src), (target, tgt)):
        if "channel" in d.columns:
            vals = sorted(d["channel"].dropna().unique().tolist())
            print(f"  channel   {name}: {len(vals)} distinct -> {vals[:5]}")
        else:
            print(f"  channel   {name}: COLUMN ABSENT")
    for name, d in ((source, src), (target, tgt)):
        if "event_time" in d.columns:
            t = d["event_time"].to_numpy(float)
            print(f"  event_time {name}: [{t.min():.0f}, {t.max():.0f}]")
        else:
            print(f"  event_time {name}: COLUMN ABSENT")


def build_physical_block(src, tgt, cols):
    """
    Design block from the physical metadata.

    Every column is inspected for NaN and non-positive entries and the counts
    are printed. Strictly positive columns get log(); a column with any bad
    entry gets log1p(clip(x, 0, inf)) with NaN mapped to 0, PLUS a separate
    binary is-bad indicator column, so no row is dropped and the handling is
    visible in the feature names. The block is standardised with a scaler fit
    on the POOLED source+target rows, matching how the domain classifier is
    cross-fitted over the pooled set.
    """
    missing = [c for c in cols if c not in src.columns or c not in tgt.columns]
    if missing:
        sys.exit(f"physical columns absent from the analysis table: {missing}. "
                 "Re-run build_dataset.py. Stopping.")

    blocks, names = [], []
    print("\nPhysical feature block:")
    for c in cols:
        v = np.concatenate([src[c].to_numpy(float), tgt[c].to_numpy(float)])
        nan = int(np.isnan(v).sum())
        nonpos = int(np.sum(v[~np.isnan(v)] <= 0))
        if nan == 0 and nonpos == 0:
            blocks.append(np.log(v))
            names.append(f"log_{c}")
            how = "log"
        else:
            u = np.where(np.isnan(v), 0.0, np.clip(v, 0.0, None))
            blocks.append(np.log1p(u))
            names.append(f"log1p_{c}")
            bad = (np.isnan(v) | (v <= 0)).astype(float)
            blocks.append(bad)
            names.append(f"isbad_{c}")
            how = "log1p(clip)+isbad indicator"
        print(f"  {c:16s} nan={nan:>7,}  nonpositive={nonpos:>7,}  -> {how}")

    X = np.column_stack(blocks)
    mu, sd = X.mean(axis=0), X.std(axis=0)
    flat = sd < 1e-12
    if flat.any():
        print("  constant columns (left unscaled, zero information): "
              f"{[names[i] for i in np.flatnonzero(flat)]}")
        sd = np.where(flat, 1.0, sd)
    X = (X - mu) / sd
    n = len(src)
    return X[:n], X[n:], names


def build_design(src, tgt, which, phys_cols):
    """Assemble (X_source, X_target, feature_names) for the requested set."""
    bs, bt, names = [], [], []
    if which in ("scores", "both"):
        bs.append(features(src[CLASSES_22].to_numpy(float)))
        bt.append(features(tgt[CLASSES_22].to_numpy(float)))
        names += [f"logscore_{c}" for c in CLASSES_22]
    if which in ("physical", "both"):
        ps, pt, pn = build_physical_block(src, tgt, phys_cols)
        bs.append(ps)
        bt.append(pt)
        names += pn
    if not bs:
        sys.exit(f"unknown feature set {which!r}. Stopping.")
    Xs = bs[0] if len(bs) == 1 else np.hstack(bs)
    Xt = bt[0] if len(bt) == 1 else np.hstack(bt)
    print(f"design matrix: {which}  d={Xs.shape[1]}  "
          f"n_source={len(Xs):,}  n_target={len(Xt):,}")
    return Xs, Xt, names


def make_clf(kind, seed):
    if kind == "logistic":
        return LogisticRegression(max_iter=2000, C=1.0)
    if kind == "gbm":
        return HistGradientBoostingClassifier(random_state=seed)
    sys.exit(f"unknown classifier {kind!r}. Stopping.")


def domain_weights(Xs, Xt, seed, clf_kind="logistic", cv=3, shuffle=True):
    """
    w(x) = P(target|x) / P(source|x) * n_source / n_target, from a
    cross-fitted domain classifier. Cross-fitting matters: an in-sample fit
    would give the calibration points systematically over-confident weights.

    Xs / Xt are already-built design matrices (see build_design), so the same
    feature construction is reused for the class-conditional fits by row
    subsetting rather than being rebuilt per class.

    `shuffle` is not cosmetic. `cross_val_predict(cv=3)` uses
    StratifiedKFold(shuffle=False), which splits on POSITION, and the analysis
    table is positionally blocked by observing run -- only 3 run-changes across
    100,406 H1 rows. Unshuffled folds therefore come out as O1/O2/O3a,
    O3a/O3b, and one that is 100% O3b, so every out-of-fold probability is an
    extrapolation to an observing run the model never saw, not merely an
    out-of-sample prediction. That miscalibration inflates the odds and is a
    direct contributor to weight degeneracy. shuffle=False is retained only to
    reproduce the superseded numbers.

    Returns (w_source, w_target, accuracy). Target weights are needed too:
    the weighted-conformal threshold depends on the test point's own weight.
    """
    X = np.vstack([Xs, Xt])
    y = np.concatenate([np.zeros(len(Xs)), np.ones(len(Xt))])
    clf = make_clf(clf_kind, seed)
    splitter = StratifiedKFold(n_splits=cv, shuffle=shuffle,
                               random_state=seed if shuffle else None)
    p = cross_val_predict(clf, X, y, cv=splitter, method="predict_proba")[:, 1]
    p = np.clip(p, 1e-6, 1 - 1e-6)
    odds = p / (1 - p)
    # Undo the training prior so the odds estimate a density ratio.
    odds *= len(Xs) / len(Xt)
    acc = float(((p > 0.5) == (y == 1)).mean())
    return odds[:len(Xs)], odds[len(Xs):], acc


def ess(w):
    """Kish effective sample size of a weighted set."""
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / np.sum(w ** 2)) if np.any(w) else 0.0


def class_ess(y, w, n_classes):
    """
    Per-class Kish effective sample size.

    A raw count is not a valid support criterion once points are weighted. In
    the sibling selection analysis the class Chirp had 47 test points but an
    effective sample size of 2 under reweighting, so its coverage was an
    average over two effective glitches and produced a worst-class deviation
    that was pure noise. The same exposure exists here, via the calibration
    weights that set each class's threshold.
    """
    return np.array([ess(w[y == k]) if (y == k).any() else 0.0
                     for k in range(n_classes)])


def class_unservable(y, servable, n_classes):
    """Per-class fraction of test points whose prediction set is all labels."""
    return np.array([1.0 - float(servable[y == k].mean()) if (y == k).any()
                     else np.nan for k in range(n_classes)])


def uniform_class_ess(y, n_classes):
    """Per-class ESS under uniform weights, which is exactly the class count.

    Written out rather than special-cased so that the unweighted and oracle
    estimators go through the identical code path as the weighted ones and the
    'the floor is a no-op under uniform weights' claim is actually tested
    rather than assumed.
    """
    return class_ess(y, np.ones(len(y)), n_classes)


def weighted_mondrian_coverage(cal_s, cal_y, cal_w, test_s, test_y, test_w,
                               alpha, measure):
    """
    Realized label-conditional coverage under weighted Mondrian calibration.

    Following Tibshirani et al. (2019), the threshold for a test point x is the
    smallest calibration score s_(j) whose cumulative weight reaches
    (1-alpha) * (sum_i w_i + w(x)). Because w(x) enters, the threshold is
    per-test-point, not per-class. Where the cumulative weight never reaches
    that level the set is all labels -- trivially covered, so those points are
    counted as unservable and reported separately rather than being allowed to
    inflate coverage silently.
    """
    n_classes = len(CLASSES_22)
    cond = np.full(n_classes, np.nan)
    support = np.zeros(n_classes, dtype=int)
    covered = np.zeros(len(test_y), dtype=bool)
    servable = np.zeros(len(test_y), dtype=bool)

    for k in range(n_classes):
        cm, tm = cal_y == k, test_y == k
        support[k] = int(tm.sum())
        if cm.sum() == 0 or tm.sum() == 0:
            continue
        s = measure(cal_s[cm], k)
        w = cal_w[cm]
        order = np.argsort(s)
        s, w = s[order], w[order]
        cw = np.cumsum(w)
        W = cw[-1]

        need = (1 - alpha) * (W + test_w[tm])          # one per test point
        j = np.searchsorted(cw, need, side="left")
        finite = j < len(s)
        q = np.where(finite, s[np.minimum(j, len(s) - 1)], np.inf)

        hit = measure(test_s[tm], k) <= q
        cond[k] = float(hit.mean())
        covered[tm] = hit
        servable[tm] = finite

    marg = covered.mean()
    return cond, marg, support, servable


def weighted_avg_set_size(cal_s, cal_y, cal_w, test_s, test_w, alpha, measure):
    """
    Mean labels per prediction set under weighted Mondrian calibration.

    Needed as a guard: a method can always buy label-conditional coverage by
    inflating the thresholds, so a coverage improvement is only meaningful
    alongside the set size that paid for it. Classes with no calibration point
    are omitted, matching cp_shift.avg_set_size.
    """
    sizes = np.zeros(len(test_w))
    for k in range(len(CLASSES_22)):
        cm = cal_y == k
        if cm.sum() == 0:
            continue
        s = measure(cal_s[cm], k)
        w = cal_w[cm]
        order = np.argsort(s)
        s, w = s[order], w[order]
        cw = np.cumsum(w)
        need = (1 - alpha) * (cw[-1] + test_w)
        j = np.searchsorted(cw, need, side="left")
        q = np.where(j < len(s), s[np.minimum(j, len(s) - 1)], np.inf)
        sizes += measure(test_s, k) <= q
    return float(sizes.mean())


def summarise(name, cond, marg, support, alpha, extra=None, min_support=30,
              cal_eff=None, min_ess=0.0):
    """
    One summary row, plus the mask of classes that actually entered it.

    `cal_eff` is the per-class effective sample size of the CALIBRATION weights,
    i.e. of the weights that determine the class's threshold. Classes below
    `min_ess` are dropped from the worst-class summary. The mask is returned so
    that main() can intersect it across methods: `classes_scored` already
    differs between methods, so per-method worst-class deviations are not
    comparable on their own.
    """
    dev = cond - (1 - alpha)
    ok = ~np.isnan(cond) & (support >= min_support)
    if cal_eff is not None and min_ess > 0:
        ok = ok & (cal_eff >= min_ess)
    row = {
        "method": name,
        "marginal": marg,
        "marginal_dev": marg - (1 - alpha),
        "worst_class_dev": float(np.nanmin(dev[ok])) if ok.any() else np.nan,
        "worst_class": (np.array(CLASSES_22)[ok][np.nanargmin(dev[ok])]
                        if ok.any() else ""),
        "n_below_5pp": int((dev[ok] < -0.05).sum()) if ok.any() else 0,
        "classes_scored": int(ok.sum()),
    }
    if extra:
        row.update(extra)
    return row, ok, dev


def add_common_support(rows, oks, devs, min_support, min_ess):
    """
    Restrict the worst-class comparison to classes every method could score.

    Without this the methods are ranked on different class sets -- in the
    L1 -> H1 run the unweighted estimator scores 16 classes and the weighted
    ones 19, because three classes have no attainable unweighted quantile --
    and an ESS floor makes the mismatch worse because it bites different
    classes under different weightings. The per-method column is kept; this
    adds a like-for-like one alongside it.
    """
    names = [r["method"] for r in rows]
    missing = [n for n in names if n not in oks or n not in devs]
    if missing:
        sys.exit(f"internal error: no mask/deviation recorded for {missing}. "
                 "Stopping rather than reporting a partial comparison.")
    common = np.ones(len(CLASSES_22), dtype=bool)
    for n in names:
        common &= oks[n]
    for r in rows:
        d = devs[r["method"]]
        if np.isnan(d[common]).any():
            sys.exit(f"internal error: NaN coverage inside the common-support "
                     f"set for {r['method']}. Stopping.")
        r["worst_class_dev_common"] = (float(d[common].min())
                                       if common.any() else np.nan)
        r["worst_class_common"] = (np.array(CLASSES_22)[common][
                                       int(np.argmin(d[common]))]
                                   if common.any() else "")
        r["n_below_5pp_common"] = (int((d[common] < -0.05).sum())
                                   if common.any() else 0)
        r["n_common_classes"] = int(common.sum())
        r["min_support"] = min_support
        r["min_class_ess"] = min_ess
    return common


# ================================================= revision: one convention
#
# Everything from here to main() was added for the ML4PS revision. It is
# additive: no function above changed signature or behaviour, because
# selection.py and the other revision analyses import them.

UNATTAINABLE_CHOICES = ("refuse", "include")

# Fine enough that the matched oracle alpha is found by direct evaluation, not
# interpolation, to within the step size.
ORACLE_ALPHAS = np.round(np.arange(0.001, 0.4005, 0.001), 3)


def load_table(path, truth, min_votes, min_frac, ds_labels):
    """
    Build the analysis sample, printing the row count after every filter.

    truth='vol' is the historical weighted_cp.py sample: volunteer plurality
    with a score column, then the vote-count and plurality-fraction filters,
    and no Dawid-Skene join. It gives the same rows in the same order as the
    previous inline code did. truth='agree' repeats cp_shift.py --truth agree
    step for step: an inner join to the DS posteriors, then drop rows whose DS
    argmax has no score column, keep plurality == DS argmax, then the vote
    filters. The rows and their order are therefore the ones Table 1 used,
    which matters because the shuffled folds and the oracle permutation both
    depend on row order.
    """
    if not os.path.exists(path):
        sys.exit(f"{path} not found. Run build_dataset.py first.")
    df = pd.read_pickle(path)
    print(f"rows in analysis table: {len(df):,}")

    if truth == "agree":
        if not os.path.exists(ds_labels):
            sys.exit(f"{ds_labels} not found. Run label_model.py first.")
        ds = pd.read_pickle(ds_labels)
        need = ["gravityspy_id", "ds_label22", "ds_conf22", "ds_scoreable"]
        miss = [c for c in need if c not in ds.columns]
        if miss:
            sys.exit(f"{ds_labels} missing columns {miss}. Stopping.")
        n0 = len(df)
        df = df.merge(ds[need], on="gravityspy_id", how="inner")
        print(f"joined DS labels: {len(df):,} of {n0:,} rows matched")
        n1 = len(df)
        df = df[df.ds_scoreable]
        print(f"dropped {n1 - len(df):,} rows whose DS argmax has no score "
              "column (this cut is NOT detector-neutral)")
        n2 = len(df)
        df = df[df.vol_label == df.ds_label22]
        print(f"dropped {n2 - len(df):,} rows where plurality and DS "
              f"disagree; {len(df):,} remain")
        n3 = len(df)
        df = df[df.vol_label.notna()]
        print(f"dropped {n3 - len(df):,} rows with no vol_label")
        n4 = len(df)
        df = df[df.vol_votes >= min_votes]
        print(f"dropped {n4 - len(df):,} rows with < {min_votes} votes")
        n5 = len(df)
        df = df[df.vol_frac >= min_frac]
        print(f"dropped {n5 - len(df):,} rows with plurality fraction "
              f"< {min_frac}")
        n6 = len(df)
        df = df[df.vol_label.isin(CLASSES_22)].copy()
        print(f"dropped {n6 - len(df):,} rows whose vol_label has no score "
              "column")
    elif truth == "vol":
        n0 = len(df)
        has = df.vol_label.notna()
        scoreable = df.vol_label.isin(CLASSES_22)
        print(f"dropped {int((~has).sum()):,} rows with no vol_label and "
              f"{int((has & ~scoreable).sum()):,} whose vol_label has no "
              "score column")
        df = df[has & scoreable]
        n1 = len(df)
        votes = df.vol_votes >= min_votes
        frac = df.vol_frac >= min_frac
        print(f"dropped {int((~votes).sum()):,} rows with < {min_votes} votes "
              f"and a further {int((votes & ~frac).sum()):,} with plurality "
              f"fraction < {min_frac}")
        df = df[votes & frac].copy()
        print(f"kept {len(df):,} of {n1:,} scoreable labelled rows "
              f"({n0:,} in table)")
    else:
        sys.exit(f"unknown --truth {truth!r}. Stopping.")

    df["truth"] = df.vol_label
    print(f"usable rows: {len(df):,}   by detector: "
          + ", ".join(f"{k} {v:,}" for k, v in df.groupby("ifo").size().items())
          + "   by run: "
          + ", ".join(f"{k} {v:,}" for k, v in df.groupby("run").size().items()))
    return df


def split_axis(df, axis, source, target):
    """Source and target rows along `axis`, as transfer_curve.py does it."""
    if axis not in df.columns:
        sys.exit(f"--axis {axis!r} is not a column. Stopping.")
    src = df[df[axis] == source]
    tgt = df[df[axis] == target]
    if src.empty or tgt.empty:
        sys.exit(f"empty source/target on axis {axis!r} ({source}: "
                 f"{len(src):,}, {target}: {len(tgt):,}). Values present: "
                 f"{sorted(df[axis].unique())}")
    return src, tgt


def domain_auc(w_s, w_t):
    """
    ROC AUC of the cross-fitted domain classifier, read off its weights.

    The weights are odds times a constant, a monotone function of
    P(target | x), so the AUC computed on them is the AUC of the classifier's
    out-of-fold probabilities. Probabilities are clipped to [1e-6, 1-1e-6]
    in domain_weights, which can only add ties.
    """
    y = np.concatenate([np.zeros(len(w_s)), np.ones(len(w_t))])
    return float(roc_auc_score(y, np.concatenate([w_s, w_t])))


def class_max_share(y, w, n_classes):
    """Per-class largest single weight as a fraction of the class's total."""
    out = np.full(n_classes, np.nan)
    for k in range(n_classes):
        m = y == k
        if m.any() and w[m].sum() > 0:
            out[k] = float(w[m].max() / w[m].sum())
    return out


def nonconformity_matrix(scores, measure):
    """A[i, k] = A(x_i, k) for every point and every class."""
    return np.column_stack([measure(scores, k)
                            for k in range(len(CLASSES_22))])


def weighted_threshold_matrix(cal_s, cal_y, cal_w, test_w, alpha, measure):
    """
    Weighted Mondrian thresholds per test point, with one column per class.

    T[i, k] is the Tibshirani et al. (2019) threshold for class k at test point
    i: the smallest calibration score of class k whose cumulative weight
    reaches (1-alpha) * (W_k + w(x_i)). This is the same construction as
    weighted_mondrian_coverage. Where no such score exists, T[i, k] is NaN,
    and that includes the case where class k has no calibration point at all.
    It is never +inf and never clamped, so prediction_sets() decides what an
    unattainable threshold means and applies one rule to every method.
    """
    n_classes = len(CLASSES_22)
    T = np.full((len(test_w), n_classes), np.nan)
    for k in range(n_classes):
        cm = cal_y == k
        if not cm.any():
            continue
        s = measure(cal_s[cm], k)
        w = cal_w[cm]
        order = np.argsort(s)
        s, w = s[order], w[order]
        cw = np.cumsum(w)
        need = (1 - alpha) * (cw[-1] + test_w)
        j = np.searchsorted(cw, need, side="left")
        ok = j < len(s)
        T[ok, k] = s[j[ok]]
    return T


def prediction_sets(T, A, unattainable):
    """
    Boolean set-membership matrix under ONE rule for unattainable thresholds.

    T is a (K,) vector of per-class thresholds (unweighted, oracle) or an
    (n, K) matrix of per-point ones (weighted), with NaN marking a threshold
    that cannot be attained.
      refuse   class k is not in the set at x, so a point whose true class is
               unattainable is a miss.
      include  the threshold is +inf, so class k is in every such set and a
               point whose true class is unattainable is trivially covered.
    The comparison is non-strict, A <= T, as in cp_shift.coverage.
    """
    if unattainable not in UNATTAINABLE_CHOICES:
        sys.exit(f"unknown unattainable rule {unattainable!r}. Stopping.")
    T = np.broadcast_to(T, A.shape)
    finite = ~np.isnan(T)
    with np.errstate(invalid="ignore"):
        inset = A <= T                      # NaN compares False
    if unattainable == "include":
        inset = inset | ~finite
    return inset, finite


def evaluate_sets(T, A, test_y, unattainable):
    """
    Coverage, servability and set size of one method under one rule.

    `cond` is per-class coverage over EVERY test point of the class, so under
    'refuse' the unservable points of a class lower it and under 'include'
    they raise it. `cond_served` excludes them and does not depend on the
    rule. A point is unservable when the threshold of its own true class is
    unattainable at that point.
    """
    n_classes = A.shape[1]
    inset, finite = prediction_sets(T, A, unattainable)
    r = np.arange(len(test_y))
    covered = inset[r, test_y]
    servable = finite[r, test_y]
    support = np.bincount(test_y, minlength=n_classes)
    n_serv = np.bincount(test_y, weights=servable.astype(float),
                         minlength=n_classes)
    hits = np.bincount(test_y, weights=covered.astype(float),
                       minlength=n_classes)
    hits_serv = np.bincount(test_y, weights=(covered & servable).astype(float),
                            minlength=n_classes)
    with np.errstate(invalid="ignore", divide="ignore"):
        cond = np.where(support > 0, hits / np.maximum(support, 1), np.nan)
        cond_served = np.where(n_serv > 0, hits_serv / np.maximum(n_serv, 1),
                               np.nan)
        cls_unserv = np.where(support > 0,
                              1.0 - n_serv / np.maximum(support, 1), np.nan)
    size = inset.sum(axis=1)
    unatt = (~finite).sum(axis=1)
    # [C5a] Set size split into CERTIFIED labels (classes with a finite
    # threshold that the score admits) and UNCERTIFIED labels (classes in the
    # set only because their threshold is unattainable, i.e. +inf under
    # 'include'). Under 'refuse' the uncertified part is 0; under 'include'
    # it equals mean_unattainable_classes. certified + uncertified = size.
    size_cert = (inset & finite).sum(axis=1)
    size_uncert = (inset & ~finite).sum(axis=1)
    return {
        "avg_set_size_certified": float(size_cert.mean()),
        "avg_set_size_uncertified": float(size_uncert.mean()),
        "covered": covered, "servable": servable, "inset": inset,
        "cond": cond, "cond_served": cond_served, "support": support,
        "class_unservable": cls_unserv,
        "marginal_all": float(covered.mean()),
        "marginal_served": (float(covered[servable].mean())
                            if servable.any() else np.nan),
        "unservable_frac": float(1.0 - servable.mean()),
        "avg_set_size": float(size.mean()),
        "avg_set_size_servable": (float(size[servable].mean())
                                  if servable.any() else np.nan),
        "frac_empty_set": float((size == 0).mean()),
        "frac_full_set": float((size == n_classes).mean()),
        "frac_points_any_unattainable": float((unatt > 0).mean()),
        "mean_unattainable_classes": float(unatt.mean()),
    }


def oracle_sweep(cal_s, cal_y, A_test, test_y, alphas, measure, unattainable):
    """
    The target-calibration frontier: realised marginal and mean set size of
    the oracle over a fine alpha grid, under the given rule.

    This is the comparator that makes an efficiency comparison fair. Set
    size grows with coverage, so a method that over-covers has to
    be compared with the oracle at the same realised coverage, not at the
    same nominal alpha.
    """
    rows = []
    for a in alphas:
        q, _ = mondrian_quantiles(cal_s, cal_y, len(CLASSES_22), float(a),
                                  measure)
        ev = evaluate_sets(q, A_test, test_y, unattainable)
        rows.append({"alpha": float(a), "marginal_all": ev["marginal_all"],
                     "marginal_served": ev["marginal_served"],
                     "avg_set_size": ev["avg_set_size"],
                     "unservable_frac": ev["unservable_frac"],
                     "classes_unattainable": int(np.isnan(q).sum())})
    return pd.DataFrame(rows)


ORACLE_MAX_UNSERVABLE = 0.01

# [C5a] A matched-coverage set-size ratio is reported as defined only when the
# oracle's realised marginal is within this distance of the method's.
MATCH_TOL = 0.005


def match_oracle(frontier, target_marginal, suffix="",
                 max_unservable=ORACLE_MAX_UNSERVABLE):
    """
    The oracle point at matched coverage, found by direct evaluation.

    Only grid points where the oracle serves at least 1 - max_unservable of
    its test points are eligible. Without this rule, 'refuse' can produce a
    spurious match: at very small alpha the oracle refuses whole rare classes,
    so its all-points marginal turns back DOWN while its set size counts only
    the classes it still serves. The unrestricted match is reported as well,
    under the '_any' suffix.

    matched     the eligible grid alpha whose realised marginal is closest to
                target_marginal. If several are equally close, the one with
                the LARGER oracle set is taken, because that choice is the
                least favourable to the claim that weighting is inefficient.
    atleast     the largest eligible alpha whose oracle marginal is
                >= target_marginal, so the oracle never gets credit for
                covering less.
    """
    keys = ["oracle_alpha_matched", "oracle_marginal_matched",
            "oracle_set_size_matched", "oracle_unservable_matched",
            "match_gap", "oracle_alpha_atleast", "oracle_marginal_atleast",
            "oracle_set_size_atleast", "oracle_alpha_matched_any",
            "oracle_marginal_matched_any", "oracle_set_size_matched_any"]
    out = {f"{k}{suffix}": np.nan for k in keys}
    if not np.isfinite(target_marginal):
        return out

    def nearest(fr):
        gap = (fr.marginal_all - target_marginal).abs()
        return fr[gap == gap.min()].sort_values("avg_set_size").iloc[-1]

    a = nearest(frontier)
    out.update({f"oracle_alpha_matched_any{suffix}": a.alpha,
                f"oracle_marginal_matched_any{suffix}": a.marginal_all,
                f"oracle_set_size_matched_any{suffix}": a.avg_set_size})
    elig = frontier[frontier.unservable_frac <= max_unservable]
    if not len(elig):
        return out
    near = nearest(elig)
    out.update({f"oracle_alpha_matched{suffix}": near.alpha,
                f"oracle_marginal_matched{suffix}": near.marginal_all,
                f"oracle_set_size_matched{suffix}": near.avg_set_size,
                f"oracle_unservable_matched{suffix}": near.unservable_frac,
                f"match_gap{suffix}": near.marginal_all - target_marginal})
    ge = elig[elig.marginal_all >= target_marginal]
    if len(ge):
        g = ge.sort_values("alpha").iloc[-1]
        out.update({f"oracle_alpha_atleast{suffix}": g.alpha,
                    f"oracle_marginal_atleast{suffix}": g.marginal_all,
                    f"oracle_set_size_atleast{suffix}": g.avg_set_size})
    return out


def worst_on(mask, dev, exclude=()):
    """Worst deviation, its class, and the count >5pp low, on a class mask."""
    m = mask.copy()
    for c in exclude:
        m[CLASSES_22.index(c)] = False
    if not m.any():
        return np.nan, "", 0, 0
    d = dev[m]
    if np.isnan(d).any():
        sys.exit("internal error: NaN coverage inside a scored class set. "
                 "Stopping.")
    names = np.array(CLASSES_22)[m]
    return (float(d.min()), str(names[int(np.argmin(d))]),
            int((d < -0.05).sum()), int(m.sum()))


def legacy_check(name, ev_refuse, ev_include, legacy):
    """
    Stop unless the new evaluator reproduces the old code where it should.

    unweighted / oracle_target: the old path is 'refuse', so its marginal_all,
    served-only marginal, per-class coverage on servable classes and set size
    must equal the new refuse numbers exactly.
    weighted_*: the old path is 'include' except for classes with no
    calibration point, which it refuses. The old marginal must therefore
    equal the include coverage after removing those classes' points, and the
    old set size must equal the include set size minus one label per such
    class.
    """
    tol = 1e-12
    bad = []
    if legacy["kind"] == "refuse":
        pairs = [("marginal_all", ev_refuse["marginal_all"],
                  legacy["marginal_all"]),
                 ("marginal_served", ev_refuse["marginal_served"],
                  legacy["marginal"]),
                 ("avg_set_size", ev_refuse["avg_set_size"],
                  legacy["avg_set_size"])]
        ok = ~np.isnan(legacy["cond"])
        pairs += [("cond", float(np.max(np.abs(ev_refuse["cond"][ok]
                                               - legacy["cond"][ok]))), 0.0)]
    else:
        nocal = legacy["nocal_point"]
        pairs = [("marginal", float((ev_include["covered"] & ~nocal).mean()),
                  legacy["marginal"]),
                 ("avg_set_size", ev_include["avg_set_size"]
                  - legacy["n_nocal_classes"], legacy["avg_set_size"])]
        ok = ~np.isnan(legacy["cond"])
        pairs += [("cond", float(np.max(np.abs(ev_include["cond"][ok]
                                               - legacy["cond"][ok]))), 0.0)]
    for what, new, old in pairs:
        if not (abs(new - old) <= tol):
            bad.append(f"{what}: new {new!r} vs old {old!r}")
    if bad:
        sys.exit(f"legacy consistency check FAILED for {name}: "
                 + "; ".join(bad) + ". Stopping.")
    print(f"  legacy consistency check passed: {name} ({legacy['kind']})")


def run_consistent(args, src, tgt, Xs, Xt, measure):
    """
    All four methods under one unattainable-threshold rule, on two test sets.

    Writes {prefix}_{tag}.csv (one row per test set x rule x method),
    {prefix}_perclass_{tag}.csv (per class: counts, calibration and test
    Kish ESS, largest weight share, coverage, served coverage, unservable
    fraction, support flags) and {prefix}_frontier_{tag}.csv (the oracle
    alpha sweep).
    """
    n_classes = len(CLASSES_22)
    idx = {c: i for i, c in enumerate(CLASSES_22)}
    src_s = src[CLASSES_22].to_numpy(float)
    src_y = src.truth.map(idx).to_numpy(int)
    tgt_s = tgt[CLASSES_22].to_numpy(float)
    tgt_y = tgt.truth.map(idx).to_numpy(int)
    rules = (list(UNATTAINABLE_CHOICES) if args.unattainable == "both"
             else [args.unattainable])
    artifacts = [c.strip() for c in args.artifact_classes.split(",")
                 if c.strip()]
    bad = [c for c in artifacts if c not in CLASSES_22]
    if bad:
        sys.exit(f"--artifact-classes names unknown classes {bad}. Stopping.")
    # [C5a] The headline class set (revision decision): every
    # class with >= headline_min_n SOURCE calibration points and >=
    # headline_min_n TARGET test points, artifact classes excluded. It is
    # fixed by raw counts on the full design, so it is the same class set for
    # every method, rule, weight model and test set on this axis.
    hl_n = int(getattr(args, "headline_min_n", 500))
    n_src_k = np.bincount(src_y, minlength=n_classes)
    n_tgt_k = np.bincount(tgt_y, minlength=n_classes)
    headline = (n_src_k >= hl_n) & (n_tgt_k >= hl_n)
    for c in artifacts:
        headline[CLASSES_22.index(c)] = False
    print(f"headline class set (>= {hl_n} source and >= {hl_n} target "
          f"points, excluding {artifacts}): "
          + ", ".join(np.array(CLASSES_22)[headline]))

    # ---- weights. Identical calls to the legacy path, so the numbers agree.
    w_s, w_t, acc = domain_weights(Xs, Xt, args.seed, args.clf,
                                   shuffle=not args.no_cv_shuffle)
    auc = domain_auc(w_s, w_t)
    e = ess(w_s)
    print(f"domain classifier (source vs target): accuracy {acc:.4f}, "
          f"AUC {auc:.4f}")
    print("source weight quantiles [0, .01, .25, .5, .75, .99, 1]: "
          f"{np.round(np.quantile(w_s, [0, .01, .25, .5, .75, .99, 1]), 4)}")
    print(f"max source weight {w_s.max():.6g} = {w_s.max() / w_s.sum():.3e} "
          f"of the total;  Kish ESS {e:,.1f} of {len(w_s):,} "
          f"({100 * e / len(w_s):.3f}%)")

    w_cc_s, w_cc_t = np.ones(len(src_y)), np.ones(len(tgt_y))
    accs, aucs, fitted = [], [], []
    for k in range(n_classes):
        cm, tm = src_y == k, tgt_y == k
        if cm.sum() < 50 or tm.sum() < 50:
            continue  # too few to fit a ratio; weight stays 1, as before
        ws, wt, ak = domain_weights(Xs[cm], Xt[tm], args.seed, args.clf,
                                    shuffle=not args.no_cv_shuffle)
        w_cc_s[cm], w_cc_t[tm] = ws, wt
        accs.append(ak)
        aucs.append(domain_auc(ws, wt))
        fitted.append(CLASSES_22[k])
    e_cc = ess(w_cc_s)
    print(f"class-conditional domain classifiers: {len(accs)} fitted "
          f"({', '.join(fitted)}), mean accuracy {np.mean(accs):.4f}, mean "
          f"AUC {np.mean(aucs):.4f}, ESS {e_cc:,.1f} "
          f"({100 * e_cc / len(w_cc_s):.3f}%)")

    # ---- oracle split, identical to the legacy path
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(tgt))
    half = len(tgt) // 2
    ci, ti = perm[:half], perm[half:]
    full = np.arange(len(tgt))

    # ---- thresholds; NaN = unattainable, for every method alike
    q_src, _ = mondrian_quantiles(src_s, src_y, n_classes, args.alpha, measure)
    q_or, _ = mondrian_quantiles(tgt_s[ci], tgt_y[ci], n_classes, args.alpha,
                                 measure)
    T_lf = weighted_threshold_matrix(src_s, src_y, w_s, w_t, args.alpha,
                                     measure)
    T_cc = weighted_threshold_matrix(src_s, src_y, w_cc_s, w_cc_t, args.alpha,
                                     measure)
    A_tgt = nonconformity_matrix(tgt_s, measure)

    meth = {
        "unweighted": {"T": q_src, "cal_y": src_y,
                       "cal_w": np.ones(len(src_y)), "test_w": np.ones(len(tgt_y)),
                       "acc": np.nan, "auc": np.nan},
        "weighted_labelfree": {"T": T_lf, "cal_y": src_y, "cal_w": w_s,
                               "test_w": w_t, "acc": acc, "auc": auc},
        "weighted_classcond": {"T": T_cc, "cal_y": src_y, "cal_w": w_cc_s,
                               "test_w": w_cc_t,
                               "acc": float(np.mean(accs)) if accs else np.nan,
                               "auc": float(np.mean(aucs)) if aucs else np.nan},
        "oracle_target": {"T": q_or, "cal_y": tgt_y[ci],
                          "cal_w": np.ones(half),
                          "test_w": np.ones(len(tgt_y)),
                          "acc": np.nan, "auc": np.nan},
    }
    for name, m in meth.items():
        m["n_cal"] = np.bincount(m["cal_y"], minlength=n_classes)
        m["cal_ess"] = class_ess(m["cal_y"], m["cal_w"], n_classes)
        m["cal_max_share"] = class_max_share(m["cal_y"], m["cal_w"], n_classes)
        m["ess"] = ess(m["cal_w"])
        m["max_weight"] = float(m["cal_w"].max())
        m["max_share"] = float(m["cal_w"].max() / m["cal_w"].sum())
        # Weight-calibration diagnostics (reviewer Hrqi). For a true density
        # ratio, E_source[w] = 1 and E_target[1/w] = 1 (the latter needs the
        # source to cover the target). A target point whose own weight
        # exceeds alpha/(1-alpha) times the TOTAL source weight cannot be
        # served for ANY class, whatever the class's share of that weight.
        # [verifier fix] That is a SUFFICIENT condition only, so
        # frac_target_unattainable_every_class is a LOWER BOUND. Class k is
        # unattainable at x iff w(x) > alpha/(1-alpha) * W_k, so the exact
        # condition is w(x) > alpha/(1-alpha) * max_k W_k, read here directly
        # off the threshold matrix (all classes NaN).
        tw = m["test_w"]
        T_all = m["T"]
        all_nan = (np.isnan(T_all).all(axis=1) if T_all.ndim == 2
                   else np.full(len(tw), bool(np.isnan(T_all).all())))
        # [C5a] The exact every-class condition in closed form,
        # w(x) > alpha/(1-alpha) * max_k W_k, with W_k the class-k total
        # calibration weight (a class with no calibration point has W_k = 0
        # and is unattainable everywhere). It must agree with the matrix
        # read-off above; any disagreement is printed, never hidden. For the
        # uniform-weight methods (unweighted, oracle) w = 1 and the
        # condition reduces to max_k n_k < (1-alpha)/alpha, which is the
        # ceil((n+1)(1-alpha)) > n rule of mondrian_quantiles.
        W_k = np.bincount(m["cal_y"], weights=m["cal_w"],
                          minlength=n_classes)
        thr_every = args.alpha / (1 - args.alpha) * float(W_k.max())
        every_cf = tw > thr_every
        n_disagree = int(np.sum(every_cf != all_nan))
        if n_disagree:
            print(f"  NOTE {name}: closed-form every-class condition "
                  f"disagrees with the threshold matrix at {n_disagree} "
                  "target points (floating-point ties at the boundary)")
        if all_nan.any():
            vc = pd.Series(np.array(CLASSES_22)[tgt_y[all_nan]]).value_counts()
            top_cls, top_share = str(vc.index[0]), float(vc.iloc[0] / vc.sum())
        else:
            top_cls, top_share = "", np.nan
        m["w_diag"] = {
            "src_weight_mean": float(m["cal_w"].mean()),
            "tgt_weight_median": float(np.median(tw)),
            "tgt_weight_q90": float(np.quantile(tw, 0.90)),
            "tgt_weight_q99": float(np.quantile(tw, 0.99)),
            "tgt_weight_max": float(tw.max()),
            "tgt_inv_weight_mean": float(np.mean(1.0 / tw)),
            "frac_target_unattainable_every_class": float(np.mean(
                tw > args.alpha / (1 - args.alpha) * m["cal_w"].sum())),
            # [verifier fix] exact; see the comment above.
            "frac_target_unattainable_every_class_exact":
                float(all_nan.mean()),
            "every_class_top_class": top_cls,
            "every_class_top_share": top_share,
            # [C5a] closed form of the exact condition, and its cross-check
            "n_target_unattainable_every_class_exact": int(all_nan.sum()),
            "every_class_threshold_weight": thr_every,
            "frac_target_unattainable_every_class_closed_form":
                float(every_cf.mean()),
            "n_every_class_closed_form_disagree": n_disagree,
        }
    print("weight diagnostics (E_src[w] and E_tgt[1/w] are 1 for a true "
          "density ratio):")
    for name in ("weighted_labelfree", "weighted_classcond"):
        d = meth[name]["w_diag"]
        print(f"  {name:20s} E_src[w] {d['src_weight_mean']:.4f}   "
              f"E_tgt[1/w] {d['tgt_inv_weight_mean']:.4f}   target w "
              f"median {d['tgt_weight_median']:.4g}, q90 "
              f"{d['tgt_weight_q90']:.4g}, q99 {d['tgt_weight_q99']:.4g}, "
              f"max {d['tgt_weight_max']:.4g}   target points unservable "
              f"for every class: exact "
              f"{d['frac_target_unattainable_every_class_exact']:.4f} "
              f"(total-weight lower bound "
              f"{d['frac_target_unattainable_every_class']:.4f}; top class "
              f"{d['every_class_top_class'] or '-'} "
              f"{d['every_class_top_share']:.3f})")

    # ---- the old code, run for comparison only, on the full target
    cond, marg, _, _, marg_all = coverage(tgt_s, tgt_y, q_src, n_classes,
                                          measure)
    legacy = {"unweighted": {"kind": "refuse", "marginal": marg,
                             "marginal_all": marg_all, "cond": cond,
                             "avg_set_size": avg_set_size(tgt_s, q_src,
                                                          measure)}}
    cond, marg, _, _, marg_all = coverage(tgt_s[ti], tgt_y[ti], q_or,
                                          n_classes, measure)
    legacy["oracle_target"] = {"kind": "refuse", "marginal": marg,
                               "marginal_all": marg_all, "cond": cond,
                               "avg_set_size": avg_set_size(tgt_s[ti], q_or,
                                                            measure)}
    nocal = np.bincount(src_y, minlength=n_classes) == 0
    for name, w_cal, w_test in (("weighted_labelfree", w_s, w_t),
                                ("weighted_classcond", w_cc_s, w_cc_t)):
        cond, marg, _, _ = weighted_mondrian_coverage(
            src_s, src_y, w_cal, tgt_s, tgt_y, w_test, args.alpha, measure)
        legacy[name] = {"kind": "include_except_nocal", "marginal": marg,
                        "marginal_all": marg, "cond": cond,
                        "avg_set_size": weighted_avg_set_size(
                            src_s, src_y, w_cal, tgt_s, w_test, args.alpha,
                            measure),
                        "nocal_point": nocal[tgt_y],
                        "n_nocal_classes": int(nocal.sum())}
    if nocal.any():
        print("classes with NO source calibration point (the old weighted "
              "path refused these, the old\nunweighted path refused them "
              "too): "
              + ", ".join(f"{CLASSES_22[k]} ({int((tgt_y == k).sum()):,} "
                          "target points)" for k in np.flatnonzero(nocal)))
    for name in meth:
        test_idx = ti if name == "oracle_target" else full
        T = meth[name]["T"]
        Tm = T if T.ndim == 1 else T[test_idx]
        evr = evaluate_sets(Tm, A_tgt[test_idx], tgt_y[test_idx], "refuse")
        evi = evaluate_sets(Tm, A_tgt[test_idx], tgt_y[test_idx], "include")
        legacy_check(name, evr, evi, legacy[name])

    # ---- the oracle frontier, once per rule (it depends on neither weights
    # nor test set: the oracle is always scored on the held-out half). Both
    # rules are always swept, because the legacy pairing below needs 'refuse'.
    frontiers = {}
    for rule in UNATTAINABLE_CHOICES:
        fr = oracle_sweep(tgt_s[ci], tgt_y[ci], A_tgt[ti], tgt_y[ti],
                          ORACLE_ALPHAS, measure, rule)
        fr.insert(0, "unattainable", rule)
        frontiers[rule] = fr

    target = 1 - args.alpha
    rows, pcrows = [], []
    base = {"axis": args.axis, "source": args.source, "target": args.target,
            "truth": args.truth, "features": args.features, "clf": args.clf,
            "n_design_cols": Xs.shape[1], "measure": args.measure,
            "alpha": args.alpha, "seed": args.seed,
            "n_source": len(src_y), "n_target": len(tgt_y),
            "min_support": args.min_support,
            "min_class_ess": args.min_class_ess,
            "artifact_classes": ",".join(artifacts),
            # [C5a] provenance of the sample and of the physical block
            "data": getattr(args, "data", ""),
            "exclude_phys": getattr(args, "exclude_phys", ""),
            "phys_cols": (",".join(getattr(args, "phys_cols_used", []))
                          if args.features in ("physical", "both") else ""),
            "headline_min_n": hl_n}
    for test_set in ("full", "half"):
        for rule in rules:
            evs, oks, devs = {}, {}, {}
            for name, m in meth.items():
                test_idx = ti if (name == "oracle_target"
                                  or test_set == "half") else full
                T = m["T"]
                Tm = T if T.ndim == 1 else T[test_idx]
                ev = evaluate_sets(Tm, A_tgt[test_idx], tgt_y[test_idx], rule)
                ev["test_idx"] = test_idx
                ok = ev["support"] >= args.min_support
                if args.min_class_ess > 0:
                    ok = ok & (m["cal_ess"] >= args.min_class_ess)
                evs[name], oks[name] = ev, ok
                devs[name] = ev["cond"] - target
            common = (oks["unweighted"] & oks["weighted_labelfree"]
                      & oks["oracle_target"])
            for name, m in meth.items():
                ev, dev = evs[name], devs[name]
                wd, wc, nb, ns = worst_on(oks[name], dev)
                cwd, cwc, cnb, cn = worst_on(common, dev)
                xwd, xwc, xnb, xn = worst_on(common, dev, artifacts)
                hwd, hwc, hnb, hn = worst_on(headline, dev)
                row = dict(base)
                row.update({
                    "test_set": test_set, "unattainable": rule,
                    "method": name, "n_test_eval": len(ev["test_idx"]),
                    "marginal_all": ev["marginal_all"],
                    "marginal_dev": ev["marginal_all"] - target,
                    "marginal_served": ev["marginal_served"],
                    "unservable_frac": ev["unservable_frac"],
                    "avg_set_size": ev["avg_set_size"],
                    "avg_set_size_servable": ev["avg_set_size_servable"],
                    "frac_empty_set": ev["frac_empty_set"],
                    "frac_full_set": ev["frac_full_set"],
                    "frac_points_any_unattainable":
                        ev["frac_points_any_unattainable"],
                    "mean_unattainable_classes":
                        ev["mean_unattainable_classes"],
                    "worst_class_dev": wd, "worst_class": wc,
                    "n_below_5pp": nb, "classes_scored": ns,
                    "worst_class_dev_common": cwd, "worst_class_common": cwc,
                    "n_below_5pp_common": cnb, "n_common_classes": cn,
                    "worst_class_dev_common_x": xwd,
                    "worst_class_common_x": xwc,
                    "n_below_5pp_common_x": xnb, "n_common_classes_x": xn,
                    # [C5a] headline class set (raw counts, see above)
                    "worst_class_dev_headline": hwd,
                    "worst_class_headline": hwc,
                    "n_below_5pp_headline": hnb, "n_headline_classes": hn,
                    "avg_set_size_certified": ev["avg_set_size_certified"],
                    "avg_set_size_uncertified":
                        ev["avg_set_size_uncertified"],
                    "ess": m["ess"], "ess_frac": m["ess"] / len(m["cal_w"]),
                    "max_weight": m["max_weight"],
                    "max_weight_share": m["max_share"],
                    "domain_clf_acc": m["acc"], "domain_clf_auc": m["auc"],
                })
                row.update(m["w_diag"])
                # The old code's numbers exist only for the full target.
                on_full = test_set == "full"
                row.update({
                    "legacy_marginal": (legacy[name]["marginal"]
                                        if on_full else np.nan),
                    "legacy_marginal_all": (legacy[name]["marginal_all"]
                                            if on_full else np.nan),
                    "legacy_avg_set_size": (legacy[name]["avg_set_size"]
                                            if on_full else np.nan),
                })
                if name == "weighted_classcond":
                    row["n_classcond_fitted"] = len(accs)
                if name != "oracle_target":
                    row.update(match_oracle(frontiers[rule],
                                            ev["marginal_all"]))
                    for kind in ("matched", "atleast", "matched_any"):
                        den = row[f"oracle_set_size_{kind}"]
                        row[f"set_size_ratio_{kind}"] = (
                            ev["avg_set_size"] / den if np.isfinite(den)
                            else np.nan)
                    # [C5a] The ratio only where the oracle, under the SAME
                    # rule, actually reaches this method's marginal within
                    # MATCH_TOL; NaN (undefined) otherwise.
                    g = row["match_gap"]
                    row["match_valid"] = bool(np.isfinite(g)
                                              and abs(g) <= MATCH_TOL)
                    row["set_size_ratio_matched_valid"] = (
                        row["set_size_ratio_matched"] if row["match_valid"]
                        else np.nan)
                if name.startswith("weighted") and on_full:
                    # The pairing behind the submitted paper's ratio: the
                    # weighted method under its historical rule (include,
                    # except classes with no calibration point) against the
                    # oracle under ITS historical rule (refuse).
                    lp = match_oracle(frontiers["refuse"],
                                      legacy[name]["marginal"])
                    row.update({
                        "legacypair_oracle_alpha": lp["oracle_alpha_matched"],
                        "legacypair_oracle_marginal":
                            lp["oracle_marginal_matched"],
                        "legacypair_oracle_set_size":
                            lp["oracle_set_size_matched"],
                        "legacypair_set_size_ratio":
                            (legacy[name]["avg_set_size"]
                             / lp["oracle_set_size_matched"]
                             if np.isfinite(lp["oracle_set_size_matched"])
                             else np.nan)})
                rows.append(row)

                te_y = tgt_y[ev["test_idx"]]
                te_w = m["test_w"][ev["test_idx"]]
                te_ess = class_ess(te_y, te_w, n_classes)
                for k, c in enumerate(CLASSES_22):
                    pcrows.append({
                        "axis": args.axis, "source": args.source,
                        "target": args.target, "truth": args.truth,
                        "features": args.features, "clf": args.clf,
                        "alpha": args.alpha, "seed": args.seed,
                        "test_set": test_set, "unattainable": rule,
                        "method": name, "class": c,
                        "n_cal": int(m["n_cal"][k]),
                        "cal_ess": float(m["cal_ess"][k]),
                        "cal_ess_frac": (float(m["cal_ess"][k] / m["n_cal"][k])
                                         if m["n_cal"][k] else np.nan),
                        "cal_max_weight_share": float(m["cal_max_share"][k]),
                        "n_test": int(ev["support"][k]),
                        "test_ess": float(te_ess[k]),
                        "coverage": float(ev["cond"][k]),
                        "deviation": float(dev[k]),
                        "coverage_served": float(ev["cond_served"][k]),
                        "unservable_frac": float(ev["class_unservable"][k]),
                        "scored": bool(oks[name][k]),
                        "in_common_support": bool(common[k]),
                        "artifact": c in artifacts,
                        "in_headline_set": bool(headline[k]),  # [C5a]
                    })

    out = pd.DataFrame(rows)
    pc = pd.DataFrame(pcrows)
    fr = pd.concat(frontiers.values(), ignore_index=True)
    for col, val in (("axis", args.axis), ("source", args.source),
                     ("target", args.target), ("truth", args.truth),
                     ("seed", args.seed)):
        fr.insert(0, col, val)
    os.makedirs(args.results, exist_ok=True)
    p = args.out_prefix
    paths = [os.path.join(args.results, f"{p}_{args.tag}.csv"),
             os.path.join(args.results, f"{p}_perclass_{args.tag}.csv"),
             os.path.join(args.results, f"{p}_frontier_{args.tag}.csv")]
    for path in paths:
        if os.path.exists(path) and not args.overwrite:
            sys.exit(f"{path} exists; pass --overwrite or choose another "
                     "--tag. Stopping rather than clobbering a result.")
    out.to_csv(paths[0], index=False)
    pc.to_csv(paths[1], index=False)
    fr.to_csv(paths[2], index=False)

    show = ["test_set", "unattainable", "method", "marginal_all",
            "marginal_served", "unservable_frac", "avg_set_size",
            "mean_unattainable_classes",
            "worst_class_dev_common", "worst_class_common",
            "n_below_5pp_common", "n_common_classes", "ess",
            "oracle_alpha_matched", "oracle_marginal_matched",
            "oracle_set_size_matched", "set_size_ratio_matched",
            "legacypair_set_size_ratio"]
    show = [c for c in show if c in out.columns]
    print(f"\n{'=' * 100}\n{args.source} -> {args.target} ({args.axis}), "
          f"truth {args.truth}, {args.features}/{args.clf}, alpha "
          f"{args.alpha}, seed {args.seed}\n{'=' * 100}")
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(out[show].round(4).to_string(index=False))
        # [C5a] certified/uncertified split, headline set, exact every-class
        show2 = ["test_set", "unattainable", "method", "avg_set_size",
                 "avg_set_size_certified", "avg_set_size_uncertified",
                 "worst_class_dev_headline", "worst_class_headline",
                 "n_below_5pp_headline", "n_headline_classes",
                 "frac_target_unattainable_every_class_exact",
                 "n_every_class_closed_form_disagree",
                 "set_size_ratio_matched_valid"]
        show2 = [c for c in show2 if c in out.columns]
        print(out[show2].round(4).to_string(index=False))

    print("\nper-class calibration Kish ESS (weighted_labelfree) for classes "
          f"with >= {args.min_support} target points:")
    sel = pc[(pc.test_set == "full") & (pc.unattainable == rules[0])
             & (pc.method == "weighted_labelfree")
             & (pc.n_test >= args.min_support)]
    print(sel[["class", "n_cal", "cal_ess", "cal_ess_frac",
               "cal_max_weight_share", "n_test", "coverage",
               "unservable_frac", "in_common_support"]]
          .round(4).to_string(index=False))
    for path in paths:
        print(f"Wrote {path}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/analysis.pkl")
    ap.add_argument("--results", default="results")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--measure", default="baseline", choices=sorted(MEASURES))
    ap.add_argument("--min-votes", type=int, default=5)
    ap.add_argument("--min-frac", type=float, default=0.8)
    ap.add_argument("--min-support", type=int, default=30)
    ap.add_argument("--min-class-ess", type=float, default=100.0,
                    help="minimum per-class effective sample size of the "
                         "CALIBRATION weights for a class to count toward the "
                         "worst-class summary. Raw counts are not a valid "
                         "support criterion under reweighting: a class whose "
                         "calibration weights are degenerate has a threshold "
                         "set by a handful of effective points, however many "
                         "test points it has. 0 disables the floor.")
    ap.add_argument("--source", default="H1")
    ap.add_argument("--target", default="L1")
    ap.add_argument("--no-cv-shuffle", action="store_true",
                    help="reproduce the superseded run-blocked CV folds; "
                         "see domain_weights() docstring. Not for new results.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="matched")
    ap.add_argument("--plot", default="")
    ap.add_argument("--features", default="scores",
                    choices=["scores", "physical", "both"],
                    help="covariates given to the density-ratio estimator")
    ap.add_argument("--clf", default="logistic", choices=["logistic", "gbm"],
                    help="domain classifier; gbm separates 'features too weak' "
                         "from 'logistic regression too rigid'")
    ap.add_argument("--exclude-phys", default="",
                    help="comma-separated physical columns to leave out, for "
                         "isolating the effect of a single column")
    # ---- revision options (see the module docstring). Defaults keep the
    # historical behaviour and output files exactly.
    ap.add_argument("--truth", default="vol", choices=["vol", "agree"],
                    help="vol: volunteer plurality, no Dawid-Skene join (the "
                         "historical sample and the default). agree: the "
                         "agreement subset of cp_shift.py --truth agree, "
                         "built by the same filter sequence")
    ap.add_argument("--ds-labels", default="data/ds_labels.pkl")
    ap.add_argument("--axis", default="ifo", choices=["ifo", "run"],
                    help="column defining source/target, as in "
                         "transfer_curve.py; e.g. --axis run --source O3a "
                         "--target O3b")
    ap.add_argument("--unattainable", default=None,
                    choices=list(UNATTAINABLE_CHOICES) + ["both"],
                    help="one rule for an unattainable threshold, applied "
                         "identically to every method. refuse: the class is "
                         "not in the set and a point of that true class is a "
                         "miss. include: threshold +inf, the class is in the "
                         "set. both: evaluate the same weights under each. "
                         "UNSET (default): the historical per-method "
                         "behaviour, which is refuse for unweighted/oracle "
                         "and include for the weighted methods except for "
                         "classes with no calibration point (refuse); see "
                         "the module docstring for line references. Setting "
                         "it writes {out-prefix}_{tag}.csv, "
                         "{out-prefix}_perclass_{tag}.csv and "
                         "{out-prefix}_frontier_{tag}.csv instead of the "
                         "historical files")
    ap.add_argument("--out-prefix", default="rev_weighted_cp",
                    help="file prefix for the --unattainable outputs")
    ap.add_argument("--artifact-classes", default="Koi_Fish",
                    help="classes left out of the *_common_x worst-class "
                         "columns (Table 1 excludes Koi_Fish). The "
                         "*_common columns keep every class. "
                         "Used only with --unattainable")
    ap.add_argument("--overwrite", action="store_true",
                    help="allow --unattainable outputs to replace existing "
                         "files")
    # ---- clean-sample round (C5a). Opt-in; defaults change nothing.
    ap.add_argument("--expect-rows", type=int, default=None,
                    help="stop unless the loaded sample (after every label "
                         "filter, before the axis split) has exactly this "
                         "many rows, e.g. 150661 for --truth agree on "
                         "data/analysis_clean.pkl (166768 on "
                         "data/analysis.pkl). Unset: no check")
    ap.add_argument("--headline-min-n", type=int, default=500,
                    help="minimum source-calibration and target-test count "
                         "for a class to enter the headline worst-class set "
                         "(*_headline columns; --artifact-classes excluded). "
                         "Used only with --unattainable")
    args = ap.parse_args()

    phys_cols = list(PHYS)
    if args.exclude_phys:
        drop = [c.strip() for c in args.exclude_phys.split(",") if c.strip()]
        bad = [c for c in drop if c not in PHYS]
        if bad:
            sys.exit(f"--exclude-phys names non-physical columns {bad}. Stop.")
        phys_cols = [c for c in PHYS if c not in drop]
        print(f"physical columns excluded by request: {drop}")
    args.phys_cols_used = list(phys_cols)  # [C5a] recorded in the outputs

    print(f"seed = {args.seed}   alpha = {args.alpha}   truth = {args.truth}"
          f"   axis = {args.axis}   {args.source} -> {args.target}   "
          f"features = {args.features}   clf = {args.clf}   unattainable = "
          f"{args.unattainable or 'UNSET (historical per-method behaviour)'}")
    # load_table(truth='vol') selects exactly the rows the previous inline
    # filter did; it only adds the per-step counts.
    df = load_table(args.data, args.truth, args.min_votes, args.min_frac,
                    args.ds_labels)
    if args.expect_rows is not None:
        if len(df) != args.expect_rows:
            sys.exit(f"--expect-rows {args.expect_rows:,} but {args.data} "
                     f"with --truth {args.truth} gives {len(df):,} rows. "
                     "Stopping.")
        print(f"row count check passed: {len(df):,} rows from {args.data}")
    idx = {c: i for i, c in enumerate(CLASSES_22)}
    measure = MEASURES[args.measure]
    n_classes = len(CLASSES_22)

    src, tgt = split_axis(df, args.axis, args.source, args.target)
    src_s = src[CLASSES_22].to_numpy(float)
    src_y = src.truth.map(idx).to_numpy(int)
    tgt_s = tgt[CLASSES_22].to_numpy(float)
    tgt_y = tgt.truth.map(idx).to_numpy(int)
    print(f"source {args.source} n={len(src):,}   target {args.target} "
          f"n={len(tgt):,}   measure {args.measure}   alpha {args.alpha}")

    report_excluded_metadata(src, tgt, args.source, args.target)
    Xs, Xt, fnames = build_design(src, tgt, args.features, phys_cols)

    if args.unattainable is not None:
        if args.plot:
            print("--plot is ignored with --unattainable; figures for the "
                  "revision are drawn from the CSVs.")
        run_consistent(args, src, tgt, Xs, Xt, measure)
        return

    rows, percls = [], {}
    oks, devs, cal_effs, test_effs, unservs = {}, {}, {}, {}, {}

    def record(name, cond, marg, sup, extra, cal_eff, test_eff, unserv,
               marg_all=None):
        row, ok, dev = summarise(name, cond, marg, sup, args.alpha, extra,
                                 args.min_support, cal_eff, args.min_class_ess)
        # The weighted estimators count unservable test
        # points as misses while cp_shift.coverage excludes them. Both are
        # emitted so no cross-method comparison silently mixes the two.
        row["marginal_all"] = marg if marg_all is None else marg_all
        rows.append(row)
        percls[name] = cond
        oks[name], devs[name] = ok, dev
        cal_effs[name], test_effs[name] = cal_eff, test_eff
        unservs[name] = unserv

    # ---- 1. unweighted (the broken baseline)
    q, _ = mondrian_quantiles(src_s, src_y, n_classes, args.alpha, measure)
    cond, marg, sup, excl, marg_all = coverage(tgt_s, tgt_y, q, n_classes,
                                               measure)
    record("unweighted", cond, marg, sup,
           {"unservable_frac": excl / len(tgt_y),
            "domain_clf_acc": np.nan,
            "avg_set_size": avg_set_size(tgt_s, q, measure)},
           uniform_class_ess(src_y, n_classes),
           uniform_class_ess(tgt_y, n_classes),
           np.where(np.isnan(q), 1.0, 0.0), marg_all)

    # ---- 2. weighted, label-free domain classifier (deployable)
    w_s, w_t, acc = domain_weights(Xs, Xt, args.seed, args.clf,
                                   shuffle=not args.no_cv_shuffle)
    e = ess(w_s)
    print(f"domain classifier accuracy (source vs target): {acc:.3f}")
    print("source weight quantiles: "
          f"{np.round(np.quantile(w_s, [0, .25, .5, .75, 1]), 3)}")
    print(f"max source weight: {w_s.max():.6g}")
    print(f"effective sample size: {e:,.0f} of {len(w_s):,} "
          f"({100 * e / len(w_s):.3f}%)")
    cond, marg, sup, serv = weighted_mondrian_coverage(
        src_s, src_y, w_s, tgt_s, tgt_y, w_t, args.alpha, measure)
    record("weighted_labelfree", cond, marg, sup,
           {"unservable_frac": 1 - serv.mean(),
            "domain_clf_acc": acc, "ess": e,
            "ess_frac": e / len(w_s),
            "max_weight": float(w_s.max()),
            "avg_set_size": weighted_avg_set_size(
                src_s, src_y, w_s, tgt_s, w_t, args.alpha, measure)},
           class_ess(src_y, w_s, n_classes),
           class_ess(tgt_y, w_t, n_classes),
           class_unservable(tgt_y, serv, n_classes))

    # ---- 3. weighted, class-conditional weights (needs target labels)
    w_cc_s, w_cc_t = np.ones(len(src_y)), np.ones(len(tgt_y))
    accs = []
    for k in range(n_classes):
        cm, tm = src_y == k, tgt_y == k
        if cm.sum() < 50 or tm.sum() < 50:
            continue  # too few to fit a ratio; leave weight at 1
        ws, wt, ak = domain_weights(Xs[cm], Xt[tm], args.seed, args.clf,
                                    shuffle=not args.no_cv_shuffle)
        w_cc_s[cm], w_cc_t[tm] = ws, wt
        accs.append(ak)
    e_cc = ess(w_cc_s)
    print(f"class-conditional domain classifiers: {len(accs)} fitted, "
          f"mean accuracy {np.mean(accs):.3f}, ESS {e_cc:,.0f} "
          f"({100 * e_cc / len(w_cc_s):.3f}%)")
    cond, marg, sup, serv = weighted_mondrian_coverage(
        src_s, src_y, w_cc_s, tgt_s, tgt_y, w_cc_t, args.alpha, measure)
    record("weighted_classcond", cond, marg, sup,
           {"unservable_frac": 1 - serv.mean(),
            "domain_clf_acc": float(np.mean(accs)),
            "ess": e_cc, "ess_frac": e_cc / len(w_cc_s),
            "max_weight": float(w_cc_s.max()),
            "avg_set_size": weighted_avg_set_size(
                src_s, src_y, w_cc_s, tgt_s, w_cc_t, args.alpha, measure)},
           class_ess(src_y, w_cc_s, n_classes),
           class_ess(tgt_y, w_cc_t, n_classes),
           class_unservable(tgt_y, serv, n_classes))

    # ---- 4. oracle: calibrate on a disjoint half of the target
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(tgt))
    half = len(tgt) // 2
    ci, ti = perm[:half], perm[half:]
    q, _ = mondrian_quantiles(tgt_s[ci], tgt_y[ci], n_classes, args.alpha,
                              measure)
    cond, marg, sup, excl, marg_all = coverage(tgt_s[ti], tgt_y[ti], q,
                                               n_classes, measure)
    # The oracle splits the target in half, so its per-class calibration and
    # test counts are roughly half the class's target count. That is the
    # existing behaviour of --min-support and is left alone; it does mean the
    # ESS floor is stricter on the oracle than on the source-calibrated
    # estimators, which is reported rather than compensated for.
    record("oracle_target", cond, marg, sup,
           {"unservable_frac": excl / len(ti),
            "domain_clf_acc": np.nan,
            "avg_set_size": avg_set_size(tgt_s[ti], q, measure)},
           uniform_class_ess(tgt_y[ci], n_classes),
           uniform_class_ess(tgt_y[ti], n_classes),
           np.where(np.isnan(q), 1.0, 0.0), marg_all)

    common = add_common_support(rows, oks, devs, args.min_support,
                                args.min_class_ess)

    out = pd.DataFrame(rows)
    out.insert(0, "features", args.features)
    out.insert(1, "clf", args.clf)
    out.insert(2, "n_design_cols", Xs.shape[1])
    out.insert(3, "source", args.source)
    out.insert(4, "target", args.target)
    os.makedirs(args.results, exist_ok=True)
    out.to_csv(os.path.join(args.results, f"weighted_cp_{args.tag}.csv"),
               index=False)
    print(f"\n{'='*88}")
    print(out.round(4).to_string(index=False))
    print(f"{'='*88}")

    methods = [r["method"] for r in rows]
    pc = pd.DataFrame(percls, index=CLASSES_22)
    pc["n_target"] = np.bincount(tgt_y, minlength=n_classes)
    for m in methods:
        pc[f"{m}__cal_ess"] = cal_effs[m]
        pc[f"{m}__test_ess"] = test_effs[m]
        pc[f"{m}__unserv"] = unservs[m]
        pc[f"{m}__scored"] = oks[m]
    pc["in_common_support"] = common
    pc = pc[pc.n_target >= args.min_support].sort_values("unweighted")
    pc.to_csv(os.path.join(args.results,
                           f"weighted_cp_perclass_{args.tag}.csv"))

    short = {"unweighted": "u", "weighted_labelfree": "lf",
             "weighted_classcond": "cc", "oracle_target": "or"}
    print("\nper-class coverage (classes with >= "
          f"{args.min_support} target points). '*' after a coverage value "
          f"means that class fell below the --min-class-ess {args.min_class_ess:g} "
          "floor\non the CALIBRATION weights for that method (or below "
          "--min-support) and was excluded from that method's worst-class "
          "summary:")
    disp = pd.DataFrame(index=pc.index)
    disp["n_target"] = pc.n_target
    for m in methods:
        disp[short[m]] = [
            f"{v:.4f}{'' if s else ' *'}" if np.isfinite(v) else "  NaN *"
            for v, s in zip(pc[m], pc[f"{m}__scored"])]
    disp["common"] = np.where(pc.in_common_support, "yes", "-")
    print(disp.to_string())

    print("\nper-class effective sample size of the CALIBRATION weights "
          "(this is what the floor gates on;\nthe threshold for a class is a "
          "weighted quantile over exactly these points):")
    ce = pd.DataFrame({short[m]: cal_effs[m] for m in methods},
                      index=CLASSES_22).loc[pc.index]
    ce.insert(0, "n_target", pc.n_target)
    print(ce.round(1).to_string())

    print("\nper-class effective sample size of the TEST weights, and the "
          "per-class fraction of test\npoints served an all-labels set. "
          "cond[k] is a plain mean over the class's test points, so the test\n"
          "ESS is a weight-concentration diagnostic, not the estimator's "
          "effective n -- it is reported,\nnot gated on:")
    te = pd.DataFrame(index=pc.index)
    te["n_target"] = pc.n_target
    for m in methods:
        te[f"{short[m]}_ess"] = np.asarray(test_effs[m])[
            [CLASSES_22.index(c) for c in pc.index]]
        te[f"{short[m]}_uns"] = np.asarray(unservs[m])[
            [CLASSES_22.index(c) for c in pc.index]]
    print(te.round(3).to_string())

    dropped = {m: [(c, float(cal_effs[m][CLASSES_22.index(c)]))
                   for c in pc.index
                   if not pc.loc[c, f"{m}__scored"]] for m in methods}
    print(f"\nclasses excluded from each method's worst-class summary "
          f"(--min-support {args.min_support}, --min-class-ess "
          f"{args.min_class_ess:g}), with calibration ESS:")
    for m in methods:
        if dropped[m]:
            print(f"  {m:20s} " + ", ".join(f"{c} (cal ESS {e:,.1f})"
                                            for c, e in dropped[m]))
        else:
            print(f"  {m:20s} none")
    print(f"\ncommon support: {int(common.sum())} classes -> "
          f"{sorted(np.array(CLASSES_22)[common].tolist())}")

    if args.plot:
        fr = oracle_frontier(tgt_s, tgt_y, args.seed, n_classes, measure,
                             [0.02, 0.03, 0.04, 0.05, 0.064, 0.08, 0.1,
                              0.13, 0.16, 0.2])
        print("\noracle efficiency frontier (marginal, set size, alpha):")
        for m, z, a in fr:
            print(f"  alpha {a:<6} marginal {m:.4f}   mean set size {z:.3f}")
        # Persist it: paper_figures.py draws this rather than recomputing, so
        # the figure cannot drift from the numbers in the text.
        pd.DataFrame(fr, columns=["marginal", "avg_set_size", "alpha"]).to_csv(
            os.path.join(args.results, "oracle_frontier.csv"), index=False)
        # Collect every other weighted configuration already on disk so the
        # figure shows the full efficiency spread, not one chosen point.
        spread = []
        for g in sorted(glob.glob(os.path.join(args.results,
                                               "weighted_cp_cvfix_*.csv"))):
            if "perclass" in g or "reverse" in g or "rev" in g:
                continue
            try:
                w = pd.read_csv(g)
                w = w[w.method == "weighted_labelfree"]
                if len(w) and np.isfinite(w.avg_set_size.iloc[0]):
                    spread.append((float(w.marginal.iloc[0]),
                                   float(w.avg_set_size.iloc[0])))
            except Exception as e:
                print(f"  (skipped {g}: {e})")
        print(f"efficiency spread: {len(spread)} weighted configurations")
        plot(out, pc, args.alpha, args.plot, args.source, args.target,
             args.measure, fr, spread)


def oracle_frontier(tgt_s, tgt_y, seed, n_classes, measure, alphas):
    """
    Set size vs realised coverage for target calibration, swept over alpha.

    This is the fair comparator for the efficiency claim. Weighted CP
    over-covers, and set size grows with coverage, so pointing at its larger
    sets while it sits at a higher coverage than the oracle proves nothing.
    The frontier answers the real question: at the coverage weighted CP
    actually achieves, how large do target-calibrated sets need to be?
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(tgt_y))
    half = len(tgt_y) // 2
    ci, ti = perm[:half], perm[half:]
    out = []
    for a in alphas:
        q, _ = mondrian_quantiles(tgt_s[ci], tgt_y[ci], n_classes, a, measure)
        _, marg, _, _, _ = coverage(tgt_s[ti], tgt_y[ti], q, n_classes,
                                    measure)
        out.append((marg, avg_set_size(tgt_s[ti], q, measure), a))
    return sorted(out)


def plot(summary, perclass, alpha, out, source, target, measure,
         frontier=None, spread=None):
    """
    Three panels, because the conclusion is a trade-off and a two-panel
    coverage-only figure asserted the opposite conclusion for two revisions.

      left   per-class coverage by method
      middle worst-class deviation (the coverage argument)
      right  coverage vs mean set size (the efficiency argument)

    The right panel is the load-bearing one. Weighted CP reaches nominal
    coverage; it does so by returning prediction sets several times larger
    than target calibration needs, and that is only visible here.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = ["unweighted", "weighted_labelfree", "weighted_classcond",
               "oracle_target"]
    nice = {"unweighted": "unweighted\n(source cal)",
            "weighted_labelfree": "weighted\n(label-free w)",
            "weighted_classcond": "weighted\n(class-cond. w)",
            "oracle_target": "oracle\n(target cal)"}
    colors = ["C3", "C1", "C4", "C0"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8),
                             gridspec_kw={"width_ratios": [2.0, 1.0, 1.25]})
    y = np.arange(len(perclass))
    for m, c in zip(methods, colors):
        axes[0].scatter(perclass[m], y, s=36, color=c,
                        label=nice[m].replace("\n", " "), alpha=0.85, zorder=3)
    axes[0].axvline(1 - alpha, color="k", ls="--", lw=1.2,
                    label=f"nominal {1 - alpha:.2f}")
    axes[0].set_yticks(y)
    # Mark classes the ESS floor removed from the label-free summary: their
    # coverage is plotted but is not evidence, and the figure must not imply
    # otherwise.
    scored = perclass.get("weighted_labelfree__scored")
    labels = []
    for i, n in zip(perclass.index, perclass.n_target):
        mark = "" if scored is None or bool(scored.loc[i]) else " *"
        labels.append(f"{i}  ({n:,}){mark}")
    axes[0].set_yticklabels(labels, fontsize=7)
    axes[0].set_xlabel("label-conditional coverage")
    axes[0].legend(fontsize=7, loc="lower left")
    axes[0].grid(axis="x", alpha=0.3)
    axes[0].set_title("per-class coverage by method\n"
                      "* below the per-class ESS floor: not evidence",
                      fontsize=9)

    s = summary.set_index("method")
    vals = [s.loc[m, "worst_class_dev"] for m in methods]
    axes[1].bar(range(len(methods)), vals, color=colors)
    axes[1].axhline(0, color="k", lw=1)
    axes[1].axhline(-0.05, color="gray", ls=":", lw=1)
    axes[1].set_xticks(range(len(methods)))
    axes[1].set_xticklabels([nice[m] for m in methods], fontsize=7)
    axes[1].set_ylabel("worst label-conditional deviation")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].set_title("coverage: weighted is fine", fontsize=10)

    n_lab = len(CLASSES_22)
    for m, c in zip(methods, colors):
        axes[2].scatter(s.loc[m, "marginal"], s.loc[m, "avg_set_size"],
                        s=150, color=c, zorder=3,
                        label=nice[m].replace("\n", " "))
    # Every weighted configuration, so the efficiency argument does not rest on
    # whichever one happens to be plotted. The text quotes the most EFFICIENT
    # configuration attaining nominal (scores/gbm); showing only the most
    # accurate one (both/gbm) would overstate the gap.
    if spread:
        sx = [p[0] for p in spread]
        sy = [p[1] for p in spread]
        axes[2].scatter(sx, sy, s=42, facecolors="none", edgecolors="C1",
                        lw=1.3, zorder=2,
                        label="other weighted configs")
    if frontier:
        fx, fy = [p[0] for p in frontier], [p[1] for p in frontier]
        axes[2].plot(fx, fy, color="C0", lw=1.4, ls="-", alpha=0.55, zorder=2,
                     label="oracle frontier (sweep $\\alpha$)")
        # Annotate the oracle point at the weighted method's realised coverage:
        # the like-for-like comparison the frontier exists to supply.
        wm = s.loc["weighted_labelfree", "marginal"]
        k = int(np.argmin([abs(v - wm) for v in fx]))
        axes[2].annotate(f"oracle at matched\ncoverage: {fy[k]:.2f} labels",
                         xy=(fx[k], fy[k]), xytext=(0.30, 0.55),
                         textcoords="axes fraction", fontsize=7.5,
                         arrowprops=dict(arrowstyle="->", lw=1.0, color="C0"))
    axes[2].axvline(1 - alpha, color="k", ls="--", lw=1.2)
    axes[2].axhline(1.0, color="gray", ls=":", lw=1)
    axes[2].set_xlabel("marginal coverage")
    axes[2].set_ylabel(f"mean prediction-set size (of {n_lab})")
    axes[2].legend(fontsize=7, loc="upper left")
    axes[2].grid(alpha=0.3)
    axes[2].set_title("efficiency\n"
                      "(down-right is better)", fontsize=9)

    fig.suptitle(f"Weighted CP: coverage and prediction-set size, "
                 f"{source} -> {target}, {measure}, "
                 f"$\\alpha$ = {alpha}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
