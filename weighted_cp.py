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
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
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


def main():
    ap = argparse.ArgumentParser()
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
    args = ap.parse_args()

    phys_cols = list(PHYS)
    if args.exclude_phys:
        drop = [c.strip() for c in args.exclude_phys.split(",") if c.strip()]
        bad = [c for c in drop if c not in PHYS]
        if bad:
            sys.exit(f"--exclude-phys names non-physical columns {bad}. Stop.")
        phys_cols = [c for c in PHYS if c not in drop]
        print(f"physical columns excluded by request: {drop}")

    df = pd.read_pickle(args.data)
    df = df[df.vol_label.notna() & df.vol_label.isin(CLASSES_22)]
    df = df[(df.vol_votes >= args.min_votes)
            & (df.vol_frac >= args.min_frac)].copy()
    df["truth"] = df.vol_label
    idx = {c: i for i, c in enumerate(CLASSES_22)}
    measure = MEASURES[args.measure]
    n_classes = len(CLASSES_22)

    src = df[df.ifo == args.source]
    tgt = df[df.ifo == args.target]
    if src.empty or tgt.empty:
        sys.exit(f"empty source/target: {df.ifo.unique()}")
    src_s = src[CLASSES_22].to_numpy(float)
    src_y = src.truth.map(idx).to_numpy(int)
    tgt_s = tgt[CLASSES_22].to_numpy(float)
    tgt_y = tgt.truth.map(idx).to_numpy(int)
    print(f"source {args.source} n={len(src):,}   target {args.target} "
          f"n={len(tgt):,}   measure {args.measure}   alpha {args.alpha}")

    report_excluded_metadata(src, tgt, args.source, args.target)
    Xs, Xt, fnames = build_design(src, tgt, args.features, phys_cols)

    rows, percls = [], {}
    oks, devs, cal_effs, test_effs, unservs = {}, {}, {}, {}, {}

    def record(name, cond, marg, sup, extra, cal_eff, test_eff, unserv,
               marg_all=None):
        row, ok, dev = summarise(name, cond, marg, sup, args.alpha, extra,
                                 args.min_support, cal_eff, args.min_class_ess)
        # See FINDINGS 10.3: the weighted estimators count unservable test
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
    axes[2].set_title("efficiency: and this is why it loses\n"
                      "(down-right is better)", fontsize=9)

    fig.suptitle(f"Weighted CP restores coverage by inflating prediction sets: "
                 f"{source} -> {target}, {measure}, "
                 f"$\\alpha$ = {alpha}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
