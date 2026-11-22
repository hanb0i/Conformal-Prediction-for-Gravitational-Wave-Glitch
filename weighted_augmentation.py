"""
Weighted augmentation: the fair "use both" comparator for the transfer curve.

transfer_curve.py compares two uses of n labelled target-domain glitches:

  augmented     all source points PLUS the n target points, UNWEIGHTED
  target_only   the n target points alone

A reviewer pointed out that unweighted pooling is an easy opponent: the
calibration set is a source/target mixture while the test point comes from the
target, so the pooled Mondrian quantile is calibrated to the wrong
distribution by construction. The principled way to "use both" is to reweight
the pooled calibration set to the target (Tibshirani et al. 2019). This script
adds that estimator and evaluates it on exactly the test sets and target draws
of transfer_curve.py.

  weighted_aug  calibration = all source + n target points. If the calibration
                set is treated as a sample from the mixture
                    p_mix = pi_s p_s + pi_t p_t,
                pi = calibration proportions (pi_t = n / (n_source + n)), the
                test point is from p_t and the covariate-shift ratio is
                    w(x) = p_t(x) / p_mix(x) = r(x) / (pi_s + pi_t r(x)),
                with r(x) = p_t(x)/p_s(x) from a cross-fitted source-vs-target
                domain classifier (weighted_cp.domain_weights: shuffled
                StratifiedKFold, cv=3, odds prior-corrected). Every calibration
                point and the test point get w(x). Note w <= 1/pi_t, so any
                n > 0 bounds the weights, which is the reason this estimator
                might beat both of its parents.
                At n = 0, pi_t = 0 and w = r: this IS weighted source-only CP
                (the paper's weighted_labelfree), so the n = 0 row of
                weighted_aug is the "weighted source-only" reference.

Under P(y|x) invariance the class-conditional ratio p_t(x|k)/p_mix(x|k) is
w(x) times a class constant, and the weighted quantile is invariant to that
constant (it scales the calibration and test weights alike), so the marginal
w(x) is the right weight for the Mondrian construction. The calibration set is
a STRATIFIED sample (fixed n_source, n), not iid from p_mix; the mixture ratio
is the standard approximation for that and is exact in the iid-mixture model.

Mondrian weighted quantile (Tibshirani et al. 2019, eq. 3), per class k: with
sorted class-k calibration scores s_(i), weights w_(i), and a test point of
weight w(x), the threshold is the smallest s_(j) with
    sum_{i<=j} w_(i) >= (1 - alpha) * (sum_i w_(i) + w(x)).
The test-point weight is in the normaliser, so the threshold is per test point.
If no j qualifies (including n_k = 0) the threshold is infinite. With unit
weights this reduces exactly to cp_shift.mondrian_quantiles, which is checked
at runtime on every unweighted evaluation.

Which target rows train the domain classifier (--weight-fit)
------------------------------------------------------------
  all   (default) source covariates vs the covariates of EVERY target row in
        the analysis sample, labels never used -- exactly what
        weighted_cp.py's deployable estimator does. Each row's r is an
        out-of-fold prediction. Test-row covariates are used (unlabelled);
        test-row labels are not. Fitted once per axis, shared by all seeds.
  pool  per seed, source vs the target POOL half only (the half the n
        labelled points are drawn from); test rows are never seen by the
        domain classifier and get the mean of the three fold models'
        predictions. A sensitivity check that the "all" choice does not leak.

Three coverage conventions, never mixed
---------------------------------------
A test point is UNSERVABLE when its true class has no finite threshold (for
the weighted methods: no finite threshold at that point's own weight).
  marg_served  coverage over servable test points only (cp_shift `marginal`;
               transfer_curve.py's `marginal`)
  marg_miss    unservable points counted as misses (cp_shift `marginal_all`;
               "refusal as miss")
  marg_inf     unservable points counted as covered, i.e. the standard
               infinite-threshold convention in which the class enters every
               prediction set (what weighted_cp.weighted_mondrian_coverage
               computes)
and two set-size conventions:
  set_size_refuse  classes with no finite threshold at x are left out of x's
                   set (cp_shift.avg_set_size, transfer_curve.py `set_size`)
  set_size_inf     they are included in x's set
  set_size_refuse0 set_size_refuse with "no class served at all" counted as
                   an empty set (size 0) instead of NaN [added by verifier:
                   the NaN rows were silently left out of seed means]
Worst class is reported three ways:
  worst_dev         served-only per-class coverage over classes with
                    >= --min-support SERVABLE test points. For the unweighted
                    methods this is exactly transfer_curve.py's worst_dev.
                    worst_dev_common restricts it to the classes every method
                    scored at the same (n, seed).
  worst_dev_miss    per-class coverage with refusals as misses, over classes
                    with >= --min-support test points
  worst_dev_inf     per-class coverage with infinite thresholds as covered,
                    same classes. This is the convention under which weighted
                    CP's guarantee is stated.

Every augmented / target_only number is checked against the existing
results/transfer_curve_agree*.csv to 1e-12 when the arguments match the ones
that produced it, which proves the test sets and the target draws are the
same as transfer_curve.py's.

Round 2: the cleaned sample (agent C6)
--------------------------------------
Additive changes; with --exclude-phys none, --prefix rev_E3c_ and the default
--data every round-1 number is reproduced unchanged.
  --data data/analysis_clean.pkl   the cleaned table (clean_sample.py). The
                   expected agreement-subset count follows the table's file
                   name (166,768 for analysis.pkl, 150,661 for
                   analysis_clean.pkl; --expect-rows overrides) and is
                   asserted, with the per-detector counts.
  --exclude-phys   physical columns left out of the domain classifier. The
                   DEFAULT IS NOW q_value: it carries a 1e20 missing-value
                   code that differs between detectors, so it can separate
                   them trivially. `none` keeps all seven (round 1).
  --prefix         output file prefix (round 1 rev_E3c_, round 2 rev_C6_).
                   Existing files are never overwritten without --overwrite.
  --ref-csv        the transfer_curve.py --truth agree CSV for the same data
                   and axis. Defaults to round 1's file only for the default
                   --data; for any other table it must be given, or the split
                   check is recorded as "missing". The check now also covers
                   transfer_curve.py's additive columns (marginal_all,
                   marginal_inf, set_size_inf, worst_dev_all/_inf,
                   n_below_5pp_all/_inf, and with --extended set_size_cert /
                   set_size_uncert) when they are present.
New per-run columns (the round-1 columns are unchanged):
  set_size_cert    labels in x's set whose class has a finite threshold at x
                   (= set_size_refuse0, "nothing served" counted as empty)
  set_size_uncert  labels in x's set only through an infinite threshold;
                   set_size_inf = set_size_cert + set_size_uncert
  worstH_inf / worstH_miss (+ class, nbH_*)   worst class and classes > 5pp
                   low over the axis's HEADLINE-ELIGIBLE set: classes with
                   >= --headline-min source rows and >= --headline-min target
                   rows, Koi_Fish excluded. The set is fixed
                   per axis, so it is a common support set for every method,
                   n and seed.
Per axis the run also writes <prefix>headline_<axis>.csv: source-only
(unweighted, all source) Mondrian CP tested on the WHOLE target, per class,
with the headline worst class (lowest coverage among the eligible set)
marked -- the paper's Table 1 rule, recomputed on whatever --data is given.

--report (after the four axes have run; reads only CSVs) writes
  <prefix>table[_<tag>].csv     per (axis, method, n): seed mean / sd / count
                                of every metric under (I) and (R), set size as
                                certified + uncertified, (S) for reference
  <prefix>verdicts[_<tag>].csv  paired same-seed WA - TO (and WA - aug) per
                                (axis, n, convention, metric), with a verdict
  <prefix>named[_<tag>].csv     per-class coverage of the headline class and
                                the always-reported classes, with paired
                                WA - TO differences
  <prefix>headline_all.csv      the headline worst class of every axis
  figs_rev/C6_weighted_augmentation_{I,R}.{png,pdf} and _h1l1_I
Verdict rule (fixed before the round-2 numbers were looked at). Comparisons
are always within ONE convention, (I) with (I) and (R) with (R), and always
paired by seed on the same test half:
  coverage metrics (marginal; worst class on the >= --min-support test-point
  set; worst class on the headline-eligible set) are compared by SHORTFALL
  below nominal, max(0, (1 - alpha) - coverage), so coverage above nominal is
  not a virtue (under (I) small-n target-only can over-cover trivially
  through infinite thresholds). Set size is the (I) set (certified +
  uncertified) or the
  (R) set (certified only, "nothing served" = empty set). For each metric,
  d = WA - TO per seed (lower is better after the shortfall transform);
  WA wins if mean d < -tol and WA is better in >= 4 of 5 seeds, TO wins
  symmetrically, otherwise "tie". tol: 0.005 marginal, 0.02 worst class,
  0.1 labels set size, 0.5 classes for the >5pp-low counts.

Usage:
    python3 weighted_augmentation.py --axis-pair h1_l1
    python3 weighted_augmentation.py --axis-pair l1_h1
    python3 weighted_augmentation.py --figure      # from the CSVs on disk
    python3 weighted_augmentation.py --data data/analysis_clean.pkl \\
        --axis-pair h1_l1 --prefix rev_C6_ \\
        --ref-csv results/rev_C6_tcx_h1_l1.csv
    python3 weighted_augmentation.py --report --prefix rev_C6_
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

from cp_shift import (CLASSES_22, MEASURES, mondrian_quantiles, coverage,
                      avg_set_size)
# weighted_cp.py is imported, never edited: the design matrix, classifier and
# cross-fitted ratio are the paper's, so the n = 0 point of weighted_aug is the
# paper's weighted estimator on this sample.
from weighted_cp import (PHYS, build_design, make_clf, domain_weights, ess)
from sklearn.model_selection import StratifiedKFold

# Copied from transfer_curve.py (not imported: that file is being edited by
# another agent, and the grid must not move under this script).
GRID = [0, 25, 50, 100, 200, 400, 800, 1600, 3200, 6400, 12800, 25600, 51200]

AXES = {
    "h1_l1": ("ifo", "H1", "L1"),
    "l1_h1": ("ifo", "L1", "H1"),
    "o3a_o3b": ("run", "O3a", "O3b"),
    "o1_o2": ("run", "O1", "O2"),
}
# transfer_curve.py --truth agree outputs for the same axis, used to prove the
# splits and draws are identical (see check_against_reference).
REF_CSV = {
    "h1_l1": "transfer_curve_agree.csv",
    "l1_h1": "transfer_curve_agree_reverse.csv",
    "o3a_o3b": "transfer_curve_agree_o3a_o3b.csv",
    "o1_o2": "transfer_curve_agree_o1_o2.csv",
}
AGREE_N = 166_768
# Expected agreement-subset size and per-detector counts, keyed by the file
# name of --data (round 2: the cleaned table from clean_sample.py).
AGREE_EXPECT = {
    "analysis.pkl": (166_768, {"H1": 93_122, "L1": 73_646}),
    "analysis_clean.pkl": (150_661, {"H1": 81_152, "L1": 69_509}),
}
METHODS = ["augmented", "target_only", "weighted_aug"]
# Classes the revised paper always reports, per axis, besides the headline
# worst class that is determined afresh on the data given.
NAMED = {"h1_l1": ["Blip", "Power_Line"], "l1_h1": ["Whistle"],
         "o3a_o3b": ["Low_Frequency_Lines"], "o1_o2": ["Low_Frequency_Burst"]}
HEADLINE_EXCLUDE = ["Koi_Fish"]            # headline worst-class rule


# ------------------------------------------------------------------- loading

def load_agreement(data, ds_labels, min_votes, min_frac, expect=None):
    """
    The cp_shift.py --truth agree path, step for step, with row counts.

    Order of operations is cp_shift.main's: inner-join DS labels, drop
    non-scoreable DS argmax, drop plurality/DS disagreement, require a vote
    label, vote-count and plurality-fraction filters, then drop labels with no
    score column.
    """
    df = pd.read_pickle(data)
    print(f"rows in analysis table: {len(df):,}")
    if not df.gravityspy_id.is_unique:
        sys.exit("gravityspy_id is not unique in the analysis table. Stopping.")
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
    print(f"dropped {n1 - len(df):,} rows whose DS argmax has no score column")
    n2 = len(df)
    df = df[df.vol_label == df.ds_label22]
    print(f"dropped {n2 - len(df):,} rows where plurality and DS disagree; "
          f"{len(df):,} remain")
    n3 = len(df)
    df = df[df.vol_label.notna()]
    print(f"dropped {n3 - len(df):,} rows with no volunteer label")
    n4 = len(df)
    df = df[df.vol_votes >= min_votes]
    print(f"dropped {n4 - len(df):,} rows with < {min_votes} volunteer votes")
    n5 = len(df)
    df = df[df.vol_frac >= min_frac]
    print(f"dropped {n5 - len(df):,} rows with plurality fraction < {min_frac}")
    n6 = len(df)
    df = df[df.vol_label.isin(CLASSES_22)].copy()
    print(f"dropped {n6 - len(df):,} rows whose label has no score column")
    df["truth"] = df.vol_label
    print(f"agreement subset: {len(df):,} rows   by detector: "
          + ", ".join(f"{k} {v:,}" for k, v in df.groupby("ifo").size().items()))
    # The expected count depends on which table was loaded (round 2 adds the
    # cleaned table); `expect` is (total, {ifo: count}) or (total, None).
    if min_votes == 5 and min_frac == 0.8:
        if expect is None:
            print(f"WARNING: no expected agreement count for {data}; "
                  "count NOT asserted (pass --expect-rows)")
        else:
            total, by_ifo = expect
            if len(df) != total:
                sys.exit(f"agreement subset has {len(df):,} rows, expected "
                         f"{total:,} for {data}. Stopping.")
            if by_ifo is not None:
                got = df.groupby("ifo").size().to_dict()
                if got != by_ifo:
                    sys.exit(f"per-detector counts {got} differ from the "
                             f"expected {by_ifo}. Stopping.")
            print(f"agreement count {len(df):,} matches the expected value "
                  f"for {os.path.basename(data)}")
    return df


def transfer_curve_order(data, ds_labels, min_votes, min_frac):
    """
    The row order transfer_curve.py --truth agree produces (its filters run in
    a different order from cp_shift's). Only the gravityspy_id sequence is
    returned; main() asserts it equals load_agreement's, because the per-seed
    permutation indexes rows by POSITION.
    """
    df = pd.read_pickle(data)
    df = df[df.vol_label.notna() & df.vol_label.isin(CLASSES_22)]
    ds = pd.read_pickle(ds_labels)
    df = df.merge(ds[["gravityspy_id", "ds_label22", "ds_scoreable"]],
                  on="gravityspy_id", how="inner")
    df = df[df.ds_scoreable & (df.vol_label == df.ds_label22)]
    df = df[(df.vol_votes >= min_votes) & (df.vol_frac >= min_frac)]
    return df


# ------------------------------------------------------------ density ratio

def crossfit_ratio_pool(Xs, Xp, Xtest, seed, clf_kind, cv=3):
    """
    r = p_t/p_s from a domain classifier fitted on source (0) vs target pool
    (1) only, cross-fitted exactly as weighted_cp.domain_weights (shuffled
    StratifiedKFold, same seed, same clip, same prior correction). The test
    rows are never in any training fold; they get the mean of the cv fold
    models' probabilities. Returns (r_source, r_pool, r_test, accuracy).
    """
    X = np.vstack([Xs, Xp])
    y = np.concatenate([np.zeros(len(Xs)), np.ones(len(Xp))])
    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
    p = np.empty(len(y))
    p_test = np.zeros(len(Xtest))
    for tr, te in splitter.split(X, y):
        clf = make_clf(clf_kind, seed)
        clf.fit(X[tr], y[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
        p_test += clf.predict_proba(Xtest)[:, 1] / cv
    acc = float(((p > 0.5) == (y == 1)).mean())
    prior = len(Xs) / len(Xp)
    odds = lambda q: (np.clip(q, 1e-6, 1 - 1e-6)
                      / (1 - np.clip(q, 1e-6, 1 - 1e-6))) * prior
    r = odds(p)
    return r[:len(Xs)], r[len(Xs):], odds(p_test), acc


def mixture_weight(r, pi_s, pi_t):
    """w = p_t/p_mix = r / (pi_s + pi_t r). pi_t = 0 returns r exactly."""
    return r / (pi_s + pi_t * r)


def phys_columns(exclude):
    """weighted_cp.PHYS minus the comma-separated `exclude` ('none' = keep
    all seven). Unknown names stop the run."""
    if exclude in ("", "none"):
        return list(PHYS)
    drop = [c.strip() for c in exclude.split(",") if c.strip()]
    bad = [c for c in drop if c not in PHYS]
    if bad:
        sys.exit(f"--exclude-phys names non-physical columns {bad}. Stopping.")
    return [c for c in PHYS if c not in drop]


def headline(src_s, src_y, tgt_s, tgt_y, alpha, measure, hmin, axis_pair):
    """
    The paper's Table 1 worst-class rule, recomputed on the data given:
    source-only unweighted Mondrian CP calibrated on ALL source rows, tested
    on the WHOLE target. Eligible classes have >= hmin source (calibration)
    rows and >= hmin target (test) rows and are not in HEADLINE_EXCLUDE; the
    headline class is the eligible class with the lowest coverage. Every
    eligible class has a finite threshold (hmin >> 1/alpha), so the three
    coverage conventions agree on it.

    Returns (per-class DataFrame, boolean eligibility mask over CLASSES_22).
    """
    K = len(CLASSES_22)
    q, n_cal = mondrian_quantiles(src_s, src_y, K, alpha, measure)
    cond, marg, support, excl, marg_all = coverage(tgt_s, tgt_y, q, K,
                                                   measure)
    names = np.array(CLASSES_22)
    elig = ((n_cal >= hmin) & (support >= hmin)
            & ~np.isin(names, HEADLINE_EXCLUDE))
    if np.isnan(cond[elig]).any():
        sys.exit("an eligible headline class has no finite threshold. "
                 "Stopping.")
    if not elig.any():
        sys.exit(f"no class has >= {hmin} source and target rows. Stopping.")
    dev = cond - (1 - alpha)
    i_worst = int(np.flatnonzero(elig)[np.argmin(dev[elig])])
    rank = np.full(K, np.nan)
    order = np.flatnonzero(elig)[np.argsort(dev[elig], kind="stable")]
    rank[order] = np.arange(1, len(order) + 1)
    out = pd.DataFrame({
        "axis": axis_pair, "class": names, "n_cal_source": n_cal,
        "n_test_target": support, "q_source": q, "coverage": cond,
        "dev": dev, "eligible": elig, "excluded_by_rule":
        np.isin(names, HEADLINE_EXCLUDE), "rank_eligible": rank,
        "headline_worst": np.arange(K) == i_worst,
        "named": np.isin(names, NAMED.get(axis_pair, [])),
        "marginal_served": marg, "marginal_miss": marg_all,
        "unservable_frac": excl / len(tgt_y), "alpha": alpha,
        "headline_min": hmin,
    })
    print(f"headline worst class (source-only on the whole target, >= {hmin} "
          f"cal and test, excl. {HEADLINE_EXCLUDE}): {names[i_worst]} "
          f"coverage {cond[i_worst]:.4f} (n_cal {n_cal[i_worst]:,}, n_test "
          f"{support[i_worst]:,}); {int(elig.sum())} eligible classes; "
          f"marginal {marg:.4f}, unservable {excl / len(tgt_y):.4f}")
    for c in NAMED.get(axis_pair, []):
        k = CLASSES_22.index(c)
        print(f"  named {c}: coverage {cond[k]:.4f} (n_cal {n_cal[k]:,}, "
              f"n_test {support[k]:,}, eligible {bool(elig[k])})")
    return out, elig


# --------------------------------------------------------------- evaluation

def evaluate(cal_s, cal_y, cal_w, test_s, test_y, test_w, alpha, measure,
             min_support, hset=None):
    """
    Weighted Mondrian CP, every convention at once. Unit weights give the
    unweighted Mondrian construction exactly (checked by the caller).

    `hset` (boolean over CLASSES_22, round 2) is the axis's fixed
    headline-eligible class set; the worstH_* columns are the worst class and
    the count of classes > 5pp low over it, under (I) and (R).

    Returns (summary dict, per-class dict of arrays).
    """
    K = len(CLASSES_22)
    nt = len(test_y)
    covered = np.zeros(nt, dtype=bool)      # true label in set AND finite
    servable = np.zeros(nt, dtype=bool)     # true-class threshold finite
    size_refuse = np.zeros(nt)
    size_inf = np.zeros(nt)
    n_cal_k = np.zeros(K, dtype=int)
    cal_ess_k = np.zeros(K)
    for k in range(K):
        cm = cal_y == k
        n_cal_k[k] = int(cm.sum())
        a_test = measure(test_s, k)
        if n_cal_k[k] == 0:
            # Quantile of delta_inf alone: infinite for every test point.
            size_inf += 1
            continue
        s = measure(cal_s[cm], k)
        w = cal_w[cm]
        order = np.argsort(s, kind="stable")
        s, w = s[order], w[order]
        cw = np.cumsum(w)
        cal_ess_k[k] = ess(w)
        need = (1 - alpha) * (cw[-1] + test_w)
        j = np.searchsorted(cw, need, side="left")
        finite = j < len(s)
        q = np.where(finite, s[np.minimum(j, len(s) - 1)], np.inf)
        inset = a_test <= q
        size_inf += inset
        size_refuse += inset & finite
        tm = test_y == k
        servable[tm] = finite[tm]
        covered[tm] = inset[tm] & finite[tm]

    support = np.bincount(test_y, minlength=K)
    hits = np.bincount(test_y, weights=covered, minlength=K)
    n_serv = np.bincount(test_y, weights=servable, minlength=K)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov_served = np.where(n_serv > 0, hits / n_serv, np.nan)
        cov_miss = np.where(support > 0, hits / support, np.nan)
        cov_inf = np.where(support > 0, (hits + support - n_serv) / support,
                           np.nan)
        unserv_k = np.where(support > 0, 1 - n_serv / support, np.nan)

    # Served-only per-class coverage needs >= min_support SERVABLE points: a
    # weighted method can serve a handful of a class's points (the ones with
    # small w(x)) and the mean over those few is noise, not a coverage figure.
    # For unit weights servability is all-or-nothing per class, so this is
    # exactly transfer_curve.py's rule (support >= 30 and finite quantile).
    dev = cov_served - (1 - alpha)
    ok = ~np.isnan(cov_served) & (n_serv >= min_support)
    big = support >= min_support
    names = np.array(CLASSES_22)

    def worst(d, mask):
        if not mask.any():
            return np.nan, "", 0
        i = int(np.nanargmin(np.where(mask, d, np.nan)))
        return float(d[i]), names[i], int((d[mask] < -0.05).sum())

    w_miss = worst(cov_miss - (1 - alpha), big)
    w_inf = worst(cov_inf - (1 - alpha), big)
    out = {
        "marg_served": covered[servable].mean() if servable.any() else np.nan,
        "marg_miss": covered.mean(),
        "marg_inf": (covered | ~servable).mean(),
        "unservable_frac": 1 - servable.mean(),
        "set_size_refuse": size_refuse.mean(),
        # [verifier] Same as set_size_refuse, but never NaN: a method that
        # serves no class gives every point an empty set (size 0).
        # check_unweighted() turns set_size_refuse into NaN in that case (to
        # match transfer_curve.py), which silently dropped those seeds from the
        # seed means and paired differences.
        "set_size_refuse0": size_refuse.mean(),
        "set_size_inf": size_inf.mean(),
        "worst_dev": float(np.nanmin(dev[ok])) if ok.any() else np.nan,
        "worst_class": (np.array(CLASSES_22)[ok][np.nanargmin(dev[ok])]
                        if ok.any() else ""),
        "n_below_5pp": int((dev[ok] < -0.05).sum()) if ok.any() else 0,
        "classes_scored": int(ok.sum()),
        "worst_dev_miss": w_miss[0], "worst_class_miss": w_miss[1],
        "n_below_5pp_miss": w_miss[2],
        "worst_dev_inf": w_inf[0], "worst_class_inf": w_inf[1],
        "n_below_5pp_inf": w_inf[2],
        "classes_ge_support": int(big.sum()),
        "n_cls_any_unserv": int(((unserv_k > 0) & big).sum()),
        "min_cal_ess_scored": (float(cal_ess_k[ok].min()) if ok.any()
                               else np.nan),
        "cal_ess": ess(cal_w),
        "max_cal_weight": float(cal_w.max()) if len(cal_w) else np.nan,
        # ---- round 2 (additive)
        # certified labels: finite threshold at x (never NaN, empty set = 0);
        # uncertified labels: in x's set only because the threshold is +inf.
        "set_size_cert": size_refuse.mean(),
        "set_size_uncert": (size_inf - size_refuse).mean(),
    }
    if hset is not None:
        hm = hset & (support > 0)
        wh_inf = worst(cov_inf - (1 - alpha), hm)
        wh_miss = worst(cov_miss - (1 - alpha), hm)
        out.update({
            "worstH_inf": wh_inf[0], "worstH_class_inf": wh_inf[1],
            "nbH_inf": wh_inf[2],
            "worstH_miss": wh_miss[0], "worstH_class_miss": wh_miss[1],
            "nbH_miss": wh_miss[2],
            "n_hset": int(hm.sum()),
            "unservH_frac": (float(1 - n_serv[hm].sum() / support[hm].sum())
                             if hm.any() else np.nan),
        })
    per = {"support": support, "n_serv": n_serv.astype(int),
           "n_cal": n_cal_k, "cal_ess": cal_ess_k,
           "cov_served": cov_served, "cov_miss": cov_miss, "cov_inf": cov_inf,
           "unserv_frac": unserv_k, "scored": ok, "dev": dev}
    return out, per


def check_unweighted(cal_s, cal_y, test_s, test_y, alpha, measure, out, per):
    """
    The unit-weight evaluate() must equal cp_shift's functions exactly, so the
    augmented / target_only rows are the same estimator transfer_curve.py
    runs, not a re-implementation of it.
    """
    K = len(CLASSES_22)
    q, _ = mondrian_quantiles(cal_s, cal_y, K, alpha, measure)
    cond, marg, sup, excl, marg_all = coverage(test_s, test_y, q, K, measure)
    ss = avg_set_size(test_s, q, measure)
    ok = (np.allclose(cond, per["cov_served"], rtol=0, atol=1e-12,
                      equal_nan=True)
          and (np.isnan(marg) and np.isnan(out["marg_served"])
               or abs(marg - out["marg_served"]) < 1e-12)
          and abs(marg_all - out["marg_miss"]) < 1e-12
          and abs(excl / len(test_y) - out["unservable_frac"]) < 1e-12
          and (np.isnan(ss) and out["set_size_refuse"] == 0
               or abs(ss - out["set_size_refuse"]) < 1e-12))
    if not ok:
        sys.exit("internal error: unit-weight evaluate() disagrees with "
                 "cp_shift.mondrian_quantiles/coverage/avg_set_size. "
                 f"marg {marg} vs {out['marg_served']}, marg_all {marg_all} vs "
                 f"{out['marg_miss']}, set {ss} vs {out['set_size_refuse']}. "
                 "Stopping.")
    # cp_shift.avg_set_size returns NaN when no class is served; evaluate()
    # returns 0 (an empty set). Reported as NaN to match transfer_curve.py.
    if np.isnan(ss):
        out["set_size_refuse"] = np.nan


def check_against_reference(res, ref_path):
    """
    Compare augmented / target_only to transfer_curve.py's own CSV for the same
    axis. Exact agreement proves the test halves and the target draws match.
    """
    if not os.path.exists(ref_path):
        print(f"reference {ref_path} not found: splits NOT cross-checked")
        return "missing"
    ref = pd.read_csv(ref_path)
    mine = res[res.method.isin(["augmented", "target_only"])].rename(
        columns={"method": "strategy", "marg_served": "marginal",
                 "set_size_refuse": "set_size",
                 # round 2: transfer_curve.py's additive columns
                 "marg_miss": "marginal_all", "marg_inf": "marginal_inf",
                 "worst_dev_miss": "worst_dev_all",
                 "n_below_5pp_miss": "n_below_5pp_all"})
    keys = ["strategy", "n_target", "seed"]
    m = ref.merge(mine, on=keys, how="outer", suffixes=("_ref", ""),
                  indicator=True)
    if (m._merge != "both").any():
        bad = m.loc[m._merge != "both", keys + ["_merge"]]
        sys.exit(f"reference and this run cover different (strategy, n, seed) "
                 f"cells:\n{bad.to_string()}\nStopping.")
    worst = 0.0
    cols = ["marginal", "worst_dev", "unservable_frac", "set_size",
            "n_below_5pp", "n_cal"]
    extra = [c for c in ("marginal_all", "marginal_inf", "set_size_inf",
                         "worst_dev_all", "worst_dev_inf", "n_below_5pp_all",
                         "n_below_5pp_inf",
                         # transfer_curve.py --extended (round 2)
                         "set_size_cert", "set_size_uncert")
             if c in ref.columns]
    if extra:
        print(f"cross-check also covers transfer_curve.py's columns {extra}")
    for c in cols + extra:
        a, b = m[f"{c}_ref"].to_numpy(float), m[c].to_numpy(float)
        both_nan = np.isnan(a) & np.isnan(b)
        d = np.where(both_nan, 0.0, np.abs(a - b))
        if np.isnan(d).any() or d.max() > 1e-12:
            sys.exit(f"column {c} differs from {ref_path} (max |diff| "
                     f"{np.nanmax(d)}); splits are NOT transfer_curve.py's. "
                     "Stopping.")
        worst = max(worst, float(d.max()))
    print(f"cross-check vs {ref_path}: {len(m)} (strategy, n, seed) cells, "
          f"{len(cols + extra)} columns, max |diff| {worst:.2e} -> identical "
          "splits and draws")
    return (f"identical ({len(m)} cells, {len(cols + extra)} cols, max diff "
            f"{worst:.1e}, {os.path.basename(ref_path)})")


def add_common(rows_here, pers_here, alpha):
    """
    Worst class on the classes every method scored at this (n, seed). Methods
    otherwise rank on different class sets (target_only cannot score a class
    with n_k < 9 at alpha 0.1, the weighted methods can).
    """
    common = np.ones(len(CLASSES_22), dtype=bool)
    for p in pers_here:
        common &= p["scored"]
    names = np.array(CLASSES_22)
    for r, p in zip(rows_here, pers_here):
        d = p["dev"][common]
        r["n_common"] = int(common.sum())
        r["worst_dev_common"] = float(d.min()) if common.any() else np.nan
        r["worst_class_common"] = (names[common][int(np.argmin(d))]
                                   if common.any() else "")
        r["n_below_5pp_common"] = int((d < -0.05).sum())
        r["common_classes"] = ";".join(names[common])


PAIRED = ["marg_served", "marg_miss", "marg_inf", "unservable_frac",
          "set_size_refuse", "set_size_inf", "worst_dev_common",
          "worst_dev_inf", "n_below_5pp_inf", "n_below_5pp_common",
          "set_size_refuse0"]
# round 2 (additive; present only in runs that computed them)
PAIRED2 = ["worst_dev_miss", "n_below_5pp_miss", "worstH_inf", "worstH_miss",
           "nbH_inf", "nbH_miss", "set_size_cert", "set_size_uncert"]


def paired(res):
    """
    weighted_aug minus each comparator, per (n, seed), on the SAME test half,
    then mean / sd / number of seeds in which weighted_aug is better. The
    seeds share nothing across n except the test half, so the paired
    difference removes test-set noise that the per-method sds include.
    "better" is higher for coverage and worst-class deviation, and lower for
    set size, unservable fraction and the count of classes > 5pp low.
    """
    lower_better = {"unservable_frac", "set_size_refuse", "set_size_inf",
                    "n_below_5pp_inf", "n_below_5pp_common",
                    "set_size_refuse0", "n_below_5pp_miss", "nbH_inf",
                    "nbH_miss", "set_size_cert", "set_size_uncert"}
    metrics = PAIRED + [m for m in PAIRED2 if m in res.columns]
    wa = res[res.method == "weighted_aug"].set_index(["n_target", "seed"])
    out = []
    for comp in ("target_only", "augmented"):
        c = res[res.method == comp].set_index(["n_target", "seed"])
        both = wa.index.intersection(c.index)
        for n in sorted({i[0] for i in both}):
            ix = [i for i in both if i[0] == n]
            row = {"axis": res.axis.iloc[0], "comparator": comp,
                   "n_target": n, "n_seeds": len(ix)}
            for m in metrics:
                d = (wa.loc[ix, m].to_numpy(float)
                     - c.loc[ix, m].to_numpy(float))
                row[f"d_{m}_mean"] = np.nanmean(d) if len(d) else np.nan
                row[f"d_{m}_sd"] = (np.nanstd(d, ddof=1) if len(d) > 1
                                    else np.nan)
                better = d < 0 if m in lower_better else d > 0
                row[f"wa_better_{m}"] = int(np.sum(better & ~np.isnan(d)))
                # [verifier] seeds actually behind d_{m}_mean (n_seeds counts
                # rows, not non-NaN differences)
                row[f"n_valid_{m}"] = int(np.sum(~np.isnan(d)))
                if m in PAIRED2:
                    # round 2: seeds where the comparator is strictly better
                    worse = d > 0 if m in lower_better else d < 0
                    row[f"comp_better_{m}"] = int(np.sum(worse & ~np.isnan(d)))
            out.append(row)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------- main

def run(args):
    axis, source, target = AXES[args.axis_pair]
    measure = MEASURES[args.measure]
    tag = f"_{args.tag}" if args.tag else ""
    stem = f"{args.axis_pair}{tag}"
    print(f"axis {axis}: {source} -> {target}   alpha {args.alpha}   "
          f"measure {args.measure}   features {args.features}/{args.clf}   "
          f"weight-fit {args.weight_fit}   seeds "
          f"{args.seed}..{args.seed + args.seeds - 1}")

    print(f"data {args.data}   output prefix {args.prefix}")
    if args.expect_rows is not None:
        expect = (args.expect_rows, None)
    else:
        expect = AGREE_EXPECT.get(os.path.basename(args.data))
    phys_cols = phys_columns(args.exclude_phys)
    print(f"physical columns for the domain classifier: {phys_cols} "
          f"(excluded: {args.exclude_phys}; used only with --features "
          "physical/both)")

    # Never overwrite an earlier result file unless asked to.
    out_names = [f"{args.prefix}{k}_{stem}.csv" for k in
                 ("runs", "perclass", "summary", "weightfit", "paired",
                  "headline")]
    exist = [p for p in out_names
             if os.path.exists(os.path.join(args.results, p))]
    if exist and not args.overwrite:
        sys.exit(f"{exist} already exist in {args.results}; pass --overwrite "
                 "or another --prefix/--tag. Stopping.")

    df = load_agreement(args.data, args.ds_labels, args.min_votes,
                        args.min_frac, expect)
    tc = transfer_curve_order(args.data, args.ds_labels, args.min_votes,
                              args.min_frac)
    if not np.array_equal(df.gravityspy_id.to_numpy(),
                          tc.gravityspy_id.to_numpy()):
        sys.exit("cp_shift and transfer_curve load paths give different row "
                 "orders; per-seed permutations would differ. Stopping.")
    print("row order identical to transfer_curve.py --truth agree "
          f"({len(tc):,} rows)")
    del tc

    idx = {c: i for i, c in enumerate(CLASSES_22)}
    src = df[df[axis] == source]
    tgt = df[df[axis] == target]
    if src.empty or tgt.empty:
        sys.exit(f"empty source/target on {axis}: "
                 f"{sorted(df[axis].unique())}. Stopping.")
    n_rest = len(df) - len(src) - len(tgt)
    print(f"source {source} {len(src):,}   target {target} {len(tgt):,}   "
          f"rows on neither side (not used): {n_rest:,}")
    src_s = src[CLASSES_22].to_numpy(float)
    src_y = src.truth.map(idx).to_numpy(int)
    tgt_s = tgt[CLASSES_22].to_numpy(float)
    tgt_y = tgt.truth.map(idx).to_numpy(int)
    src_id = src.gravityspy_id.to_numpy()
    tgt_id = tgt.gravityspy_id.to_numpy()
    if np.intersect1d(src_id, tgt_id).size:
        sys.exit("source and target share gravityspy_ids. Stopping.")

    # ---- headline worst class (Table 1 rule), recomputed on this data:
    # source-only unweighted Mondrian CP, calibrated on ALL source rows and
    # tested on the WHOLE target; lowest coverage among classes with
    # >= headline_min source and >= headline_min target rows, Koi_Fish out.
    # No RNG is consumed.
    head, hset = headline(src_s, src_y, tgt_s, tgt_y, args.alpha, measure,
                          args.headline_min, args.axis_pair)
    head_path = os.path.join(args.results, f"{args.prefix}headline_{stem}.csv")

    Xs, Xt, fnames = build_design(src, tgt, args.features, phys_cols)
    wrows = []
    if args.weight_fit == "all":
        t0 = time.time()
        r_s, r_t, acc = domain_weights(Xs, Xt, args.seed, args.clf)
        print(f"domain classifier (source vs ALL {len(Xt):,} target rows, "
              f"labels unused): accuracy {acc:.3f}, "
              f"{time.time() - t0:.0f}s")
        print(f"  source r quantiles {np.round(np.quantile(r_s, [0, .25, .5, .75, 1]), 4)}")
        print(f"  target r quantiles {np.round(np.quantile(r_t, [0, .25, .5, .75, 1]), 4)}")
        print(f"  source Kish ESS {ess(r_s):,.0f} of {len(r_s):,}")
        wrows.append({"fit_seed": "all", "n_fit_source": len(Xs),
                      "n_fit_target": len(Xt), "domain_acc": acc,
                      "source_ess": ess(r_s), "source_max_r": r_s.max()})

    rows, perrows = [], []
    for seed in range(args.seed, args.seed + args.seeds):
        # ---- exactly transfer_curve.py's RNG consumption
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(tgt))
        half = len(tgt) // 2
        pool_i, test_i = perm[:half], perm[half:]
        if np.intersect1d(tgt_id[pool_i], tgt_id[test_i]).size:
            sys.exit("pool and test share gravityspy_ids. Stopping.")
        test_s, test_y = tgt_s[test_i], tgt_y[test_i]

        if args.weight_fit == "pool":
            t0 = time.time()
            r_src, r_pool, r_test, acc = crossfit_ratio_pool(
                Xs, Xt[pool_i], Xt[test_i], args.seed, args.clf)
            print(f"  seed {seed}: domain classifier on source vs "
                  f"{len(pool_i):,} POOL rows (test rows unseen): accuracy "
                  f"{acc:.3f}, {time.time() - t0:.0f}s")
            wrows.append({"fit_seed": seed, "n_fit_source": len(Xs),
                          "n_fit_target": len(pool_i), "domain_acc": acc,
                          "source_ess": ess(r_src),
                          "source_max_r": r_src.max()})
        else:
            r_src, r_pool, r_test = r_s, r_t[pool_i], r_t[test_i]

        for n in GRID:
            if n > len(pool_i):
                continue
            take = (rng.choice(len(pool_i), size=n, replace=False) if n
                    else np.array([], dtype=int))
            cal_tgt = pool_i[take]
            cal_ids = np.concatenate([src_id, tgt_id[cal_tgt]])
            if np.intersect1d(cal_ids, tgt_id[test_i]).size:
                sys.exit(f"seed {seed} n {n}: calibration and test share "
                         "gravityspy_ids. Stopping.")
            pi_t = n / (len(src) + n)
            pi_s = 1 - pi_t
            aug_s = np.vstack([src_s, tgt_s[cal_tgt]]) if n else src_s
            aug_y = np.concatenate([src_y, tgt_y[cal_tgt]]) if n else src_y

            here, pers = [], []
            for method in METHODS:
                if method == "target_only" and n == 0:
                    continue
                if method == "augmented":
                    cs, cy = aug_s, aug_y
                    cw, tw = np.ones(len(cy)), np.ones(len(test_y))
                elif method == "target_only":
                    cs, cy = tgt_s[cal_tgt], tgt_y[cal_tgt]
                    cw, tw = np.ones(len(cy)), np.ones(len(test_y))
                else:
                    cs, cy = aug_s, aug_y
                    r_cal = (np.concatenate([r_src, r_pool[take]]) if n
                             else r_src)
                    cw = mixture_weight(r_cal, pi_s, pi_t)
                    tw = mixture_weight(r_test, pi_s, pi_t)
                    if n == 0 and not (np.array_equal(cw, r_src)
                                       and np.array_equal(tw, r_test)):
                        sys.exit("pi_t = 0 did not reduce to w = r. Stopping.")
                out, per = evaluate(cs, cy, cw, test_s, test_y, tw,
                                    args.alpha, measure, args.min_support,
                                    hset)
                if method != "weighted_aug":
                    check_unweighted(cs, cy, test_s, test_y, args.alpha,
                                     measure, out, per)
                out.update({
                    "axis": args.axis_pair, "source": source,
                    "target": target, "method": method, "n_target": n,
                    "seed": seed, "n_cal": len(cy),
                    "n_cal_source": 0 if method == "target_only" else len(src),
                    "n_cal_target": n, "n_test": len(test_y),
                    "pi_t": pi_t if method == "weighted_aug" else np.nan,
                    "target_weight_share": (
                        float(cw[len(src):].sum() / cw.sum())
                        if method == "weighted_aug" else
                        (1.0 if method == "target_only" else n / len(cy))),
                    "mean_test_weight": float(tw.mean()),
                    "alpha": args.alpha, "measure": args.measure,
                    "features": args.features, "clf": args.clf,
                    "weight_fit": args.weight_fit, "domain_seed": args.seed,
                    "phys_excluded": args.exclude_phys,
                })
                here.append(out)
                pers.append(per)
            add_common(here, pers, args.alpha)
            for out, per in zip(here, pers):
                rows.append(out)
                for k, c in enumerate(CLASSES_22):
                    perrows.append({
                        "axis": args.axis_pair, "method": out["method"],
                        "n_target": n, "seed": seed, "class": c,
                        "n_test": int(per["support"][k]),
                        "n_test_servable": int(per["n_serv"][k]),
                        "n_cal": int(per["n_cal"][k]),
                        "cal_ess": per["cal_ess"][k],
                        "cov_served": per["cov_served"][k],
                        "cov_miss": per["cov_miss"][k],
                        "cov_inf": per["cov_inf"][k],
                        "unserv_frac": per["unserv_frac"][k],
                        "scored": bool(per["scored"][k]),
                    })
        # Anchor, not part of the grid: target-only on the WHOLE pool half.
        # weighted_cp.py's oracle_target is the same construction (calibrate
        # on perm[:half] of default_rng(seed).permutation, test on the rest),
        # so for seed 0 this is its agreement-subset analogue. No RNG is
        # consumed, so the grid draws above are untouched.
        out, per = evaluate(tgt_s[pool_i], tgt_y[pool_i],
                            np.ones(len(pool_i)), test_s, test_y,
                            np.ones(len(test_y)), args.alpha, measure,
                            args.min_support, hset)
        check_unweighted(tgt_s[pool_i], tgt_y[pool_i], test_s, test_y,
                         args.alpha, measure, out, per)
        out.update({"axis": args.axis_pair, "source": source,
                    "target": target, "method": "target_full_pool",
                    "n_target": len(pool_i), "seed": seed,
                    "n_cal": len(pool_i), "n_cal_source": 0,
                    "n_cal_target": len(pool_i), "n_test": len(test_y),
                    "pi_t": np.nan, "target_weight_share": 1.0,
                    "mean_test_weight": 1.0, "alpha": args.alpha,
                    "measure": args.measure, "features": args.features,
                    "clf": args.clf, "weight_fit": args.weight_fit,
                    "domain_seed": args.seed, "n_common": np.nan,
                    "worst_dev_common": np.nan, "worst_class_common": "",
                    "n_below_5pp_common": np.nan, "common_classes": "",
                    "phys_excluded": args.exclude_phys})
        rows.append(out)
        # round 2: per-class rows for the anchor too (named classes need it)
        for k, c in enumerate(CLASSES_22):
            perrows.append({
                "axis": args.axis_pair, "method": "target_full_pool",
                "n_target": len(pool_i), "seed": seed, "class": c,
                "n_test": int(per["support"][k]),
                "n_test_servable": int(per["n_serv"][k]),
                "n_cal": int(per["n_cal"][k]), "cal_ess": per["cal_ess"][k],
                "cov_served": per["cov_served"][k],
                "cov_miss": per["cov_miss"][k], "cov_inf": per["cov_inf"][k],
                "unserv_frac": per["unserv_frac"][k],
                "scored": bool(per["scored"][k]),
            })
        print(f"  seed {seed} done (pool {len(pool_i):,}, test {len(test_i):,})")

    res = pd.DataFrame(rows)
    front = ["axis", "source", "target", "method", "n_target", "seed",
             "n_cal", "n_cal_source", "n_cal_target", "n_test", "marg_served",
             "marg_miss", "marg_inf", "unservable_frac", "set_size_refuse",
             "set_size_inf", "worst_dev", "worst_class", "n_below_5pp",
             "classes_scored", "worst_dev_common", "worst_class_common",
             "n_below_5pp_common", "n_common"]
    res = res[front + [c for c in res.columns if c not in front]]

    ref_status = "not checked (arguments differ from the reference run)"
    if args.ref_csv:
        # An explicitly named reference is checked whatever the arguments:
        # the caller asserts it was produced with the same ones.
        ref_status = check_against_reference(res, args.ref_csv)
    elif (args.alpha == 0.1 and args.measure == "baseline"
            and args.min_votes == 5 and args.min_frac == 0.8
            and args.seed == 0 and args.seeds == 5
            and args.min_support == 30):
        if os.path.basename(args.data) == "analysis.pkl":
            ref_status = check_against_reference(
                res, os.path.join(args.results, REF_CSV[args.axis_pair]))
        else:
            print(f"NO transfer_curve.py reference for {args.data}: splits NOT "
                  "cross-checked (pass --ref-csv)")
            ref_status = "missing (no --ref-csv for this --data)"
    res["split_check"] = ref_status
    res["data"] = args.data

    os.makedirs(args.results, exist_ok=True)
    p_runs = os.path.join(args.results, f"{args.prefix}runs_{stem}.csv")
    p_per = os.path.join(args.results, f"{args.prefix}perclass_{stem}.csv")
    p_sum = os.path.join(args.results, f"{args.prefix}summary_{stem}.csv")
    p_w = os.path.join(args.results, f"{args.prefix}weightfit_{stem}.csv")
    res.to_csv(p_runs, index=False)
    pd.DataFrame(perrows).to_csv(p_per, index=False)
    head.to_csv(head_path, index=False)
    wdf = pd.DataFrame(wrows)
    wdf.insert(0, "axis", args.axis_pair)
    wdf["features"], wdf["clf"] = args.features, args.clf
    wdf["n_design_cols"] = Xs.shape[1]
    wdf["design_cols"] = ";".join(fnames)
    wdf["phys_excluded"] = args.exclude_phys
    wdf["data"] = args.data
    wdf.to_csv(p_w, index=False)

    num = ["marg_served", "marg_miss", "marg_inf", "unservable_frac",
           "set_size_refuse", "set_size_inf", "worst_dev", "n_below_5pp",
           "classes_scored", "worst_dev_common", "n_below_5pp_common",
           "n_common", "worst_dev_miss", "n_below_5pp_miss", "worst_dev_inf",
           "n_below_5pp_inf", "classes_ge_support", "cal_ess",
           "max_cal_weight", "target_weight_share", "n_cls_any_unserv",
           "min_cal_ess_scored", "set_size_refuse0"]
    num += [c for c in ("set_size_cert", "set_size_uncert", "worstH_inf",
                        "nbH_inf", "worstH_miss", "nbH_miss", "n_hset",
                        "unservH_frac") if c in res.columns]
    g = res.groupby(["axis", "source", "target", "method", "n_target"])
    agg = g[num].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg["n_seeds"] = g.size()
    # [verifier] pandas means skip NaN, so these can be below n_seeds
    for c in ("set_size_refuse", "worst_dev", "worst_dev_common",
              "worst_dev_inf", "marg_served"):
        agg[f"{c}_nseeds"] = g[c].count()
    agg = agg.reset_index()
    for c in ["features", "clf", "weight_fit", "alpha", "measure",
              "domain_seed", "phys_excluded", "data"]:
        agg[c] = res[c].iloc[0]
    agg.to_csv(p_sum, index=False)
    p_pair = os.path.join(args.results, f"{args.prefix}paired_{stem}.csv")
    pr = paired(res)
    pr.to_csv(p_pair, index=False)
    for p in (p_runs, p_per, p_sum, p_w, p_pair, head_path):
        print(f"Wrote {p}")

    print("\nweighted_aug minus target_only, paired by seed (mean, sd; "
          "seeds where weighted_aug is better out of n_seeds):")
    t = pr[pr.comparator == "target_only"]
    for _, r in t.iterrows():
        print(f"  n={int(r.n_target):>6}  "
              + "  ".join(f"{m.replace('marg_', 'm_').replace('set_size', 'ss')}"
                          f" {r[f'd_{m}_mean']:+.4f}±{r[f'd_{m}_sd']:.4f}"
                          f" ({int(r[f'wa_better_{m}'])}/{int(r.n_seeds)})"
                          for m in ("marg_miss", "marg_inf", "set_size_refuse",
                                    "set_size_inf", "worst_dev_common",
                                    "worst_dev_inf")))

    show = ["method", "n_target", "marg_served_mean", "marg_miss_mean",
            "marg_inf_mean", "unservable_frac_mean", "set_size_refuse_mean",
            "set_size_inf_mean", "worst_dev_mean", "n_below_5pp_mean",
            "worst_dev_common_mean", "worst_dev_miss_mean",
            "worst_dev_inf_mean", "n_below_5pp_inf_mean"]
    short = {c: c.replace("_mean", "").replace("set_size", "ss")
             .replace("worst_dev", "wd").replace("n_below_5pp", "nb")
             .replace("unservable_frac", "unserv") for c in show}
    with pd.option_context("display.width", 250):
        print(agg[show].rename(columns=short)
              .sort_values(["n_target", "method"]).round(4)
              .to_string(index=False))


# -------------------------------------------------------------------- figure

def figure(args):
    """
    Draw figs_rev/E3c_weighted_augmentation{,_h1l1}.{png,pdf} from the untagged
    rev_E3c_summary_<axis>.csv files on disk. One row per axis, five panels:
    marginal coverage with refusals as misses (+-1 sd band over seeds),
    unservable fraction, worst-class deviation under the infinite-threshold
    convention, and mean set size under the refusal and the
    infinite-threshold conventions. n = 0 is drawn at x = 10 on the log axis
    with a hollow marker: augmented there is unweighted source-only CP and
    weighted_aug is weighted source-only CP.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = {a: os.path.join(args.results, f"rev_E3c_summary_{a}.csv")
             for a in AXES}
    have = {a: pd.read_csv(p) for a, p in files.items() if os.path.exists(p)}
    if not have:
        sys.exit("no rev_E3c_summary_<axis>.csv on disk; run an axis first.")
    alpha = float(next(iter(have.values())).alpha.iloc[0])
    for name, axes_wanted in (("E3c_weighted_augmentation", list(have)),
                              ("E3c_weighted_augmentation_h1l1", ["h1_l1"])):
        sub = {a: have[a] for a in axes_wanted if a in have}
        if sub:
            _figure(sub, alpha, os.path.join(args.figdir, name), plt)


def _figure(have, alpha, stem, plt):
    color = {"augmented": "#2a78d6", "target_only": "#eb6834",
             "weighted_aug": "#1baf7a"}
    label = {"augmented": "source + n target, unweighted",
             "target_only": "n target only",
             "weighted_aug": "source + n target, mixture-weighted"}
    nice = {"h1_l1": "H1 \u2192 L1", "l1_h1": "L1 \u2192 H1",
            "o3a_o3b": "O3a \u2192 O3b", "o1_o2": "O1 \u2192 O2"}
    ink, muted = "#52514e", "#a3a29b"
    panels = [("marg_miss", "marginal coverage\n(refusals = misses)"),
              ("unservable_frac", "unservable test points (%)"),
              ("worst_dev_inf", "worst-class deviation\n(\u221e threshold = "
                                "covered, \u226530 test)"),
              ("set_size_refuse", "mean set size\n(no-threshold classes "
                                  "refused)"),
              ("set_size_inf", "mean set size\n(no-threshold classes in "
                               "every set)")]
    head = 0.9                                   # inches of header
    H = 3.0 * len(have) + head
    fig, axes = plt.subplots(len(have), len(panels), figsize=(16, H),
                             squeeze=False)
    for row, (a, s) in enumerate(have.items()):
        ax = axes[row]
        for m in METHODS:
            g = s[s.method == m].sort_values("n_target")
            if g.empty:
                continue
            x = g.n_target.replace(0, 10).to_numpy(float)
            for j, (col, _) in enumerate(panels):
                y = g[f"{col}_mean"].to_numpy(float)
                sd = g[f"{col}_std"].to_numpy(float)
                if col == "unservable_frac":
                    y, sd = 100 * y, 100 * sd
                ax[j].plot(x, y, color=color[m], lw=2, marker="o", ms=4,
                           label=label[m] if (row == 0 and j == 0) else None,
                           zorder=3)
                if col == "marg_miss":
                    ax[j].fill_between(x, y - sd, y + sd, color=color[m],
                                       alpha=0.15, lw=0, zorder=1)
                z0 = g.n_target.to_numpy() == 0
                if z0.any():
                    ax[j].plot(x[z0], y[z0], ls="none", marker="D", ms=8,
                               mfc="white", mec=color[m], mew=2, zorder=4)
        ax[0].axhline(1 - alpha, color=ink, ls=":", lw=1)
        ax[2].axhline(0, color=ink, ls=":", lw=1)
        ax[2].axhline(-0.05, color=muted, ls=":", lw=1)
        ax[4].axhline(22, color=muted, ls=":", lw=1)
        for j, (col, lab) in enumerate(panels):
            ax[j].set_ylabel(lab, fontsize=8.5)
        ax[0].set_ylabel(f"{nice[a]}\n" + panels[0][1], fontsize=8.5)
        for z in ax:
            z.set_xscale("log")
            z.grid(alpha=0.25, lw=0.6)
            z.set_xticks([10, 100, 1000, 10000])
            z.set_xticklabels(["0", "100", "1k", "10k"])
            z.tick_params(labelsize=8)
            for sp in ("top", "right"):
                z.spines[sp].set_visible(False)
        if row == len(have) - 1:
            for z in ax:
                z.set_xlabel("labelled target glitches n", fontsize=8.5)
    handles, labels = axes[0][0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    handles.append(Line2D([], [], ls="none", marker="D", ms=7, mfc="white",
                          mec=ink, mew=1.5))
    labels.append("n = 0: source-only (weighted / unweighted)")
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8.5,
               frameon=False, bbox_to_anchor=(0.5, 1 - 0.05 / H))
    fig.text(0.5, 1 - 0.5 / H,
             f"Agreement subset, \u03b1 = {alpha}; mean over 5 seeds "
             "(band: \u00b11 sd); identical test halves and target draws "
             "to transfer_curve.py", ha="center", va="center", fontsize=9,
             color=ink)
    fig.tight_layout(rect=(0, 0, 1, 1 - head / H))
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=170)
        print(f"Wrote {stem}.{ext}")
    plt.close(fig)


# ------------------------------------------------------------- round 2 report

# Per convention: which run column is the marginal, the worst class on the
# >= min-support test-point set, the worst class on the headline-eligible set,
# the counts of classes > 5pp low, and the set size. (R) sets hold certified
# labels only, with "nothing served" counted as an empty set (never NaN).
CONV = {
    "I": {"marg": "marg_inf", "worst": "worst_dev_inf",
          "nb": "n_below_5pp_inf", "worstH": "worstH_inf", "nbH": "nbH_inf",
          "size": "set_size_inf"},
    "R": {"marg": "marg_miss", "worst": "worst_dev_miss",
          "nb": "n_below_5pp_miss", "worstH": "worstH_miss", "nbH": "nbH_miss",
          "size": "set_size_cert"},
}
VERDICT_TOL = {"marg": 0.005, "worst": 0.02, "worstH": 0.02, "size": 0.1,
               "nb": 0.5, "nbH": 0.5}
SHORTFALL = {"marg", "worst", "worstH"}     # compared by shortfall below 1-a
TABLE_COLS = ["marg_inf", "marg_miss", "marg_served", "unservable_frac",
              "set_size_cert", "set_size_uncert", "set_size_inf",
              "worst_dev_inf", "n_below_5pp_inf", "worst_dev_miss",
              "n_below_5pp_miss", "worstH_inf", "nbH_inf", "worstH_miss",
              "nbH_miss", "unservH_frac", "worst_dev_common",
              "n_below_5pp_common", "target_weight_share", "cal_ess"]


def _mode(s):
    s = s.dropna().astype(str)
    s = s[s != ""]
    if s.empty:
        return ""
    vc = s.value_counts()
    return f"{vc.index[0]} ({vc.iloc[0]}/{len(s)})"


def _verdict(d, tol, need):
    """d = WA - comparator per seed, lower is better. Returns (verdict,
    n_wa_better, n_comp_better)."""
    wa = int(np.sum(d < 0))
    cp = int(np.sum(d > 0))
    m = float(np.mean(d))
    if m < -tol and wa >= need:
        return "WA", wa, cp
    if m > tol and cp >= need:
        return "comp", wa, cp
    return "tie", wa, cp


def _overall(cov, size):
    if cov == size:
        return {"WA": "WA dominates", "comp": "comparator dominates",
                "tie": "tie"}[cov]
    if cov == "tie":
        return ("WA: smaller sets, coverage tied" if size == "WA" else
                "comparator: smaller sets, coverage tied")
    if size == "tie":
        return ("WA: better coverage, sizes tied" if cov == "WA" else
                "comparator: better coverage, sizes tied")
    return (f"trade-off: coverage {'WA' if cov == 'WA' else 'comparator'}, "
            f"size {'WA' if size == 'WA' else 'comparator'}")


def report(args):
    """
    Cross-axis tables, paired verdicts and figures from the CSVs that the
    four axis runs wrote. Reads no data table and fits nothing.
    """
    alpha = None
    for tag in args.report_tags:
        sfx = f"_{tag}" if tag else ""
        runs, pers, heads = [], [], []
        for a in AXES:
            p = os.path.join(args.results, f"{args.prefix}runs_{a}{sfx}.csv")
            if not os.path.exists(p):
                print(f"MISSING {p}: axis {a} (tag {tag!r}) not reported")
                continue
            r = pd.read_csv(p)
            runs.append(r)
            pers.append(pd.read_csv(os.path.join(
                args.results, f"{args.prefix}perclass_{a}{sfx}.csv")))
            heads.append(pd.read_csv(os.path.join(
                args.results, f"{args.prefix}headline_{a}{sfx}.csv")))
            chk = str(r.split_check.iloc[0])
            print(f"{a}{sfx}: {len(r):,} run rows; data {r.data.iloc[0]}; "
                  f"phys excluded {r.phys_excluded.iloc[0]}; features "
                  f"{r.features.iloc[0]}; split check: {chk}")
            if not chk.startswith("identical"):
                print(f"  WARNING: {a}{sfx} splits were NOT cross-checked "
                      "against transfer_curve.py")
        if not runs:
            continue
        res = pd.concat(runs, ignore_index=True)
        per = pd.concat(pers, ignore_index=True)
        head = pd.concat(heads, ignore_index=True)
        alpha = float(res.alpha.iloc[0])
        nominal = 1 - alpha

        # ---- (1) table: seed mean / sd / count per (axis, method, n)
        g = res.groupby(["axis", "method", "n_target"], sort=False)
        tab = g[TABLE_COLS].agg(["mean", "std", "count"])
        tab.columns = [f"{a}_{b}" for a, b in tab.columns]
        tab["n_seeds"] = g.size()
        for c in ("worst_class_inf", "worst_class_miss", "worstH_class_inf",
                  "worstH_class_miss"):
            tab[f"{c}_mode"] = g[c].agg(_mode)
        tab = tab.reset_index()
        # every (I)/(R) metric must be present in every seed: nothing dropped
        for conv in CONV.values():
            for col in conv.values():
                short = tab[f"{col}_count"] < tab.n_seeds
                if short.any():
                    sys.exit(f"{col} is NaN in some seeds:\n"
                             f"{tab.loc[short, ['axis', 'method', 'n_target']]}"
                             "\nStopping.")
        p_tab = os.path.join(args.results, f"{args.prefix}table{sfx}.csv")
        tab.to_csv(p_tab, index=False)
        print(f"Wrote {p_tab}")

        # ---- (2) paired verdicts within one convention
        vrows = []
        for a, ra in res.groupby("axis", sort=False):
            wa = ra[ra.method == "weighted_aug"].set_index(["n_target", "seed"])
            for comp in ("target_only", "augmented"):
                cm = ra[ra.method == comp].set_index(["n_target", "seed"])
                ix_all = wa.index.intersection(cm.index)
                for n in sorted({i[0] for i in ix_all}):
                    ix = [i for i in ix_all if i[0] == n]
                    need = int(np.ceil(0.8 * len(ix)))
                    for cname, conv in CONV.items():
                        verd = {}
                        for key, col in conv.items():
                            x = wa.loc[ix, col].to_numpy(float)
                            y = cm.loc[ix, col].to_numpy(float)
                            if key in SHORTFALL:
                                if key == "marg":
                                    sx = np.maximum(0, nominal - x)
                                    sy = np.maximum(0, nominal - y)
                                else:
                                    sx, sy = np.maximum(0, -x), np.maximum(0, -y)
                            else:
                                sx, sy = x, y
                            d = sx - sy
                            v, nwa, ncp = _verdict(d, VERDICT_TOL[key], need)
                            verd[key] = v
                            vrows.append({
                                "axis": a, "comparator": comp, "n_target": n,
                                "convention": cname, "metric": key,
                                "column": col, "n_seeds": len(ix),
                                "wa_mean": x.mean(), "comp_mean": y.mean(),
                                "d_raw_mean": float(np.mean(x - y)),
                                "d_raw_sd": (float(np.std(x - y, ddof=1))
                                             if len(ix) > 1 else np.nan),
                                "compared_as": ("shortfall" if key in SHORTFALL
                                                else "raw, lower better"),
                                "wa_short_mean": sx.mean(),
                                "comp_short_mean": sy.mean(),
                                "d_mean": float(np.mean(d)),
                                "d_sd": (float(np.std(d, ddof=1))
                                         if len(ix) > 1 else np.nan),
                                "n_wa_better": nwa, "n_comp_better": ncp,
                                "n_equal": len(ix) - nwa - ncp,
                                "tol": VERDICT_TOL[key], "verdict": v,
                            })
                        vrows.append({
                            "axis": a, "comparator": comp, "n_target": n,
                            "convention": cname, "metric": "overall",
                            "column": "marg+size", "n_seeds": len(ix),
                            "verdict": _overall(verd["marg"], verd["size"]),
                            "worst_verdict": verd["worst"],
                            "worstH_verdict": verd["worstH"],
                        })
        ver = pd.DataFrame(vrows)
        p_ver = os.path.join(args.results, f"{args.prefix}verdicts{sfx}.csv")
        ver.to_csv(p_ver, index=False)
        print(f"Wrote {p_ver}")

        # ---- (3) headline + always-reported classes, per class
        hl = head[head.headline_worst | head.named]
        want = {a: set(hl[hl.axis == a]["class"]) for a in hl.axis.unique()}
        sel = per[[c in want.get(a, set()) for a, c in
                   zip(per.axis, per["class"])]]
        gp = sel.groupby(["axis", "class", "method", "n_target"], sort=False)
        nm = gp[["cov_inf", "cov_miss", "cov_served", "unserv_frac", "n_cal",
                 "cal_ess", "n_test", "n_test_servable"]].agg(["mean", "std"])
        nm.columns = [f"{a}_{b}" for a, b in nm.columns]
        nm["n_seeds"] = gp.size()
        nm = nm.reset_index()
        # paired WA - TO per class
        prow = []
        for (a, c), s in sel.groupby(["axis", "class"], sort=False):
            w = s[s.method == "weighted_aug"].set_index(["n_target", "seed"])
            t = s[s.method == "target_only"].set_index(["n_target", "seed"])
            both = w.index.intersection(t.index)
            for n in sorted({i[0] for i in both}):
                ix = [i for i in both if i[0] == n]
                row = {"axis": a, "class": c, "method": "weighted_aug",
                       "n_target": n}
                for col, cn in (("cov_inf", "I"), ("cov_miss", "R")):
                    d = (np.maximum(0, nominal - w.loc[ix, col].to_numpy(float))
                         - np.maximum(0, nominal - t.loc[ix, col]
                                      .to_numpy(float)))
                    v, nwa, ncp = _verdict(d, VERDICT_TOL["worst"],
                                           int(np.ceil(0.8 * len(ix))))
                    row.update({
                        f"d_cov_{cn}_vs_TO_mean": float(np.mean(
                            w.loc[ix, col].to_numpy(float)
                            - t.loc[ix, col].to_numpy(float))),
                        f"d_short_{cn}_vs_TO_mean": float(np.mean(d)),
                        f"n_wa_better_{cn}": nwa, f"n_to_better_{cn}": ncp,
                        f"verdict_{cn}": v})
                prow.append(row)
        if prow:
            nm = nm.merge(pd.DataFrame(prow), how="left",
                          on=["axis", "class", "method", "n_target"])
        hw = head.loc[head.headline_worst, ["axis", "class"]].rename(
            columns={"class": "headline_class"})
        nm = nm.merge(hw, on="axis", how="left")
        nm["is_headline"] = nm["class"] == nm.headline_class
        p_nm = os.path.join(args.results, f"{args.prefix}named{sfx}.csv")
        nm.to_csv(p_nm, index=False)
        print(f"Wrote {p_nm}")
        if not tag:
            p_h = os.path.join(args.results, f"{args.prefix}headline_all.csv")
            head.to_csv(p_h, index=False)
            print(f"Wrote {p_h}")

        # ---- printed digest
        print(f"\n=== tag {tag or 'primary'}: headline worst class per axis "
              "(source-only, all source -> whole target)")
        for _, r in head[head.headline_worst].iterrows():
            print(f"  {r.axis}: {r['class']} coverage {r.coverage:.4f} "
                  f"(n_cal {r.n_cal_source:,}, n_test {r.n_test_target:,}); "
                  f"{int(head[(head.axis == r.axis) & head.eligible].shape[0])}"
                  " eligible")
        show = ["axis", "method", "n_target", "marg_inf_mean", "marg_miss_mean",
                "unservable_frac_mean", "set_size_cert_mean",
                "set_size_uncert_mean", "worst_dev_inf_mean",
                "n_below_5pp_inf_mean", "worst_dev_miss_mean",
                "worstH_inf_mean", "worstH_miss_mean"]
        with pd.option_context("display.width", 250, "display.max_rows", 500):
            print(tab[show].round(4).to_string(index=False))
            vt = ver[(ver.comparator == "target_only")
                     & (ver.metric != "overall")]
            pv = vt.pivot_table(index=["axis", "n_target"],
                                columns=["convention", "metric"],
                                values="verdict", aggfunc="first")
            print("\nverdicts WA vs TO (WA / comp = target_only / tie):")
            print(pv.to_string())
            ov = ver[(ver.comparator == "target_only")
                     & (ver.metric == "overall")]
            print(ov.pivot_table(index=["axis", "n_target"],
                                 columns="convention", values="verdict",
                                 aggfunc="first").to_string())
        if not tag:
            _figure_c6(tab, alpha, args.figdir, args.prefix)


def _figure_c6(tab, alpha, figdir, prefix):
    """One figure per convention: rows = axes, panels = marginal coverage,
    worst class (>= 30 test points), worst class (headline-eligible set) and
    mean set size (I: certified + uncertified, dashed = certified only;
    R: certified only). Mean over 5 seeds, band +-1 sd."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    color = {"augmented": "#2a78d6", "target_only": "#eb6834",
             "weighted_aug": "#1baf7a"}
    marker = {"augmented": "s", "target_only": "o", "weighted_aug": "^"}
    label = {"augmented": "source + n target, unweighted",
             "target_only": "n target only",
             "weighted_aug": "source + n target, mixture-weighted"}
    nice = {"h1_l1": "H1 → L1", "l1_h1": "L1 → H1",
            "o3a_o3b": "O3a → O3b", "o1_o2": "O1 → O2"}
    ink, muted = "#52514e", "#a3a29b"
    cname = {"I": "(I) no threshold → class in every set",
             "R": "(R) no threshold → refusal counted as a miss"}
    tag = prefix.rstrip("_").replace("rev_", "")
    axes_have = [a for a in AXES if a in set(tab.axis)]
    jobs = [("I", axes_have, f"{tag}_weighted_augmentation_I"),
            ("R", axes_have, f"{tag}_weighted_augmentation_R"),
            ("I", [a for a in axes_have if a == "h1_l1"],
             f"{tag}_weighted_augmentation_h1l1_I")]
    for conv, axs, name in jobs:
        if not axs:
            continue
        c = CONV[conv]
        panels = [(c["marg"], "marginal coverage"),
                  (c["worst"], "worst class − (1−α)\n"
                               "(classes with ≥30 test points)"),
                  (c["worstH"], "worst class − (1−α)\n"
                                "(≥500 source & target, no Koi_Fish)"),
                  (c["size"], "mean set size (labels)")]
        head = 0.95
        H = 2.9 * len(axs) + head
        fig, axes = plt.subplots(len(axs), 4, figsize=(15, H), squeeze=False)
        for row, a in enumerate(axs):
            ax = axes[row]
            s = tab[tab.axis == a]
            for m in METHODS:
                gm = s[s.method == m].sort_values("n_target")
                if gm.empty:
                    continue
                x = gm.n_target.replace(0, 10).to_numpy(float)
                for j, (col, _) in enumerate(panels):
                    y = gm[f"{col}_mean"].to_numpy(float)
                    sd = gm[f"{col}_std"].to_numpy(float)
                    ax[j].plot(x, y, color=color[m], lw=2, marker=marker[m],
                               ms=5, zorder=3,
                               label=label[m] if (row == 0 and j == 0)
                               else None)
                    ax[j].fill_between(x, y - sd, y + sd, color=color[m],
                                       alpha=0.13, lw=0, zorder=1)
                    if conv == "I" and j == 3:
                        yc = gm["set_size_cert_mean"].to_numpy(float)
                        ax[j].plot(x, yc, color=color[m], lw=1.3, ls="--",
                                   zorder=2)
                    z0 = gm.n_target.to_numpy() == 0
                    if z0.any():
                        ax[j].plot(x[z0], y[z0], ls="none", marker="D", ms=8,
                                   mfc="white", mec=color[m], mew=2, zorder=4)
            ax[0].axhline(1 - alpha, color=ink, ls=":", lw=1)
            for j in (1, 2):
                ax[j].axhline(0, color=ink, ls=":", lw=1)
                ax[j].axhline(-0.05, color=muted, ls=":", lw=1)
            for j, (col, lab) in enumerate(panels):
                ax[j].set_ylabel(lab, fontsize=8.5)
            ax[0].set_ylabel(f"{nice[a]}\n" + panels[0][1], fontsize=9)
            for z in ax:
                z.set_xscale("log")
                z.grid(alpha=0.25, lw=0.6)
                z.set_xticks([10, 100, 1000, 10000])
                z.set_xticklabels(["0", "100", "1k", "10k"])
                z.tick_params(labelsize=8)
                for sp in ("top", "right"):
                    z.spines[sp].set_visible(False)
            if row == len(axs) - 1:
                for z in ax:
                    z.set_xlabel("labelled target glitches n", fontsize=8.5)
        handles, labels = axes[0][0].get_legend_handles_labels()
        handles.append(Line2D([], [], ls="none", marker="D", ms=7,
                              mfc="white", mec=ink, mew=1.5))
        labels.append("n = 0: source-only")
        if conv == "I":
            handles.append(Line2D([], [], color=ink, lw=1.3, ls="--"))
            labels.append("set size: certified labels only")
        fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=8.5,
                   frameon=False, bbox_to_anchor=(0.5, 1 - 0.05 / H))
        fig.text(0.5, 1 - 0.55 / H,
                 f"Cleaned agreement subset, α = {alpha}, {cname[conv]}; "
                 "mean over 5 seeds (band ±1 sd); same test halves and "
                 "target draws as transfer_curve.py", ha="center",
                 va="center", fontsize=9, color=ink)
        fig.tight_layout(rect=(0, 0, 1, 1 - head / H))
        os.makedirs(figdir, exist_ok=True)
        stem = os.path.join(figdir, name)
        for ext in ("png", "pdf"):
            fig.savefig(f"{stem}.{ext}", dpi=170)
            print(f"Wrote {stem}.{ext}")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(
        description="Weighted augmentation (source + n target, reweighted to "
                    "the target by the mixture ratio) vs target-only and "
                    "unweighted augmentation, on transfer_curve.py's splits.")
    ap.add_argument("--data", default="data/analysis.pkl")
    ap.add_argument("--ds-labels", default="data/ds_labels.pkl")
    ap.add_argument("--results", default="results")
    ap.add_argument("--figdir", default="figs_rev")
    ap.add_argument("--axis-pair", default="h1_l1", choices=sorted(AXES))
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--measure", default="baseline", choices=sorted(MEASURES))
    ap.add_argument("--min-votes", type=int, default=5)
    ap.add_argument("--min-frac", type=float, default=0.8)
    ap.add_argument("--min-support", type=int, default=30,
                    help="minimum test points for a class to enter the "
                         "worst-class summary (transfer_curve.py uses 30)")
    ap.add_argument("--seed", type=int, default=0,
                    help="first split seed (split seeds are seed .. "
                         "seed+seeds-1, as transfer_curve.py's range(seeds) "
                         "when seed = 0) and the domain-classifier seed")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--features", default="both",
                    choices=["scores", "physical", "both"])
    ap.add_argument("--clf", default="gbm", choices=["logistic", "gbm"])
    ap.add_argument("--weight-fit", default="all", choices=["all", "pool"],
                    help="which target rows train the domain classifier; "
                         "see the module docstring")
    ap.add_argument("--tag", default="",
                    help="suffix for output files; the figure reads only "
                         "untagged runs")
    ap.add_argument("--figure", action="store_true",
                    help="draw figs_rev/E3c_weighted_augmentation{,_h1l1}"
                         ".{png,pdf} from the untagged summary CSVs on disk "
                         "and exit")
    # ---- round 2
    ap.add_argument("--prefix", default="rev_E3c_",
                    help="output file prefix (round 2: rev_C6_)")
    ap.add_argument("--exclude-phys", default="q_value",
                    help="comma-separated physical columns left out of the "
                         "domain classifier; 'none' keeps all seven (round 1)")
    ap.add_argument("--expect-rows", type=int, default=None,
                    help="expected agreement-subset size; default follows the "
                         "file name of --data (AGREE_EXPECT)")
    ap.add_argument("--ref-csv", default="",
                    help="transfer_curve.py --truth agree CSV for the same "
                         "data and axis, for the split cross-check")
    ap.add_argument("--headline-min", type=int, default=500,
                    help="min source and target rows for a class to be "
                         "headline-eligible")
    ap.add_argument("--overwrite", action="store_true",
                    help="allow replacing existing output files")
    ap.add_argument("--report", action="store_true",
                    help="cross-axis table, paired verdicts and figure from "
                         "<prefix>runs/perclass/headline CSVs, then exit")
    ap.add_argument("--report-tags", nargs="+", default=["", "scores"],
                    help="run tags to tabulate in --report ('' = primary)")
    args = ap.parse_args()
    if args.report:
        report(args)
    elif args.figure:
        figure(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
