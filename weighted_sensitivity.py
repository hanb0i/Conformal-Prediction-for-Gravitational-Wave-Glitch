"""
How much of weighted conformal prediction's coverage recovery is theorem, and
how much depends on the density-ratio model? (ML4PS review Hrqi, point 2.)

Tibshirani, Barber, Candes & Ramdas (2019) guarantee coverage for weighted
split conformal when the likelihood ratio w(x) = dP_target/dP_source is KNOWN
and P(y|x) is unchanged. weighted_cp.py uses an ESTIMATED ratio: the odds of a
cross-fitted source-vs-target domain classifier. This script separates the two.

Part `grid` (real H1 -> L1 detector shift, agreement subset of
cp_shift.py --truth agree, alpha = 0.1, A(x,y) = 1 - f_y(x)):
    sensitivity of weighted Mondrian CP to the density-ratio model. Full
    product of
      classifier   logistic C in {0.01, 1, 100}; HistGradientBoosting at four
                   regularisation settings (the paper's sklearn defaults plus
                   shallow, strongly regularised and weakly regularised)
      calibration  none | Platt (sigmoid) | isotonic, fitted INSIDE each outer
                   cross-fitting fold on inner out-of-fold predictions of the
                   outer training fold only, so no row's calibrated
                   probability ever saw that row
      truncation   none | 99th pct | 99.9th pct of the source weights | cap 20
    on the paper's 'both' design matrix (22 log-scores + 7 log physical
    covariates), plus a few feature-set and unshuffled-fold rows. For every
    configuration: held-out domain log-loss, accuracy, AUC, ECE; Kish ESS; max
    weight; mean source weight (should be 1 for a correct ratio); marginal
    coverage under BOTH unattainable-threshold conventions; worst class and
    classes >5pp low on a fixed common support set; mean set size; and the
    target-calibrated oracle's set size at matched coverage.

Part `repro` (same code, the plurality "matched" sample that weighted_cp.py
    actually uses): reproduces the weighted-CP numbers the submitted paper
    quotes, as an anchor that this script's estimator is the paper's
    estimator, and adds the refusal convention.

Part `synth` (known-weights validity check): the L1 agreement data are split
    at random into a source half A and a pool B; the target T is drawn from B
    by rejection sampling with acceptance a(x) = sigmoid(beta * z(x)), z a
    standardised combination of log snr and log peak_frequency. Then
      p_T(x) / p_A(x) = a(x) / E_A[a(X)]            (true ratio, known)
      P_T(y | x) = P_A(y | x)                         (by construction)
    and within class k
      p_T(x | y=k) / p_A(x | y=k) = a(x) / E_A[a(X) | y=k],
    a per-class constant times a(x). The weighted quantile
    min{j : sum_{i<=j} w_(i) >= (1-alpha)(W + w(x))} is unchanged when every
    weight in the class (calibration and test) is multiplied by the same
    constant, so weighting by a(x) IS exact class-conditional weighted CP and
    the theorem applies to each class separately. Compared, over several beta
    and repetitions: unweighted Mondrian; weighted with the TRUE ratio;
    weighted with the ESTIMATED ratio (the paper's estimator, fitted on
    unlabelled A vs T covariates); plus truncated and logistic variants.

Conventions (cp_shift.py / README):
  * Quantiles are never clamped. When the (weighted) quantile is unattainable
    the threshold does not exist. Two conventions are reported side by side:
      inf      the threshold is +inf: the label is in the set and the point is
               trivially covered. This is the convention of Tibshirani et al.
               and the one under which the theorem holds.
      refuse   the label is left out (the method refuses); a test point whose
               TRUE label is refused counts as a miss.
    A class with no calibration points at all is treated the same way (inf:
    in every set; refuse: never). weighted_cp.py's weighted estimator instead
    counts that case as a miss and leaves it out of the set size; on the
    detector split every class has H1 calibration points, so it never arises.
  * Cross-fitting is shuffled, as in weighted_cp.domain_weights.

Usage:
    python3 weighted_sensitivity.py --part grid --seed 0
    python3 weighted_sensitivity.py --part repro --seed 0
    python3 weighted_sensitivity.py --part synth --design onesided --reps 20
    python3 weighted_sensitivity.py --part synth --design twosided --reps 20 \
        --betas 0,0.5,1,1.5,2,3
    python3 weighted_sensitivity.py --part synth --design twosided \
        --no-estimate --reps 500 --betas 0,0.5,1,1.5,2,3
    python3 weighted_sensitivity.py --part grid --exclude-phys q_value
    python3 weighted_sensitivity.py --part sentinel
    python3 weighted_sensitivity.py --part plot

Clean-sample round (agent C5b; data/analysis_clean.pkl, 150,661 agreement
rows). Outputs carry --prefix (results/<prefix>_*.csv, figs_rev/<C5b>_*), so
no first-round file is touched; --headline-exclude Koi_Fish applies the
revised headline rule (>= 500 / >= 500, Koi_Fish excluded):
    python3 weighted_sensitivity.py --part sens --data data/analysis_clean.pkl \
        --prefix rev_C5b --exclude-phys q_value --headline-exclude Koi_Fish \
        --boot 500 --seed 0
    python3 weighted_sensitivity.py --part synth --data data/analysis_clean.pkl \
        --prefix rev_C5b --exclude-phys q_value --design onesided --reps 20 \
        --seed 0
    python3 weighted_sensitivity.py --part synth --data data/analysis_clean.pkl \
        --prefix rev_C5b --exclude-phys q_value --design twosided --reps 20 \
        --betas 0,0.5,1,1.5,2,3 --seed 0
    python3 weighted_sensitivity.py --part synth --data data/analysis_clean.pkl \
        --prefix rev_C5b --exclude-phys q_value --design onesided \
        --no-estimate --reps 500 --seed 0
    python3 weighted_sensitivity.py --part synth --data data/analysis_clean.pkl \
        --prefix rev_C5b --exclude-phys q_value --design twosided \
        --no-estimate --reps 500 --betas 0,0.5,1,1.5,2,3 --seed 0
    python3 weighted_sensitivity.py --part plot_sens --prefix rev_C5b
  SeedSequence(seed).spawn(R) children are fixed by index, so the 20-rep
  estimated runs reuse exactly the first 20 draws of the 500-rep runs
  (common random numbers; checked: identical true/unweighted rows).

Part `sens`: the paper's estimator (both features WITHOUT q_value, default
    boosted trees, shuffled 3-fold cross-fitting, 1e-6 clip, no calibration,
    no truncation) and the 7 classifiers x 3 calibrations x 4 truncations
    around it, every row labelled by whether it is a one-at-a-time departure
    from the paper's estimator; plus ONE documented row of the paper's
    original estimator WITH q_value. Primary convention (I): an unattainable
    weighted quantile is +inf (label in every set); (R) counts it as a miss.
    Set size = certified labels (finite threshold) + uncertified labels
    (included only through +inf). Per-class 95% percentile intervals from a
    bootstrap with the weights held FIXED (calibration resampled within class,
    target resampled as a whole, as cp_shift.bootstrap_ci mode='both'); the
    same random draws for every configuration.
"""

import argparse
import contextlib
import io
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from cp_shift import CLASSES_22, mondrian_quantiles, coverage, avg_set_size
# The paper's density-ratio estimator lives in weighted_cp.py (commit
# 1d97cc9). It is imported, not copied, so 'same estimator as the paper' is
# true by construction; check_equivalence() also asserts it numerically.
from weighted_cp import (PHYS, build_design, domain_weights,
                         weighted_mondrian_coverage, weighted_avg_set_size,
                         ess)

N_CLASSES = len(CLASSES_22)
IDX = {c: i for i, c in enumerate(CLASSES_22)}

# Classes the submitted paper marked with a dagger and kept out of every
# headline worst-class summary. This is the
# first-round default; the revised paper's rule excludes Koi_Fish only
# (--headline-exclude Koi_Fish), which main() writes into this set.
DAGGER = {"Koi_Fish", "Extremely_Loud", "1080Lines"}

# Classes always reported on H1 -> L1 whatever the worst class turns out to be.
SENS_REPORT = ["Blip", "Low_Frequency_Burst", "Power_Line", "Whistle",
               "Low_Frequency_Lines"]

# Expected agreement-subset sizes, by analysis table (cp_shift.py --truth agree
# filters). The check is a hard stop, not a warning.
EXPECTED_AGREE_ROWS = {"analysis.pkl": 166768, "analysis_clean.pkl": 150661}

# Domain-classifier specifications. 'gbm_default' and 'lr_C1' are the paper's
# make_clf() (weighted_cp.py:159-164 at 1d97cc9). All HistGradientBoosting
# settings not named keep sklearn defaults (sklearn 1.8: max_iter=100,
# learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=20,
# l2_regularization=0, early_stopping='auto', i.e. ON for n > 10,000 with a
# 10% internal validation split and n_iter_no_change=10).
CLF_SPECS = {
    "lr_C0.01": ("logistic", {"C": 0.01}),
    "lr_C1": ("logistic", {"C": 1.0}),
    "lr_C100": ("logistic", {"C": 100.0}),
    "gbm_default": ("gbm", {}),
    "gbm_shallow": ("gbm", {"max_leaf_nodes": 7, "min_samples_leaf": 100,
                            "l2_regularization": 1.0}),
    "gbm_strongreg": ("gbm", {"max_leaf_nodes": 15, "min_samples_leaf": 1000,
                              "learning_rate": 0.05, "max_iter": 200,
                              "l2_regularization": 10.0}),
    "gbm_flexible": ("gbm", {"max_leaf_nodes": 255, "min_samples_leaf": 5,
                             "learning_rate": 0.1, "max_iter": 300,
                             "early_stopping": False}),
}
CALIBS = ["none", "sigmoid", "isotonic"]
TRUNCS = ["none", "p99", "p99.9", "cap20"]


# ------------------------------------------------------------------ loading

def load_agree(data, ds_labels, min_votes=5, min_frac=0.8):
    """
    The agreement subset, by the exact filter sequence of
    cp_shift.py main() --truth agree (cp_shift.py:409-493): inner join to the
    DS labels, ds_scoreable, vol_label == ds_label22, vol_label present,
    vol_votes >= min_votes, vol_frac >= min_frac, label in CLASSES_22.
    """
    df = pd.read_pickle(data)
    print(f"rows in analysis table: {len(df):,}")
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
    df = df[df.vol_label == df.ds_label22].copy()
    print(f"dropped {n2 - len(df):,} rows where plurality and DS disagree; "
          f"{len(df):,} remain")
    n3 = len(df)
    df = df[df.vol_label.notna()]
    print(f"dropped {n3 - len(df):,} rows with no vol_label")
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
    print(f"usable rows (agreement subset): {len(df):,}   by detector: "
          + ", ".join(f"{k} {v:,}" for k, v in df.groupby("ifo").size().items()))
    return df


def load_matched(data, min_votes=5, min_frac=0.8):
    """The sample weighted_cp.py main() uses (weighted_cp.py:426-430 at
    1d97cc9): plurality labels with the vote filters, no DS join."""
    df = pd.read_pickle(data)
    print(f"rows in analysis table: {len(df):,}")
    n0 = len(df)
    df = df[df.vol_label.notna() & df.vol_label.isin(CLASSES_22)]
    print(f"dropped {n0 - len(df):,} rows with no scoreable vol_label")
    n1 = len(df)
    df = df[(df.vol_votes >= min_votes) & (df.vol_frac >= min_frac)].copy()
    print(f"dropped {n1 - len(df):,} rows failing vol_votes >= {min_votes} & "
          f"vol_frac >= {min_frac}")
    df["truth"] = df.vol_label
    print(f"usable rows (plurality, matched): {len(df):,}   by detector: "
          + ", ".join(f"{k} {v:,}" for k, v in df.groupby("ifo").size().items()))
    return df


def arrays(d):
    return d[CLASSES_22].to_numpy(float), d.truth.map(IDX).to_numpy(int)


def quiet_design(src, tgt, which, phys_cols=None):
    """weighted_cp.build_design with its per-call printout suppressed (used
    inside the repetition loop only; the grid prints it once)."""
    with contextlib.redirect_stdout(io.StringIO()):
        return build_design(src, tgt, which,
                            list(PHYS) if phys_cols is None else phys_cols)


# -------------------------------------------------------- domain classifier

def make_base(name, seed):
    kind, kw = CLF_SPECS[name]
    if kind == "logistic":
        return LogisticRegression(max_iter=2000, **kw)
    return HistGradientBoostingClassifier(random_state=seed, **kw)


def _logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def crossfit(X, y, clf_name, seed, cv=3, shuffle=True, calibrate=True):
    """
    Out-of-fold P(target | x) for every pooled row.

    The 'none' output is exactly weighted_cp.domain_weights' probability:
    StratifiedKFold(cv, shuffle, random_state=seed) and a fresh classifier per
    fold (cross_val_predict does the same). With calibrate=True, inside each
    OUTER fold the outer training rows get their own inner out-of-fold
    predictions (StratifiedKFold(cv, shuffle=True, random_state=seed)); a
    Platt map (1-D logistic regression on logit p, effectively unpenalised)
    and an isotonic map are fitted on those and applied to the outer model's
    held-out probabilities. This is sklearn's CalibratedClassifierCV with
    ensemble=False, written out so both maps share the inner fits.
    """
    outer = StratifiedKFold(n_splits=cv, shuffle=shuffle,
                            random_state=seed if shuffle else None)
    out = {"none": np.empty(len(y))}
    if calibrate:
        out["sigmoid"] = np.empty(len(y))
        out["isotonic"] = np.empty(len(y))
    n_conv = 0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        for tr, te in outer.split(X, y):
            m = make_base(clf_name, seed).fit(X[tr], y[tr])
            raw = m.predict_proba(X[te])[:, 1]
            out["none"][te] = raw
            if not calibrate:
                continue
            inner = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
            oof = cross_val_predict(make_base(clf_name, seed), X[tr], y[tr],
                                    cv=inner, method="predict_proba")[:, 1]
            platt = LogisticRegression(C=1e10, max_iter=1000)
            platt.fit(_logit(oof)[:, None], y[tr])
            out["sigmoid"][te] = platt.predict_proba(_logit(raw)[:, None])[:, 1]
            iso = IsotonicRegression(y_min=0.0, y_max=1.0,
                                     out_of_bounds="clip").fit(oof, y[tr])
            out["isotonic"][te] = iso.predict(raw)
        n_conv = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    return out, n_conv


def ece(y, p, bins=15):
    """Expected calibration error of P(target|x), 15 equal-width bins."""
    b = np.minimum((p * bins).astype(int), bins - 1)
    tot = 0.0
    for k in range(bins):
        m = b == k
        if m.any():
            tot += m.sum() * abs(y[m].mean() - p[m].mean())
    return tot / len(y)


def domain_metrics(y, p):
    pc = np.clip(p, 1e-6, 1 - 1e-6)     # the clip the weights use
    return {"domain_logloss": float(log_loss(y, pc)),
            "domain_acc": float(((pc > 0.5) == (y == 1)).mean()),
            "domain_auc": float(roc_auc_score(y, pc)),
            "domain_ece": float(ece(y, pc))}


def weights_from_p(p, n_s, n_t):
    """weighted_cp.domain_weights' transform (weighted_cp.py:196-199 at
    1d97cc9): clip to [1e-6, 1-1e-6], odds, times n_source / n_target."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    odds = p / (1 - p) * (n_s / n_t)
    return odds[:n_s], odds[n_s:]


def truncate(ws, wt, rule):
    """Cap source AND test weights at the same value; the cap is a quantile
    of the SOURCE (calibration) weights, or a fixed 20. No renormalisation is
    needed: the weighted quantile is invariant to a common rescaling."""
    if rule == "none":
        return ws, wt, np.nan
    if rule == "p99":
        c = float(np.quantile(ws, 0.99))
    elif rule == "p99.9":
        c = float(np.quantile(ws, 0.999))
    elif rule == "cap20":
        c = 20.0
    else:
        sys.exit(f"unknown truncation {rule!r}. Stopping.")
    return np.minimum(ws, c), np.minimum(wt, c), c


# ---------------------------------------------------- weighted Mondrian CP

class WeightedMondrian:
    """
    Weighted Mondrian split CP for a fixed calibration / test pair, evaluated
    for any weight vector. Per class k and test point x the threshold is the
    smallest calibration score s_(j) of class k with
    cumsum_j(w) >= (1-alpha)(W_k + w(x))  (Tibshirani et al. 2019, eq. 3, as
    in weighted_cp.weighted_mondrian_coverage), computed for every candidate
    label so that set sizes are exact. Uniform weights reduce it to
    cp_shift.mondrian_quantiles (asserted in check_equivalence).
    """

    def __init__(self, cal_s, cal_y, test_s, test_y, alpha):
        self.alpha = alpha
        self.cal_y, self.test_y = cal_y, test_y
        self.n_cal = np.bincount(cal_y, minlength=N_CLASSES)
        self.n_test = np.bincount(test_y, minlength=N_CLASSES)
        self.sorted_nc, self.sorted_idx = [], []
        for k in range(N_CLASSES):
            ix = np.flatnonzero(cal_y == k)
            nc = 1.0 - cal_s[ix, k]
            o = np.argsort(nc, kind="stable")
            self.sorted_nc.append(nc[o])
            self.sorted_idx.append(ix[o])
        self.test_nc = 1.0 - test_s

    def evaluate(self, cal_w, test_w, subset=None):
        tn = self.test_nc if subset is None else self.test_nc[subset]
        tw = test_w if subset is None else test_w[subset]
        ty = self.test_y if subset is None else self.test_y[subset]
        n = len(ty)
        inset = np.zeros((n, N_CLASSES), dtype=bool)
        infin = np.zeros((n, N_CLASSES), dtype=bool)
        cal_ess = np.zeros(N_CLASSES)
        for k in range(N_CLASSES):
            s = self.sorted_nc[k]
            if len(s) == 0:
                inset[:, k] = True
                infin[:, k] = True
                continue
            w = cal_w[self.sorted_idx[k]]
            cal_ess[k] = ess(w)
            cw = np.cumsum(w)
            need = (1 - self.alpha) * (cw[-1] + tw)
            j = np.searchsorted(cw, need, side="left")
            fin = j < len(s)
            thr = np.where(fin, s[np.minimum(j, len(s) - 1)], np.inf)
            inset[:, k] = tn[:, k] <= thr
            infin[:, k] = ~fin
        rows = np.arange(n)
        hit = inset[rows, ty]
        refused = infin[rows, ty]
        hit_ref = hit & ~refused
        sup = np.bincount(ty, minlength=N_CLASSES)
        with np.errstate(invalid="ignore", divide="ignore"):
            cov_inf = np.bincount(ty, weights=hit, minlength=N_CLASSES) / sup
            cov_ref = np.bincount(ty, weights=hit_ref, minlength=N_CLASSES) / sup
        size_inf = inset.sum(axis=1)
        size_ref = (inset & ~infin).sum(axis=1)
        return {
            "cov_inf": np.where(sup > 0, cov_inf, np.nan),
            "cov_ref": np.where(sup > 0, cov_ref, np.nan),
            "unserv_k": np.where(sup > 0, np.bincount(
                ty, weights=refused, minlength=N_CLASSES) / np.maximum(sup, 1),
                np.nan),
            "n_test_k": sup,
            "cal_ess": cal_ess,
            "marginal_inf": float(hit.mean()),
            "marginal_refuse": float(hit_ref.mean()),
            "marginal_served": (float(hit[~refused].mean())
                                if (~refused).any() else np.nan),
            "unservable_frac": float(refused.mean()),
            "frac_any_inf_label": float(infin.any(axis=1).mean()),
            "frac_all22": float((size_inf == N_CLASSES).mean()),
            "set_size_inf": float(size_inf.mean()),
            "set_size_refuse": float(size_ref.mean()),
            # per test point: true-class threshold infinite (for by-run splits)
            "refused_pt": refused,
            # per label: fraction of test points whose set contains it only
            # through an infinite threshold (its share of the uncertified size)
            "uncert_label_frac": infin.mean(axis=0),
        }


def class_summary(res, mask, alpha, prefix):
    """Worst class and count >5pp below nominal over a FIXED class mask."""
    out = {}
    for conv in ("inf", "ref"):
        c = res[f"cov_{conv}"]
        v = c[mask]
        if np.isnan(v).any():
            sys.exit(f"internal error: NaN coverage inside the {prefix} set. "
                     "Stopping.")
        j = int(np.argmin(v))
        out[f"{prefix}_worst_class_{conv}"] = np.array(CLASSES_22)[mask][j]
        out[f"{prefix}_worst_cov_{conv}"] = float(v[j])
        out[f"{prefix}_n_below_5pp_{conv}"] = int((v < (1 - alpha) - 0.05).sum())
    out[f"{prefix}_min_cal_ess"] = float(res["cal_ess"][mask].min())
    out[f"{prefix}_n_cal_ess_lt100"] = int((res["cal_ess"][mask] < 100).sum())
    return out


def support_masks(n_cal, n_test):
    """Two fixed, method-agnostic class sets for worst-class summaries.
    'common': Table 1's rule, >= 500 calibration and >= 500 test points, no
    excluded class (DAGGER: the first-round dagger set by default, Koi_Fish
    only under --headline-exclude Koi_Fish). 'broad': >= 100 and >= 100, no
    excluded class."""
    nd = np.array([c not in DAGGER for c in CLASSES_22])
    common = (n_cal >= 500) & (n_test >= 500) & nd
    broad = (n_cal >= 100) & (n_test >= 100) & nd
    return common, broad


# ------------------------------------------------------------ oracle frontier

def oracle_frontier(tgt_s, tgt_y, seed, alphas):
    """Target-calibrated Mondrian on a random half of the target, evaluated
    on the other half, over a fine alpha grid. Same split as
    weighted_cp.oracle_frontier (default_rng(seed).permutation)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(tgt_y))
    half = len(tgt_y) // 2
    ci, ti = perm[:half], perm[half:]
    rows = []
    for a in alphas:
        wm = WeightedMondrian(tgt_s[ci], tgt_y[ci], tgt_s[ti], tgt_y[ti], a)
        r = wm.evaluate(np.ones(half), np.ones(len(ti)))
        rows.append({"alpha": a, "marginal_inf": r["marginal_inf"],
                     "marginal_refuse": r["marginal_refuse"],
                     "set_size_inf": r["set_size_inf"],
                     "set_size_refuse": r["set_size_refuse"],
                     "unservable_frac": r["unservable_frac"]})
    return pd.DataFrame(rows), ci, ti


def match_oracle(fr, marginal, conv="inf"):
    j = int(np.argmin(np.abs(fr[f"marginal_{conv}"].to_numpy() - marginal)))
    r = fr.iloc[j]
    return float(r.alpha), float(r[f"marginal_{conv}"]), float(r[f"set_size_{conv}"])


# ------------------------------------------------------------- equivalence

def check_equivalence(Xs, Xt, src_s, src_y, tgt_s, tgt_y, seed, alpha,
                      p_none_gbm):
    """
    Assert that (1) crossfit('gbm_default', 'none') reproduces
    weighted_cp.domain_weights exactly, (2) WeightedMondrian under the inf
    convention reproduces weighted_cp.weighted_mondrian_coverage and
    weighted_avg_set_size, and (3) under uniform weights it reproduces
    cp_shift.mondrian_quantiles + coverage + avg_set_size.
    """
    ws_ref, wt_ref, acc_ref = domain_weights(Xs, Xt, seed, "gbm", cv=3,
                                             shuffle=True)
    ws, wt = weights_from_p(p_none_gbm, len(Xs), len(Xt))
    if not (np.array_equal(ws, ws_ref) and np.array_equal(wt, wt_ref)):
        d = max(np.abs(ws - ws_ref).max(), np.abs(wt - wt_ref).max())
        sys.exit(f"crossfit does not reproduce weighted_cp.domain_weights "
                 f"(max |diff| {d:.3g}). Stopping.")
    print(f"  [ok] gbm_default/none weights == weighted_cp.domain_weights "
          f"(accuracy {acc_ref:.4f})")

    wm = WeightedMondrian(src_s, src_y, tgt_s, tgt_y, alpha)
    r = wm.evaluate(ws, wt)
    measure = lambda s, k: 1.0 - s[:, k]
    cond, marg, sup, serv = weighted_mondrian_coverage(
        src_s, src_y, ws, tgt_s, tgt_y, wt, alpha, measure)
    ok = ~np.isnan(cond)
    if not np.allclose(cond[ok], r["cov_inf"][ok]) or \
            (np.all(wm.n_cal > 0) and not np.isclose(marg, r["marginal_inf"])):
        sys.exit("WeightedMondrian(inf) != weighted_mondrian_coverage. Stopping.")
    sz = weighted_avg_set_size(src_s, src_y, ws, tgt_s, wt, alpha, measure)
    if np.all(wm.n_cal > 0) and not np.isclose(sz, r["set_size_inf"]):
        sys.exit(f"set size {r['set_size_inf']} != weighted_avg_set_size "
                 f"{sz}. Stopping.")
    print(f"  [ok] weighted coverage / set size == weighted_cp "
          f"(marginal {marg:.4f}, size {sz:.3f}, "
          f"infinite-threshold fraction {1 - serv.mean():.4f})")

    u = wm.evaluate(np.ones(len(src_y)), np.ones(len(tgt_y)))
    q, _ = mondrian_quantiles(src_s, src_y, N_CLASSES, alpha)
    cond, marg, sup, excl, marg_all = coverage(tgt_s, tgt_y, q, N_CLASSES)
    fin = ~np.isnan(q) & (sup > 0)
    if not np.allclose(cond[fin], u["cov_ref"][fin]) or \
            not np.isclose(marg_all, u["marginal_refuse"]) or \
            excl != int(round(u["unservable_frac"] * len(tgt_y))):
        sys.exit("uniform-weight WeightedMondrian != cp_shift. Stopping.")
    if np.all(~np.isnan(q)) and not np.isclose(
            avg_set_size(tgt_s, q), u["set_size_refuse"]):
        sys.exit("uniform-weight set size != cp_shift.avg_set_size. Stopping.")
    print(f"  [ok] uniform weights == cp_shift Mondrian (marginal "
          f"{marg:.4f}, marginal_all {marg_all:.4f}, unservable {excl})")


# --------------------------------------------------------------- part: grid

def run_grid(df, args, label, configs):
    """Fit every (features, classifier, folds) once; evaluate every
    calibration x truncation on it. `configs` is a list of
    (features, clf_name, shuffle, calibrate, truncs)."""
    t0 = time.time()
    src = df[df.ifo == args.source]
    tgt = df[df.ifo == args.target]
    src_s, src_y = arrays(src)
    tgt_s, tgt_y = arrays(tgt)
    n_s, n_t = len(src), len(tgt)
    print(f"\n[{label}] source {args.source} n={n_s:,}   target {args.target} "
          f"n={n_t:,}   alpha {args.alpha}   seed {args.seed}")
    wm = WeightedMondrian(src_s, src_y, tgt_s, tgt_y, args.alpha)
    common, broad = support_masks(wm.n_cal, wm.n_test)
    print(f"common support set ({int(common.sum())} classes, >=500 cal & "
          f">=500 test, no dagger): {list(np.array(CLASSES_22)[common])}")
    print(f"broad support set ({int(broad.sum())} classes, >=100 & >=100, no "
          f"dagger): {list(np.array(CLASSES_22)[broad])}")

    # Up to 0.6 so that low refusal-convention marginals of untruncated
    # weighted configurations still have an interior match.
    alphas = np.round(np.arange(0.005, 0.6005, 0.001), 3)
    fr, ci, ti = oracle_frontier(tgt_s, tgt_y, args.seed, alphas)
    fr.to_csv(os.path.join(args.results,
                           f"{args.prefix}_oracle_frontier_{label}{args.tag}.csv"),
              index=False)
    print(f"oracle frontier over {len(alphas)} alphas -> "
          f"{args.prefix}_oracle_frontier_{label}{args.tag}.csv")

    rows, pcs = [], []
    y_dom = np.r_[np.zeros(n_s), np.ones(n_t)]

    def record(base, res, res_half):
        row = dict(base)
        for k in ("marginal_inf", "marginal_refuse", "marginal_served",
                  "unservable_frac", "frac_any_inf_label", "frac_all22",
                  "set_size_inf", "set_size_refuse"):
            row[k] = res[k]
        row.update(class_summary(res, common, args.alpha, "common"))
        row.update(class_summary(res, broad, args.alpha, "broad"))
        # Like-for-like efficiency comparator: the oracle at the alpha whose
        # realised marginal matches, both on the oracle's held-out half.
        for conv in ("inf", "refuse"):
            m = res_half[f"marginal_{conv}"]
            a, om, osz = match_oracle(fr, m, conv)
            row[f"half_marginal_{conv}"] = m
            row[f"half_set_size_{conv}"] = res_half[f"set_size_{conv}"]
            row[f"oracle_alpha_matched_{conv}"] = a
            row[f"oracle_marginal_matched_{conv}"] = om
            row[f"oracle_set_size_matched_{conv}"] = osz
            row[f"size_ratio_vs_oracle_{conv}"] = (
                res_half[f"set_size_{conv}"] / osz if osz > 0 else np.nan)
            row[f"oracle_alpha_at_grid_edge_{conv}"] = bool(
                a in (float(fr.alpha.min()), float(fr.alpha.max())))
        # The submitted paper's comparison: weighted set size
        # under the inf convention (weighted_avg_set_size) against the oracle's
        # set size under the refuse convention (cp_shift.avg_set_size), at the
        # oracle alpha matched on the weighted inf marginal. Mixed conventions;
        # reported so the submitted ratio can be traced, not endorsed.
        a, _, _ = match_oracle(fr, res_half["marginal_inf"], "inf")
        osz = float(fr.loc[fr.alpha == a, "set_size_refuse"].iloc[0])
        row["oracle_set_size_refuse_at_inf_match"] = osz
        row["size_ratio_paper_mixed"] = (res_half["set_size_inf"] / osz
                                         if osz > 0 else np.nan)
        rows.append(row)
        cid = len(rows) - 1
        for k in range(N_CLASSES):
            pcs.append({"config_id": cid, "features": base["features"],
                        "clf": base["clf"], "calib": base["calib"],
                        "trunc": base["trunc"], "cv_shuffle": base["cv_shuffle"],
                        "class": CLASSES_22[k], "n_cal": int(wm.n_cal[k]),
                        "n_test": int(wm.n_test[k]),
                        "cal_ess": res["cal_ess"][k],
                        "cov_inf": res["cov_inf"][k],
                        "cov_refuse": res["cov_ref"][k],
                        "unserv_frac": res["unserv_k"][k],
                        "in_common": bool(common[k]), "in_broad": bool(broad[k]),
                        "dagger": CLASSES_22[k] in DAGGER})

    # ---- unweighted and oracle reference rows
    ones_s, ones_t = np.ones(n_s), np.ones(n_t)
    base = {"subset": label, "features": "-", "clf": "unweighted",
            "calib": "-", "trunc": "-", "cv_shuffle": "-", "d": 0,
            "n_source": n_s, "n_target": n_t, "alpha": args.alpha,
            "seed": args.seed}
    record({**base, "ess": float(n_s), "ess_frac": 1.0, "max_w_source": 1.0,
            "max_w_target": 1.0, "mean_w_source": 1.0, "mean_invw_target": 1.0},
           wm.evaluate(ones_s, ones_t), wm.evaluate(ones_s, ones_t, ti))

    design_cache = {}
    for feats, clf_name, shuffle, calibrate, truncs in configs:
        if feats not in design_cache:
            if label == "agree" or not design_cache:
                Xs, Xt, _ = build_design(src, tgt, feats, args.phys_cols)
            else:
                Xs, Xt, _ = quiet_design(src, tgt, feats, args.phys_cols)
            design_cache[feats] = np.vstack([Xs, Xt])
        X = design_cache[feats]
        t1 = time.time()
        probs, n_conv = crossfit(X, y_dom, clf_name, args.seed, cv=3,
                                 shuffle=shuffle, calibrate=calibrate)
        if feats == "both" and clf_name == "gbm_default" and shuffle:
            print(f"equivalence checks ({label}):")
            check_equivalence(X[:n_s], X[n_s:], src_s, src_y, tgt_s, tgt_y,
                              args.seed, args.alpha, probs["none"])
        for calib, p in probs.items():
            dm = domain_metrics(y_dom, p)
            ws0, wt0 = weights_from_p(p, n_s, n_t)
            for tr in truncs:
                ws, wt, cap = truncate(ws0, wt0, tr)
                e = ess(ws)
                b = {"subset": label, "phys_excluded": args.exclude_phys or "-",
             "features": feats, "clf": clf_name,
                     "calib": calib, "trunc": tr, "cv_shuffle": shuffle,
                     "d": X.shape[1], "n_source": n_s, "n_target": n_t,
                     "alpha": args.alpha, "seed": args.seed, **dm,
                     "convergence_warnings": n_conv,
                     "w_cap": cap,
                     "n_capped_source": int((ws0 > cap).sum()) if tr != "none" else 0,
                     "n_capped_target": int((wt0 > cap).sum()) if tr != "none" else 0,
                     "mean_w_source_untrunc": float(ws0.mean()),
                     "mean_invw_target_untrunc": float((1 / wt0).mean()),
                     "mean_w_source": float(ws.mean()),
                     "mean_invw_target": float((1 / wt).mean()),
                     "max_w_source": float(ws.max()),
                     "max_w_target": float(wt.max()),
                     "ess": e, "ess_frac": e / n_s}
                record(b, wm.evaluate(ws, wt), wm.evaluate(ws, wt, ti))
        last = rows[-1]
        print(f"  {feats:8s} {clf_name:13s} shuffle={shuffle!s:5s} "
              f"calib={'yes' if calibrate else 'no ':3s} "
              f"acc {dm['domain_acc']:.3f}  fit {time.time() - t1:5.1f}s  "
              f"[last row: {last['calib']}/{last['trunc']} "
              f"marg_inf {last['marginal_inf']:.4f} "
              f"size {last['set_size_inf']:.2f}]", flush=True)

    # ---- oracle reference row, on its own half
    wo = WeightedMondrian(tgt_s[ci], tgt_y[ci], tgt_s[ti], tgt_y[ti], args.alpha)
    ro = wo.evaluate(np.ones(len(ci)), np.ones(len(ti)))
    row = {"subset": label, "features": "-", "clf": "oracle_target",
           "calib": "-", "trunc": "-", "cv_shuffle": "-", "d": 0,
           "n_source": len(ci), "n_target": len(ti), "alpha": args.alpha,
           "seed": args.seed, "ess": float(len(ci)), "ess_frac": 1.0}
    for k in ("marginal_inf", "marginal_refuse", "marginal_served",
              "unservable_frac", "frac_any_inf_label", "frac_all22",
              "set_size_inf", "set_size_refuse"):
        row[k] = ro[k]
    # The oracle's class counts differ (half the target); the summary is on
    # the same fixed class sets for comparability, with its own n.
    row.update(class_summary(ro, common, args.alpha, "common"))
    row.update(class_summary(ro, broad, args.alpha, "broad"))
    rows.append(row)

    out = pd.DataFrame(rows)
    out.insert(0, "config_id", np.arange(len(out)))
    pc = pd.DataFrame(pcs)
    print(f"[{label}] {len(out)} rows in {time.time() - t0:.0f}s")
    return out, pc


def grid_configs():
    cfg = []
    for clf in CLF_SPECS:
        cfg.append(("both", clf, True, True, TRUNCS))
    # Feature-set factor at the paper's two classifiers (no calibration).
    for feats in ("scores", "physical"):
        for clf in ("lr_C1", "gbm_default"):
            cfg.append((feats, clf, True, False, TRUNCS))
    # The superseded run-blocked folds, for the record.
    cfg.append(("both", "gbm_default", False, False, ["none"]))
    cfg.append(("scores", "lr_C1", False, False, ["none"]))
    return cfg


def repro_configs():
    cfg = []
    for feats in ("scores", "physical", "both"):
        for clf in ("lr_C1", "gbm_default"):
            cfg.append((feats, clf, True, False, ["none"]))
    cfg.append(("both", "gbm_default", False, False, ["none"]))
    cfg.append(("scores", "lr_C1", False, False, ["none"]))
    return cfg


def print_grid(out):
    cols = ["config_id", "features", "clf", "calib", "trunc", "cv_shuffle",
            "domain_acc", "domain_auc", "domain_ece", "ess_frac", "max_w_source",
            "mean_w_source", "marginal_inf", "marginal_refuse",
            "unservable_frac", "common_worst_cov_inf", "common_worst_class_inf",
            "common_n_below_5pp_inf", "common_worst_cov_ref",
            "set_size_inf", "size_ratio_vs_oracle_inf"]
    cols = [c for c in cols if c in out.columns]
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(out[cols].round(4).to_string(index=False))


# -------------------------------------------------------------- part: synth

def sigmoid(t):
    return 1.0 / (1.0 + np.exp(-t))


def run_synth(df, args):
    """
    Known-ratio covariate shift built from the L1 agreement data. Each
    repetition draws a random half A and the complementary half B.

      onesided  source S = A; target T = B thinned with acceptance
                a_t(x) = sigmoid(beta z). True ratio p_T/p_S = a_t / E[a_t],
                bounded above by 1 / E[a_t] (about 2), so the shift is mild by
                construction: T only re-weights where S already has mass.
      twosided  source S = A thinned with a_s(x) = sigmoid(-beta z); target
                T = B thinned with a_t(x) = sigmoid(beta z). True ratio
                p_T/p_S = (a_t / a_s) E[a_s] / E[a_t] = c exp(beta z):
                unbounded, heavy-tailed, so large beta reaches an
                extreme-weight regime like the real H1 -> L1 problem's.

    In both, selection depends on x only, so P_T(y|x) = P_S(y|x) and the
    class-conditional ratio is a per-class constant times the marginal one.
    """
    l1 = df[df.ifo == "L1"].reset_index(drop=True)
    S, Y = arrays(l1)
    n = len(l1)
    print(f"\n[synth/{args.design}] L1 agreement rows: {n:,}   "
          f"estimate={not args.no_estimate}")
    for c in ("snr", "peak_frequency"):
        v = l1[c].to_numpy(float)
        if np.isnan(v).any() or (v <= 0).any():
            sys.exit(f"{c} has NaN or non-positive values; log undefined. Stop.")
    u1 = np.log(l1.snr.to_numpy(float))
    u2 = np.log(l1.peak_frequency.to_numpy(float))
    u1 = (u1 - u1.mean()) / u1.std()
    u2 = (u2 - u2.mean()) / u2.std()
    print(f"corr(std log snr, std log peak_frequency) = "
          f"{np.corrcoef(u1, u2)[0, 1]:.3f}")
    # Two shift directions, fixed before any result was seen: the task's
    # example (sum) and its orthogonal complement (difference).
    dirs = {}
    for name, v in (("snr_plus_pf", u1 + u2), ("snr_minus_pf", u1 - u2)):
        dirs[name] = (v - v.mean()) / v.std()
    betas = [float(b) for b in args.betas.split(",")]
    half = n // 2
    ss = np.random.SeedSequence(args.seed).spawn(args.reps)
    rows, pcs = [], []
    t0 = time.time()
    for r in range(args.reps):
        rng = np.random.default_rng(ss[r])
        perm = rng.permutation(n)
        A0, B = perm[:half], perm[half:]
        uB = rng.random(len(B))          # common random numbers across beta
        uA = rng.random(len(A0))
        for dname, z in dirs.items():
            for beta in betas:
                a_t = sigmoid(beta * z)
                T = B[uB < a_t[B]]
                if args.design == "onesided":
                    A = A0
                    w_true = a_t                          # up to a constant
                    true_ratio = a_t / a_t[B].mean()
                else:
                    a_s = sigmoid(-beta * z)
                    A = A0[uA < a_s[A0]]
                    w_true = np.exp(beta * z)             # = a_t / a_s
                    true_ratio = (a_t / a_s) * (a_s[A0].mean() / a_t[B].mean())
                cal_s, cal_y, te_s, te_y = S[A], Y[A], S[T], Y[T]
                wm = WeightedMondrian(cal_s, cal_y, te_s, te_y, args.alpha)
                methods = {"unweighted": (np.ones(len(A)), np.ones(len(T))),
                           "true": (w_true[A], w_true[T])}
                ws, wt, _ = truncate(w_true[A], w_true[T], "p99")
                methods["true_p99"] = (ws, wt)
                yd = np.r_[np.zeros(len(A)), np.ones(len(T))]
                # The truth-side domain metrics: the Bayes classifier's
                # P(T|x) = n_T r / (n_T r + n_S), r = p_T/p_S -- best achievable.
                pb = (len(T) * true_ratio) / (len(T) * true_ratio + len(A))
                pb = np.r_[pb[A], pb[T]]
                dmets = {"true": {**domain_metrics(yd, pb),
                                  "corr_logw_true": 1.0, "rmse_logw_true": 0.0}}
                dmets["true_p99"] = dmets["true"]
                if not args.no_estimate:
                    # args.phys_cols honours --exclude-phys (q_value is left
                    # out in the clean-sample round; the first round used all 7)
                    Xs, Xt, _ = quiet_design(l1.iloc[A], l1.iloc[T], "both",
                                             args.phys_cols)
                    X = np.vstack([Xs, Xt])
                    lt = np.log(np.r_[true_ratio[A], true_ratio[T]])
                    for est, clf in (("est_gbm", "gbm_default"),
                                     ("est_lr", "lr_C1")):
                        probs, _ = crossfit(X, yd, clf, args.seed, cv=3,
                                            shuffle=True, calibrate=False)
                        ws, wt = weights_from_p(probs["none"], len(A), len(T))
                        methods[est] = (ws, wt)
                        le = np.log(np.r_[ws, wt])
                        with np.errstate(invalid="ignore", divide="ignore"):
                            cr = (float(np.corrcoef(lt, le)[0, 1])
                                  if lt.std() > 0 else np.nan)
                        dmets[est] = {**domain_metrics(yd, probs["none"]),
                                      "corr_logw_true": cr,
                                      "rmse_logw_true": float(
                                          np.sqrt(np.mean((le - lt) ** 2)))}
                        if est == "est_gbm":
                            ws9, wt9, _ = truncate(ws, wt, "p99")
                            methods["est_gbm_p99"] = (ws9, wt9)
                            dmets["est_gbm_p99"] = dmets["est_gbm"]
                for m, (ws, wt) in methods.items():
                    res = wm.evaluate(ws, wt)
                    e = ess(ws)
                    row = {"rep": r, "design": args.design, "direction": dname,
                           "beta": beta, "method": m, "n_source": len(A),
                           "n_target": len(T),
                           "accept_rate": len(T) / len(B),
                           "ess": e, "ess_frac": e / len(A),
                           "max_w_over_mean": float(ws.max() / ws.mean()),
                           **dmets.get(m, {})}
                    for k in ("marginal_inf", "marginal_refuse",
                              "marginal_served", "unservable_frac",
                              "frac_any_inf_label", "frac_all22",
                              "set_size_inf", "set_size_refuse"):
                        row[k] = res[k]
                    # certified = finite-threshold labels (= the (R) set);
                    # uncertified = labels present only through +inf
                    row["set_size_certified"] = res["set_size_refuse"]
                    row["set_size_uncertified"] = (res["set_size_inf"]
                                                   - res["set_size_refuse"])
                    rows.append(row)
                    for k in range(N_CLASSES):
                        pcs.append({"rep": r, "direction": dname, "beta": beta,
                                    "method": m, "class": CLASSES_22[k],
                                    "n_cal": int(wm.n_cal[k]),
                                    "n_test": int(wm.n_test[k]),
                                    "cal_ess": res["cal_ess"][k],
                                    "cov_inf": res["cov_inf"][k],
                                    "cov_refuse": res["cov_ref"][k],
                                    "unserv_frac": res["unserv_k"][k]})
        if (r + 1) % max(1, args.reps // 20) == 0:
            print(f"  rep {r + 1}/{args.reps} done ({time.time() - t0:.0f}s)",
                  flush=True)
    return pd.DataFrame(rows), pd.DataFrame(pcs)


def summarise_synth(reps, pcs, alpha, min_n):
    """
    Per (direction, beta): the class set = classes with >= min_n calibration
    AND >= min_n target points in EVERY repetition (method-agnostic, so every
    method is scored on the same classes). Then per method: mean/sd over
    repetitions of marginal coverage (both conventions), set size, ESS; the
    per-repetition worst class; and the per-class mean coverage across
    repetitions, whose minimum is what the theorem speaks to (E[coverage_k]
    >= 1 - alpha for every k).
    """
    nominal = 1 - alpha
    out, pcs_out = [], []
    for (d, b), g in pcs.groupby(["direction", "beta"]):
        sup = g[g.method == "unweighted"].groupby("class")[["n_cal", "n_test"]].min()
        keep = sup[(sup.n_cal >= min_n) & (sup.n_test >= min_n)].index.tolist()
        R = g.rep.nunique()
        for m, gm in g.groupby("method"):
            gk = gm[gm["class"].isin(keep)]
            per_rep_worst_inf = gk.groupby("rep").cov_inf.min()
            per_rep_worst_ref = gk.groupby("rep").cov_refuse.min()
            per_rep_below = gk.groupby("rep").cov_inf.apply(
                lambda v: int((v < nominal - 0.05).sum()))
            cls = gk.groupby("class").agg(
                mean_cov_inf=("cov_inf", "mean"), sd_cov_inf=("cov_inf", "std"),
                mean_cov_refuse=("cov_refuse", "mean"),
                sd_cov_refuse=("cov_refuse", "std"),
                mean_n_cal=("n_cal", "mean"), mean_n_test=("n_test", "mean"),
                mean_cal_ess=("cal_ess", "mean"),
                mean_unserv=("unserv_frac", "mean"))
            cls["se_cov_inf"] = cls.sd_cov_inf / np.sqrt(R)
            cls["z_vs_nominal_inf"] = (cls.mean_cov_inf - nominal) / cls.se_cov_inf
            for c, rr in cls.iterrows():
                pcs_out.append({"direction": d, "beta": b, "method": m,
                                "class": c, "reps": R, **rr.to_dict()})
            rm = reps[(reps.direction == d) & (reps.beta == b) & (reps.method == m)]
            worst_c = cls.mean_cov_inf.idxmin()
            row = {"design": rm.design.iloc[0] if len(rm) else "",
                   "direction": d, "beta": b, "method": m, "reps": R,
                   "n_classes_scored": len(keep),
                   "classes_scored": ";".join(keep),
                   "accept_rate": rm.accept_rate.mean(),
                   "n_target_mean": rm.n_target.mean()}
            for k in ("marginal_inf", "marginal_refuse", "marginal_served",
                      "unservable_frac", "frac_any_inf_label",
                      "frac_all22", "set_size_inf", "set_size_refuse",
                      "set_size_certified", "set_size_uncertified",
                      "ess_frac", "n_source",
                      "max_w_over_mean", "domain_acc", "domain_auc",
                      "domain_ece", "domain_logloss", "corr_logw_true",
                      "rmse_logw_true"):
                if k in rm.columns:
                    row[f"{k}_mean"] = rm[k].mean()
                    row[f"{k}_sd"] = rm[k].std()
            row.update({
                "worst_class_of_means": worst_c,
                "worst_mean_cov_inf": cls.mean_cov_inf.min(),
                "worst_mean_cov_refuse": cls.mean_cov_refuse.min(),
                "min_z_vs_nominal_inf": float(cls.z_vs_nominal_inf.min()),
                "class_min_z": (cls.z_vs_nominal_inf.idxmin()
                                if cls.z_vs_nominal_inf.notna().any() else ""),
                "n_classes_mean_below_nominal_2se": int(
                    (cls.mean_cov_inf + 2 * cls.se_cov_inf < nominal).sum()),
                "n_classes_mean_below_5pp": int(
                    (cls.mean_cov_inf < nominal - 0.05).sum()),
                "per_rep_worst_cov_inf_mean": per_rep_worst_inf.mean(),
                "per_rep_worst_cov_inf_sd": per_rep_worst_inf.std(),
                "per_rep_worst_cov_refuse_mean": per_rep_worst_ref.mean(),
                "per_rep_n_below_5pp_mean": per_rep_below.mean(),
                "mean_abs_classdev_from_true": np.nan,
            })
            out.append(row)
    s = pd.DataFrame(out)
    pcs_s = pd.DataFrame(pcs_out)
    # How far each method's per-class mean coverage sits from the
    # true-weight method's, averaged over the scored classes.
    for (d, b), g in pcs_s.groupby(["direction", "beta"]):
        tru = g[g.method == "true"].set_index("class").mean_cov_inf
        for m, gm in g.groupby("method"):
            dev = (gm.set_index("class").mean_cov_inf - tru).dropna()
            sel = (s.direction == d) & (s.beta == b) & (s.method == m)
            s.loc[sel, "mean_abs_classdev_from_true"] = float(dev.abs().mean())
            s.loc[sel, "min_classdev_from_true"] = float(dev.min())
    return s, pcs_s


# --------------------------------------------------------------- part: sens

def _boot_prep(wm, cal_w, test_w, classes):
    """Per bootstrapped class: sorted calibration scores and their weights,
    the indices of the target points of that class, their true-class
    nonconformity and their weights."""
    pre = []
    for k in classes:
        tk = np.flatnonzero(wm.test_y == k)
        pre.append((wm.sorted_nc[k], cal_w[wm.sorted_idx[k]], tk,
                    wm.test_nc[tk, k], test_w[tk]))
    return pre


def _cov_from_counts(pre, cal_cnt, tcnt, alpha):
    """Per-class coverage of a resample given as multiplicities. A point drawn
    c times adds c * w to the cumulative weight; zero-count points add nothing,
    so the first index whose cumulative weight reaches (1-alpha)(W* + w(x)) is
    always a drawn point: this is the weighted quantile of the resample."""
    ci = np.full(len(pre), np.nan)
    cr = np.full(len(pre), np.nan)
    for j, (s, w, tk, tnc, tw) in enumerate(pre):
        ct = tcnt[tk]
        tot = ct.sum()
        if tot == 0:
            continue
        if len(s) == 0:              # no calibration point: (I) in, (R) miss
            ci[j], cr[j] = 1.0, 0.0
            continue
        cw = np.cumsum(w * cal_cnt[j])
        jj = np.searchsorted(cw, (1 - alpha) * (cw[-1] + tw), side="left")
        fin = jj < len(s)
        le = tnc <= s[np.minimum(jj, len(s) - 1)]
        ci[j] = float((ct * (~fin | le)).sum() / tot)
        cr[j] = float((ct * (fin & le)).sum() / tot)
    return ci, cr


def boot_fixed_weights(wm, cal_w, test_w, classes, alpha, n_boot, seed):
    """
    Percentile bootstrap of per-class coverage with the weights held FIXED
    (weight-estimation noise is NOT included, so the intervals are if anything
    too narrow). Mirrors cp_shift.bootstrap_ci(mode='both'): each class's
    calibration points are resampled within the class (n_k fixed) and the
    per-test-point weighted threshold recomputed; the target is resampled as a
    whole. The draws depend only on class sizes and the seed, so every
    configuration gets the same resamples (common random numbers).
    Returns (cov_inf, cov_ref), each of shape (n_boot, len(classes)).
    """
    pre = _boot_prep(wm, cal_w, test_w, classes)
    # unit multiplicities must reproduce the point estimate exactly
    ci0, cr0 = _cov_from_counts(pre, [np.ones(len(p[0])) for p in pre],
                                np.ones(len(wm.test_y)), alpha)
    r0 = wm.evaluate(cal_w, test_w)
    if not (np.allclose(ci0, r0["cov_inf"][classes], equal_nan=True) and
            np.allclose(cr0, r0["cov_ref"][classes], equal_nan=True)):
        sys.exit("bootstrap kernel does not reproduce the point estimate. "
                 "Stopping.")
    rng = np.random.default_rng(seed)
    n = len(wm.test_y)
    bi = np.full((n_boot, len(classes)), np.nan)
    br = np.full_like(bi, np.nan)
    for b in range(n_boot):
        cal_cnt = [np.bincount(rng.integers(0, len(p[0]), len(p[0])),
                               minlength=len(p[0])) if len(p[0]) else None
                   for p in pre]
        tcnt = np.bincount(rng.integers(0, n, n), minlength=n)
        bi[b], br[b] = _cov_from_counts(pre, cal_cnt, tcnt, alpha)
    return bi, br


def oat_label(clf, calib, trunc):
    """Which one-at-a-time departure from the paper's estimator
    (gbm_default / none / none) a configuration is, if any."""
    d = [clf != "gbm_default", calib != "none", trunc != "none"]
    if not any(d):
        return "paper"
    if sum(d) > 1:
        return "combination"
    return ("classifier", "calibration", "truncation")[d.index(True)]


SENS_RES_KEYS = ("marginal_inf", "marginal_refuse", "marginal_served",
                 "unservable_frac", "frac_any_inf_label", "frac_all22",
                 "set_size_inf", "set_size_refuse")


def run_sens(df, args):
    """
    The clean-sample density-ratio sensitivity study (H1 -> L1). See the module
    docstring, part `sens`. Returns (summary, perclass, prevalence).
    """
    t0 = time.time()
    if "q_value" in args.phys_cols:
        sys.exit("--part sens builds its grid WITHOUT q_value (the with-q_value "
                 "row is added separately); pass --exclude-phys q_value. "
                 "Stopping.")
    src = df[df.ifo == args.source]
    tgt = df[df.ifo == args.target]
    src_s, src_y = arrays(src)
    tgt_s, tgt_y = arrays(tgt)
    n_s, n_t = len(src), len(tgt)
    nominal = 1 - args.alpha
    print(f"\n[sens] source {args.source} n={n_s:,}   target {args.target} "
          f"n={n_t:,}   alpha {args.alpha}   seed {args.seed}   "
          f"bootstrap {args.boot}")
    wm = WeightedMondrian(src_s, src_y, tgt_s, tgt_y, args.alpha)
    common, broad = support_masks(wm.n_cal, wm.n_test)
    print(f"headline exclusion: {sorted(DAGGER)}")
    print(f"common support set ({int(common.sum())} classes, >=500 cal & "
          f">=500 test): {list(np.array(CLASSES_22)[common])}")
    print(f"broad support set ({int(broad.sum())} classes, >=100 & >=100): "
          f"{list(np.array(CLASSES_22)[broad])}")
    boot_idx = list(np.flatnonzero(common)) + [
        IDX[c] for c in SENS_REPORT if not common[IDX[c]]]
    boot_names = [CLASSES_22[k] for k in boot_idx]
    in_common_b = np.array([bool(common[k]) for k in boot_idx])
    run_t = tgt.run.to_numpy()
    qs = (tgt.q_value >= 1e19).to_numpy()

    prev = []
    for (ifo, run), g in df.groupby(["ifo", "run"]):
        prev.append({"ifo": ifo, "run": run, "n": len(g),
                     "n_q_sentinel": int((g.q_value >= 1e19).sum()),
                     "frac_q_sentinel": float((g.q_value >= 1e19).mean())})

    # oracle: target-calibrated Mondrian, random half / other half of L1
    perm = np.random.default_rng(args.seed).permutation(n_t)
    half = n_t // 2
    oci, oti = perm[:half], perm[half:]
    wo = WeightedMondrian(tgt_s[oci], tgt_y[oci], tgt_s[oti], tgt_y[oti],
                          args.alpha)

    rows, pcs = [], []

    def record(base, cal_w, test_w, wmx):
        res = wmx.evaluate(cal_w, test_w)
        row = dict(base)
        for k in SENS_RES_KEYS:
            row[k] = res[k]
        row["set_size_certified"] = res["set_size_refuse"]
        row["set_size_uncertified"] = res["set_size_inf"] - res["set_size_refuse"]
        row.update(class_summary(res, common, args.alpha, "common"))
        row.update(class_summary(res, broad, args.alpha, "broad"))
        for conv in ("inf", "ref"):
            v = res[f"cov_{conv}"][common]
            row[f"common_n_point_below_nominal_{conv}"] = int((v < nominal).sum())
        if wmx is wm:
            rp = res["refused_pt"]
            for r in sorted(np.unique(run_t)):
                row[f"unserv_frac_{r}"] = float(rp[run_t == r].mean())
            row["frac_of_infinite_with_q_sentinel"] = float(
                (rp & qs).sum() / max(rp.sum(), 1))
            row["unserv_frac_non_sentinel"] = float(rp[~qs].mean())
        bi, br = boot_fixed_weights(wmx, cal_w, test_w, boot_idx, args.alpha,
                                    args.boot, args.seed)
        lo, hi = {}, {}
        for conv, B in (("inf", bi), ("ref", br)):
            lo[conv], hi[conv] = np.nanpercentile(B, [2.5, 97.5], axis=0)
            mn = B[:, in_common_b].min(axis=1)
            row[f"common_min_cov_{conv}_boot_lo"] = float(np.percentile(mn, 2.5))
            row[f"common_min_cov_{conv}_boot_hi"] = float(np.percentile(mn, 97.5))
            j = boot_names.index(row[f"common_worst_class_{conv}"])
            row[f"common_worst_cov_{conv}_lo"] = float(lo[conv][j])
            row[f"common_worst_cov_{conv}_hi"] = float(hi[conv][j])
            row[f"common_n_ci_below_nominal_{conv}"] = int(
                (hi[conv][in_common_b] < nominal).sum())
            row[f"common_classes_ci_below_nominal_{conv}"] = ";".join(
                n for n, h, ic in zip(boot_names, hi[conv], in_common_b)
                if ic and h < nominal)
            cv = res[f"cov_{conv}"]
            row[f"common_classes_point_below_nominal_{conv}"] = ";".join(
                CLASSES_22[k] for k in np.flatnonzero(common) if cv[k] < nominal)
        for c in SENS_REPORT:
            k, j = IDX[c], boot_names.index(c)
            row[f"{c}_cov_inf"] = float(res["cov_inf"][k])
            row[f"{c}_cov_inf_lo"] = float(lo["inf"][j])
            row[f"{c}_cov_inf_hi"] = float(hi["inf"][j])
            row[f"{c}_cov_ref"] = float(res["cov_ref"][k])
            row[f"{c}_cov_ref_lo"] = float(lo["ref"][j])
            row[f"{c}_cov_ref_hi"] = float(hi["ref"][j])
            row[f"{c}_unserv"] = float(res["unserv_k"][k])
            row[f"{c}_cal_ess"] = float(res["cal_ess"][k])
        rows.append(row)
        cid = len(rows) - 1
        for k in range(N_CLASSES):
            jb = boot_names.index(CLASSES_22[k]) if k in boot_idx else None
            pcs.append({"config_id": cid, "clf": base["clf"],
                        "calib": base["calib"], "trunc": base["trunc"],
                        "phys_excluded": base["phys_excluded"],
                        "oat": base["oat"], "class": CLASSES_22[k],
                        "n_cal": int(wmx.n_cal[k]), "n_test": int(wmx.n_test[k]),
                        "cal_ess": float(res["cal_ess"][k]),
                        "cov_inf": res["cov_inf"][k],
                        "cov_inf_lo": lo["inf"][jb] if jb is not None else np.nan,
                        "cov_inf_hi": hi["inf"][jb] if jb is not None else np.nan,
                        "cov_refuse": res["cov_ref"][k],
                        "cov_refuse_lo": lo["ref"][jb] if jb is not None else np.nan,
                        "cov_refuse_hi": hi["ref"][jb] if jb is not None else np.nan,
                        "unserv_frac": res["unserv_k"][k],
                        "uncert_label_frac": float(res["uncert_label_frac"][k]),
                        "in_common": bool(common[k]), "in_broad": bool(broad[k]),
                        "headline_excluded": CLASSES_22[k] in DAGGER})
        return row

    ref = {"features": "-", "phys_excluded": "-", "calib": "-", "trunc": "-",
           "oat": "reference", "cv_shuffle": "-", "d": 0, "alpha": args.alpha,
           "seed": args.seed}
    record({**ref, "clf": "unweighted", "n_source": n_s, "n_target": n_t,
            "ess": float(n_s), "ess_frac": 1.0, "max_w_source": 1.0,
            "max_w_target": 1.0}, np.ones(n_s), np.ones(n_t), wm)
    print(f"  unweighted done ({time.time() - t0:.0f}s)", flush=True)

    y_dom = np.r_[np.zeros(n_s), np.ones(n_t)]
    designs = [(args.phys_cols, args.exclude_phys, list(CLF_SPECS), True,
                TRUNCS),
               # the ONE documented row of the paper's original estimator
               (list(PHYS), "-", ["gbm_default"], False, ["none"])]
    for phys, excl, clfs, calibrate, truncs in designs:
        Xs, Xt, names = build_design(src, tgt, "both", phys)
        print(f"  design columns: {names}")
        X = np.vstack([Xs, Xt])
        for clf_name in clfs:
            t1 = time.time()
            probs, n_conv = crossfit(X, y_dom, clf_name, args.seed, cv=3,
                                     shuffle=True, calibrate=calibrate)
            if clf_name == "gbm_default" and excl != "-":
                print("equivalence checks (paper's estimator, no q_value):")
                check_equivalence(Xs, Xt, src_s, src_y, tgt_s, tgt_y,
                                  args.seed, args.alpha, probs["none"])
            for calib, p in probs.items():
                dm = domain_metrics(y_dom, p)
                ws0, wt0 = weights_from_p(p, n_s, n_t)
                for tr in truncs:
                    ws, wt, cap = truncate(ws0, wt0, tr)
                    e = ess(ws)
                    oat = (oat_label(clf_name, calib, tr) if excl != "-"
                           else "paper_with_q_value")
                    b = {"features": "both", "phys_excluded": excl,
                         "clf": clf_name, "calib": calib, "trunc": tr,
                         "oat": oat, "cv_shuffle": True, "d": X.shape[1],
                         "alpha": args.alpha, "seed": args.seed,
                         "n_source": n_s, "n_target": n_t, **dm,
                         "convergence_warnings": n_conv, "w_cap": cap,
                         "n_capped_source": int((ws0 > cap).sum())
                         if tr != "none" else 0,
                         "n_capped_target": int((wt0 > cap).sum())
                         if tr != "none" else 0,
                         "mean_w_source_untrunc": float(ws0.mean()),
                         "mean_invw_target_untrunc": float((1 / wt0).mean()),
                         "max_w_source": float(ws.max()),
                         "max_w_target": float(wt.max()),
                         "ess": e, "ess_frac": e / n_s}
                    r = record(b, ws, wt, wm)
            print(f"  {clf_name:13s} q_value {'out' if excl != '-' else 'IN '} "
                  f"AUC {dm['domain_auc']:.3f}  fit {time.time() - t1:5.1f}s  "
                  f"[last: {r['calib']}/{r['trunc']} worst(I) "
                  f"{r['common_worst_class_inf']} {r['common_worst_cov_inf']:.3f}"
                  f"  worst(R) {r['common_worst_cov_ref']:.3f}  infinite "
                  f"{r['unservable_frac']:.4f}]  total {time.time() - t0:.0f}s",
                  flush=True)

    record({**ref, "clf": "oracle_target", "n_source": len(oci),
            "n_target": len(oti), "ess": float(len(oci)), "ess_frac": 1.0,
            "max_w_source": 1.0, "max_w_target": 1.0},
           np.ones(len(oci)), np.ones(len(oti)), wo)

    out = pd.DataFrame(rows)
    out.insert(0, "config_id", np.arange(len(out)))
    # Pre-declared selection of "best combinations" (fixed before the grid was
    # run): among q_value-free weighted rows, rank by the worst common class
    # under (R), which infinite thresholds cannot inflate; and, separately,
    # by the worst common class under (I) among rows with < 1% of target
    # points on an infinite true-class threshold. Both are selected on the
    # same data they are scored on, so the top rows are optimistic.
    wsel = (~out.clf.isin(["unweighted", "oracle_target"])
            & (out.phys_excluded != "-"))
    out["rank_worst_ref"] = np.nan
    out.loc[wsel, "rank_worst_ref"] = out.loc[wsel, "common_worst_cov_ref"].rank(
        ascending=False, method="min")
    lt1 = wsel & (out.unservable_frac < 0.01)
    out["rank_worst_inf_lt1pct"] = np.nan
    out.loc[lt1, "rank_worst_inf_lt1pct"] = out.loc[
        lt1, "common_worst_cov_inf"].rank(ascending=False, method="min")
    out["best_combo"] = ((out.rank_worst_ref <= 3) |
                         (out.rank_worst_inf_lt1pct <= 3)) & (out.oat == "combination")
    print(f"[sens] {len(out)} rows in {time.time() - t0:.0f}s")
    return out, pd.DataFrame(pcs), pd.DataFrame(prev)


def print_sens(out):
    cols = ["config_id", "clf", "calib", "trunc", "oat", "phys_excluded",
            "domain_logloss", "domain_auc", "domain_ece", "ess_frac",
            "max_w_source", "unservable_frac",
            "common_worst_class_inf", "common_worst_cov_inf",
            "common_worst_cov_inf_lo", "common_worst_cov_inf_hi",
            "common_n_below_5pp_inf", "common_worst_class_ref",
            "common_worst_cov_ref", "common_n_below_5pp_ref",
            "set_size_certified", "set_size_uncertified"]
    with pd.option_context("display.width", 320, "display.max_rows", 500,
                           "display.max_columns", 50):
        print(out[cols].round(4).to_string(index=False))


# ----------------------------------------------------------- part: sentinel

def run_sentinel(df, args):
    """
    Where do the infinite thresholds come from? For the paper's two
    classifiers (no calibration, no truncation), with and without q_value in
    the design: the fraction of L1 test points whose TRUE-class threshold is
    infinite, by observing run and for the q_value = 1e20 sentinel, plus the
    sentinel's prevalence by detector and run.
    """
    src, tgt = df[df.ifo == args.source], df[df.ifo == args.target]
    src_s, src_y = arrays(src)
    tgt_s, tgt_y = arrays(tgt)
    wm = WeightedMondrian(src_s, src_y, tgt_s, tgt_y, args.alpha)
    rows = []
    for (ifo, run), g in df.groupby(["ifo", "run"]):
        rows.append({"kind": "prevalence", "ifo": ifo, "run": run,
                     "n": len(g), "n_q_sentinel": int((g.q_value >= 1e19).sum()),
                     "frac_q_sentinel": float((g.q_value >= 1e19).mean())})
    qs = (tgt.q_value >= 1e19).to_numpy()
    run = tgt.run.to_numpy()
    y_dom = np.r_[np.zeros(len(src)), np.ones(len(tgt))]
    for phys, lab in ((list(PHYS), "all7"),
                      ([c for c in PHYS if c != "q_value"], "no_q_value")):
        Xs, Xt, _ = quiet_design(src, tgt, "both", phys)
        X = np.vstack([Xs, Xt])
        for clf in ("gbm_default", "lr_C1"):
            pr, _ = crossfit(X, y_dom, clf, args.seed, calibrate=False)
            ws, wt = weights_from_p(pr["none"], len(src), len(tgt))
            infin = np.zeros(len(tgt_y), dtype=bool)
            for k in range(N_CLASSES):
                m = tgt_y == k
                if not m.any():
                    continue
                if len(wm.sorted_nc[k]) == 0:
                    infin[m] = True
                    continue
                cw = np.cumsum(ws[wm.sorted_idx[k]])
                j = np.searchsorted(cw, (1 - args.alpha) * (cw[-1] + wt[m]),
                                    side="left")
                infin[m] = j >= len(cw)
            base = {"kind": "infinite_threshold", "design": lab, "clf": clf,
                    "domain_auc": float(roc_auc_score(y_dom, pr["none"]))}
            rows.append({**base, "run": "all", "n": len(tgt_y),
                         "frac_infinite": float(infin.mean()),
                         "frac_of_infinite_with_q_sentinel": float(
                             (infin & qs).sum() / max(infin.sum(), 1)),
                         "frac_of_q_sentinel_infinite": float(
                             (infin & qs).sum() / max(qs.sum(), 1)),
                         "frac_infinite_non_sentinel": float(infin[~qs].mean())})
            for r in sorted(np.unique(run)):
                m = run == r
                rows.append({**base, "run": r, "n": int(m.sum()),
                             "frac_infinite": float(infin[m].mean())})
            print(f"  {lab:10s} {clf:12s} AUC {base['domain_auc']:.3f}  "
                  f"infinite {infin.mean():.4f}  of which q-sentinel "
                  f"{(infin & qs).sum() / max(infin.sum(), 1):.4f}", flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------- part: plot

PAL = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a",
       "ink": "#0b0b0b", "ink2": "#52514e", "grid": "#e4e3df"}


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": PAL["ink2"], "axes.labelcolor": PAL["ink"],
        "xtick.color": PAL["ink2"], "ytick.color": PAL["ink2"],
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
    return plt


def plot_grid(args):
    plt = _style()
    g = pd.read_csv(os.path.join(args.results, "rev_E3b_grid_agree.csv"))
    nominal = 1 - args.alpha
    w = g[(g.features == "both") & (g.cv_shuffle.astype(str) == "True")]
    ref_u = g[g.clf == "unweighted"].iloc[0]
    ref_o = g[g.clf == "oracle_target"].iloc[0]
    fr = pd.read_csv(os.path.join(args.results,
                                  "rev_E3b_oracle_frontier_agree.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    colors = {"lr": PAL["blue"], "gbm": PAL["orange"]}
    marks = {"none": "o", "sigmoid": "s", "isotonic": "^"}
    for conv, ax, title in (("inf", axes[0], "infinite threshold = label included"),
                            ("refuse", axes[1], "unattainable = refused (miss)")):
        fx = fr[f"marginal_{conv}"].to_numpy()
        fy = fr[f"set_size_{conv}"].to_numpy()
        ax.scatter(fx, fy, s=3, color=PAL["ink2"], alpha=0.6, lw=0, zorder=1,
                   label="target-calibrated oracle (sweep $\\alpha$)")
        for _, r in w.iterrows():
            fam = "lr" if r.clf.startswith("lr") else "gbm"
            ax.scatter(r[f"marginal_{conv}"], r[f"set_size_{conv}"],
                       s=22, marker=marks[r.calib], facecolor=colors[fam],
                       edgecolor="white", linewidth=0.6, alpha=0.9, zorder=3)
        ax.scatter(ref_u[f"marginal_{conv}"], ref_u[f"set_size_{conv}"], s=40,
                   marker="X", color=PAL["ink"], zorder=4, label="unweighted")
        ax.axvline(nominal, color=PAL["ink2"], ls="--", lw=0.8)
        ax.set_xlabel("marginal coverage on L1")
        ax.set_title(title)
        ax.grid(alpha=0.6, color=PAL["grid"], lw=0.6)
    axes[0].set_ylabel("mean prediction-set size (of 22)")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=PAL["ink2"], marker=".", ls="",
                label="oracle, alpha 0.005-0.6"),
         Line2D([], [], marker="X", ls="", color=PAL["ink"], label="unweighted"),
         Line2D([], [], marker="o", ls="", color=PAL["blue"], label="logistic"),
         Line2D([], [], marker="o", ls="", color=PAL["orange"], label="boosted trees"),
         Line2D([], [], marker="o", ls="", color=PAL["ink2"], mfc="none", label="no calibration"),
         Line2D([], [], marker="s", ls="", color=PAL["ink2"], mfc="none", label="Platt"),
         Line2D([], [], marker="^", ls="", color=PAL["ink2"], mfc="none", label="isotonic")]
    axes[1].legend(handles=h, loc="upper left", frameon=False, ncol=1)
    fig.suptitle("Weighted Mondrian CP, H1$\\rightarrow$L1, 84 density-ratio "
                 "configurations (4 truncations each)", fontsize=8.5)
    fig.tight_layout()
    os.makedirs(args.figs, exist_ok=True)
    for ext in ("png", "pdf"):
        p = os.path.join(args.figs, f"E3b_grid_efficiency.{ext}")
        fig.savefig(p, dpi=200)
        print(f"wrote {p}")


def plot_mechanism(args):
    """Worst common-class coverage vs the fraction of L1 test points whose
    TRUE-label threshold is infinite, one pair of markers per configuration:
    filled = infinite threshold counted as covered, hollow = counted as a
    refusal (miss). The vertical gap is coverage that exists only because
    the set is trivially enlarged. Left: the paper's seven physical
    covariates; right: q_value (1e20 sentinel) left out."""
    plt = _style()
    nominal = 1 - args.alpha
    panels = [("rev_E3b_grid_agree.csv", "all 7 physical covariates (paper)"),
              ("rev_E3b_grid_agree_noq_value.csv", "q_value excluded")]
    panels = [(f, t) for f, t in panels
              if os.path.exists(os.path.join(args.results, f))]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.5 * len(panels), 3.0),
                             sharey=True, squeeze=False)
    for ax, (f, title) in zip(axes[0], panels):
        g = pd.read_csv(os.path.join(args.results, f))
        w = g[~g.clf.isin(["unweighted", "oracle_target"])]
        u = g[g.clf == "unweighted"].iloc[0]
        x = 100 * w.unservable_frac.to_numpy()
        yi = w.common_worst_cov_inf.to_numpy()
        yr = w.common_worst_cov_ref.to_numpy()
        for xi, a, b in zip(x, yi, yr):
            ax.plot([xi, xi], [b, a], color=PAL["grid"], lw=0.8, zorder=1)
        ax.scatter(x, yi, s=18, color=PAL["orange"], edgecolor="white", lw=0.5,
                   zorder=3, label="infinite threshold = covered")
        ax.scatter(x, yr, s=18, facecolor="none", edgecolor=PAL["blue"], lw=1.0,
                   zorder=3, label="infinite threshold = refused (miss)")
        ax.axhline(nominal, color=PAL["ink2"], ls="--", lw=0.8)
        ax.axhline(u.common_worst_cov_inf, color=PAL["ink"], ls=":", lw=0.9)
        ax.text(53, u.common_worst_cov_inf + 0.012, "unweighted", ha="right",
                fontsize=6.5, color=PAL["ink2"])
        ax.text(53, nominal + 0.012, "nominal", ha="right", fontsize=6.5,
                color=PAL["ink2"])
        ax.set_xlabel("L1 test points with infinite true-class threshold (%)")
        ax.set_xlim(-1, 54)
        ax.set_ylim(0.2, 1.0)
        ax.grid(alpha=0.6, color=PAL["grid"], lw=0.6)
        ax.set_title(f"{title}: {len(w)} configurations", fontsize=8)
    axes[0][0].set_ylabel("worst common-support class coverage")
    axes[0][0].legend(loc="lower left", frameon=False)
    fig.suptitle("Weighted Mondrian CP, H1$\\rightarrow$L1, agreement subset",
                 fontsize=8.5)
    fig.tight_layout()
    os.makedirs(args.figs, exist_ok=True)
    for ext in ("png", "pdf"):
        p = os.path.join(args.figs, f"E3b_grid_mechanism.{ext}")
        fig.savefig(p, dpi=200)
        print(f"wrote {p}")


def plot_synth(args, design):
    plt = _style()
    f = os.path.join(args.results, f"rev_E3b_synth_{design}_perclass_summary.csv")
    if not os.path.exists(f):
        print(f"skip plot: {f} not found")
        return
    s = pd.read_csv(f)
    d = args.plot_direction
    betas = sorted(s[s.direction == d].beta.unique())
    betas = [b for b in betas if b > 0]
    fig, axes = plt.subplots(1, len(betas), figsize=(2.35 * len(betas), 3.0),
                             sharey=True)
    if len(betas) == 1:
        axes = [axes]
    meth = [("unweighted", PAL["blue"], "unweighted"),
            ("true", PAL["orange"], "true ratio"),
            ("est_gbm", PAL["aqua"], "estimated ratio (paper)")]
    nominal = 1 - args.alpha
    # ONE class order for every panel (sharey): the union of classes scored
    # at any beta, ordered by target size at the weakest shift. A class not
    # scored at a given beta is simply absent from that panel.
    sd = s[(s.direction == d) & (s.method == "unweighted") & (s.beta > 0)]
    first = sd[sd.beta == min(betas)].sort_values("mean_n_test", ascending=False)
    order = first["class"].tolist()
    order += [c for c in sd["class"].unique() if c not in order]
    ypos = {c: i for i, c in enumerate(order)}
    for ax, b in zip(axes, betas):
        g = s[(s.direction == d) & (s.beta == b)]
        for j, (m, c, lab) in enumerate(meth):
            gm = g[g.method == m]
            y = np.array([ypos[k] for k in gm["class"]]) + (j - 1) * 0.25
            ax.errorbar(gm.mean_cov_inf, y, xerr=gm.sd_cov_inf, fmt="o",
                        ms=3.2, color=c, ecolor=c, elinewidth=0.9, capsize=0,
                        label=lab)
        ax.axvline(nominal, color=PAL["ink2"], ls="--", lw=0.8)
        ax.set_yticks(np.arange(len(order)))
        ax.set_yticklabels(order)
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.set_title(f"$\\beta$ = {b:g}")
        ax.set_xlabel("class coverage (mean $\\pm$ sd)")
        ax.grid(axis="x", alpha=0.6, color=PAL["grid"], lw=0.6)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"Known-ratio check on L1 ({design}, {d}; "
                 f"{int(s.reps.iloc[0])} repetitions, infinite-threshold convention)",
                 fontsize=8.5)
    fig.tight_layout()
    os.makedirs(args.figs, exist_ok=True)
    for ext in ("png", "pdf"):
        p = os.path.join(args.figs, f"E3b_synth_{design}_{d}.{ext}")
        fig.savefig(p, dpi=200)
        print(f"wrote {p}")


def plot_synth_summary(args):
    """Worst class (minimum over scored classes of the mean coverage across
    repetitions) against beta, for both designs, both directions and both
    unattainable-threshold conventions."""
    plt = _style()
    nominal = 1 - args.alpha
    meth = [("unweighted", PAL["blue"], "unweighted"),
            ("true", PAL["orange"], "true ratio"),
            ("est_gbm", PAL["aqua"], "estimated ratio (paper)"),
            ("true_p99", PAL["ink2"], "true ratio, 99th-pct cap")]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6), sharey="row")
    for col, design in enumerate(("onesided", "twosided")):
        f = os.path.join(args.results, f"rev_E3b_synth_{design}_summary.csv")
        if not os.path.exists(f):
            print(f"skip summary plot: {f} not found")
            return
        sm = pd.read_csv(f)
        reps = int(sm.reps.iloc[0])
        for row, (col_name, conv) in enumerate(
                (("worst_mean_cov_inf", "infinite threshold = covered"),
                 ("worst_mean_cov_refuse", "infinite threshold = refused"))):
            ax = axes[row, col]
            for m, c, lab in meth:
                for dname, ls, mk in (("snr_plus_pf", "-", "o"),
                                      ("snr_minus_pf", "--", "s")):
                    g = sm[(sm.method == m) & (sm.direction == dname)
                           ].sort_values("beta")
                    ax.plot(g.beta, g[col_name], ls=ls, marker=mk, ms=3.5,
                            lw=1.4, color=c,
                            label=lab if dname == "snr_plus_pf" else None)
            ax.axhline(nominal, color=PAL["ink2"], ls=":", lw=0.8)
            ax.set_title(f"{design}: {conv}")
            ax.grid(alpha=0.6, color=PAL["grid"], lw=0.6)
            if row == 1:
                ax.set_xlabel("shift strength $\\beta$")
            if col == 0:
                ax.set_ylabel("worst class, mean coverage")
    from matplotlib.lines import Line2D
    h, l = axes[0, 0].get_legend_handles_labels()
    h += [Line2D([], [], color=PAL["ink2"], ls="-", marker="o", ms=3.5),
          Line2D([], [], color=PAL["ink2"], ls="--", marker="s", ms=3.5)]
    l += ["z = log snr + log f_peak", "z = log snr - log f_peak"]
    axes[1, 0].legend(h, l, loc="lower left", frameon=False, fontsize=6.5)
    fig.suptitle(f"Known-ratio check on L1 agreement data ({reps} repetitions "
                 "per point; alpha = 0.1)", fontsize=8.5)
    fig.tight_layout()
    os.makedirs(args.figs, exist_ok=True)
    for ext in ("png", "pdf"):
        p = os.path.join(args.figs, f"E3b_synth_summary.{ext}")
        fig.savefig(p, dpi=200)
        print(f"wrote {p}")


CLF_LABEL = {"lr_C0.01": "logistic C=0.01", "lr_C1": "logistic C=1",
             "lr_C100": "logistic C=100", "gbm_default": "GBM default",
             "gbm_shallow": "GBM shallow", "gbm_strongreg": "GBM strong reg.",
             "gbm_flexible": "GBM flexible"}
CAL_LABEL = {"none": "", "sigmoid": "Platt", "isotonic": "isotonic"}
TR_LABEL = {"none": "", "p99": "cap p99", "p99.9": "cap p99.9",
            "cap20": "cap 20"}
ABBR = {"Blip": "Blip", "Low_Frequency_Burst": "LFB", "Power_Line": "PL",
        "Low_Frequency_Lines": "LFL", "Extremely_Loud": "EL",
        "No_Glitch": "NG", "Scattered_Light": "SL", "Whistle": "Wh",
        "Repeating_Blips": "RB"}


def _sens_label(r):
    if r.clf == "unweighted":
        return "unweighted Mondrian"
    if r.clf == "oracle_target":
        return "target-calibrated oracle (half L1)"
    if r.oat == "paper_with_q_value":
        return "paper's estimator WITH q_value"
    if r.oat == "paper":
        return "paper's estimator (no q_value)"
    parts = []
    if r.clf != "gbm_default" or r.oat == "combination":
        parts.append(CLF_LABEL[r.clf])
    for p in (CAL_LABEL[r.calib], TR_LABEL[r.trunc]):
        if p:
            parts.append(p)
    return " + ".join(parts)


def plot_sens(args):
    """Two figures from results/<prefix>_sens.csv.
    <C5b>_sens_forest: the paper's estimator, its one-at-a-time departures
    and the pre-declared best combinations, with unweighted / with-q_value /
    oracle references. Panels: worst common-support class, Blip,
    Low_Frequency_Burst, Power_Line (point and 95% fixed-weight bootstrap
    interval, (I) filled, (R) hollow), and mean set size split into
    certified and uncertified labels.
    <C5b>_sens_mechanism: worst common class against the % of L1 points
    whose true-class threshold is infinite, every q_value-free configuration
    under (I) and (R)."""
    plt = _style()
    nominal = 1 - args.alpha
    f = os.path.join(args.results, f"{args.prefix}_sens.csv")
    if not os.path.exists(f):
        print(f"skip plot: {f} not found")
        return
    g = pd.read_csv(f)
    order = (["reference"], ["paper_with_q_value"], ["paper"], ["classifier"],
             ["calibration"], ["truncation"])
    sel = []
    for o in order:
        part = g[g.oat.isin(o) & (g.clf != "oracle_target")]
        sel.append(part)
    sel.append(g[g.best_combo.astype(str) == "True"])
    sel.append(g[g.clf == "oracle_target"])
    t = pd.concat(sel)
    t = t.drop_duplicates("config_id")
    labels = [_sens_label(r) for r in t.itertuples()]
    y = np.arange(len(t))

    panels = [("common_worst", "worst common class"),
              ("Blip", "Blip"), ("Low_Frequency_Burst", "Low_Freq._Burst"),
              ("Power_Line", "Power_Line")]
    xlo = 0.6      # values below are drawn as an arrow at the edge + value
    fig, axes = plt.subplots(1, len(panels) + 1, figsize=(7.2, 0.21 * len(t) + 1.3),
                             sharey=True,
                             gridspec_kw={"width_ratios": [1.25, 1, 1, 1, 1.05]})
    for ax, (key, title) in zip(axes, panels):
        for conv, dy, face, mk in (("inf", -0.15, PAL["orange"], "o"),
                                   ("ref", 0.15, "none", "s")):
            if key == "common_worst":
                c = t[f"common_worst_cov_{conv}"].to_numpy()
                lo = t[f"common_worst_cov_{conv}_lo"].to_numpy()
                hi = t[f"common_worst_cov_{conv}_hi"].to_numpy()
            else:
                c = t[f"{key}_cov_{conv}"].to_numpy()
                lo = t[f"{key}_cov_{conv}_lo"].to_numpy()
                hi = t[f"{key}_cov_{conv}_hi"].to_numpy()
            col = PAL["orange"] if conv == "inf" else PAL["blue"]
            ax.hlines(y + dy, np.maximum(lo, xlo), np.maximum(hi, xlo),
                      color=col, lw=1.0, zorder=2)
            ok = c >= xlo
            ax.scatter(c[ok], (y + dy)[ok], s=14, marker=mk, facecolor=face,
                       edgecolor=col, lw=0.9, zorder=3,
                       label=("(I) unattainable = +inf, label included"
                              if conv == "inf" else
                              "(R) unattainable = refusal, counted as miss"))
            for yy, v in zip((y + dy)[~ok], c[~ok]):
                ax.scatter([xlo + 0.004], [yy], s=16, marker="<", color=col,
                           zorder=3, clip_on=False)
                ax.text(xlo + 0.016, yy, f"{v:.2f}", fontsize=5.5, color=col,
                        va="center", ha="left")
            if key == "common_worst" and conv == "inf":
                for yy, cl in zip(y, t["common_worst_class_inf"]):
                    ax.text(0.995, yy - 0.15, ABBR.get(cl, cl), fontsize=5.5,
                            color=PAL["ink2"], va="center", ha="right")
        ax.axvline(nominal, color=PAL["ink2"], ls="--", lw=0.7)
        ax.set_xlim(xlo, 1.0)
        ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
        ax.set_xticklabels(["0.6", "", "0.8", "0.9", "1"])
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.6, color=PAL["grid"], lw=0.6)
        ax.set_xlabel("coverage on L1")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].set_ylim(len(t) - 0.5, -0.5)
    ax = axes[-1]
    cert = t.set_size_certified.to_numpy()
    unc = t.set_size_uncertified.to_numpy()
    ax.barh(y, cert, height=0.6, color=PAL["blue"], label="certified labels")
    ax.barh(y, unc, left=cert, height=0.6, color=PAL["orange"],
            label="uncertified (only via +inf)")
    for yy, u, c in zip(y, t.unservable_frac.to_numpy(), cert + unc):
        ax.text(c + 0.2, yy, f"{100 * u:.1f}%", fontsize=5.5,
                color=PAL["ink2"], va="center")
    ax.set_title("set size; % inf.")
    ax.set_xlabel("labels (of 22)")
    ax.grid(axis="x", alpha=0.6, color=PAL["grid"], lw=0.6)
    ax.set_xlim(0, max(cert + unc) * 1.35)
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = axes[-1].get_legend_handles_labels()
    fig.suptitle("Weighted Mondrian CP, H1$\\rightarrow$L1, clean agreement "
                 "subset; 95% bootstrap intervals with weights held fixed",
                 fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    os.makedirs(args.figs, exist_ok=True)
    for ext in ("png", "pdf"):
        p = os.path.join(args.figs, f"{args.fig_prefix}_sens_forest.{ext}")
        fig.savefig(p, dpi=200)
        print(f"wrote {p}")

    # ---- mechanism scatter
    plt.close(fig)
    w = g[~g.clf.isin(["unweighted", "oracle_target"]) & (g.phys_excluded != "-")]
    wq = g[g.oat == "paper_with_q_value"]
    u = g[g.clf == "unweighted"].iloc[0]
    o = g[g.clf == "oracle_target"].iloc[0]
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    x = 100 * w.unservable_frac.to_numpy()
    for xi, a, b in zip(x, w.common_worst_cov_inf, w.common_worst_cov_ref):
        ax.plot([xi, xi], [b, a], color=PAL["grid"], lw=0.8, zorder=1)
    ax.scatter(x, w.common_worst_cov_inf, s=16, marker="o",
               color=PAL["orange"], edgecolor="white", lw=0.5, zorder=3,
               label="(I) +inf = covered")
    ax.scatter(x, w.common_worst_cov_ref, s=16, marker="s", facecolor="none",
               edgecolor=PAL["blue"], lw=0.9, zorder=3,
               label="(R) +inf = refused (miss)")
    for _, r in wq.iterrows():
        xq = 100 * r.unservable_frac
        ax.plot([xq, xq], [r.common_worst_cov_ref, r.common_worst_cov_inf],
                color=PAL["ink2"], lw=0.8, ls=":")
        ax.scatter([xq], [r.common_worst_cov_inf], s=34, marker="D",
                   color=PAL["ink"], zorder=4,
                   label="paper's estimator with q_value, (I) and (R)")
        ax.scatter([xq], [r.common_worst_cov_ref], s=34, marker="D",
                   facecolor="none", edgecolor=PAL["ink"], zorder=4)
    ax.axhline(nominal, color=PAL["ink2"], ls="--", lw=0.8)
    ax.axhline(u.common_worst_cov_inf, color=PAL["ink"], ls=":", lw=0.9)
    xmax = max(x.max(), 100 * wq.unservable_frac.max() if len(wq) else 0) + 2
    ax.text(xmax, u.common_worst_cov_inf + 0.006, "unweighted", ha="right",
            fontsize=6.5, color=PAL["ink2"])
    ax.text(xmax, nominal + 0.008, "nominal", ha="right", fontsize=6.5,
            color=PAL["ink2"])
    ax.set_xlim(-1, xmax + 1)
    ax.set_xlabel("L1 points with infinite true-class threshold (%)")
    ax.set_ylabel("worst common-support class coverage")
    ax.set_title(f"{len(w)} q_value-free density-ratio configurations\n"
                 f"(oracle worst class {o.common_worst_cov_inf:.3f})",
                 fontsize=7.5)
    ax.grid(alpha=0.6, color=PAL["grid"], lw=0.6)
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.42), frameon=False,
              fontsize=6)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = os.path.join(args.figs, f"{args.fig_prefix}_sens_mechanism.{ext}")
        fig.savefig(p, dpi=200)
        print(f"wrote {p}")
    plt.close(fig)


def plot_synth_compare(args):
    """<C5b>_synth_summary: for both designs, worst class (minimum over
    scored classes of the across-repetition mean coverage) under (I) and
    (R), and the % of target points with an infinite true-class threshold,
    against beta. True ratio and unweighted from the 500-repetition runs;
    estimated ratios from the 20-repetition runs (same first 20 seeds)."""
    plt = _style()
    nominal = 1 - args.alpha
    tag = "_noq_value"
    files = {}
    for design in ("onesided", "twosided"):
        fe = os.path.join(args.results, f"{args.prefix}_synth_{design}{tag}_summary.csv")
        ft = os.path.join(args.results, f"{args.prefix}_synth_{design}_trueonly_summary.csv")
        if not (os.path.exists(fe) and os.path.exists(ft)):
            print(f"skip synth plot: {fe} or {ft} not found")
            return
        files[design] = (pd.read_csv(fe), pd.read_csv(ft))
    # the true ratio is drawn first and wide, so coincident series on top
    # of it stay visible
    meth = [("true", "T", PAL["orange"], "s", "true ratio"),
            ("unweighted", "T", PAL["blue"], "o", "unweighted"),
            ("est_gbm", "E", PAL["aqua"], "^", "estimated, paper's GBM"),
            ("est_lr", "E", "#eda100", "v", "estimated, logistic"),
            ("true_p99", "T", "#e87ba4", "D", "true ratio, p99 cap")]
    rows = (("worst_mean_cov_inf", "worst class, (I)"),
            ("worst_mean_cov_refuse", "worst class, (R)"),
            ("unservable_frac_mean", "% infinite true-class thr."))
    fig, axes = plt.subplots(3, 4, figsize=(7.2, 5.6), sharey="row")
    for c0, design in enumerate(("onesided", "twosided")):
        est, tru = files[design]
        for c1, (dname, dlab) in enumerate((("snr_plus_pf", "z = snr + f_peak"),
                                            ("snr_minus_pf", "z = snr - f_peak"))):
            col = 2 * c0 + c1
            for rr, (key, ylab) in enumerate(rows):
                ax = axes[rr, col]
                for m, src, colr, mk, lab in meth:
                    s = tru if src == "T" else est
                    gg = s[(s.method == m) & (s.direction == dname)].sort_values("beta")
                    v = gg[key] * (100 if key.startswith("unserv") else 1)
                    ax.plot(gg.beta, v, color=colr, marker=mk,
                            ms=4.5 if m == "true" else 3.2,
                            lw=3.0 if m == "true" else 1.2, label=lab)
                if not key.startswith("unserv"):
                    ax.axhline(nominal, color=PAL["ink2"], ls="--", lw=0.7)
                ax.grid(alpha=0.6, color=PAL["grid"], lw=0.6)
                if rr == 0:
                    ax.set_title(f"{design}\n{dlab}", fontsize=7.5)
                if rr == 2:
                    ax.set_xlabel("shift strength $\\beta$")
                if col == 0:
                    ax.set_ylabel(ylab)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    rt = int(files["twosided"][1].reps.iloc[0])
    re_ = int(files["twosided"][0].reps.iloc[0])
    fig.suptitle(f"Known-ratio check on clean L1 agreement data (alpha 0.1; "
                 f"true ratio and unweighted {rt} repetitions, estimated "
                 f"{re_})", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    os.makedirs(args.figs, exist_ok=True)
    for ext in ("png", "pdf"):
        p = os.path.join(args.figs, f"{args.fig_prefix}_synth_summary.{ext}")
        fig.savefig(p, dpi=200)
        print(f"wrote {p}")
    plt.close(fig)


# --------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True,
                    choices=["grid", "repro", "synth", "sentinel", "plot",
                             "sens", "plot_sens"])
    ap.add_argument("--prefix", default="rev_E3b",
                    help="stem of every results/<prefix>_*.csv; figures go to "
                         "figs_rev/<prefix without 'rev_'>_*. rev_E3b is the "
                         "first round; the clean-sample round uses rev_C5b")
    ap.add_argument("--expect-rows", type=int, default=-1,
                    help="required agreement-subset size; -1 (default) picks "
                         "it from the --data file name (analysis.pkl 166,768; "
                         "analysis_clean.pkl 150,661), 0 disables the check")
    ap.add_argument("--headline-exclude",
                    default="Koi_Fish,Extremely_Loud,1080Lines",
                    help="classes never used as a headline worst class. The "
                         "default is the first-round dagger set; the revised "
                         "paper's rule is Koi_Fish only")
    ap.add_argument("--boot", type=int, default=500,
                    help="sens: bootstrap replicates (weights held fixed)")
    ap.add_argument("--data", default="data/analysis.pkl")
    ap.add_argument("--ds-labels", default="data/ds_labels.pkl")
    ap.add_argument("--results", default="results")
    ap.add_argument("--figs", default="figs_rev")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--min-votes", type=int, default=5)
    ap.add_argument("--min-frac", type=float, default=0.8)
    ap.add_argument("--source", default="H1")
    ap.add_argument("--target", default="L1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reps", type=int, default=20,
                    help="synth: random source/target constructions")
    ap.add_argument("--betas", default="0,0.5,1,2,4",
                    help="synth: shift strengths; 0 is the no-shift null")
    ap.add_argument("--synth-min-n", type=int, default=100,
                    help="synth: a class is scored only if it has at least "
                         "this many calibration AND target points in every "
                         "repetition")
    ap.add_argument("--exclude-phys", default="",
                    help="grid/repro: comma-separated physical columns left out "
                         "of the density-ratio design, e.g. q_value (carries "
                         "a 1e20 sentinel). Outputs get the suffix "
                         "_no<cols>.")
    ap.add_argument("--design", default="onesided",
                    choices=["onesided", "twosided"],
                    help="synth: onesided thins only the target (true ratio "
                         "bounded by ~2); twosided also thins the source the "
                         "opposite way (true ratio c*exp(beta z), unbounded)")
    ap.add_argument("--no-estimate", action="store_true",
                    help="synth: skip the estimated-ratio methods, for many "
                         "cheap repetitions of the known-ratio check")
    ap.add_argument("--plot-direction", default="snr_plus_pf")
    args = ap.parse_args()
    os.makedirs(args.results, exist_ok=True)
    print(f"seed {args.seed}   alpha {args.alpha}   part {args.part}")
    drop = [c.strip() for c in args.exclude_phys.split(",") if c.strip()]
    bad = [c for c in drop if c not in PHYS]
    if bad:
        sys.exit(f"--exclude-phys names non-physical columns {bad}. Stopping.")
    args.phys_cols = [c for c in PHYS if c not in drop]
    args.tag = ("_no" + "_".join(drop)) if drop else ""
    if drop:
        print(f"physical columns excluded from the density-ratio design: {drop}")
    global DAGGER
    DAGGER = {c.strip() for c in args.headline_exclude.split(",") if c.strip()}
    unknown = DAGGER - set(CLASSES_22)
    if unknown:
        sys.exit(f"--headline-exclude names unknown classes {unknown}. Stopping.")
    print(f"headline exclusion: {sorted(DAGGER)}")
    args.fig_prefix = args.prefix[4:] if args.prefix.startswith("rev_") \
        else args.prefix
    if os.path.basename(args.prefix) != args.prefix:
        sys.exit("--prefix is a file stem, not a path. Stopping.")
    expect = args.expect_rows
    if expect < 0:
        expect = EXPECTED_AGREE_ROWS.get(os.path.basename(args.data), 0)

    def agree():
        d = load_agree(args.data, args.ds_labels, args.min_votes, args.min_frac)
        if expect and len(d) != expect:
            sys.exit(f"agreement subset has {len(d):,} rows, expected "
                     f"{expect:,} for {args.data} (--expect-rows). Stopping.")
        if expect:
            print(f"row-count check passed: {len(d):,} == {expect:,}")
        return d

    if args.part == "grid":
        df = agree()
        out, pc = run_grid(df, args, "agree", grid_configs())
        out.to_csv(os.path.join(args.results,
                                f"{args.prefix}_grid_agree{args.tag}.csv"),
                   index=False)
        pc.to_csv(os.path.join(args.results,
                               f"{args.prefix}_grid_agree{args.tag}_perclass.csv"),
                  index=False)
        print_grid(out)
    elif args.part == "repro":
        df = load_matched(args.data, args.min_votes, args.min_frac)
        out, pc = run_grid(df, args, "matched", repro_configs())
        out.to_csv(os.path.join(args.results,
                                f"{args.prefix}_repro_matched{args.tag}.csv"),
                   index=False)
        pc.to_csv(os.path.join(args.results,
                               f"{args.prefix}_repro_matched{args.tag}_perclass.csv"),
                  index=False)
        print_grid(out)
    elif args.part == "sens":
        df = agree()
        out, pc, prev = run_sens(df, args)
        for name, d in (("sens", out), ("sens_perclass", pc),
                        ("sens_sentinel_prevalence", prev)):
            p = os.path.join(args.results, f"{args.prefix}_{name}.csv")
            d.to_csv(p, index=False)
            print(f"wrote {p} ({len(d)} rows)")
        print_sens(out)
    elif args.part == "plot_sens":
        plot_sens(args)
        plot_synth_compare(args)
    elif args.part == "synth":
        df = agree()
        reps, pcs = run_synth(df, args)
        # the estimated-ratio files carry the --exclude-phys tag; the
        # true-only files do not depend on the design matrix
        stem = f"{args.prefix}_synth_{args.design}" + (
            "_trueonly" if args.no_estimate else args.tag)
        reps.to_csv(os.path.join(args.results, f"{stem}_reps.csv"), index=False)
        pcs.to_csv(os.path.join(args.results, f"{stem}_perclass_reps.csv"),
                   index=False)
        s, ps = summarise_synth(reps, pcs, args.alpha, args.synth_min_n)
        s.to_csv(os.path.join(args.results, f"{stem}_summary.csv"), index=False)
        ps.to_csv(os.path.join(args.results, f"{stem}_perclass_summary.csv"),
                  index=False)
        print(f"wrote {args.results}/{stem}_*.csv")
        cols = ["direction", "beta", "method", "n_classes_scored",
                "accept_rate", "marginal_inf_mean", "marginal_inf_sd",
                "marginal_refuse_mean", "worst_mean_cov_inf",
                "worst_class_of_means", "n_classes_mean_below_nominal_2se",
                "per_rep_worst_cov_inf_mean", "set_size_inf_mean",
                "set_size_refuse_mean", "unservable_frac_mean",
                "ess_frac_mean", "domain_auc_mean", "corr_logw_true_mean",
                "mean_abs_classdev_from_true"]
        cols = [c for c in cols if c in s.columns]
        with pd.option_context("display.width", 250, "display.max_rows", 500):
            print(s[cols].round(4).to_string(index=False))
    elif args.part == "sentinel":
        df = agree()
        out = run_sentinel(df, args)
        out.to_csv(os.path.join(args.results,
                                f"{args.prefix}_sentinel_agree.csv"),
                   index=False)
        with pd.option_context("display.width", 250, "display.max_rows", 100):
            print(out.round(4).to_string(index=False))
    elif args.part == "plot":
        plot_grid(args)
        plot_mechanism(args)
        plot_synth_summary(args)
        for design in ("onesided", "twosided"):
            for d in ("snr_plus_pf", "snr_minus_pf"):
                args.plot_direction = d
                plot_synth(args, design)


if __name__ == "__main__":
    main()
