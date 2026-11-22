"""
Is the detector coverage drop an artifact of WHICH glitches got labelled?

The analysis sample is not a random subset of glitches. A glitch is in it only
if volunteers looked at it and voted consistently enough to pass the
min-votes / min-fraction filter, and that happens at substantially different
rates in the two detectors -- the script prints the measured rates before it
does anything else.

So calibration (H1) and test (L1) are conditioned on different selection
events, and labelled glitches are systematically higher-confidence than
unlabelled ones. If coverage depends on that conditioning, part of the
reported H1 -> L1 drop is selection rather than detector shift. This script
tests that.

Two independent lines of evidence, deliberately of different strengths:

  1. SELECTION-STRENGTH SWEEP (assumption-free). Vary the filter and watch the
     drop. Already computable from the existing runs; reproduced here so the
     comparison sits next to the correction.

  2. INVERSE-PROPENSITY REWEIGHTING (assumes MAR). Fit a per-detector
     propensity e(x) = P(in analysis sample | x) on the score vector plus the
     physical covariates, then weight each included glitch by 1/e(x) to
     estimate what coverage would be over ALL of that detector's glitches.

The MAR assumption is not verifiable: coverage on unlabelled glitches cannot
be measured, because they have no label. What line 2 gives is the answer under
the stated assumption, with the degree of extrapolation quantified (effective
sample size and propensity overlap). It is a sensitivity analysis, not proof.
Read it alongside line 1, which assumes nothing.

Weighted Mondrian quantile: with normalised cumulative calibration weight c_j,
take the smallest score with c_j >= (1-alpha)(n_k+1)/n_k, and NaN if that
exceeds 1. With equal weights this reduces exactly to the usual
ceil((n_k+1)(1-alpha)) order statistic, so the unweighted path is recovered
identically rather than approximately.

Usage:
    python3 selection.py --min-votes 5 --min-frac 0.8

Revised-paper mode (additive; the legacy outputs above are unchanged):

    python3 selection.py --data data/analysis_clean.pkl --truth agree \\
        --grid --boot 500 --prefix rev_C10

--truth agree builds the sample exactly as cp_shift.py --truth agree and
weighted_cp.load_table do (inner join to the Dawid-Skene posteriors, DS argmax
scoreable, plurality == DS argmax, then the vote filters), and checks the
resulting rows against weighted_cp.load_table row for row. The selection
model's population is still EVERY glitch of that detector in --data; the
inclusion indicator is membership of that agreement sample.

--prefix writes results/<prefix>_*.csv and never the legacy selection_*.csv
names. In that mode every estimator is reported under the two conventions for
an unattainable class threshold:
  (I) infinite threshold: the class is in every prediction set, so its test
      points are covered (primary; what split and weighted CP theory give);
  (R) the same test points counted as misses (inclusive marginal);
plus (S), served-only, for reference only. Set size is certified labels
(finite thresholds) + uncertified labels (classes with no finite threshold).
The worst class follows the paper's rule (>= 500 calibration and >= 500 test
points, Koi_Fish excluded) and additionally requires a per-class Kish ESS of
at least --min-class-ess on BOTH the calibration and the test weights.
--grid runs the six feature x classifier specifications with the
--exclude-phys columns removed (default q_value), plus the four
physical/both specifications with q_value put back, for comparison.
--boot N adds percentile CIs (calibration resampled within class, test iid,
weights carried; the propensity model is not refitted). --by-run adds
<prefix>_byrun.csv: per class and observing run, the share of IPW weight and
the coverage inside the run.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from cp_shift import CLASSES_22, MEASURES
from weighted_cp import PHYS, build_design, ess, make_clf, load_table

# Expected size of the --truth agree sample at mv5 / mf0.8, keyed by the
# basename of --data. Checked under --expect-rows auto; other tables or filter
# settings are not checked unless --expect-rows is given a number.
EXPECTED_AGREE_ROWS = {"analysis.pkl": 166768, "analysis_clean.pkl": 150661}

# Paper's headline support rule: classes excluded from the worst class.
PAPER_EXCLUDE = ("Koi_Fish",)


def propensity(df_all, included, seed, which, phys_cols, clf_kind, cv=3,
               shuffle=True):
    """
    Cross-fitted e(x) = P(included | x) over one detector's full glitch set.

    Cross-fitting matters here for the same reason it does for the domain
    classifier: an in-sample fit would push e(x) toward the observed inclusion
    indicator and make 1/e look far better behaved than it is.
    """
    inc = df_all[included]
    exc = df_all[~included]
    if len(inc) == 0 or len(exc) == 0:
        sys.exit(f"degenerate selection: {len(inc)} included, {len(exc)} "
                 "excluded. Stopping.")
    # build_design standardises over the pooled rows, which is what we want:
    # the two blocks together are this detector's full population.
    Xi, Xe, _ = build_design(inc, exc, which, phys_cols)
    X = np.vstack([Xi, Xe])
    y = np.concatenate([np.ones(len(Xi)), np.zeros(len(Xe))])
    # shuffle=True is required, not cosmetic: StratifiedKFold(shuffle=False)
    # splits on POSITION and this table is positionally blocked by observing
    # run, so unshuffled folds are near-perfect run blocks (one is 100% O3b).
    # Every out-of-fold probability would then be an extrapolation across runs.
    splitter = StratifiedKFold(n_splits=cv, shuffle=shuffle,
                               random_state=seed if shuffle else None)
    p = cross_val_predict(make_clf(clf_kind, seed), X, y, cv=splitter,
                          method="predict_proba")[:, 1]
    p = np.clip(p, 1e-6, 1 - 1e-6)
    acc = float(((p > 0.5) == (y == 1)).mean())
    return p[:len(Xi)], p[len(Xi):], acc


def weighted_mondrian_quantiles(cal_s, cal_y, cal_w, n_classes, alpha, measure):
    """
    One quantile per true class from IPW-weighted calibration points.

    Returns (q, n_cal). q[k] is NaN when the required level is unattainable at
    this alpha with this many points -- never clamped to the maximum score,
    which would silently manufacture coverage.
    """
    q = np.full(n_classes, np.nan)
    n = np.zeros(n_classes, dtype=int)
    for k in range(n_classes):
        m = cal_y == k
        n[k] = int(m.sum())
        if n[k] == 0:
            continue
        s = measure(cal_s[m], k)
        w = cal_w[m]
        order = np.argsort(s)
        s, w = s[order], w[order]
        c = np.cumsum(w)
        if c[-1] <= 0:
            continue
        c = c / c[-1]
        target = (1 - alpha) * (n[k] + 1) / n[k]
        if target > 1:
            continue                      # unattainable -> stays NaN
        j = int(np.searchsorted(c, target, side="left"))
        if j < len(s):
            q[k] = s[j]
    return q, n


def weighted_coverage(test_s, test_y, test_w, q, n_classes, measure):
    """IPW-weighted label-conditional and marginal coverage."""
    cond = np.full(n_classes, np.nan)
    support = np.zeros(n_classes, dtype=int)
    hit = np.zeros(len(test_y), dtype=bool)
    served = np.zeros(len(test_y), dtype=bool)
    for k in range(n_classes):
        m = test_y == k
        support[k] = int(m.sum())
        if support[k] == 0 or np.isnan(q[k]):
            continue
        h = measure(test_s[m], k) <= q[k]
        w = test_w[m]
        cond[k] = float(np.average(h, weights=w)) if w.sum() > 0 else np.nan
        hit[m] = h
        served[m] = True
    if served.sum() == 0:
        return cond, np.nan, support, 0
    marg = float(np.average(hit[served], weights=test_w[served]))
    return cond, marg, support, int((~served).sum())


def class_ess(y, w, n_classes):
    """Per-class Kish ESS of the test weights.

    A raw count is the wrong support criterion once points are weighted: Chirp
    has 47 L1 test points but an IPW effective sample size of 2, so its
    coverage is an average over what is effectively two glitches. Reporting a
    worst-class deviation from that would be reporting noise.
    """
    return np.array([ess(w[y == k]) if (y == k).any() else 0.0
                     for k in range(n_classes)])


def summarise(name, cond, marg, support, alpha, extra=None, min_support=30,
              eff=None, min_ess=0.0):
    dev = cond - (1 - alpha)
    ok = ~np.isnan(cond) & (support >= min_support)
    if eff is not None and min_ess > 0:
        ok &= eff >= min_ess
    row = {
        "estimator": name,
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
    return row


def sweep(df, args, measure, idx, n_classes):
    """Line 1: assumption-free. Vary selection strength, watch the drop."""
    print(f"\n{'='*78}\n1. SELECTION-STRENGTH SWEEP (no modelling assumptions)"
          f"\n{'='*78}")
    rows = []
    for mv, mf in [(1, 0.0), (2, 0.0), (5, 0.0), (10, 0.0),
                   (5, 0.6), (5, 0.8), (5, 1.0)]:
        d = df[(df.vol_votes >= mv) & (df.vol_frac >= mf)]
        cal = d[d.ifo == args.source]
        test = d[d.ifo == args.target]
        if cal.empty or test.empty:
            continue
        cs = cal[CLASSES_22].to_numpy(float)
        cy = cal.truth.map(idx).to_numpy(int)
        ts = test[CLASSES_22].to_numpy(float)
        ty = test.truth.map(idx).to_numpy(int)
        q, _ = weighted_mondrian_quantiles(cs, cy, np.ones(len(cy)), n_classes,
                                           args.alpha, measure)
        cond, marg, sup, unserved = weighted_coverage(
            ts, ty, np.ones(len(ty)), q, n_classes, measure)
        r = summarise(f"mv{mv}_mf{mf}", cond, marg, sup, args.alpha,
                      {"min_votes": mv, "min_frac": mf,
                       "n_cal": len(cal), "n_test": len(test),
                       "frac_of_target_kept": len(test) / int(
                           (df.ifo == args.target).sum()),
                       "unserved_test": unserved})
        rows.append(r)
    out = pd.DataFrame(rows)
    print(out.round(4).to_string(index=False))
    return out


# ----------------------------------------------------------------- revised mode

def inclusion_masks(df, args):
    """
    Row masks over the FULL table (aligned with df, same order).

    Returns (inc, base, steps):
      inc   -- row is in the analysis sample (the selection event);
      base  -- row could enter the sample before the vote filters (labelled in
               the 22-class taxonomy; under --truth agree also DS-joined,
               DS-scoreable and plurality == DS argmax). The sweep varies the
               vote filters inside `base`.
      steps -- dict name -> mask for the per-detector selection-rate table.

    --truth vol reproduces the legacy masks exactly. --truth agree repeats
    cp_shift.py / weighted_cp.load_table step for step; a left join is used
    here (the population must keep every glitch), so unmatched rows simply
    fail the 'ds_joined' step.
    """
    in22 = (df.vol_label.notna() & df.vol_label.isin(CLASSES_22)).to_numpy()
    votes = (df.vol_votes >= args.min_votes).to_numpy()
    frac = (df.vol_frac >= args.min_frac).to_numpy()
    steps = {"labelled_in_22": in22}
    if args.truth == "vol":
        base = in22
    elif args.truth == "agree":
        if not os.path.exists(args.ds_labels):
            sys.exit(f"{args.ds_labels} not found. Run label_model.py first.")
        ds = pd.read_pickle(args.ds_labels)
        need = ["gravityspy_id", "ds_label22", "ds_conf22", "ds_scoreable"]
        miss = [c for c in need if c not in ds.columns]
        if miss:
            sys.exit(f"{args.ds_labels} missing columns {miss}. Stopping.")
        if not ds.gravityspy_id.is_unique or not df.gravityspy_id.is_unique:
            sys.exit("gravityspy_id is not unique in the table or the DS "
                     "labels; a join would duplicate rows. Stopping.")
        m = df[["gravityspy_id"]].merge(ds[need], on="gravityspy_id",
                                        how="left", indicator=True,
                                        validate="one_to_one")
        if len(m) != len(df) or not (m.gravityspy_id.to_numpy()
                                     == df.gravityspy_id.to_numpy()).all():
            sys.exit("left join changed row order or count. Stopping.")
        joined = (m["_merge"] == "both").to_numpy()
        scoreable = joined & (m.ds_scoreable.to_numpy() == True)  # noqa: E712
        vl = df.vol_label.to_numpy(object)
        dl = m.ds_label22.to_numpy(object)
        agree = (scoreable & df.vol_label.notna().to_numpy()
                 & m.ds_label22.notna().to_numpy())
        agree = agree & np.array([a == b if ok else False
                                  for a, b, ok in zip(vl, dl, agree)])
        base = agree & in22
        steps.update({"ds_joined": joined, "ds_scoreable": scoreable,
                      "plurality_eq_ds": agree, "agree_in_22": base})
    else:
        sys.exit(f"unknown --truth {args.truth!r}. Stopping.")
    steps[f"votes_ge_{args.min_votes}"] = base & votes
    inc = base & votes & frac
    steps["in_analysis"] = inc
    return inc, base, steps


def check_against_load_table(df, inc, args):
    """Stop unless the agreement rows equal weighted_cp.load_table's, in order."""
    print("\ncross-check against weighted_cp.load_table (cp_shift.py path):")
    ref = load_table(args.data, "agree", args.min_votes, args.min_frac,
                     args.ds_labels)
    mine = df.gravityspy_id.to_numpy()[inc]
    theirs = ref.gravityspy_id.to_numpy()
    if len(mine) != len(theirs) or not (mine == theirs).all():
        sys.exit(f"agreement sample differs from load_table: {len(mine):,} "
                 f"vs {len(theirs):,} rows. Stopping.")
    print(f"  identical: {len(mine):,} rows, same order")


def check_expected_rows(n, args):
    exp = args.expect_rows
    if exp == "auto":
        key = os.path.basename(args.data)
        if (args.truth == "agree" and args.min_votes == 5
                and args.min_frac == 0.8 and key in EXPECTED_AGREE_ROWS):
            exp = EXPECTED_AGREE_ROWS[key]
        else:
            print(f"(no expected row count for {key} / truth {args.truth} / "
                  f"mv{args.min_votes} mf{args.min_frac}; not checked)")
            return
    exp = int(exp)
    if n != exp:
        sys.exit(f"analysis sample has {n:,} rows, expected {exp:,} for "
                 f"{args.data}. Stopping.")
    print(f"analysis sample row count {n:,} matches expected {exp:,}")


def selection_rate_table(df, steps):
    """Counts and percentages of each detector's glitches passing each step."""
    rows = []
    for keys, g in [(("ifo",), df.groupby("ifo").indices),
                    (("ifo", "run"), df.groupby(["ifo", "run"]).indices)]:
        for key, ix in g.items():
            key = key if isinstance(key, tuple) else (key,)
            r = {"ifo": key[0], "run": key[1] if len(key) > 1 else "all",
                 "n_glitches": len(ix)}
            for name, msk in steps.items():
                r[f"n_{name}"] = int(msk[ix].sum())
                r[f"pct_{name}"] = 100.0 * float(msk[ix].mean())
            rows.append(r)
    return pd.DataFrame(rows)


def _wquantile(s, w, alpha):
    """Same rule as weighted_mondrian_quantiles, for one class."""
    n = len(s)
    if n == 0:
        return np.nan
    order = np.argsort(s, kind="mergesort")
    s, w = s[order], w[order]
    c = np.cumsum(w)
    if c[-1] <= 0:
        return np.nan
    c = c / c[-1]
    target = (1 - alpha) * (n + 1) / n
    if target > 1:
        return np.nan
    j = int(np.searchsorted(c, target, side="left"))
    return s[j] if j < n else np.nan


def true_label_nc(s, y, n_classes, measure):
    a = np.empty(len(y))
    for k in range(n_classes):
        m = y == k
        if m.any():
            a[m] = measure(s[m], k)
    return a


def evaluate_conventions(cs, cy, cw, ts, ty, tw, alpha, measure, n_classes):
    """
    One estimator under (I), (R) and (S), with IPW test weights.

    Thresholds come from weighted_mondrian_quantiles (NaN = no finite
    threshold: the level is unattainable or the class has no calibration
    points). Under (I) such a class has an infinite threshold, is in every
    set, and its test points are covered; under (R) they are misses; (S)
    drops them. Per-class coverage of a class WITH a finite threshold is the
    same under all three.
    """
    q, ncal = weighted_mondrian_quantiles(cs, cy, cw, n_classes, alpha,
                                          measure)
    finite = ~np.isnan(q)
    A = np.column_stack([measure(ts, k) for k in range(n_classes)])
    a_true = A[np.arange(len(ty)), ty]
    fin_true = finite[ty]
    hit = a_true <= np.where(fin_true, q[ty], -np.inf)
    W = tw.sum()
    cert = ((A[:, finite] <= q[finite]).sum(axis=1) if finite.any()
            else np.zeros(len(ty)))
    n_unc = int((~finite).sum())
    m = {
        "marg_I": float(np.sum(tw * (hit | ~fin_true)) / W),
        "marg_R": float(np.sum(tw * hit) / W),
        "marg_S": (float(np.sum(tw[fin_true] * hit[fin_true])
                         / tw[fin_true].sum()) if fin_true.any() else np.nan),
        "no_threshold_frac_weighted": float(tw[~fin_true].sum() / W),
        "no_threshold_frac_unweighted": float((~fin_true).mean()),
        "no_threshold_n_test": int((~fin_true).sum()),
        "set_certified": float(np.average(cert, weights=tw)),
        "set_uncertified": n_unc,
        "set_total_I": float(np.average(cert, weights=tw)) + n_unc,
        "no_threshold_classes": ";".join(
            f"{CLASSES_22[k]}(cal {ncal[k]}, test {int((ty == k).sum())})"
            for k in np.flatnonzero(~finite)),
    }
    n_test = np.bincount(ty, minlength=n_classes)
    cov_R = np.full(n_classes, np.nan)
    cov_I = np.full(n_classes, np.nan)
    for k in range(n_classes):
        mk = ty == k
        if mk.any() and tw[mk].sum() > 0:
            cov_R[k] = float(np.average(hit[mk], weights=tw[mk]))
            cov_I[k] = 1.0 if not finite[k] else cov_R[k]
    pc = pd.DataFrame({
        "class": CLASSES_22, "n_cal": ncal, "n_test": n_test,
        "finite_threshold": finite, "quantile": q,
        "cov_I": cov_I, "cov_R": cov_R,
        "cov_S": np.where(finite, cov_R, np.nan),
        "cal_ess": class_ess(cy, cw, n_classes),
        "test_ess": class_ess(ty, tw, n_classes),
    })
    return m, pc, q


def boot_ci(cs, cy, cw, ts, ty, tw, q0, alpha, measure, n_classes, n_boot,
            seed):
    """
    Percentile 95% CIs, cp_shift.bootstrap_ci(mode='both') design: resample
    calibration within each class (n_k fixed) and the test set iid, carrying
    each row's IPW weight, and recompute every threshold per replicate.

    The propensity model is NOT refitted, so these intervals are conditional
    on the fitted weights and understate the total uncertainty.
    """
    rng = np.random.default_rng(seed)
    cal_a = true_label_nc(cs, cy, n_classes, measure)
    test_a = true_label_nc(ts, ty, n_classes, measure)
    groups = [np.flatnonzero(cy == k) for k in range(n_classes)]
    chk = np.array([_wquantile(cal_a[g], cw[g], alpha) for g in groups])
    if not np.array_equal(np.isnan(chk), np.isnan(q0)) or not np.allclose(
            chk[~np.isnan(chk)], q0[~np.isnan(q0)]):
        sys.exit("internal error: bootstrap quantile rule does not reproduce "
                 "weighted_mondrian_quantiles. Stopping.")
    n = len(ty)
    draws = np.full((n_boot, n_classes), np.nan)
    mI, mR = np.full(n_boot, np.nan), np.full(n_boot, np.nan)
    for b in range(n_boot):
        q = np.full(n_classes, np.nan)
        for k, g in enumerate(groups):
            if len(g):
                t = g[rng.integers(0, len(g), len(g))]
                q[k] = _wquantile(cal_a[t], cw[t], alpha)
        t = rng.integers(0, n, n)
        yy, aa, ww = ty[t], test_a[t], tw[t]
        fin = ~np.isnan(q[yy])
        hit = aa <= np.where(fin, q[yy], -np.inf)
        W = ww.sum()
        mI[b] = np.sum(ww * (hit | ~fin)) / W
        mR[b] = np.sum(ww * hit) / W
        sw = np.bincount(yy, weights=ww, minlength=n_classes)
        sh = np.bincount(yy, weights=ww * hit, minlength=n_classes)
        with np.errstate(invalid="ignore", divide="ignore"):
            cond = np.where(sw > 0, sh / np.where(sw > 0, sw, 1), np.nan)
        cond[np.isnan(q)] = np.nan
        draws[b] = cond
    # classes with no finite threshold in any replicate give all-NaN columns;
    # their CI is NaN by design, so the warning carries no information
    lo, hi = np.full(n_classes, np.nan), np.full(n_classes, np.nan)
    has = ~np.isnan(draws).all(axis=0)
    lo[has] = np.nanpercentile(draws[:, has], 2.5, axis=0)
    hi[has] = np.nanpercentile(draws[:, has], 97.5, axis=0)
    return (lo, hi, tuple(np.percentile(mI, [2.5, 97.5])),
            tuple(np.percentile(mR, [2.5, 97.5])))


def worst_eligible(pc, elig):
    """Lowest coverage on an eligibility mask (finite thresholds only)."""
    if not elig.any():
        return None
    sub = pc[elig]
    if sub.cov_R.isna().any():
        sys.exit("internal error: NaN coverage inside the eligible set.")
    r = sub.loc[sub.cov_R.idxmin()]
    return r


def run_revised_spec(df, inc, args, features, clf, phys_cols, measure, idx,
                     n_classes, alpha):
    """
    One propensity specification: fit e(x) per detector over every glitch of
    that detector, then evaluate the four estimators under (I)/(R)/(S).
    Returns (propensity rows, estimator rows, per-class rows).
    """
    excl = [c for c in PHYS if c not in phys_cols]
    q_used = features in ("physical", "both") and "q_value" in phys_cols
    spec = (f"{features}_{clf}"
            + ("" if features == "scores" else
               ("_withq" if q_used else "_noq")))
    print(f"\n{'#' * 78}\nSPEC {spec}: features {features}, clf {clf}, "
          f"physical columns "
          f"{phys_cols if features != 'scores' else 'none (scores only)'}"
          f"\n{'#' * 78}")
    tag = {"spec": spec, "features": features, "clf": clf,
           "q_value_in_model": q_used,
           "phys_excluded": ",".join(excl) if features != "scores" else "n/a"}

    weights, prows = {}, []
    for det in (args.source, args.target):
        dm = (df.ifo == det).to_numpy()
        sub = df[dm]
        inc_d = inc[dm]
        print(f"\n--- {det}: {inc_d.sum():,} of {len(sub):,} glitches in the "
              f"analysis sample ({100 * inc_d.mean():.2f}%)")
        e_inc, e_exc, acc = propensity(sub, inc_d, args.seed, features,
                                       phys_cols, clf,
                                       shuffle=not args.no_cv_shuffle)
        yy = np.concatenate([np.ones(len(e_inc)), np.zeros(len(e_exc))])
        auc = float(roc_auc_score(yy, np.concatenate([e_inc, e_exc])))
        base_acc = float(max(inc_d.mean(), 1 - inc_d.mean()))
        w = 1.0 / e_inc
        w = w / w.mean()
        e_ss = ess(w)
        off = float((e_exc < e_inc.min()).mean())
        print(f"  propensity accuracy {acc:.4f} (majority-class baseline "
              f"{base_acc:.4f})   AUC {auc:.4f}")
        print(f"  IPW weight max {w.max():.1f}   ESS {e_ss:,.0f} of "
              f"{len(w):,} ({100 * e_ss / len(w):.2f}%)   excluded rows below "
              f"included e(x) support {100 * off:.2f}%")
        weights[det] = w
        qi = np.quantile(e_inc, [0, .05, .5, .95, 1])
        qe = np.quantile(e_exc, [0, .05, .5, .95, 1])
        prows.append({**tag, "ifo": det, "n_total": len(sub),
                      "n_included": int(inc_d.sum()),
                      "pct_included": 100 * float(inc_d.mean()),
                      "propensity_acc": acc, "majority_baseline_acc": base_acc,
                      "propensity_auc": auc, "ipw_max": float(w.max()),
                      "ipw_ess": e_ss, "ipw_ess_frac": e_ss / len(w),
                      "excluded_below_support": off,
                      **{f"e_inc_q{p}": v for p, v in
                         zip([0, 5, 50, 95, 100], qi)},
                      **{f"e_exc_q{p}": v for p, v in
                         zip([0, 5, 50, 95, 100], qe)}})

    d = df[inc]
    cal = d[d.ifo == args.source]
    test = d[d.ifo == args.target]
    cs = cal[CLASSES_22].to_numpy(float)
    cy = cal.vol_label.map(idx).to_numpy(int)
    ts = test[CLASSES_22].to_numpy(float)
    ty = test.vol_label.map(idx).to_numpy(int)
    wc, wt = weights[args.source], weights[args.target]
    if len(wc) != len(cs) or len(wt) != len(ts):
        sys.exit(f"weight/row mismatch: cal {len(wc)} vs {len(cs)}, "
                 f"test {len(wt)} vs {len(ts)}. Stopping.")
    print(f"\ncalibration ({args.source}) {len(cs):,} rows, test "
          f"({args.target}) {len(ts):,} rows")

    ones_c, ones_t = np.ones(len(cy)), np.ones(len(ty))
    settings = [("unweighted", ones_c, ones_t), ("ipw_test_only", ones_c, wt),
                ("ipw_cal_only", wc, ones_t), ("ipw_both", wc, wt)]
    excl_paper = np.isin(np.array(CLASSES_22), PAPER_EXCLUDE)
    floor = args.min_class_ess
    erows, crows, brows = [], [], []
    for name, a, b in settings:
        m, pc, q = evaluate_conventions(cs, cy, a, ts, ty, b, alpha, measure,
                                        n_classes)
        raw = (pc.finite_threshold & (pc.n_cal >= args.paper_min_cal)
               & (pc.n_test >= args.paper_min_test) & ~excl_paper).to_numpy()
        ess_ok = ((pc.cal_ess >= floor) & (pc.test_ess >= floor)).to_numpy()
        elig = raw & ess_ok
        legacy = (pc.finite_threshold & (pc.n_test >= args.min_support)
                  & (pc.test_ess >= floor)).to_numpy()
        pc["eligible_paper_raw"] = raw
        pc["eligible_paper"] = elig
        pc["eligible_legacy_s14"] = legacy
        pc["dev"] = pc.cov_R - (1 - alpha)
        if args.boot > 0:
            lo, hi, (mI_lo, mI_hi), (mR_lo, mR_hi) = boot_ci(
                cs, cy, a, ts, ty, b, q, alpha, measure, n_classes, args.boot,
                args.seed)
            pc["ci_lo"], pc["ci_hi"] = lo, hi
        else:
            pc["ci_lo"] = pc["ci_hi"] = np.nan
            mI_lo = mI_hi = mR_lo = mR_hi = np.nan
        w_ = worst_eligible(pc, elig)
        lw = worst_eligible(pc, legacy)
        row = {**tag, "estimator": name, "alpha": alpha,
               "n_cal": len(cy), "n_test": len(ty),
               **m, "dev_I": m["marg_I"] - (1 - alpha),
               "dev_R": m["marg_R"] - (1 - alpha),
               "marg_I_lo": mI_lo, "marg_I_hi": mI_hi,
               "marg_R_lo": mR_lo, "marg_R_hi": mR_hi,
               "min_class_ess": floor,
               "m_eligible_raw": int(raw.sum()), "m_eligible": int(elig.sum()),
               "dropped_by_ess_floor": ";".join(
                   f"{c}(cal_ess {ce:.0f}, test_ess {te:.0f})"
                   for c, ce, te in zip(pc["class"][raw & ~ess_ok],
                                        pc.cal_ess[raw & ~ess_ok],
                                        pc.test_ess[raw & ~ess_ok])),
               "worst_class": w_["class"] if w_ is not None else "",
               "worst_cov": w_.cov_R if w_ is not None else np.nan,
               "worst_dev": w_.dev if w_ is not None else np.nan,
               "worst_ci_lo": w_.ci_lo if w_ is not None else np.nan,
               "worst_ci_hi": w_.ci_hi if w_ is not None else np.nan,
               "worst_n_cal": w_.n_cal if w_ is not None else np.nan,
               "worst_n_test": w_.n_test if w_ is not None else np.nan,
               "worst_cal_ess": w_.cal_ess if w_ is not None else np.nan,
               "worst_test_ess": w_.test_ess if w_ is not None else np.nan,
               "n_below_5pp": int((pc.dev[elig] < -0.05).sum()),
               "classes_below_5pp": ";".join(
                   pc["class"][elig & (pc.dev < -0.05).to_numpy()]),
               "legacy_worst_class": lw["class"] if lw is not None else "",
               "legacy_worst_dev": lw.dev if lw is not None else np.nan,
               "legacy_n_below_5pp": int((pc.dev[legacy] < -0.05).sum()),
               "legacy_classes_scored": int(legacy.sum())}
        for c in args.report_classes:
            r = pc.set_index("class").loc[c]
            key = c.lower()
            row.update({f"{key}_cov": r.cov_R, f"{key}_dev": r.dev,
                        f"{key}_ci_lo": r.ci_lo, f"{key}_ci_hi": r.ci_hi,
                        f"{key}_n_cal": r.n_cal, f"{key}_n_test": r.n_test,
                        f"{key}_cal_ess": r.cal_ess,
                        f"{key}_test_ess": r.test_ess,
                        f"{key}_eligible": bool(r.eligible_paper)})
        erows.append(row)
        if args.by_run and name in ("unweighted", "ipw_both"):
            brows.append(by_run_rows(tag, name, cal, cy, a, test, ty, b, q,
                                     measure, n_classes))
        pc.insert(0, "estimator", name)
        for k, v in reversed(list(tag.items())):
            pc.insert(0, k, v)
        crows.append(pc)

    out = pd.DataFrame(erows)
    show = ["estimator", "marg_I", "marg_R", "marg_S",
            "no_threshold_frac_weighted", "set_certified", "set_uncertified",
            "worst_class", "worst_cov", "worst_ci_lo", "worst_ci_hi",
            "n_below_5pp", "m_eligible"]
    print(f"\n{args.source} -> {args.target}, alpha {alpha}, spec {spec}")
    print(out[show].round(4).to_string(index=False))
    pcb = crows[-1]
    print("\nipw_both per class on the paper rule (eligible_paper) and "
          "the reported classes:")
    keep = pcb.eligible_paper_raw | pcb["class"].isin(args.report_classes)
    print(pcb[keep][["class", "n_cal", "n_test", "cal_ess", "test_ess",
                     "cov_R", "ci_lo", "ci_hi", "eligible_paper"]]
          .sort_values("cov_R").round(4).to_string(index=False))
    byrun = pd.concat(brows, ignore_index=True) if brows else None
    return prows, erows, pd.concat(crows, ignore_index=True), byrun


def by_run_rows(tag, name, cal, cy, cw, test, ty, tw, q, measure, n_classes):
    """
    Diagnostic: per class and observing run, the share of the class's
    calibration and test weight that sits in that run, and the (weighted)
    test coverage inside the run. Shows where reweighting moves mass.
    """
    rows = []
    ts = test[CLASSES_22].to_numpy(float)
    a_true = true_label_nc(ts, ty, n_classes, measure)
    fin = ~np.isnan(q[ty])
    hit = a_true <= np.where(fin, q[ty], -np.inf)
    crun, trun = cal.run.to_numpy(), test.run.to_numpy()
    for k in range(n_classes):
        mc, mt = cy == k, ty == k
        Wc, Wt = cw[mc].sum(), tw[mt].sum()
        for r in sorted(set(crun) | set(trun)):
            c_, t_ = mc & (crun == r), mt & (trun == r)
            rows.append({**tag, "estimator": name, "class": CLASSES_22[k],
                         "run": r, "n_cal": int(c_.sum()),
                         "n_test": int(t_.sum()),
                         "cal_weight_share": (cw[c_].sum() / Wc if Wc > 0
                                              else np.nan),
                         "test_weight_share": (tw[t_].sum() / Wt if Wt > 0
                                               else np.nan),
                         "test_cov_R": (float(np.average(hit[t_],
                                                         weights=tw[t_]))
                                        if t_.any() else np.nan),
                         "class_finite_threshold": bool(~np.isnan(q[k]))})
    return pd.DataFrame(rows)


def revised_sweep(df, base, args, measure, idx, n_classes, alpha):
    """Selection-strength sweep inside `base`, under (I)/(R)/(S)."""
    print(f"\n{'=' * 78}\n1. SELECTION-STRENGTH SWEEP inside the "
          f"{args.truth} base sample (no modelling assumptions)\n{'=' * 78}")
    n_tgt_all = int((df.ifo == args.target).sum())
    rows = []
    excl_paper = np.isin(np.array(CLASSES_22), PAPER_EXCLUDE)
    for mv, mf in [(1, 0.0), (2, 0.0), (5, 0.0), (10, 0.0),
                   (5, 0.6), (5, 0.8), (5, 1.0)]:
        keep = base & (df.vol_votes >= mv).to_numpy() & (
            df.vol_frac >= mf).to_numpy()
        d = df[keep]
        cal = d[d.ifo == args.source]
        test = d[d.ifo == args.target]
        if cal.empty or test.empty:
            continue
        cs = cal[CLASSES_22].to_numpy(float)
        cy = cal.vol_label.map(idx).to_numpy(int)
        ts = test[CLASSES_22].to_numpy(float)
        ty = test.vol_label.map(idx).to_numpy(int)
        m, pc, _ = evaluate_conventions(cs, cy, np.ones(len(cy)), ts, ty,
                                        np.ones(len(ty)), alpha, measure,
                                        n_classes)
        elig = (pc.finite_threshold & (pc.n_cal >= args.paper_min_cal)
                & (pc.n_test >= args.paper_min_test) & ~excl_paper).to_numpy()
        dev = pc.cov_R - (1 - alpha)
        w_ = worst_eligible(pc, elig)
        r = {"filter": f"mv{mv}_mf{mf}", "min_votes": mv, "min_frac": mf,
             "n_cal": len(cal), "n_test": len(test),
             "frac_of_source_glitches": len(cal) / int(
                 (df.ifo == args.source).sum()),
             "frac_of_target_glitches": len(test) / n_tgt_all,
             "marg_I": m["marg_I"], "marg_R": m["marg_R"],
             "marg_S": m["marg_S"],
             "no_threshold_frac": m["no_threshold_frac_unweighted"],
             "worst_class": w_["class"] if w_ is not None else "",
             "worst_cov": w_.cov_R if w_ is not None else np.nan,
             "n_below_5pp": int((dev[elig] < -0.05).sum()),
             "m_eligible": int(elig.sum())}
        for c in args.report_classes:
            rc = pc.set_index("class").loc[c]
            r[f"{c.lower()}_cov"] = rc.cov_R
            r[f"{c.lower()}_n_test"] = rc.n_test
        rows.append(r)
    out = pd.DataFrame(rows)
    print(out.round(4).to_string(index=False))
    return out


def grid_specs(args, phys_cols):
    """Six specs with the excluded columns removed, then q_value put back."""
    specs = [(f, c, phys_cols) for f in ("scores", "physical", "both")
             for c in ("logistic", "gbm")]
    if "q_value" in phys_cols:
        sys.exit("--grid expects q_value in --exclude-phys (the primary "
                 "specification excludes it). Stopping.")
    withq = [c for c in PHYS if c in phys_cols or c == "q_value"]
    specs += [(f, c, withq) for f in ("physical", "both")
              for c in ("logistic", "gbm")]
    return specs


def revised_main(args, df, phys_cols):
    measure = MEASURES[args.measure]
    idx = {c: i for i, c in enumerate(CLASSES_22)}
    n_classes = len(CLASSES_22)
    alpha = args.alpha
    bad = [c for c in args.report_classes if c not in CLASSES_22]
    if bad:
        sys.exit(f"--report-classes not in the taxonomy: {bad}. Stopping.")

    print(f"\ntotal glitches {len(df):,}   by detector: "
          + ", ".join(f"{k} {v:,}" for k, v in
                      df.groupby("ifo").size().items()))
    inc, base, steps = inclusion_masks(df, args)
    if args.truth == "agree":
        check_against_load_table(df, inc, args)
    check_expected_rows(int(inc.sum()), args)

    rates = selection_rate_table(df, steps)
    print("\nselection rates (percent of each detector's glitches in "
          f"{args.data} passing each step):")
    cols = ["ifo", "run", "n_glitches"] + [c for c in rates.columns
                                           if c.startswith("pct_")]
    print(rates[cols].round(2).to_string(index=False))
    tot = rates[rates.run == "all"].set_index("ifo")
    for det in tot.index:
        print(f"  {det}: {int(tot.loc[det, 'n_in_analysis']):,} of "
              f"{int(tot.loc[det, 'n_glitches']):,} "
              f"({tot.loc[det, 'pct_in_analysis']:.2f}%) in the analysis sample")
    os.makedirs(args.results, exist_ok=True)
    pfx = os.path.join(args.results, args.prefix)
    rates.to_csv(f"{pfx}_selection_rates.csv", index=False)

    sw = revised_sweep(df, base, args, measure, idx, n_classes, alpha)
    sw.to_csv(f"{pfx}_sweep.csv", index=False)

    print(f"\n{'=' * 78}\n2. INVERSE-PROPENSITY REWEIGHTING (assumes MAR given "
          f"the covariates)\n{'=' * 78}")
    specs = (grid_specs(args, phys_cols) if args.grid
             else [(args.features, args.clf, phys_cols)])
    P, E, C, B = [], [], [], []
    for f, c, pcols in specs:
        p, e, pc, br = run_revised_spec(df, inc, args, f, c, pcols, measure,
                                        idx, n_classes, alpha)
        P += p
        E += e
        C.append(pc)
        if br is not None:
            B.append(br)
            pd.concat(B, ignore_index=True).to_csv(f"{pfx}_byrun.csv",
                                                   index=False)
        # written after every spec so a partial run leaves usable output
        pd.DataFrame(P).to_csv(f"{pfx}_propensity.csv", index=False)
        pd.DataFrame(E).to_csv(f"{pfx}_ipw.csv", index=False)
        pd.concat(C, ignore_index=True).to_csv(f"{pfx}_perclass.csv",
                                               index=False)

    E = pd.DataFrame(E)
    show = ["spec", "estimator", "marg_I", "marg_R", "dev_I", "worst_class",
            "worst_cov", "worst_ci_lo", "worst_ci_hi", "n_below_5pp",
            "m_eligible", "blip_cov", "power_line_cov"]
    show = [s for s in show if s in E.columns]
    print(f"\n{'=' * 78}\nSUMMARY {args.source} -> {args.target}, alpha "
          f"{alpha}\n{'=' * 78}")
    print(E[E.estimator.isin(["unweighted", "ipw_both"])][show]
          .round(4).to_string(index=False))
    print(f"\nwrote {pfx}_selection_rates.csv, {pfx}_sweep.csv, "
          f"{pfx}_propensity.csv, {pfx}_ipw.csv, {pfx}_perclass.csv")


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
                    help="minimum per-class IPW effective sample size for a "
                         "class to count toward the worst-class summary. "
                         "Raw counts are not a valid support criterion under "
                         "reweighting; Chirp has 47 test points and ESS 2.")
    ap.add_argument("--source", default="H1")
    ap.add_argument("--target", default="L1")
    ap.add_argument("--features", default="both",
                    choices=["scores", "physical", "both"])
    ap.add_argument("--clf", default="gbm", choices=["logistic", "gbm"])
    ap.add_argument("--exclude-phys", default="q_value",
                    help="comma-separated physical columns to drop; q_value "
                         "carries a 1e20 missing-value code that differs "
                         "between detectors")
    ap.add_argument("--no-cv-shuffle", action="store_true",
                    help="reproduce the superseded run-blocked folds; see "
                         "propensity() docstring. Not for new results.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="matched")
    # ---- additive options (revised paper); defaults keep the legacy run
    ap.add_argument("--truth", default="vol", choices=["vol", "agree"],
                    help="vol: volunteer plurality (legacy). agree: "
                         "plurality == Dawid-Skene argmax, built exactly as "
                         "cp_shift.py --truth agree")
    ap.add_argument("--ds-labels", default="data/ds_labels.pkl")
    ap.add_argument("--expect-rows", default="auto",
                    help="expected analysis-sample size; 'auto' checks the "
                         "known agreement counts for analysis.pkl / "
                         "analysis_clean.pkl at mv5 mf0.8")
    ap.add_argument("--prefix", default="",
                    help="revised mode: write results/<prefix>_*.csv with "
                         "(I)/(R)/(S) conventions and the paper support rule; "
                         "legacy selection_*.csv files are not written")
    ap.add_argument("--grid", action="store_true",
                    help="revised mode: all six feature x classifier specs "
                         "without the --exclude-phys columns, plus the four "
                         "physical/both specs with q_value included")
    ap.add_argument("--boot", type=int, default=0,
                    help="revised mode: bootstrap replicates for CIs "
                         "(propensity weights held fixed)")
    ap.add_argument("--paper-min-cal", type=int, default=500)
    ap.add_argument("--paper-min-test", type=int, default=500)
    ap.add_argument("--report-classes", default="Blip,Power_Line",
                    help="classes always reported, eligible or not")
    ap.add_argument("--by-run", action="store_true",
                    help="revised mode: also write <prefix>_byrun.csv, the "
                         "per-class weight share and coverage by observing "
                         "run (unweighted and ipw_both)")
    args = ap.parse_args()
    args.report_classes = [c.strip() for c in args.report_classes.split(",")
                           if c.strip()]

    drop = [c.strip() for c in args.exclude_phys.split(",") if c.strip()]
    bad = [c for c in drop if c not in PHYS]
    if bad:
        sys.exit(f"--exclude-phys names non-physical columns {bad}. Stopping.")
    phys_cols = [c for c in PHYS if c not in drop]
    print(f"physical columns used: {phys_cols}")
    if drop:
        print(f"physical columns excluded: {drop}")

    df = pd.read_pickle(args.data)
    measure = MEASURES[args.measure]
    idx = {c: i for i, c in enumerate(CLASSES_22)}
    n_classes = len(CLASSES_22)

    if args.prefix:
        revised_main(args, df, phys_cols)
        return
    if args.grid or args.boot:
        sys.exit("--grid and --boot need --prefix. Stopping.")

    # Rows that could in principle enter the analysis: a volunteer label inside
    # the score taxonomy. Everything else has no usable truth at all.
    lab = df.vol_label.notna() & df.vol_label.isin(CLASSES_22)
    inc_all = (df.vol_label.notna() & df.vol_label.isin(CLASSES_22)
               & (df.vol_votes >= args.min_votes)
               & (df.vol_frac >= args.min_frac))
    if args.truth == "agree":
        # Same masks as the revised mode; the legacy tables then describe the
        # agreement sample. `lab` becomes the agreement base (pre vote filter).
        inc_m, base_m, _ = inclusion_masks(df, args)
        check_against_load_table(df, inc_m, args)
        check_expected_rows(int(inc_m.sum()), args)
        lab = pd.Series(base_m, index=df.index)
        inc_all = pd.Series(inc_m, index=df.index)
    df_lab = df[lab].copy()
    df_lab["truth"] = df_lab.vol_label

    print(f"\ntotal glitches {len(df):,}   with usable volunteer label "
          f"{len(df_lab):,}")
    print("\nselection rates by detector:")
    tab = pd.DataFrame({
        "n_glitches": df.groupby("ifo").size(),
        "n_labelled": df.assign(l=lab).groupby("ifo").l.sum(),
        "n_in_analysis": df.assign(i=inc_all).groupby("ifo").i.sum(),
    })
    tab["pct_labelled"] = 100 * tab.n_labelled / tab.n_glitches
    tab["pct_in_analysis"] = 100 * tab.n_in_analysis / tab.n_glitches
    print(tab.round(2).to_string())

    os.makedirs(args.results, exist_ok=True)
    tab.to_csv(os.path.join(args.results, f"selection_rates_{args.tag}.csv"))

    sw = sweep(df_lab, args, measure, idx, n_classes)
    sw.to_csv(os.path.join(args.results, f"selection_sweep_{args.tag}.csv"),
              index=False)

    # ---- Line 2: inverse-propensity reweighting to the full glitch population
    print(f"\n{'='*78}\n2. INVERSE-PROPENSITY REWEIGHTING (assumes MAR given "
          f"the covariates)\n{'='*78}")

    weights, diag = {}, []
    for det in (args.source, args.target):
        sub = df[df.ifo == det]
        # identical to the former inline vol filter; under --truth agree it is
        # the agreement-sample indicator
        inc = inc_all[df.ifo == det].to_numpy()
        print(f"\n--- {det}: {inc.sum():,} of {len(sub):,} in analysis "
              f"({100 * inc.mean():.2f}%)")
        e_inc, e_exc, acc = propensity(sub, inc, args.seed, args.features,
                                       phys_cols, args.clf,
                                       shuffle=not args.no_cv_shuffle)
        w = 1.0 / e_inc
        w = w / w.mean()
        e_ss = ess(w)
        print(f"  propensity model accuracy      {acc:.4f}")
        print("  e(x) on INCLUDED  quantiles    "
              f"{np.round(np.quantile(e_inc, [0, .05, .5, .95, 1]), 4)}")
        print("  e(x) on EXCLUDED  quantiles    "
              f"{np.round(np.quantile(e_exc, [0, .05, .5, .95, 1]), 4)}")
        print(f"  IPW weight max                 {w.max():.1f}")
        print(f"  IPW effective sample size      {e_ss:,.0f} of {len(w):,} "
              f"({100 * e_ss / len(w):.2f}%)")
        # Overlap: excluded glitches whose propensity is below anything seen
        # among the included ones cannot be extrapolated to at all.
        off = float((e_exc < e_inc.min()).mean())
        print(f"  excluded rows below included e(x) support: {100 * off:.2f}%")
        weights[det] = w
        diag.append({"ifo": det, "n_total": len(sub), "n_included": int(inc.sum()),
                     "pct_included": 100 * float(inc.mean()),
                     "propensity_acc": acc, "ipw_max": float(w.max()),
                     "ipw_ess": e_ss, "ipw_ess_frac": e_ss / len(w),
                     "excluded_below_support": off})
    pd.DataFrame(diag).to_csv(
        os.path.join(args.results, f"selection_propensity_{args.tag}.csv"),
        index=False)

    d = df_lab[(df_lab.vol_votes >= args.min_votes)
               & (df_lab.vol_frac >= args.min_frac)]
    cal = d[d.ifo == args.source]
    test = d[d.ifo == args.target]
    cs = cal[CLASSES_22].to_numpy(float)
    cy = cal.truth.map(idx).to_numpy(int)
    ts = test[CLASSES_22].to_numpy(float)
    ty = test.truth.map(idx).to_numpy(int)
    wc, wt = weights[args.source], weights[args.target]
    if len(wc) != len(cs) or len(wt) != len(ts):
        sys.exit(f"weight/row mismatch: cal {len(wc)} vs {len(cs)}, "
                 f"test {len(wt)} vs {len(ts)}. Stopping.")

    ones_c, ones_t = np.ones(len(cy)), np.ones(len(ty))
    settings = [
        ("unweighted", ones_c, ones_t),
        ("ipw_test_only", ones_c, wt),
        ("ipw_cal_only", wc, ones_t),
        ("ipw_both", wc, wt),
    ]
    rows, percls, effs = [], {}, {}
    for name, a, b in settings:
        q, ncal = weighted_mondrian_quantiles(cs, cy, a, n_classes, args.alpha,
                                              measure)
        cond, marg, sup, unserved = weighted_coverage(ts, ty, b, q, n_classes,
                                                      measure)
        eff = class_ess(ty, b, n_classes)
        rows.append(summarise(name, cond, marg, sup, args.alpha,
                              {"n_cal": len(cy), "n_test": len(ty),
                               "unserved_test": unserved,
                               "min_class_ess": args.min_class_ess},
                              args.min_support, eff, args.min_class_ess))
        percls[name] = cond
        effs[name] = eff

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(args.results, f"selection_ipw_{args.tag}.csv"),
               index=False)
    print(f"\n{args.source} -> {args.target}, alpha {args.alpha}, "
          f"measure {args.measure}, features {args.features}, clf {args.clf}")
    print(out.round(4).to_string(index=False))

    pc = pd.DataFrame(percls, index=CLASSES_22)
    pc["n_test"] = np.bincount(ty, minlength=n_classes)
    pc["ipw_test_ess"] = effs["ipw_both"]
    pc = pc[pc.n_test >= args.min_support].sort_values("unweighted")
    pc.to_csv(os.path.join(args.results,
                           f"selection_ipw_perclass_{args.tag}.csv"))
    print(f"\nper-class coverage (>= {args.min_support} test points). "
          f"IPW columns are only interpretable where ipw_test_ess is large; "
          f"rows below the {args.min_class_ess:g} floor are excluded from the "
          "worst-class summary above and marked *:")
    show = pc.copy()
    show.index = [f"{c} *" if e < args.min_class_ess else c
                  for c, e in zip(show.index, show.ipw_test_ess)]
    print(show.round(4).to_string())

    u = out.set_index("estimator")
    shift = u.loc["ipw_both", "marginal"] - u.loc["unweighted", "marginal"]
    print(f"\nmarginal coverage moves {shift:+.4f} under full IPW correction "
          f"({u.loc['unweighted', 'marginal']:.4f} -> "
          f"{u.loc['ipw_both', 'marginal']:.4f}); nominal {1 - args.alpha}.")


if __name__ == "__main__":
    main()
