"""
Is the detector coverage drop an artifact of WHICH glitches got labelled?

The analysis sample is not a random subset of glitches. A glitch is in it only
if volunteers looked at it and voted consistently enough to pass the
min-votes / min-fraction filter, and that happens at very different rates in
the two detectors:

    any volunteer label in the 22-class taxonomy   H1 84.5%   L1 68.1%
    passes the headline filter (mv 5, mf 0.8)      H1 37.7%   L1 20.2%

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
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from cp_shift import CLASSES_22, MEASURES
from weighted_cp import PHYS, build_design, ess, make_clf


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
                    help="comma-separated physical columns to drop; q_value is "
                         "sentinel-valued (1e20) on 53-58%% of L1 O1/O2 rows "
                         "and nowhere in H1 (see label_mapping.md 4a)")
    ap.add_argument("--no-cv-shuffle", action="store_true",
                    help="reproduce the superseded run-blocked folds; see "
                         "propensity() docstring. Not for new results.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="matched")
    args = ap.parse_args()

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

    # Rows that could in principle enter the analysis: a volunteer label inside
    # the score taxonomy. Everything else has no usable truth at all.
    lab = df.vol_label.notna() & df.vol_label.isin(CLASSES_22)
    df_lab = df[lab].copy()
    df_lab["truth"] = df_lab.vol_label

    print(f"\ntotal glitches {len(df):,}   with usable volunteer label "
          f"{len(df_lab):,}")
    print("\nselection rates by detector:")
    inc_all = (df.vol_label.notna() & df.vol_label.isin(CLASSES_22)
               & (df.vol_votes >= args.min_votes)
               & (df.vol_frac >= args.min_frac))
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
        inc = (sub.vol_label.notna() & sub.vol_label.isin(CLASSES_22)
               & (sub.vol_votes >= args.min_votes)
               & (sub.vol_frac >= args.min_frac)).to_numpy()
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
