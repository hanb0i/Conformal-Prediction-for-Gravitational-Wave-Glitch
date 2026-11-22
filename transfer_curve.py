"""
Calibration-transfer curve: how many labelled glitches from the TARGET
detector are needed before the label-conditional guarantee comes back?

Two calibration strategies are swept over n = number of target-detector
labels made available:

  augmented    calibrate on all source (H1) points PLUS n target (L1) points
  target_only  calibrate on the n target points alone, discarding the source

n = 0 for `augmented` reproduces the pure transfer result of Figure 1.
`target_only` is the honest baseline: if source data never helps, the right
advice is "throw it away and wait for target labels".

Protocol (audited; every claim below is also enforced by an assertion)
-----------------------------------------------------------------------
  source       EVERY source-domain row of the filtered sample (e.g. all H1
               rows for --source H1). Never subsampled, never split.
  target       every target-domain row. Per seed s, one permutation from
               default_rng(s) splits it into two disjoint halves:
                 pool  = first floor(N/2) rows   (calibration labels drawn here)
                 test  = remaining ceil(N/2) rows (held out, never calibrated on)
  draws        for each n in GRID, n rows are drawn WITHOUT replacement from
               the pool, from the same generator, in GRID order. Draws are
               independent across n (NOT nested: the n=100 draw is not a
               superset of the n=50 draw). At a given (seed, n) BOTH
               strategies use the identical n target rows.
  test set     a function of the seed only: identical across strategies and
               across n within a seed (checked via `test_hash`). Because the
               split depends only on (seed, target rows), it is also identical
               across alpha for a fixed source/target pair.
  disjointness source, pool and test are disjoint by gravityspy_id
               (asserted). The release also contains exact re-uploads of the
               same glitch under different gravityspy_ids (same ifo and
               event_time, identical features and scores); those groups are
               reported, never span source and target (asserted), and can
               span pool and test under the default row-level split --
               `test_twin_in_pool_frac` and `test_twin_in_cal_frac` measure
               how often. --group-split keeps every such group on one side
               (sensitivity check; changes the random stream).

Reported per (strategy, n, seed):
  marginal          coverage over test points whose class has a finite quantile
                    (served-only convention; the historical column)
  worst_dev         most negative label-conditional deviation from 1-alpha
  n_below_5pp       classes more than 5pp below nominal
  unservable_frac   fraction of test points whose class has NO finite quantile
                    -- with few target labels, ceil((n_k+1)(1-alpha)) > n_k for
                    rare classes and no threshold exists at all. Operationally
                    this is a refusal to predict, so it must be reported
                    alongside coverage rather than hidden by it.
Added columns (additive; the columns above are unchanged):
  marginal_all      INCLUSIVE convention: coverage over ALL test points, a
                    refusal (unservable point) counted as a miss
  marginal_inf      INFINITE-THRESHOLD convention: a class with no attainable
                    quantile gets q = +inf and is in every prediction set, so
                    its test points are covered
  set_size_inf      mean set size under the infinite-threshold convention
                    (= set_size + number of classes with no finite quantile)
  worst_dev_all / n_below_5pp_all   per-class analogues under the inclusive
                    convention (unservable class -> coverage 0)
  worst_dev_inf / n_below_5pp_inf   ... under the infinite convention (-> 1)
  n_test, unservable_n, n_unservable_classes_ge30, n_source, n_pool,
  test_hash, cal_target_hash, test_twin_in_pool_frac, test_twin_in_cal_frac,
  alpha, axis, source, target, truth, measure, group_split

Each run also writes <prefix><tag>_agg.csv (seed means and SDs per strategy
and n) and <prefix><tag>_summary.csv (augmented at n = 0, best augmented,
the n at which target_only first overtakes it, and n*, under each of the
three conventions). `--collect` stacks several per-run CSVs into one summary
table and one figure without reloading the data.

Third strategy (opt-in, `--strategies ... target_first`; revision round 2)
-------------------------------------------------------------------------
  target_first  per class k: the target-only threshold when it is attainable
                from the n target labels, i.e. ceil((n_k^T+1)(1-alpha)) <=
                n_k^T; otherwise the source-only threshold for that class
                (computed once from all source rows); if neither is
                attainable, no finite threshold. Chosen a priori because
                target-only calibration cannot certify classes that are rare
                in the target. Nothing is tuned: no minimum count beyond
                attainability. The switch depends only on label COUNTS, never
                on scores, so a class that uses its target threshold keeps the
                Mondrian guarantee conditional on n_k^T. At n = 0 it is pure
                transfer and equals augmented at n = 0 (asserted). It draws
                nothing from the RNG, so adding it changes no other number.

`--extended` (round 2) adds, per (strategy, n, seed):
  set_size_cert     mean number of labels in the set from classes WITH a
                    finite threshold ("certified"); = set_size, NaN -> 0
  set_size_uncert   labels added only by an infinite threshold under (I)
                    (= number of classes with no finite threshold)
  set_size_fallback part of set_size_cert from target_first's source-fallback
                    classes (finite, but carrying no target guarantee)
  covgap_inf / covgap_all / covgap_served   mean |class coverage - (1-alpha)|
                    over classes with >= 30 test points, under (I) / (R) /
                    (S, finite classes only)
  worst_class_inf / worst_class_all, n_classes_ge30   name of the worst class
                    on that support set and the size of the set (a function
                    of the seed's test half only, so common to every strategy
                    and n within a seed)
  t1_worst_class / t1_worst_cov   headline rule: >= 500 calibration points
                    behind the threshold used and >= 500 test points, Koi_Fish
                    excluded
  n_uncert_absent / n_uncert_lt30   classes without a finite threshold that
                    have 0 / 1-29 test points
  n_cls_target / n_cls_fallback / frac_test_fallback   target_first only:
                    classes on a target threshold, on a source fallback, and
                    the fraction of test points whose class is on a fallback
and writes <prefix><tag>_perclass.csv (per strategy, n, seed and class: the
threshold's origin, calibration and test counts, and coverage under each
convention) and <prefix><tag>_budget.csv (label-budget summary under (R) and
(I)). `--expect-rows N` stops if the filtered sample is not N rows.

Usage:
    python transfer_curve.py --min-votes 5 --min-frac 0.8 --tag matched
    python transfer_curve.py --collect results/a.csv results/b.csv \\
        --collect-names A B --collect-out results/all.csv --collect-fig f.png
"""

import argparse
import hashlib
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cp_shift import (CLASSES_22, MEASURES, mondrian_quantiles, coverage,
                      avg_set_size)

GRID = [0, 25, 50, 100, 200, 400, 800, 1600, 3200, 6400, 12800, 25600, 51200]

# convention name -> (marginal column, per-class worst column, below-5pp column)
CONVENTIONS = {
    "served": ("marginal", "worst_dev", "n_below_5pp"),
    "inclusive": ("marginal_all", "worst_dev_all", "n_below_5pp_all"),
    "infinite": ("marginal_inf", "worst_dev_inf", "n_below_5pp_inf"),
}

STRATEGIES = ("augmented", "target_only", "target_first")
SUPPORT_MIN = 30          # common support set for worst class and CovGap
HEADLINE_MIN = 500        # headline rule: >= 500 calibration and >= 500 test
HEADLINE_EXCLUDE = ("Koi_Fish",)
# Classes every revised-paper table reports, per (source, target).
ALWAYS_REPORT = {("H1", "L1"): ["Blip", "Power_Line"],
                 ("L1", "H1"): ["Whistle"],
                 ("O3a", "O3b"): ["Low_Frequency_Lines"],
                 ("O1", "O2"): ["Low_Frequency_Burst"]}
EXT_COLS = ["set_size_cert", "set_size_uncert", "set_size_fallback",
            "covgap_inf", "covgap_all", "covgap_served", "n_classes_ge30",
            "worst_class_inf", "worst_class_all", "worst_cov_inf",
            "worst_cov_all", "t1_worst_class", "t1_worst_cov",
            "n_uncert_absent", "n_uncert_lt30", "n_cls_target",
            "n_cls_fallback", "frac_test_fallback"]


def _digest(ids):
    """Order-independent short digest of a set of row identifiers."""
    blob = "\n".join(sorted(map(str, ids))).encode()
    return hashlib.sha1(blob).hexdigest()[:16]


def evaluate(cal, test_s, test_y, alpha, measure, q=None):
    """Historical metrics. `q` (optional) is a precomputed per-class threshold
    vector (target_first); otherwise it is the Mondrian quantile of `cal`."""
    if q is None:
        q, n_cal = mondrian_quantiles(cal[0], cal[1], len(CLASSES_22), alpha,
                                      measure)
    cond, marg, support, excluded, marg_all = coverage(test_s, test_y, q,
                                                       len(CLASSES_22),
                                                       measure)
    target = 1 - alpha
    dev = cond - target
    ok = ~np.isnan(cond) & (support >= 30)
    n_test = len(test_y)
    nan_q = np.isnan(q)
    set_size = avg_set_size(test_s, q, measure)

    # Per-class coverage under the two alternative conventions. A class with
    # support but no finite quantile has coverage 0 if its points are refused
    # (inclusive) and 1 if q = +inf puts it in every set (infinite).
    present = support >= 30
    cond_all = np.where(nan_q, 0.0, cond)
    cond_inf = np.where(nan_q, 1.0, cond)
    dev_all, dev_inf = cond_all - target, cond_inf - target
    return {
        "marginal": marg,
        "worst_dev": float(np.nanmin(dev[ok])) if ok.any() else np.nan,
        "n_below_5pp": int((dev[ok] < -0.05).sum()) if ok.any() else 0,
        "unservable_frac": excluded / len(test_y),
        "set_size": set_size,
        "n_classes_served": int((~nan_q).sum()),
        # ---- additive columns
        "n_test": n_test,
        "unservable_n": int(excluded),
        "n_unservable_classes_ge30": int((present & nan_q).sum()),
        "marginal_all": marg_all,
        "marginal_inf": marg_all + excluded / n_test,
        "set_size_inf": (0.0 if np.isnan(set_size) else set_size)
                        + int(nan_q.sum()),
        "worst_dev_all": float(dev_all[present].min()) if present.any()
                         else np.nan,
        "n_below_5pp_all": int((dev_all[present] < -0.05).sum()),
        "worst_dev_inf": float(dev_inf[present].min()) if present.any()
                         else np.nan,
        "n_below_5pp_inf": int((dev_inf[present] < -0.05).sum()),
    }


def evaluate_ext(q, n_cal_k, origin, nc, test_y, alpha):
    """
    Round-2 metrics from a threshold vector `q` (NaN = no finite threshold),
    the per-class calibration count behind each threshold `n_cal_k`, the
    threshold's `origin` per class ('pooled', 'target', 'source' or 'none'),
    and the test half's nonconformity matrix `nc` (n_test x K).

    Returns (dict of scalar columns, dict of per-class arrays). Per-class
    coverage of a class WITH a finite threshold is the same under (I), (R) and
    (S); a class without one has coverage 1 under (I) and 0 under (R).
    """
    K = len(CLASSES_22)
    target = 1 - alpha
    nan_q = np.isnan(q)
    finite = ~nan_q
    n_test = len(test_y)
    support = np.bincount(test_y, minlength=K)
    inset = np.zeros(nc.shape, dtype=bool)
    inset[:, finite] = nc[:, finite] <= q[finite]
    hit = inset[np.arange(n_test), test_y]
    hits = np.bincount(test_y, weights=hit, minlength=K)
    with np.errstate(invalid="ignore", divide="ignore"):
        cond = np.where(support > 0, hits / np.maximum(support, 1), np.nan)
    cond_s = np.where(nan_q, np.nan, cond)
    cond_r = np.where(support > 0, np.where(nan_q, 0.0, cond), np.nan)
    cond_i = np.where(support > 0, np.where(nan_q, 1.0, cond), np.nan)
    present = support >= SUPPORT_MIN
    fallback = origin == "source"

    def worst(c):
        if not present.any():
            return "", np.nan
        idx = np.flatnonzero(present)
        j = idx[int(np.argmin(c[idx]))]   # ties: first in CLASSES_22 order
        return CLASSES_22[j], float(c[j])

    w_i, wc_i = worst(cond_i)
    w_r, wc_r = worst(cond_r)
    t1 = present & finite & (support >= HEADLINE_MIN) & \
        (np.asarray(n_cal_k) >= HEADLINE_MIN)
    for c in HEADLINE_EXCLUDE:
        t1[CLASSES_22.index(c)] = False
    if t1.any():
        idx = np.flatnonzero(t1)
        j = idx[int(np.argmin(cond[idx]))]
        t1_name, t1_cov = CLASSES_22[j], float(cond[j])
    else:
        t1_name, t1_cov = "", np.nan
    served_present = present & finite
    out = {
        "set_size_cert": float(inset.sum(axis=1).mean()),
        "set_size_uncert": int(nan_q.sum()),
        "set_size_fallback": float(inset[:, fallback].sum(axis=1).mean()),
        "covgap_inf": float(np.abs(cond_i[present] - target).mean())
        if present.any() else np.nan,
        "covgap_all": float(np.abs(cond_r[present] - target).mean())
        if present.any() else np.nan,
        "covgap_served": float(np.abs(cond_s[served_present] - target).mean())
        if served_present.any() else np.nan,
        "n_classes_ge30": int(present.sum()),
        "worst_class_inf": w_i, "worst_cov_inf": wc_i,
        "worst_class_all": w_r, "worst_cov_all": wc_r,
        "t1_worst_class": t1_name, "t1_worst_cov": t1_cov,
        "n_uncert_absent": int((nan_q & (support == 0)).sum()),
        "n_uncert_lt30": int((nan_q & (support > 0)
                              & (support < SUPPORT_MIN)).sum()),
        "n_cls_target": int((origin == "target").sum()),
        "n_cls_fallback": int(fallback.sum()),
        "frac_test_fallback": float(fallback[test_y].mean()),
        # consistency checks (dropped before writing)
        "_marginal_r": float(hit.mean()),
        "_marginal_i": float((hit | nan_q[test_y]).mean()),
    }
    per = {"origin": origin, "n_cal_k": np.asarray(n_cal_k, int),
           "n_test_k": support, "q": q, "cov_served": cond_s,
           "cov_inf": cond_i, "cov_all": cond_r}
    return out, per


def thresholds(strategy, n, src, tgt, src_q, src_ncal, alpha, measure):
    """
    Per-class thresholds, calibration counts and threshold origins for one
    strategy. `src` = (scores, labels) of every source row; `tgt` = the n
    drawn target rows; `src_q`, `src_ncal` = source-only Mondrian quantiles.
    Returns (q, n_cal_k, origin, cal) where `cal` is the (scores, labels)
    calibration set for strategies that have a single one, else None.
    """
    K = len(CLASSES_22)
    if strategy == "augmented":
        cal = ((np.vstack([src[0], tgt[0]]), np.concatenate([src[1], tgt[1]]))
               if n else src)
        q, nk = mondrian_quantiles(cal[0], cal[1], K, alpha, measure)
        origin = np.where(np.isnan(q), "none", "pooled")
        return q, nk, origin, cal
    if strategy == "target_only":
        q, nk = mondrian_quantiles(tgt[0], tgt[1], K, alpha, measure)
        origin = np.where(np.isnan(q), "none", "target")
        return q, nk, origin, tgt
    if strategy == "target_first":
        if n:
            q_t, n_t = mondrian_quantiles(tgt[0], tgt[1], K, alpha, measure)
        else:
            q_t, n_t = np.full(K, np.nan), np.zeros(K, dtype=int)
        use_t = ~np.isnan(q_t)        # attainable from the n target labels
        q = np.where(use_t, q_t, src_q)
        origin = np.where(use_t, "target",
                          np.where(np.isnan(src_q), "none", "source"))
        nk = np.where(use_t, n_t, np.where(np.isnan(src_q), n_t, src_ncal))
        return q, nk, origin, None
    raise ValueError(strategy)


def _mode(s):
    """Most frequent value (ties: alphabetical) and its count."""
    s = s[s.astype(str) != ""].dropna()
    if s.empty:
        return "", 0
    vc = s.value_counts()
    top = vc.max()
    return sorted(vc.index[vc == top])[0], int(top)


# ------------------------------------------------------------------ summaries

AGG_COLS = ["marginal", "marginal_all", "marginal_inf", "unservable_frac",
            "worst_dev", "worst_dev_all", "worst_dev_inf", "n_below_5pp",
            "n_below_5pp_all", "n_below_5pp_inf", "set_size", "set_size_inf",
            "n_classes_served", "test_twin_in_cal_frac"]
# round-2 numeric columns, aggregated only when present (--extended)
AGG_COLS_EXT = ["set_size_cert", "set_size_uncert", "set_size_fallback",
                "covgap_inf", "covgap_all", "covgap_served", "n_classes_ge30",
                "worst_cov_inf", "worst_cov_all", "t1_worst_cov",
                "n_uncert_absent", "n_uncert_lt30", "n_unservable_classes_ge30",
                "n_cls_target", "n_cls_fallback", "frac_test_fallback"]


def aggregate(res):
    """Seed mean and SD of every metric, per (strategy, n_target)."""
    cols = [c for c in AGG_COLS if c in res.columns]
    ext = "set_size_cert" in res.columns
    if ext:
        cols += [c for c in AGG_COLS_EXT if c in res.columns]
    g = res.groupby(["strategy", "n_target"])
    agg = g[cols].mean()
    sd = g[cols].std().add_suffix("_sd")
    agg = agg.join(sd)
    agg["n_seeds"] = g.size()
    if ext:
        agg["n_classes_ge30_min"] = g.n_classes_ge30.min()
        agg["n_classes_ge30_max"] = g.n_classes_ge30.max()
        for c in ("worst_class_inf", "worst_class_all", "t1_worst_class"):
            m = g[c].agg(lambda s: _mode(s)[0])
            k = g[c].agg(lambda s: _mode(s)[1])
            agg[c + "_mode"] = m
            agg[c + "_mode_seeds"] = k
            agg[c + "_all"] = g[c].agg(
                lambda s: ";".join(sorted(set(map(str, s)) - {""})))
    return agg.reset_index()


# ------------------------------------------------- round-2 label-budget summary

BUDGET_CONV = {"R": "marginal_all", "I": "marginal_inf"}
TOL = 0.005


def _first_n(ns, ok):
    ns, ok = np.asarray(ns), np.asarray(ok, bool)
    return int(ns[ok].min()) if ok.any() else np.nan


def _stable_n(ns, ok):
    """Smallest n from which the condition holds at every larger grid n."""
    ns, ok = np.asarray(ns), np.asarray(ok, bool)
    for i in range(len(ns)):
        if ok[i:].all():
            return int(ns[i])
    return np.nan


def _budget_ok(m, un, target, two_sided):
    cov_ok = (np.abs(m - target) <= TOL) if two_sided else (m >= target - TOL)
    return cov_ok & (un < 0.01)


def summarize_budget(res, alpha):
    """
    Label-budget summary under (R) and (I), one row per (convention,
    strategy in {target_only, target_first}); augmented reference values are
    repeated on every row.

    nstar1_*   smallest n with seed-mean marginal >= 1-alpha-0.005 AND seed-mean
               fraction of test points without a finite threshold < 1%
               (one-sided; E5's `nstar_tol005`)
    nstar2_*   the same with |marginal - (1-alpha)| <= 0.005 (two-sided)
    *_mean / *_stable   on the all-seed mean: first n / first n from which
               every larger grid n also satisfies it
    *_seed_min/med/max  the first n computed seed by seed (each seed's own
               marginal and fraction), over seeds; NaN seeds counted in
               *_seed_never
    *_half1 / *_half2   on the mean of the first / second half of the seeds
    """
    target = 1 - alpha
    agg = aggregate(res).set_index(["strategy", "n_target"])
    aug = agg.loc["augmented"].sort_index()
    seeds = sorted(res.seed.unique())
    halves = (seeds[:len(seeds) // 2], seeds[len(seeds) // 2:])
    nmax = int(aug.index.max())
    rows = []
    for conv, mcol in BUDGET_CONV.items():
        best_n = int(aug[mcol].idxmax())
        base = {
            "convention": conv, "alpha": alpha, "n_seeds": len(seeds),
            "n_source": int(res.loc[res.strategy == "augmented",
                                    "n_source"].iloc[0]),
            "n_test": float(res.n_test.mean()),
            "aug_n0": aug.loc[0, mcol], "aug_n0_sd": aug.loc[0, mcol + "_sd"],
            "aug_n0_unservable": aug.loc[0, "unservable_frac"],
            "nmax": nmax, "aug_nmax": aug.loc[nmax, mcol],
            "aug_nmax_sd": aug.loc[nmax, mcol + "_sd"],
            "aug_best": aug.loc[best_n, mcol], "aug_best_n": best_n,
            "aug_best_sd": aug.loc[best_n, mcol + "_sd"],
            "aug_worst_n0": aug.loc[0, "worst_class_" +
                                    ("all" if conv == "R" else "inf") + "_mode"],
            "aug_worst_cov_n0": aug.loc[0, "worst_cov_" +
                                        ("all" if conv == "R" else "inf")],
            "aug_worst_nmax": aug.loc[nmax, "worst_class_" +
                                      ("all" if conv == "R" else "inf")
                                      + "_mode"],
            "aug_worst_cov_nmax": aug.loc[nmax, "worst_cov_" +
                                          ("all" if conv == "R" else "inf")],
        }
        for strat in ("target_only", "target_first"):
            if strat not in agg.index.get_level_values(0):
                continue
            s = agg.loc[strat].sort_index()
            ns = s.index.to_numpy()
            row = dict(base, strategy=strat)
            for key, two in (("nstar1", False), ("nstar2", True)):
                ok = _budget_ok(s[mcol], s["unservable_frac"], target, two)
                row[f"{key}_mean"] = _first_n(ns, ok)
                row[f"{key}_stable"] = _stable_n(ns, ok)
                per = []
                for sd_ in seeds:
                    r = res[(res.strategy == strat) & (res.seed == sd_)] \
                        .sort_values("n_target")
                    per.append(_first_n(r.n_target, _budget_ok(
                        r[mcol].to_numpy(), r.unservable_frac.to_numpy(),
                        target, two)))
                per = np.array(per, float)
                fin = per[~np.isnan(per)]
                row[f"{key}_seed_min"] = fin.min() if fin.size else np.nan
                row[f"{key}_seed_med"] = np.median(fin) if fin.size else np.nan
                row[f"{key}_seed_max"] = fin.max() if fin.size else np.nan
                row[f"{key}_seed_never"] = int(np.isnan(per).sum())
                row[f"{key}_seed_values"] = ";".join(
                    "never" if np.isnan(v) else str(int(v)) for v in per)
                for h, hs in zip(("half1", "half2"), halves):
                    r = res[(res.strategy == strat) & res.seed.isin(hs)] \
                        .groupby("n_target")[[mcol, "unservable_frac"]].mean()
                    row[f"{key}_{h}"] = _first_n(r.index, _budget_ok(
                        r[mcol], r.unservable_frac, target, two))
                n1 = row[f"{key}_mean"]
                for col in (mcol, "unservable_frac", "set_size_inf",
                            "set_size_cert", "set_size_uncert"):
                    row[f"{key}_{col}"] = (s.loc[n1, col]
                                           if not np.isnan(n1) else np.nan)
                row[f"{key}_seeds"] = (f"{halves[0][0]}-{halves[0][-1]} / "
                                       f"{halves[1][0]}-{halves[1][-1]}")
            # per-class view: worst class (>= 30 test points, this
            # convention) within 5pp of nominal, on the all-seed mean
            wcol = "worst_cov_" + ("all" if conv == "R" else "inf")
            wok = s[wcol] >= target - 0.05
            row["worst5_first"] = _first_n(ns, wok)
            row["worst5_stable"] = _stable_n(ns, wok)
            row["aug_worst5_first"] = _first_n(aug.index, aug[wcol] >=
                                               target - 0.05)
            row["worst_cov_nmax"] = s.loc[nmax, wcol] if nmax in s.index \
                else np.nan
            row["covgap_nmax"] = (s.loc[nmax, "covgap_" + ("all" if conv == "R"
                                                           else "inf")]
                                  if nmax in s.index else np.nan)
            # where the strategy first beats augmented (both conventions
            # identical on both sides)
            row["first_above_aug_nmax"] = _first_n(ns, s[mcol] >
                                                   aug.loc[nmax, mcol])
            row["first_above_aug_best"] = _first_n(ns, s[mcol] >
                                                   aug.loc[best_n, mcol])
            for n in (0, 25, 100, 400, 1600, 3200, 6400, nmax):
                if n in s.index:
                    row[f"m_{n}"] = s.loc[n, mcol]
                    row[f"m_{n}_sd"] = s.loc[n, mcol + "_sd"]
                    row[f"size_inf_{n}"] = s.loc[n, "set_size_inf"]
                    row[f"size_cert_{n}"] = s.loc[n, "set_size_cert"]
                    row[f"size_uncert_{n}"] = s.loc[n, "set_size_uncert"]
                    if n in aug.index:
                        row[f"aug_size_inf_{n}"] = aug.loc[n, "set_size_inf"]
            rows.append(row)
    return pd.DataFrame(rows)


def headline_table(perclass, setting, source, target, alpha):
    """
    Seed-mean per-class coverage of (a) the classes every revised table
    reports on this axis and (b) the headline-rule worst class, determined
    afresh: lowest seed-mean coverage at augmented n = 0 (pure transfer) among
    classes with >= 500 calibration and >= 500 test points in EVERY seed,
    Koi_Fish excluded. Also the same rule applied to each (strategy, n).
    """
    pc = perclass
    a0 = pc[(pc.strategy == "augmented") & (pc.n_target == 0)]
    g = a0.groupby("cls").agg(cov=("cov_served", "mean"),
                              ncal_min=("n_cal_k", "min"),
                              ntest_min=("n_test_k", "min"))
    elig = g[(g.ncal_min >= HEADLINE_MIN) & (g.ntest_min >= HEADLINE_MIN)
             & ~g.index.isin(HEADLINE_EXCLUDE) & g["cov"].notna()]
    worst0 = elig["cov"].idxmin() if len(elig) else ""
    classes = list(dict.fromkeys(
        ALWAYS_REPORT.get((source, target), []) + ([worst0] if worst0 else [])))
    sub = pc[pc.cls.isin(classes)]
    out = (sub.groupby(["strategy", "n_target", "cls"])
           .agg(cov_inf=("cov_inf", "mean"), cov_inf_sd=("cov_inf", "std"),
                cov_all=("cov_all", "mean"), cov_all_sd=("cov_all", "std"),
                n_cal_k=("n_cal_k", "mean"), n_test_k=("n_test_k", "mean"),
                seeds_finite=("q", lambda s: int(s.notna().sum())),
                seeds_target_thr=("origin",
                                  lambda s: int((s == "target").sum())),
                n_seeds=("seed", "nunique"))
           .reset_index())
    out.insert(0, "setting", setting)
    out["alpha"] = alpha
    out["is_headline_worst_n0"] = out.cls == worst0
    out["role"] = np.where(out.cls == worst0, "worst (rule, aug n=0)",
                           "always reported")
    # per (strategy, n): the headline-rule worst class itself
    rule = []
    for (st, n), d in pc.groupby(["strategy", "n_target"]):
        gg = d.groupby("cls").agg(cov=("cov_served", "mean"),
                                  ncal_min=("n_cal_k", "min"),
                                  ntest_min=("n_test_k", "min"),
                                  fin=("q", lambda s: s.notna().all()))
        e = gg[(gg.ncal_min >= HEADLINE_MIN) & (gg.ntest_min >= HEADLINE_MIN)
               & ~gg.index.isin(HEADLINE_EXCLUDE) & gg.fin]
        rule.append({"strategy": st, "n_target": n,
                     "rule_worst": e["cov"].idxmin() if len(e) else "",
                     "rule_worst_cov": e["cov"].min() if len(e) else np.nan,
                     "rule_m": len(e)})
    rule = pd.DataFrame(rule)
    out = out.merge(rule, on=["strategy", "n_target"], how="left")
    return out, worst0


def budget_figure(agg, settings, out):
    """
    Label-budget panel: per setting, marginal coverage under (I), under (R),
    and mean set size under (I) against n, for augmented, target_only and
    target_first; seed mean +- 1 SD bands. n = 0 is drawn as an unconnected
    marker at the left edge. Set size: solid = certified + uncertified,
    dotted = certified only.
    """
    col = {"augmented": "#2a78d6", "target_only": "#eb6834",
           "target_first": "#1baf7a"}
    # marker shape is a second encoding, so identity is never colour alone
    mk = {"augmented": "o", "target_only": "^", "target_first": "s"}
    lab = {"augmented": "augmented: source + n target",
           "target_only": "target only: n target",
           "target_first": "target first: source fallback"}
    x0 = 10.0
    ink = "#3d3d3a"
    nrow = len(settings)
    fig, axes = plt.subplots(nrow, 3, figsize=(7.2, 2.35 * nrow + 0.35),
                             squeeze=False)
    for r, name in enumerate(settings):
        g = agg[agg.setting == name]
        alpha = float(g.alpha.iloc[0])
        panels = (("marginal_inf", "(a) coverage, (I) infinite threshold"),
                  ("marginal_all", "(b) coverage, (R) refusal = miss"),
                  ("set_size_inf", "(c) mean set size, (I)"))
        for c, (mcol, ttl) in enumerate(panels):
            ax = axes[r, c]
            for st in ("augmented", "target_only", "target_first"):
                s = g[g.strategy == st].sort_values("n_target")
                if s.empty:
                    continue
                pos = s[s.n_target > 0]
                ax.plot(pos.n_target, pos[mcol], "-", color=col[st], lw=1.5,
                        marker=mk[st], ms=3.2, label=lab[st], zorder=3)
                ax.fill_between(pos.n_target, pos[mcol] - pos[mcol + "_sd"],
                                pos[mcol] + pos[mcol + "_sd"], color=col[st],
                                alpha=0.16, lw=0, zorder=2)
                if mcol == "set_size_inf":
                    ax.plot(pos.n_target, pos.set_size_cert, ":",
                            color=col[st], lw=1.3, zorder=3)
            # n = 0 is pure transfer: augmented and target_first coincide
            # there (asserted in the run), so draw it once in neutral ink
            z = g[(g.strategy == "augmented") & (g.n_target == 0)]
            if len(z):
                ax.errorbar([x0], z[mcol], yerr=z[mcol + "_sd"], color=ink,
                            marker="D", ms=3.6, lw=1.1, capsize=2, zorder=4,
                            ls="none", label="n = 0: source only (both)")
                if mcol == "set_size_inf":
                    ax.plot([x0], z.set_size_cert, marker="D", ms=3.6,
                            mfc="none", mec=ink, ls="none", zorder=4)
            if mcol != "set_size_inf":
                ax.axhline(1 - alpha, color="0.25", ls="--", lw=0.9, zorder=1)
            ax.set_xscale("log")
            ticks = [x0, 25, 100, 400, 1600, 6400, 25600]
            ax.set_xticks(ticks)
            ax.set_xticklabels(["0", "25", "100", "400", "1.6k", "6.4k",
                                "25.6k"])
            ax.minorticks_off()
            ax.set_xlim(7.5, 40000)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.25, lw=0.5)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.set_title(ttl if nrow == 1 else f"{name}: {ttl}", fontsize=8)
            ax.set_xlabel("target labels n", fontsize=7.5)
            if c == 0:
                ax.set_ylabel("marginal coverage", fontsize=7.5)
            if c == 2:
                ax.set_ylabel("labels per set (of 22)", fontsize=7.5)
    for r in range(nrow):
        lo = min(axes[r, 0].get_ylim()[0], axes[r, 1].get_ylim()[0])
        axes[r, 1].set_ylim(max(0.0, lo), 1.0)
        axes[r, 0].set_ylim(axes[r, 0].get_ylim()[0], 1.0)
        axes[r, 2].set_ylim(0, None)
    h, l = axes[0, 0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color="0.3", ls=":", lw=1.3))
    l.append("dotted in (c): certified labels only")
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.8, frameon=False)
    fig.tight_layout(rect=(0, 0.13 if nrow == 1 else 0.04, 1, 1))
    fig.savefig(out, dpi=200)
    root, ext = os.path.splitext(out)
    if ext.lower() == ".png":
        fig.savefig(root + ".pdf")
    plt.close(fig)
    print(f"Wrote {out}")


def _first(ns):
    return int(ns.min()) if len(ns) else np.nan


def summarize(res, alpha):
    """
    Per-setting summary under each marginal-coverage convention.

    aug_n0            augmented at n = 0 (pure transfer)
    aug_at_nmax       augmented at the largest n in the grid -- what the
                      first round tabulated as "augmented best"
    aug_best          max over n of the seed-mean augmented marginal, and the
                      n where it occurs (the literal "best" configuration)
    overtake_*        smallest n at which the seed-mean target_only marginal
                      strictly exceeds the reference ("first"), and the
                      smallest n from which it exceeds it at every larger n
                      ("stable"). NaN = never on the grid.
    nstar_1pct        smallest n with seed-mean target_only marginal >= 1-alpha
                      AND seed-mean unservable fraction < 1%
    nstar_1pct_round3 the same with the marginal rounded to 3 decimals first;
                      reproduces how the first round read the table
    nstar_cov         smallest n with marginal >= 1-alpha, no unservable cap
    nstar_tol005      smallest n with marginal >= 1-alpha-0.005 and < 1%
                      unservable; *_stable = smallest n from which every
                      larger grid point also satisfies it. Added because the
                      strict n* can flip between distant grid points under a
                      re-randomised split: an estimator calibrated in
                      expectation sits AT nominal, so "first n with seed mean
                      >= nominal" is decided by seed noise.
    overtake_worst_*  as overtake_*, but on the seed-mean worst-class
                      deviation under that convention (auxiliary)
    """
    target = 1 - alpha
    agg = aggregate(res).set_index(["strategy", "n_target"])
    aug = agg.loc["augmented"].sort_index()
    to = agg.loc["target_only"].sort_index()
    rows = []
    for conv, (mcol, wcol, bcol) in CONVENTIONS.items():
        nmax = int(aug.index.max())
        ref_nmax = aug.loc[nmax, mcol]
        n_best = int(aug[mcol].idxmax())
        ref_best = aug.loc[n_best, mcol]
        m = to[mcol]

        def stable(ref):
            above = (m > ref).to_numpy()
            ns = m.index.to_numpy()
            for i in range(len(ns)):
                if above[i:].all():
                    return int(ns[i])
            return np.nan

        un = to["unservable_frac"]
        tol_ok = ((m >= target - 0.005) & (un < 0.01)).to_numpy()
        tol_stable = np.nan
        for i in range(len(tol_ok)):
            if tol_ok[i:].all():
                tol_stable = int(m.index[i])
                break
        w_best_n = int(aug[wcol].idxmax())
        w_ref = aug.loc[w_best_n, wcol]
        row = {
            "convention": conv, "alpha": alpha,
            "aug_n0": aug.loc[0, mcol] if 0 in aug.index else np.nan,
            "aug_n0_unservable": (aug.loc[0, "unservable_frac"]
                                  if 0 in aug.index else np.nan),
            "nmax": nmax, "aug_at_nmax": ref_nmax,
            "aug_best": ref_best, "aug_best_n": n_best,
            "overtake_first_vs_nmax": _first(m.index[m > ref_nmax]),
            "overtake_first_vs_best": _first(m.index[m > ref_best]),
            "overtake_stable_vs_best": stable(ref_best),
            "nstar_1pct": _first(m.index[(m >= target) & (un < 0.01)]),
            "nstar_1pct_round3": _first(
                m.index[(m.round(3) >= round(target, 3)) & (un < 0.01)]),
            "nstar_cov": _first(m.index[m >= target]),
            "nstar_tol005": _first(m.index[tol_ok]),
            "nstar_tol005_stable": tol_stable,
            "aug_best_worst": w_ref, "aug_best_worst_n": w_best_n,
            "overtake_worst_first": _first(to.index[to[wcol] > w_ref]),
        }
        for n in (25, 100, 400, 1600, 3200, 6400):
            if n in to.index:
                row[f"to_{n}"] = to.loc[n, mcol]
                row[f"to_{n}_sd"] = to.loc[n, mcol + "_sd"]
        for k in ("nstar_1pct", "nstar_cov", "nstar_tol005"):
            n = row[k]
            row[f"{k}_marginal"] = (to.loc[n, mcol] if not np.isnan(n)
                                    else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def collect(args):
    """Stack several per-run CSVs into one summary table and one figure."""
    names = args.collect_names or [os.path.basename(p) for p in args.collect]
    if len(names) != len(args.collect):
        sys.exit("--collect-names must match --collect one-to-one. Stopping.")
    sums, aggs = [], []
    for name, path in zip(names, args.collect):
        res = pd.read_csv(path)
        if "alpha" not in res.columns:
            sys.exit(f"{path} has no alpha column: it predates the additive "
                     "columns. Re-run transfer_curve.py. Stopping.")
        alpha = float(res.alpha.iloc[0])
        s = summarize(res, alpha)
        s.insert(0, "setting", name)
        s.insert(1, "source", res.source.iloc[0])
        s.insert(2, "target", res.target.iloc[0])
        s["n_seeds"] = res.seed.nunique()
        s["file"] = path
        sums.append(s)
        a = aggregate(res)
        a.insert(0, "setting", name)
        a["alpha"] = alpha
        aggs.append(a)
    out = pd.concat(sums, ignore_index=True)
    if args.collect_out:
        out.to_csv(args.collect_out, index=False)
        print(f"Wrote {args.collect_out}")
    show = ["setting", "convention", "aug_n0", "aug_at_nmax", "aug_best",
            "aug_best_n", "overtake_first_vs_nmax", "overtake_first_vs_best",
            "overtake_stable_vs_best", "nstar_1pct", "nstar_1pct_round3",
            "nstar_cov", "nstar_tol005", "nstar_tol005_stable"]
    print(out[show].round(4).to_string(index=False))
    if args.collect_fig:
        collect_figure(pd.concat(aggs, ignore_index=True), names,
                       args.collect_fig)
    collect_budget(args, names)


def collect_budget(args, names):
    """Round-2 outputs from --extended per-run CSVs (and their _perclass)."""
    want = (args.collect_budget_out or args.collect_table_out
            or args.collect_headline_out or args.budget_fig)
    if not want:
        return
    buds, tabs, heads = [], [], []
    for name, path in zip(names, args.collect):
        res = pd.read_csv(path, keep_default_na=False,
                          na_values=["", "NaN", "nan"])
        if "set_size_cert" not in res.columns:
            sys.exit(f"{path} was not written with --extended. Stopping.")
        for c in ("worst_class_inf", "worst_class_all", "t1_worst_class"):
            res[c] = res[c].fillna("").astype(str)
        alpha = float(res.alpha.iloc[0])
        src, tgt = res.source.iloc[0], res.target.iloc[0]
        b = summarize_budget(res, alpha)
        b.insert(0, "setting", name)
        b.insert(1, "source", src)
        b.insert(2, "target", tgt)
        b["file"] = path
        buds.append(b)
        a = aggregate(res)
        a.insert(0, "setting", name)
        a.insert(1, "source", src)
        a.insert(2, "target", tgt)
        a["alpha"] = alpha
        a["n_source"] = a.strategy.map(
            res.groupby("strategy").n_source.first())
        tabs.append(a)
        pcp = path[:-4] + "_perclass.csv"
        if args.collect_headline_out:
            pc = pd.read_csv(pcp)
            h, w0 = headline_table(pc, name, src, tgt, alpha)
            print(f"{name}: headline-rule worst class at augmented n=0 "
                  f"(test half, >=500 cal and test in every seed, Koi_Fish "
                  f"excluded): {w0}")
            heads.append(h)
    if args.collect_budget_out:
        out = pd.concat(buds, ignore_index=True)
        out.to_csv(args.collect_budget_out, index=False)
        print(f"Wrote {args.collect_budget_out}")
        show = ["setting", "convention", "strategy", "aug_n0", "aug_nmax",
                "aug_best", "aug_best_n", "nstar1_mean", "nstar1_stable",
                "nstar1_seed_min", "nstar1_seed_max", "nstar1_half1",
                "nstar1_half2", "nstar2_mean", "nstar2_seed_min",
                "nstar2_seed_max"]
        print(out[show].round(4).to_string(index=False))
    tab = pd.concat(tabs, ignore_index=True)
    if args.collect_table_out:
        tab.to_csv(args.collect_table_out, index=False)
        print(f"Wrote {args.collect_table_out}")
    if args.collect_headline_out:
        out = pd.concat(heads, ignore_index=True)
        out.to_csv(args.collect_headline_out, index=False)
        print(f"Wrote {args.collect_headline_out}")
    if args.budget_fig:
        sel = args.budget_fig_settings or names
        budget_figure(tab, sel, args.budget_fig)


def collect_figure(agg, names, out):
    """
    One panel per setting: seed-mean marginal coverage against n under the
    served-only (dashed) and inclusive (solid) conventions. The two curves
    of a strategy differ exactly where it has unservable test points.
    """
    blue, orange = "#2a78d6", "#eb6834"
    ncol = 3
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(11.5, 3.3 * nrow),
                             squeeze=False)
    for ax, name in zip(axes.ravel(), names):
        g = agg[agg.setting == name]
        alpha = float(g.alpha.iloc[0])
        for strat, c, lab in (("augmented", blue, "source + n target"),
                              ("target_only", orange, "n target only")):
            s = g[(g.strategy == strat) & (g.n_target > 0)].sort_values(
                "n_target")
            ax.plot(s.n_target, s.marginal_all, "-", color=c, lw=2, marker="o",
                    ms=4, label=f"{lab}, inclusive")
            ax.fill_between(s.n_target, s.marginal_all - s.marginal_all_sd,
                            s.marginal_all + s.marginal_all_sd, color=c,
                            alpha=0.15, lw=0)
            ax.plot(s.n_target, s.marginal, "--", color=c, lw=1.4,
                    label=f"{lab}, served-only")
        ax.axhline(1 - alpha, color="0.2", ls=":", lw=1)
        ax.set_xscale("log")
        ax.set_ylim(max(0.0, ax.get_ylim()[0]), 1.0)
        ax.set_title(f"{name}  ($\\alpha$ = {alpha:g})", fontsize=9)
        ax.set_xlabel("n target labels", fontsize=8)
        ax.set_ylabel("marginal coverage", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, lw=0.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in axes.ravel()[len(names):]:
        ax.set_visible(False)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out, dpi=170)
    root, ext = os.path.splitext(out)
    if ext.lower() == ".png":
        fig.savefig(root + ".pdf")
    print(f"Wrote {out}")


# ------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/analysis.pkl")
    ap.add_argument("--results", default="results")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--measure", default="baseline", choices=sorted(MEASURES))
    ap.add_argument("--min-votes", type=int, default=5)
    ap.add_argument("--min-frac", type=float, default=0.8)
    ap.add_argument("--axis", default="ifo", choices=["ifo", "run"],
                    help="which column defines source/target. 'run' sweeps the "
                         "temporal axis (e.g. --axis run --source O3a "
                         "--target O3b).")
    ap.add_argument("--source", default="H1")
    ap.add_argument("--target", default="L1")
    ap.add_argument("--seeds", type=int, default=5,
                    help="number of seeds; seeds run are seed, seed+1, ...")
    ap.add_argument("--seed", type=int, default=0,
                    help="first seed (default 0, which reproduces the "
                         "historical seeds 0..seeds-1)")
    ap.add_argument("--truth", default="vol", choices=["vol", "agree"],
                    help="'agree' restricts to glitches where the naive "
                         "plurality and the Dawid-Skene argmax pick the same "
                         "class. The transfer result is a "
                         "comparison between calibration strategies on a fixed "
                         "label set, so it should not be label-sensitive -- "
                         "this is the check of that argument.")
    ap.add_argument("--ds-labels", default="data/ds_labels.pkl")
    ap.add_argument("--group-split", action="store_true",
                    help="split the target into pool/test by (ifo, event_time) "
                         "group so exact re-uploads of one glitch never span "
                         "pool and test. Sensitivity check only: it changes "
                         "the random stream, so numbers differ from the "
                         "default row-level split.")
    ap.add_argument("--tag", default="matched")
    ap.add_argument("--prefix", default="transfer_curve_",
                    help="output CSV name prefix; files are "
                         "<results>/<prefix><tag>.csv (+ _agg, _summary)")
    ap.add_argument("--out", default="transfer_curve.png")
    ap.add_argument("--collect", nargs="+", default=None,
                    help="per-run CSVs to stack into one summary; skips the "
                         "experiment entirely")
    ap.add_argument("--collect-names", nargs="+", default=None)
    ap.add_argument("--collect-out", default=None)
    ap.add_argument("--collect-fig", default=None)
    # ---- round 2 (additive; defaults reproduce the historical outputs)
    ap.add_argument("--strategies", nargs="+",
                    default=["augmented", "target_only"],
                    choices=list(STRATEGIES),
                    help="calibration strategies to run (default: the two "
                         "historical ones, in historical row order)")
    ap.add_argument("--extended", action="store_true",
                    help="write the round-2 columns, <tag>_perclass.csv and "
                         "<tag>_budget.csv")
    ap.add_argument("--expect-rows", type=int, default=None,
                    help="stop unless the filtered sample has exactly this "
                         "many rows (e.g. 150661 for data/analysis_clean.pkl "
                         "--truth agree)")
    ap.add_argument("--collect-budget-out", default=None)
    ap.add_argument("--collect-table-out", default=None)
    ap.add_argument("--collect-headline-out", default=None)
    ap.add_argument("--budget-fig", default=None)
    ap.add_argument("--budget-fig-settings", nargs="+", default=None,
                    help="--collect-names to draw in --budget-fig "
                         "(default: all)")
    args = ap.parse_args()

    if args.collect:
        collect(args)
        return

    df = pd.read_pickle(args.data)
    print(f"rows in analysis table: {len(df):,}")
    n0 = len(df)
    df = df[df.vol_label.notna() & df.vol_label.isin(CLASSES_22)]
    print(f"dropped {n0 - len(df):,} rows with no volunteer label or a label "
          f"with no score column; {len(df):,} remain")
    if args.truth == "agree":
        if not os.path.exists(args.ds_labels):
            sys.exit(f"{args.ds_labels} not found. Run label_model.py first.")
        ds = pd.read_pickle(args.ds_labels)
        need = ["gravityspy_id", "ds_label22", "ds_scoreable"]
        miss = [c for c in need if c not in ds.columns]
        if miss:
            sys.exit(f"{args.ds_labels} missing columns {miss}. Stopping.")
        n0 = len(df)
        df = df.merge(ds[need], on="gravityspy_id", how="inner")
        print(f"joined DS labels: {len(df):,} of {n0:,} rows matched")
        df = df[df.ds_scoreable & (df.vol_label == df.ds_label22)]
        print(f"agreement subset: {len(df):,} of {n0:,} rows "
              f"({100 * len(df) / n0:.1f}%)")
    n0 = len(df)
    df = df[(df.vol_votes >= args.min_votes) & (df.vol_frac >= args.min_frac)]
    print(f"dropped {n0 - len(df):,} rows with < {args.min_votes} votes or "
          f"plurality fraction < {args.min_frac}")
    df = df.copy()
    df["truth"] = df.vol_label
    print(f"usable rows {len(df):,}   min_votes {args.min_votes}   "
          f"min_frac {args.min_frac}   measure {args.measure}")
    q = df.groupby("ifo").vol_frac.mean()
    print("mean plurality fraction by detector: "
          + ", ".join(f"{k} {v:.3f}" for k, v in q.items()))
    print("rows by detector: " + ", ".join(
        f"{k} {v:,}" for k, v in df.ifo.value_counts().sort_index().items())
        + "   by run: " + ", ".join(
        f"{k} {v:,}" for k, v in df.run.value_counts().sort_index().items()))
    if args.expect_rows is not None and len(df) != args.expect_rows:
        sys.exit(f"filtered sample has {len(df):,} rows, --expect-rows "
                 f"{args.expect_rows:,}. Stopping.")

    # ---- duplicate audit. gravityspy_id must be unique; (ifo, event_time)
    # groups of size > 1 are re-uploads of one physical glitch.
    assert not df.gravityspy_id.duplicated().any(), \
        "duplicate gravityspy_id in the filtered sample"
    df["dup_group"] = df.groupby(["ifo", "event_time"], sort=False).ngroup()
    gsize = df.dup_group.map(df.dup_group.value_counts())
    print(f"re-upload audit: {int((gsize > 1).sum()):,} rows in "
          f"{int(df.loc[gsize > 1, 'dup_group'].nunique()):,} (ifo, event_time) "
          f"groups of size > 1; {df.dup_group.nunique():,} distinct glitches")

    idx = {c: i for i, c in enumerate(CLASSES_22)}
    if args.axis not in df.columns:
        sys.exit(f"--axis {args.axis!r} is not a column. Stopping.")
    src = df[df[args.axis] == args.source]
    tgt = df[df[args.axis] == args.target]
    if src.empty or tgt.empty:
        sys.exit(f"Empty source/target on axis {args.axis!r}. "
                 f"Values present: {sorted(df[args.axis].unique())}")
    print(f"source {args.axis}={args.source}: {len(src):,} rows (all used for "
          f"augmented calibration)   target {args.axis}={args.target}: "
          f"{len(tgt):,} rows")
    assert not set(src.gravityspy_id) & set(tgt.gravityspy_id), \
        "a gravityspy_id is in both source and target"
    assert not set(src.dup_group) & set(tgt.dup_group), \
        "a re-uploaded glitch spans source and target"
    src_s = src[CLASSES_22].to_numpy(float)
    src_y = src.truth.map(idx).to_numpy(int)
    measure = MEASURES[args.measure]
    tgt_ids = tgt.gravityspy_id.to_numpy()
    tgt_grp = tgt.dup_group.to_numpy()
    K = len(CLASSES_22)
    # source-only Mondrian thresholds: target_first's fallback (fixed per run)
    src_q, src_ncal = mondrian_quantiles(src_s, src_y, K, args.alpha, measure)
    print(f"source-only thresholds: {int((~np.isnan(src_q)).sum())} of {K} "
          f"classes attainable at alpha {args.alpha}")
    strategies = list(dict.fromkeys(args.strategies))

    rows, pc_rows = [], []
    for seed in range(args.seed, args.seed + args.seeds):
        rng = np.random.default_rng(seed)
        if args.group_split:
            groups = np.unique(tgt_grp)
            gperm = rng.permutation(len(groups))
            pool_groups = set(groups[gperm[:len(groups) // 2]])
            in_pool = np.fromiter((g in pool_groups for g in tgt_grp), bool,
                                  len(tgt_grp))
            pool_pos = np.flatnonzero(in_pool)
            test_pos = np.flatnonzero(~in_pool)
        else:
            perm = rng.permutation(len(tgt))
            half = len(tgt) // 2
            pool_pos, test_pos = perm[:half], perm[half:]
        pool, test = tgt.iloc[pool_pos], tgt.iloc[test_pos]

        # ---- disjointness: pool and test partition the target
        assert len(pool) + len(test) == len(tgt)
        assert not set(pool_pos) & set(test_pos)
        assert not set(tgt_ids[pool_pos]) & set(tgt_ids[test_pos]), \
            "a gravityspy_id is in both the calibration pool and the test half"
        test_grp = tgt_grp[test_pos]
        pool_grp_set = set(tgt_grp[pool_pos])
        twin_in_pool = np.fromiter((g in pool_grp_set for g in test_grp),
                                   bool, len(test_grp))
        if args.group_split:
            assert not twin_in_pool.any(), "group split leaked a re-upload"
        test_hash = _digest(tgt_ids[test_pos])

        pool_s = pool[CLASSES_22].to_numpy(float)
        pool_y = pool.truth.map(idx).to_numpy(int)
        test_s = test[CLASSES_22].to_numpy(float)
        test_y = test.truth.map(idx).to_numpy(int)
        pool_ids = tgt_ids[pool_pos]
        pool_grp = tgt_grp[pool_pos]
        nc = (np.column_stack([measure(test_s, k) for k in range(K)])
              if args.extended else None)

        for n in GRID:
            if n > len(pool):
                continue
            take = rng.choice(len(pool), size=n, replace=False) if n else \
                np.array([], dtype=int)
            assert len(np.unique(take)) == n
            cal_grp = set(pool_grp[take])
            twin_in_cal = (float(np.mean([g in cal_grp for g in test_grp]))
                           if n else 0.0)
            cal_hash = _digest(pool_ids[take]) if n else ""
            q_seen = {}
            for strategy in strategies:
                if strategy == "target_only" and n == 0:
                    continue
                qv, nk, origin, cal = thresholds(
                    strategy, n, (src_s, src_y), (pool_s[take], pool_y[take]),
                    src_q, src_ncal, args.alpha, measure)
                q_seen[strategy] = qv
                if strategy in ("augmented", "target_only"):
                    # historical path: evaluate() recomputes q from cal
                    r = evaluate(cal, test_s, test_y, args.alpha, measure)
                    n_cal_tot = len(cal[1])
                else:
                    r = evaluate(None, test_s, test_y, args.alpha, measure,
                                 q=qv)
                    n_cal_tot = int(np.asarray(nk)[origin != "none"].sum())
                if args.extended:
                    ext, per = evaluate_ext(qv, nk, origin, nc, test_y,
                                            args.alpha)
                    # the extended path must agree with the historical one
                    assert abs(ext.pop("_marginal_r") - r["marginal_all"]) \
                        < 1e-12
                    assert abs(ext.pop("_marginal_i") - r["marginal_inf"]) \
                        < 1e-12
                    ss = 0.0 if np.isnan(r["set_size"]) else r["set_size"]
                    assert abs(ext["set_size_cert"] - ss) < 1e-9
                    assert abs(ext["set_size_cert"] + ext["set_size_uncert"]
                               - r["set_size_inf"]) < 1e-9
                    assert ext["set_size_uncert"] == K - r["n_classes_served"]
                    r.update(ext)
                    for k in range(K):
                        pc_rows.append((strategy, n, seed, CLASSES_22[k],
                                        per["origin"][k], per["n_cal_k"][k],
                                        per["n_test_k"][k], per["q"][k],
                                        per["cov_served"][k],
                                        per["cov_inf"][k], per["cov_all"][k]))
                r.update({"strategy": strategy, "n_target": n, "seed": seed,
                          "n_cal": n_cal_tot,
                          "n_source": len(src) if strategy != "target_only"
                          else 0,
                          "n_pool": len(pool), "test_hash": test_hash,
                          "cal_target_hash": cal_hash,
                          "test_twin_in_pool_frac": float(twin_in_pool.mean()),
                          "test_twin_in_cal_frac": twin_in_cal})
                rows.append(r)
            # target_first is exactly what it claims to be
            if n == 0 and {"augmented", "target_first"} <= q_seen.keys():
                assert np.array_equal(q_seen["augmented"],
                                      q_seen["target_first"], equal_nan=True)
            if n and {"target_only", "target_first"} <= q_seen.keys():
                q_to, q_tf = q_seen["target_only"], q_seen["target_first"]
                fin = ~np.isnan(q_to)
                assert np.array_equal(q_to[fin], q_tf[fin])
                assert np.array_equal(q_tf[~fin], src_q[~fin], equal_nan=True)
        print(f"  seed {seed} done (pool {len(pool):,}, test {len(test):,}, "
              f"test hash {test_hash}, test rows with a re-upload twin in the "
              f"pool {100 * twin_in_pool.mean():.2f}%)")

    res = pd.DataFrame(rows)
    # Historical columns first, in their historical order; additive after.
    hist = ["marginal", "worst_dev", "n_below_5pp", "unservable_frac",
            "set_size", "n_classes_served", "strategy", "n_target", "seed",
            "n_cal"]
    res = res[hist + [c for c in res.columns if c not in hist]]
    res["alpha"] = args.alpha
    res["axis"] = args.axis
    res["source"] = args.source
    res["target"] = args.target
    res["truth"] = args.truth
    res["measure"] = args.measure
    res["group_split"] = bool(args.group_split)

    # Test half depends on the seed only; both strategies at one (seed, n)
    # share the same target draw.
    assert (res.groupby("seed").test_hash.nunique() == 1).all()
    assert (res[res.n_target > 0].groupby(["seed", "n_target"])
            .cal_target_hash.nunique() == 1).all()

    os.makedirs(args.results, exist_ok=True)
    path = os.path.join(args.results, f"{args.prefix}{args.tag}.csv")
    res.to_csv(path, index=False)
    print(f"\nWrote {path}")

    agg_full = aggregate(res)
    agg_path = os.path.join(args.results, f"{args.prefix}{args.tag}_agg.csv")
    agg_full.to_csv(agg_path, index=False)
    summ = summarize(res, args.alpha)
    summ_path = os.path.join(args.results,
                             f"{args.prefix}{args.tag}_summary.csv")
    summ.to_csv(summ_path, index=False)
    print(f"Wrote {agg_path}\nWrote {summ_path}")

    if args.extended:
        pc = pd.DataFrame(pc_rows, columns=[
            "strategy", "n_target", "seed", "cls", "origin", "n_cal_k",
            "n_test_k", "q", "cov_served", "cov_inf", "cov_all"])
        pc_path = os.path.join(args.results,
                               f"{args.prefix}{args.tag}_perclass.csv")
        pc.to_csv(pc_path, index=False)
        bud = summarize_budget(res, args.alpha)
        bud_path = os.path.join(args.results,
                                f"{args.prefix}{args.tag}_budget.csv")
        bud.to_csv(bud_path, index=False)
        print(f"Wrote {pc_path} ({len(pc):,} rows)\nWrote {bud_path}")
        print("\nround-2 table (seed means; (I) = infinite threshold, "
              "(R) = refusal counted as a miss):")
        print(agg_full[["strategy", "n_target", "marginal_inf",
                        "marginal_inf_sd", "marginal_all", "marginal_all_sd",
                        "unservable_frac", "set_size_cert", "set_size_uncert",
                        "covgap_inf", "covgap_all", "worst_cov_inf",
                        "worst_class_inf_mode", "n_below_5pp_inf",
                        "n_classes_ge30"]].round(4).to_string(index=False))
        print("\nbudget summary:")
        print(bud[["convention", "strategy", "aug_n0", "aug_nmax", "aug_best",
                   "aug_best_n", "nstar1_mean", "nstar1_stable",
                   "nstar1_seed_values", "nstar2_mean",
                   "nstar2_seed_values"]].round(4).to_string(index=False))

    agg = res.groupby(["strategy", "n_target"]).agg(
        marginal=("marginal", "mean"), marginal_sd=("marginal", "std"),
        worst_dev=("worst_dev", "mean"),
        n_below_5pp=("n_below_5pp", "mean"),
        unservable=("unservable_frac", "mean"),
        set_size=("set_size", "mean")).reset_index()
    print()
    print(agg.round(4).to_string(index=False))
    print("\nadditional conventions (seed means):")
    print(agg_full[["strategy", "n_target", "marginal_all", "marginal_inf",
                    "set_size_inf", "worst_dev_all"]].round(4)
          .to_string(index=False))
    print("\nsummary:")
    print(summ.round(4).T.to_string(header=False))

    target_cov = 1 - args.alpha
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    colors = {"augmented": "C0", "target_only": "C3", "target_first": "C2"}
    labels = {"augmented": f"{args.source} + n {args.target} labels",
              "target_only": f"n {args.target} labels only",
              "target_first": f"n {args.target} labels, {args.source} "
                              "fallback per class"}

    for strat, g in agg.groupby("strategy"):
        g = g.sort_values("n_target")
        x = g.n_target.replace(0, 1)  # log axis: draw n=0 at x=1
        axes[0].plot(x, g.marginal, "o-", color=colors[strat],
                     label=labels[strat], ms=4)
        axes[0].fill_between(x, g.marginal - g.marginal_sd,
                             g.marginal + g.marginal_sd,
                             color=colors[strat], alpha=0.18)
        axes[1].plot(x, g.worst_dev, "o-", color=colors[strat], ms=4)
        axes[2].plot(x, g.unservable, "o-", color=colors[strat], ms=4)

    axes[0].axhline(target_cov, color="k", ls="--", lw=1,
                    label=f"nominal {target_cov:.2f}")
    # served-only (S): reference diagnostic only, never a paper comparison
    axes[0].set_ylabel("marginal coverage, served-only (S)")
    axes[0].legend(fontsize=8, loc="lower right")
    axes[1].axhline(0, color="k", ls="--", lw=1)
    axes[1].axhline(-0.05, color="gray", ls=":", lw=1)
    axes[1].set_ylabel("worst class deviation, served-only (S)")
    axes[2].set_ylabel("fraction of test points with no threshold")

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel(f"labelled {args.target} glitches in calibration (n)")
        ax.grid(alpha=0.3)
    fig.suptitle(
        f"Calibration transfer: {args.source} -> {args.target} "
        f"($\\alpha$ = {args.alpha}, {args.measure}, {args.seeds} seeds, "
        f"min_votes {args.min_votes}, min_frac {args.min_frac})", fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out, dpi=170)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
