"""
Multiplicity-corrected inference for the per-class coverage failures of
Table 1 (agreement subset, alpha = 0.1, the four shift axes of cp_shift.py).

Why: the paper reports the WORST of ~22 per-class coverages on each axis with
a pointwise 95% bootstrap interval. The worst class is chosen after looking at
every class, so a pointwise interval overstates the evidence. This script
re-derives the per-class bootstrap distributions with exactly the Table 1
procedure and reports, per axis:

  (a) Bonferroni-adjusted percentile intervals at level 1 - 0.05/m, with m the
      number of classes eligible under the paper's support rule, and again at
      m = 22 (every class, the most conservative reading);
  (b) a simultaneous max-type bootstrap band over the same family -- primary:
      STANDARDISED SUP-T (max_k |theta*_k - theta_hat_k| / se_k, with se_k the
      bootstrap SD of class k computed ONCE from all replicates; se_k is not
      re-estimated inside each replicate, so this is a standardised max-type
      band, NOT a bootstrap-t). Also the unstandardised version
      (max_k |theta*_k - theta_hat_k|) and a one-sided standardised upper
      band. The band is simultaneous only over the m classes of the family;
      it says nothing about classes outside it;
  (c) Holm-adjusted one-sided bootstrap p-values for H0_k: coverage_k >= 1-alpha
      (percentile p = (1 + #{theta*_k >= 1-alpha}) / (B + 1); basic-bootstrap
      and normal-approximation p-values as checks).

Families
  paper   n_cal >= 500 AND n_test >= 500, finite quantile, class not in
          --drop. Default --drop is the set the submitted paper excluded,
          {Koi_Fish, Extremely_Loud, 1080Lines}: the rule of the submitted
          paper and of the first-round run (results/rev_E5_multiplicity_*).
          The revised paper's headline rule excludes Koi_Fish only; run it
          with --drop Koi_Fish. The two rules can give different m.
  broad   n_test >= 30 and finite quantile, NO class excluded -- the display
          rule of Fig. 1. A larger, more conservative family.

Exactness: the data path is cp_shift.py --truth agree --min-votes 5
--min-frac 0.8 (copied below, row order preserved), the point estimates come
from cp_shift.run_split, and the bootstrap reproduces cp_shift.bootstrap_ci
(mode "both") replicate for replicate, including its per-config RNG seed.
The first 500 replicates are therefore the Table 1 bootstrap, and their 2.5/
97.5 percentiles are checked against results/<config>_agree_ci.csv.

--cluster resamples (ifo, event_time) groups instead of rows. The original
release table contains exact re-uploads of one glitch under several
gravityspy_ids; a row bootstrap treats them as independent. This
is a sensitivity check and uses its own random stream. In the cleaned table
data/analysis_clean.pkl (clean_sample.py) re-uploads are collapsed to one row
per (ifo, event_time), every group has size 1, and the row bootstrap already
resamples physical glitches; --cluster is then redundant.

Unattainable thresholds. Per-class coverage of a class WITH a finite
threshold is the same under every convention. Classes without one (n_k < 9
at alpha = 0.1) are never in the paper family (n_cal >= 500). They are kept
out of every inferential family -- under convention (I) (infinite threshold,
the primary convention of the revised paper) their coverage is 1 by
construction, under (R) it is 0 by construction, and in the row bootstrap
(n_k fixed) it has zero variance -- but every one with n_test >= the broad
support cut is written to the per-class file with coverage_I = 1 and
coverage_R = 0, never silently dropped. Marginal coverage is reported under
(I) (primary), (R) refusal counted as a miss, and (S) served-only (for
reference only), with the unservable fraction and the set size split into
certified labels (finite threshold) + uncertified labels (infinite
threshold).

Row-count check. --expect-rows defaults to the known agreement-subset size
of the table named by --data (166,768 for data/analysis.pkl, 150,661 for
data/analysis_clean.pkl); pass --expect-rows 0 to disable.

Usage:
    python multiplicity.py --bootstrap 10000 --seed 0
    python multiplicity.py --bootstrap 5000 --cluster --tag cluster
    # revised paper (clean sample, headline family excludes Koi_Fish only)
    python multiplicity.py --data data/analysis_clean.pkl --bootstrap 20000 \\
        --drop Koi_Fish --prefix rev_C2_multiplicity --table1-dir "" \\
        --compare-to results/rev_E5_multiplicity_perclass.csv \\
        --fig figs_rev/C2_multiplicity.png
    # same, submitted-paper family (all three label-scheme classes excluded)
    python multiplicity.py --data data/analysis_clean.pkl --bootstrap 20000 \\
        --prefix rev_C2_multiplicity --tag drop3 --table1-dir "" \\
        --compare-to results/rev_E5_multiplicity_perclass.csv \\
        --fig figs_rev/C2_multiplicity_drop3.png
"""

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cp_shift import CLASSES_22, bootstrap_ci, nonconformity, run_split

# Agreement-subset size (cp_shift.py --truth agree --min-votes 5
# --min-frac 0.8) of each known analysis table, by file name. Used as the
# default of --expect-rows.
EXPECT_ROWS = {
    "analysis.pkl": 166_768,          # submitted paper
    "analysis_clean.pkl": 150_661,    # revised paper (clean_sample.py)
}
EXPECT_IFO = {
    "analysis.pkl": {"H1": 93_122, "L1": 73_646},
    "analysis_clean.pkl": {"H1": 81_152, "L1": 69_509},
}

# The classes the submitted paper excluded from its headline rule (the
# first-round default of --drop).
DROPPED = ("Koi_Fish", "Extremely_Loud", "1080Lines")

# key, label, column, calibration value, test value -- cp_shift.py's four
# treatment configurations, in its order.
SPLITS = [
    ("detector_h1_to_l1", "H1->L1", "ifo", "H1", "L1"),
    ("detector_l1_to_h1", "L1->H1", "ifo", "L1", "H1"),
    ("temporal_o3a_to_o3b", "O3a->O3b", "run", "O3a", "O3b"),
    ("temporal_o1_to_o2", "O1->O2", "run", "O1", "O2"),
]

# Headline classes the paper quotes, per axis.
HEADLINE = {
    "detector_h1_to_l1": ["Power_Line", "Blip"],
    "detector_l1_to_h1": ["Whistle"],
    "temporal_o3a_to_o3b": ["Low_Frequency_Lines"],
    "temporal_o1_to_o2": ["Low_Frequency_Burst"],
}


# ------------------------------------------------------------------- loading

def load_agree(args):
    """
    The data path of cp_shift.py --truth agree, copied line for line (main(),
    lines ~411-493) so the sample AND its row order are identical; the row
    order matters because the bootstrap draws row indices.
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
    sel = df["vol_label"].notna()
    print(f"rows with vol_label: {int(sel.sum()):,}")
    df = df[sel].copy()
    n0 = len(df)
    df = df[df.vol_votes >= args.min_votes]
    print(f"dropped {n0 - len(df):,} rows with < {args.min_votes} votes")
    n2 = len(df)
    df = df[df.vol_frac >= args.min_frac]
    print(f"dropped {n2 - len(df):,} rows with plurality fraction "
          f"< {args.min_frac}")
    inx = df["vol_label"].isin(CLASSES_22)
    print(f"dropped {int((~inx).sum()):,} rows whose label has no score column")
    df = df[inx].copy()
    df["truth"] = df["vol_label"]
    print(f"usable rows: {len(df):,}   classes present: {df.truth.nunique()}")
    print("  by detector: " + ", ".join(
        f"{k} {v:,}" for k, v in df.groupby("ifo").size().items())
          + "   by run: " + ", ".join(
        f"{k} {v:,}" for k, v in df.groupby("run").size().items()))
    if args.expect_rows and len(df) != args.expect_rows:
        sys.exit(f"expected {args.expect_rows:,} rows, got {len(df):,}. "
                 "The sample does not match the paper's. Stopping.")
    want_ifo = EXPECT_IFO.get(os.path.basename(args.data))
    if args.expect_rows and want_ifo:
        got = df.groupby("ifo").size().to_dict()
        if any(got.get(k) != v for k, v in want_ifo.items()):
            sys.exit(f"expected per-detector counts {want_ifo}, got {got}. "
                     "Stopping.")
    df["dup_group"] = df.groupby(["ifo", "event_time"], sort=False).ngroup()
    return df


# ----------------------------------------------------------------- bootstrap

def _expand(starts, sizes, picks):
    """Row indices of the clusters `picks`, concatenated."""
    lens = sizes[picks]
    tot = int(lens.sum())
    off = np.arange(tot) - np.repeat(np.cumsum(lens) - lens, lens)
    return np.repeat(starts[picks], lens) + off


def bootstrap_draws(cal, test, alpha, n_boot, rng, cluster=False):
    """
    Per-class coverage draws under calibration-AND-test resampling.

    Row mode reproduces cp_shift.bootstrap_ci(mode="both") exactly -- same
    precomputation, same RNG calls in the same order -- but keeps the full
    (n_boot, 22) matrix instead of only its percentiles, and additionally
    records the marginal under convention (R) (refusals counted as misses)
    and under convention (I) (a class with no finite threshold is in every
    set, so its points are covered), neither of which costs random numbers.
    Returns draws, marginal (S), marginal (R), marginal (I).

    Cluster mode resamples (ifo, event_time) groups: within each class for
    calibration (so n_k varies and the order-statistic index is recomputed;
    NaN when it is unattainable, never clamped), and over the whole test set.
    """
    idx = {c: i for i, c in enumerate(CLASSES_22)}
    K = len(CLASSES_22)
    cal_s = cal[CLASSES_22].to_numpy(float)
    cal_y = cal["truth"].map(idx).to_numpy(int)
    test_s = test[CLASSES_22].to_numpy(float)
    test_y = test["truth"].map(idx).to_numpy(int)

    test_nc = np.empty(len(test_y))
    for k in range(K):
        m = test_y == k
        if m.any():
            test_nc[m] = nonconformity(test_s[m], k)

    cal_nc, jstar = [], np.zeros(K, dtype=int)
    cal_cl = []
    for k in range(K):
        m = cal_y == k
        if cluster:
            # sort class-k calibration rows by group so groups are contiguous
            g = cal["dup_group"].to_numpy()[m]
            s_all = nonconformity(cal_s[m], k) if m.any() else np.empty(0)
            o = np.argsort(g, kind="stable")
            g, s_all = g[o], s_all[o]
            _, starts, sizes = np.unique(g, return_index=True,
                                         return_counts=True)
            cal_cl.append((s_all, starts, sizes))
        s = np.sort(nonconformity(cal_s[m], k)) if m.any() else np.empty(0)
        cal_nc.append(s)
        j = int(np.ceil((len(s) + 1) * (1 - alpha)))
        jstar[k] = j if (len(s) and j <= len(s)) else -1

    if cluster:
        tg = test["dup_group"].to_numpy()
        o = np.argsort(tg, kind="stable")
        test_y_c, test_nc_c = test_y[o], test_nc[o]
        _, t_starts, t_sizes = np.unique(tg[o], return_index=True,
                                         return_counts=True)

    draws = np.full((n_boot, K), np.nan)
    marg = np.full(n_boot, np.nan)
    marg_all = np.full(n_boot, np.nan)
    marg_inf = np.full(n_boot, np.nan)
    n = len(test_y)
    for b in range(n_boot):
        q = np.full(K, np.nan)
        for k in range(K):
            if jstar[k] < 0:
                continue
            if cluster:
                s_all, st, sz = cal_cl[k]
                rows = _expand(st, sz, rng.integers(0, len(sz), len(sz)))
                samp = s_all[rows]
                j = int(np.ceil((len(samp) + 1) * (1 - alpha)))
                if j > len(samp):
                    continue
                q[k] = np.partition(samp, j - 1)[j - 1]
            else:
                nk = len(cal_nc[k])
                samp = cal_nc[k][rng.integers(0, nk, nk)]
                q[k] = np.partition(samp, jstar[k] - 1)[jstar[k] - 1]

        if cluster:
            rows = _expand(t_starts, t_sizes,
                           rng.integers(0, len(t_sizes), len(t_sizes)))
            yy, nc = test_y_c[rows], test_nc_c[rows]
        else:
            take = rng.integers(0, n, n)
            yy, nc = test_y[take], test_nc[take]
        qy = q[yy]
        hit = nc <= qy
        valid = ~np.isnan(qy)

        sup = np.bincount(yy, minlength=K)
        hits = np.bincount(yy, weights=hit, minlength=K)
        with np.errstate(invalid="ignore", divide="ignore"):
            cond = np.where(sup > 0, hits / np.maximum(sup, 1), np.nan)
        cond[np.isnan(q)] = np.nan
        draws[b] = cond
        marg[b] = hit[valid].mean() if valid.any() else np.nan
        marg_all[b] = hit.mean()
        marg_inf[b] = (hit | ~valid).mean()
    return draws, marg, marg_all, marg_inf


# -------------------------------------------------------------- corrections

def holm(p):
    """Holm step-down adjusted p-values (FWER), same order as the input."""
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[j]))
        adj[j] = run
    return adj


def family_inference(theta, draws, members, level, null):
    """
    Simultaneous inference over the classes in `members` (column indices).
    Returns per-member dicts and the critical values.
    """
    D = draws[:, members]
    th = theta[members]
    B = D.shape[0]
    m = len(members)
    se = np.nanstd(D, axis=0, ddof=1)
    # A class covered (or missed) in every replicate has zero bootstrap SD:
    # its standardised deviation is 0/0. It is left out of the max statistic
    # and its standardised band is NaN -- reported, not silently dropped.
    zero = ~(se > 0)
    if zero.any():
        print("  zero bootstrap SD (excluded from the standardised max, band "
              "NaN): " + ", ".join(CLASSES_22[members[i]]
                                   for i in np.flatnonzero(zero)))
    se_t = np.where(zero, np.nan, se)
    dev = D - th
    with np.errstate(invalid="ignore", divide="ignore"):
        t_abs = np.nanmax(np.abs(dev) / se_t, axis=1)
        r_abs = np.nanmax(np.abs(dev), axis=1)
        t_low = np.nanmax(-dev / se_t, axis=1)  # one-sided, for upper bounds
    c_t = float(np.quantile(t_abs, 1 - level))
    c_r = float(np.quantile(r_abs, 1 - level))
    c_t1 = float(np.quantile(t_low, 1 - level))
    a_b = level / m
    bonf_lo = np.nanpercentile(D, 100 * a_b / 2, axis=0)
    bonf_hi = np.nanpercentile(D, 100 * (1 - a_b / 2), axis=0)

    p_perc = (1 + np.sum(D >= null, axis=0)) / (B + 1)
    p_basic = (1 + np.sum(D <= 2 * th - null, axis=0)) / (B + 1)
    from math import erf, sqrt
    p_z = np.array([0.5 * (1 + erf(((t - null) / s) / sqrt(2))) if s > 0
                    else float(t < null) for t, s in zip(th, se)])
    out = {
        "se_boot": se,
        "bonf_lo": bonf_lo, "bonf_hi": bonf_hi,
        "simt_lo": th - c_t * se_t, "simt_hi": th + c_t * se_t,
        "simraw_lo": th - c_r, "simraw_hi": th + c_r,
        "simt1_hi": th + c_t1 * se_t,
        "p_perc": p_perc, "p_perc_holm": holm(p_perc),
        "p_basic": p_basic, "p_basic_holm": holm(p_basic),
        "p_z": p_z, "p_z_holm": holm(p_z),
    }
    crit = {"m": m, "crit_t": c_t, "crit_raw": c_r, "crit_t1": c_t1,
            "bonf_level": 1 - a_b}
    return out, crit


# ---------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/analysis.pkl")
    ap.add_argument("--ds-labels", default="data/ds_labels.pkl")
    ap.add_argument("--results", default="results")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--min-votes", type=int, default=5)
    ap.add_argument("--min-frac", type=float, default=0.8)
    ap.add_argument("--expect-rows", type=int, default=None,
                    help="stop unless the sample has exactly this many rows "
                         "(0 disables). Default: the known count for the "
                         "--data file name (EXPECT_ROWS), else disabled")
    ap.add_argument("--bootstrap", type=int, default=10000,
                    help="replicates per axis. Bonferroni tails at 0.05/m "
                         "need many more than the 500 of Table 1.")
    ap.add_argument("--table1-boot", type=int, default=500,
                    help="the first this-many replicates are compared with "
                         "results/<config>_agree_ci.csv")
    ap.add_argument("--table1-tag", default="agree_ci")
    ap.add_argument("--table1-dir", default="results",
                    help="where the cp_shift.py Table 1 per-class CSVs are. "
                         "'' skips the file check (e.g. for a sample with no "
                         "cp_shift.py run on disk); the in-process check "
                         "against cp_shift.bootstrap_ci always runs")
    ap.add_argument("--min-cal", type=int, default=500)
    ap.add_argument("--min-test", type=int, default=500)
    ap.add_argument("--broad-min-test", type=int, default=30)
    ap.add_argument("--fwer", type=float, default=0.05)
    ap.add_argument("--cluster", action="store_true",
                    help="resample (ifo, event_time) groups, not rows")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--prefix", default="rev_E5_multiplicity",
                    help="output stem: <results>/<prefix>[_<tag>]_"
                         "{perclass,axes}.csv")
    ap.add_argument("--compare-to", default="",
                    help="an earlier *_perclass.csv; writes "
                         "<prefix>[_<tag>]_vs_earlier.csv for the headline "
                         "and worst classes")
    ap.add_argument("--fig", default="figs_rev/E5_multiplicity.png")
    ap.add_argument("--drop", default=",".join(DROPPED),
                    help="comma-separated classes excluded from the paper "
                         "family (default: the classes the submitted "
                         "paper excluded)")
    args = ap.parse_args()

    drop = tuple(c.strip() for c in args.drop.split(",") if c.strip())
    bad = [c for c in drop if c not in CLASSES_22]
    if bad:
        sys.exit(f"--drop names unknown classes {bad}. Stopping.")
    print(f"paper family excludes: {', '.join(drop) or 'nothing'}")
    # Percentiles of classes with no finite threshold (all-NaN draws) are NaN
    # by design; the classes are listed explicitly per axis below.
    warnings.filterwarnings("ignore", message="All-NaN slice encountered")
    if args.expect_rows is None:
        args.expect_rows = EXPECT_ROWS.get(os.path.basename(args.data), 0)
        if not args.expect_rows:
            print(f"WARNING: no known row count for {args.data}; "
                  "row-count check disabled")
    null = 1 - args.alpha
    print(f"seed {args.seed}   alpha {args.alpha}   B {args.bootstrap}   "
          f"{'CLUSTER' if args.cluster else 'row'} bootstrap")
    df = load_agree(args)
    g = df.dup_group.value_counts()
    n_dup_groups = int((g > 1).sum())
    print(f"re-upload groups: {n_dup_groups:,} groups of size > 1 "
          f"holding {int(g[g > 1].sum()):,} rows")
    if n_dup_groups == 0 and not args.cluster:
        print("  every (ifo, event_time) is one row: the row bootstrap "
              "resamples physical glitches")

    per_rows, axis_rows, fig_data = [], [], []
    for key, label, col, a, b in SPLITS:
        cal, test = df[df[col] == a], df[df[col] == b]
        print(f"\n{'=' * 78}\n{label}  ({key}): calibration {len(cal):,}, "
              f"test {len(test):,}")
        res = run_split(cal, test, args.alpha)
        theta = res["conditional"]
        n_cal, n_test = res["n_cal_per_class"], res["support"]

        # ---- check against Table 1's per-class file
        t1 = None
        if args.table1_dir:
            t1_path = os.path.join(args.table1_dir,
                                   f"{key}_{args.table1_tag}.csv")
            t1 = pd.read_csv(t1_path) if os.path.exists(t1_path) else None
            if t1 is None:
                print(f"WARNING: {t1_path} not found; Table 1 file check "
                      "skipped")
        else:
            print("Table 1 file check disabled (--table1-dir ''); the "
                  "in-process cp_shift.bootstrap_ci check below still runs")
        if t1 is not None:
            assert list(t1["class"]) == CLASSES_22
            assert (t1.n_cal.to_numpy() == n_cal).all()
            assert (t1.n_test.to_numpy() == n_test).all()
            assert np.allclose(t1.coverage, theta, equal_nan=True,
                               rtol=0, atol=1e-12)
            print(f"point estimates match {t1_path}")

        # Same seed derivation as cp_shift.run_and_record.
        seed = args.seed + int.from_bytes(key.encode(), "little") % 10_000
        if args.cluster:
            seed += 1_000_003     # separate stream; never confused with Table 1
        rng = np.random.default_rng(seed)
        draws, marg, marg_all, marg_inf = bootstrap_draws(
            cal, test, args.alpha, args.bootstrap, rng, cluster=args.cluster)
        with np.errstate(invalid="ignore"):
            lo95 = np.nanpercentile(draws, 2.5, axis=0)
            hi95 = np.nanpercentile(draws, 97.5, axis=0)
        nb1 = min(args.table1_boot, args.bootstrap)
        with np.errstate(invalid="ignore"):
            lo_t1 = np.nanpercentile(draws[:nb1], 2.5, axis=0)
            hi_t1 = np.nanpercentile(draws[:nb1], 97.5, axis=0)
        if t1 is not None and not args.cluster:
            ok = (np.allclose(lo_t1, t1.ci_lo, equal_nan=True, atol=1e-9) and
                  np.allclose(hi_t1, t1.ci_hi, equal_nan=True, atol=1e-9))
            print(f"first {nb1} replicates reproduce Table 1 CIs: {ok}")
            if not ok:
                sys.exit("bootstrap does not reproduce cp_shift. Stopping.")
        if not args.cluster:
            # Sample-independent check: cp_shift.bootstrap_ci itself, same
            # seed, nb1 replicates, on the very cal/test frames used here.
            c_lo, c_hi, c_mlo, c_mhi = bootstrap_ci(
                cal, test, args.alpha, nb1, np.random.default_rng(seed),
                mode="both")
            with np.errstate(invalid="ignore"):
                s_lo, s_hi = np.nanpercentile(marg[:nb1], [2.5, 97.5])
            ok = (np.allclose(lo_t1, c_lo, equal_nan=True, atol=1e-12) and
                  np.allclose(hi_t1, c_hi, equal_nan=True, atol=1e-12) and
                  np.isclose(s_lo, c_mlo, atol=1e-12) and
                  np.isclose(s_hi, c_mhi, atol=1e-12))
            print(f"first {nb1} replicates reproduce cp_shift.bootstrap_ci "
                  f"(per-class and marginal CIs, in process): {ok}")
            if not ok:
                sys.exit("bootstrap does not reproduce cp_shift. Stopping.")

        finite = ~np.isnan(theta)
        # Classes with test support but no finite threshold: reported, kept
        # out of every family (coverage 1 under (I), 0 under (R), by
        # construction; zero bootstrap variance with n_k fixed).
        nothr = ~finite & (n_test >= args.broad_min_test)
        unc = np.isnan(res["quantiles"])
        print(f"classes with no finite threshold: {int(unc.sum())} "
              f"(n_cal per class: "
              + ", ".join(f"{CLASSES_22[k]} {n_cal[k]}"
                          for k in np.flatnonzero(unc)) + ")")
        print(f"  of which with >= {args.broad_min_test} test points "
              f"(listed in the per-class file, outside every family): "
              + (", ".join(f"{CLASSES_22[k]} (n_test {n_test[k]})"
                           for k in np.flatnonzero(nothr)) or "none"))
        # Label-scheme classes that WOULD meet the paper support rule: listed
        # so that the exclusion is visible.
        sup_ok = finite & (n_cal >= args.min_cal) & (n_test >= args.min_test)
        dr = [CLASSES_22[k] for k in np.flatnonzero(
            sup_ok & np.isin(CLASSES_22, drop))]
        print(f"label-scheme classes meeting the support rule but excluded: "
              f"{', '.join(dr) or 'none'}")
        paper = (finite & (n_cal >= args.min_cal) & (n_test >= args.min_test)
                 & ~np.isin(CLASSES_22, drop))
        broad = finite & (n_test >= args.broad_min_test)
        fam = {}
        for name, mask in (("paper", paper), ("broad", broad)):
            members = np.flatnonzero(mask)
            fam[name] = (members,) + family_inference(
                theta, draws, members, args.fwer, null)
        # Bonferroni with m = 22, applied to every class with a finite draw
        a22 = args.fwer / len(CLASSES_22)
        with np.errstate(invalid="ignore"):
            b22_lo = np.nanpercentile(draws, 100 * a22 / 2, axis=0)
            b22_hi = np.nanpercentile(draws, 100 * (1 - a22 / 2), axis=0)

        members_p = fam["paper"][0]
        worst = members_p[np.argmin(theta[members_p])]
        # One-sided Bonferroni upper bounds (percentile at 1 - fwer/m), the
        # interval matching the one-sided null H0_k: coverage_k >= 1 - alpha
        # that the Holm test uses. The two-sided intervals above put only
        # fwer/(2m) in the upper tail and are therefore stricter.
        with np.errstate(invalid="ignore"):
            b1p_hi = np.nanpercentile(
                draws, 100 * (1 - args.fwer / len(members_p)), axis=0)
            b1_22_hi = np.nanpercentile(draws, 100 * (1 - a22), axis=0)
        print(f"paper family m = {len(members_p)}: "
              + ", ".join(CLASSES_22[i] for i in members_p))
        print(f"broad family m = {len(fam['broad'][0])}")
        print(f"worst class (paper rule): {CLASSES_22[worst]} "
              f"{theta[worst]:.4f}")

        for k in np.flatnonzero(broad | nothr):
            r = {"axis": label, "config": key, "class": CLASSES_22[k],
                 "n_cal": int(n_cal[k]), "n_test": int(n_test[k]),
                 "coverage": theta[k], "in_paper_family": bool(paper[k]),
                 "in_broad_family": bool(broad[k]),
                 "is_worst_paper": bool(k == worst),
                 "is_headline": CLASSES_22[k] in HEADLINE[key],
                 "dropped_label_scheme": CLASSES_22[k] in drop,
                 "ci95_lo": lo95[k], "ci95_hi": hi95[k],
                 f"ci95_lo_first{nb1}": lo_t1[k],
                 f"ci95_hi_first{nb1}": hi_t1[k],
                 "table1_ci_lo": t1.ci_lo[k] if t1 is not None else np.nan,
                 "table1_ci_hi": t1.ci_hi[k] if t1 is not None else np.nan,
                 "bonf22_lo": b22_lo[k], "bonf22_hi": b22_hi[k]}
            for name in ("paper", "broad"):
                members, out, crit = fam[name]
                pos = np.flatnonzero(members == k)
                for c, v in out.items():
                    r[f"{c}_{name}"] = v[pos[0]] if len(pos) else np.nan
                r[f"m_{name}"] = crit["m"]
            r["excl090_pointwise"] = bool(hi95[k] < null)
            r["excl090_bonf_paper"] = bool(r["bonf_hi_paper"] < null)
            r["excl090_bonf22"] = bool(b22_hi[k] < null)
            r["excl090_simt_paper"] = bool(r["simt_hi_paper"] < null)
            r["excl090_simt_broad"] = bool(r["simt_hi_broad"] < null)
            r["reject_holm_paper"] = bool(r["p_perc_holm_paper"] < args.fwer)
            r["reject_holm_broad"] = bool(r["p_perc_holm_broad"] < args.fwer)
            r["B"] = args.bootstrap
            r["bootstrap"] = "cluster" if args.cluster else "row"
            r["seed"] = args.seed
            # appended columns (earlier files keep their layout)
            r["no_finite_threshold"] = bool(nothr[k])
            r["coverage_I"] = 1.0 if nothr[k] else theta[k]
            r["coverage_R"] = 0.0 if nothr[k] else theta[k]
            r["z_below_null"] = ((null - theta[k]) / r["se_boot_paper"]
                                 if paper[k] and r["se_boot_paper"] > 0
                                 else np.nan)
            r["margin_simt_paper"] = (null - r["simt_hi_paper"]
                                      if paper[k] else np.nan)
            r["bonf1_hi_paper"] = b1p_hi[k] if paper[k] else np.nan
            r["bonf1_hi_22"] = b1_22_hi[k]
            r["excl090_bonf1_paper"] = bool(paper[k] and b1p_hi[k] < null)
            r["excl090_bonf1_22"] = bool(b1_22_hi[k] < null)
            r["excl090_simt1_paper"] = bool(r["simt1_hi_paper"] < null)
            r["n_boot_ge_null"] = int(np.sum(draws[:, k] >= null))
            per_rows.append(r)

        with np.errstate(invalid="ignore"):
            mlo, mhi = np.nanpercentile(marg, [2.5, 97.5])
            alo, ahi = np.nanpercentile(marg_all, [2.5, 97.5])
            ilo, ihi = np.nanpercentile(marg_inf, [2.5, 97.5])
        unserv = res["n_test_excluded_nan_q"] / len(test)
        marg_I = res["marginal_all"] + unserv
        # (I) point estimate from the per-point definition, as a check.
        idx = {c: i for i, c in enumerate(CLASSES_22)}
        ty = test["truth"].map(idx).to_numpy(int)
        assert np.isclose(marg_I, res["marginal_all"]
                          + np.isnan(res["quantiles"][ty]).mean(), atol=1e-12)
        n_unc = int(unc.sum())
        unc_sup = n_test[unc]
        wr = [r for r in per_rows if r["config"] == key and r["is_worst_paper"]][0]
        ar = {"axis": label, "config": key, "n_cal": len(cal),
              "n_test": len(test), "B": args.bootstrap,
              "bootstrap": "cluster" if args.cluster else "row",
              "marginal": res["marginal"], "marginal_ci_lo": mlo,
              "marginal_ci_hi": mhi, "marginal_all": res["marginal_all"],
              "marginal_all_ci_lo": alo, "marginal_all_ci_hi": ahi,
              "unservable_frac": unserv,
              "worst_class": CLASSES_22[worst], "worst_coverage": theta[worst],
              "worst_ci95": f"[{wr['ci95_lo']:.3f}, {wr['ci95_hi']:.3f}]",
              "worst_bonf_paper": f"[{wr['bonf_lo_paper']:.3f}, "
                                  f"{wr['bonf_hi_paper']:.3f}]",
              "worst_bonf22": f"[{wr['bonf22_lo']:.3f}, {wr['bonf22_hi']:.3f}]",
              "worst_simt_paper": f"[{wr['simt_lo_paper']:.3f}, "
                                  f"{wr['simt_hi_paper']:.3f}]",
              "worst_simt_broad": f"[{wr['simt_lo_broad']:.3f}, "
                                  f"{wr['simt_hi_broad']:.3f}]",
              "worst_p_perc_holm_paper": wr["p_perc_holm_paper"],
              "seed": args.seed}
        for name in ("paper", "broad"):
            members, out, crit = fam[name]
            ar[f"m_{name}"] = crit["m"]
            ar[f"crit_t_{name}"] = crit["crit_t"]
            ar[f"crit_raw_{name}"] = crit["crit_raw"]
            ar[f"crit_t1_{name}"] = crit["crit_t1"]
            ar[f"bonf_level_{name}"] = crit["bonf_level"]
            ar[f"n_reject_holm_{name}"] = int(
                (out["p_perc_holm"] < args.fwer).sum())
            ar[f"min_p_perc_holm_{name}"] = float(out["p_perc_holm"].min())
            ar[f"n_excl090_simt_{name}"] = int((out["simt_hi"] < null).sum())
        # Appended after the original columns so earlier files keep their
        # layout. Convention names are explicit: (I) primary, (R) refusal =
        # miss, (S) served-only, reference only.
        ar.update({
            "marginal_I": marg_I, "marginal_I_ci_lo": ilo,
            "marginal_I_ci_hi": ihi,
            "marginal_R": res["marginal_all"], "marginal_R_ci_lo": alo,
            "marginal_R_ci_hi": ahi,
            "marginal_S_reference": res["marginal"],
            "marginal_S_reference_ci_lo": mlo,
            "marginal_S_reference_ci_hi": mhi,
            "unservable_n": int(res["n_test_excluded_nan_q"]),
            "set_size_certified": res["set_size"],
            "set_size_uncertified": n_unc,
            "set_size_I_total": res["set_size"] + n_unc,
            "n_uncertified_test0": int((unc_sup == 0).sum()),
            "n_uncertified_test1_29": int(((unc_sup > 0)
                                           & (unc_sup < 30)).sum()),
            "n_uncertified_test30plus": int((unc_sup >= 30).sum()),
            "uncertified_classes": ";".join(
                f"{CLASSES_22[k]}({n_cal[k]}/{n_test[k]})"
                for k in np.flatnonzero(unc)),
            "paper_family": ";".join(CLASSES_22[k] for k in members_p),
            "n_reupload_groups_gt1": n_dup_groups,
            "data": args.data,
        })
        # Selection-valid bounds on the LOWEST true coverage in each family:
        # on the 95% event that the band covers every member, min_k theta_k
        # lies in [min_k lo_k, min_k hi_k]. min_k hi_k can belong to a class
        # other than the worst point estimate (a better-estimated class with
        # a tighter band). Valid only for the members of the family.
        for name in ("paper", "broad"):
            members, out, crit = fam[name]
            for band in ("simt", "simt1"):
                hi = out[f"{band}_hi"]
                ok = np.isfinite(hi)
                ar[f"min_{band}_hi_{name}"] = (float(hi[ok].min()) if ok.any()
                                               else np.nan)
                ar[f"min_{band}_hi_class_{name}"] = (
                    CLASSES_22[members[ok][np.argmin(hi[ok])]] if ok.any()
                    else "")
            lo = out["simt_lo"]
            ok = np.isfinite(lo)
            ar[f"min_simt_lo_{name}"] = float(lo[ok].min()) if ok.any() else np.nan
            ar[f"drop_{name}"] = ";".join(drop) if name == "paper" else ""
        axis_rows.append(ar)
        fig_data.append((label, key, members_p, theta, lo95, hi95,
                         fam["paper"][1], n_test))

        print(f"critical values: standardised sup-t {ar['crit_t_paper']:.3f} "
              f"(paper, m={ar['m_paper']}), {ar['crit_t_broad']:.3f} "
              f"(broad, m={ar['m_broad']}); unstandardised "
              f"{ar['crit_raw_paper']:.4f}")
        print(f"{'class':<22}{'cov':>7}{'95% pointwise':>18}{'Bonferroni':>18}"
              f"{'simult. sup-t':>18}{'Holm p':>9}")
        for r in per_rows:
            if r["config"] != key or not r["in_paper_family"]:
                continue
            tag = " <- worst" if r["is_worst_paper"] else ""
            print(f"{r['class']:<22}{r['coverage']:>7.3f}"
                  f"   [{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}]"
                  f"   [{r['bonf_lo_paper']:.3f}, {r['bonf_hi_paper']:.3f}]"
                  f"   [{r['simt_lo_paper']:.3f}, {r['simt_hi_paper']:.3f}]"
                  f"{r['p_perc_holm_paper']:>9.4f}{tag}")

    sfx = f"_{args.tag}" if args.tag else ""
    per = pd.DataFrame(per_rows)
    axes_df = pd.DataFrame(axis_rows)
    os.makedirs(args.results, exist_ok=True)
    p1 = os.path.join(args.results, f"{args.prefix}{sfx}_perclass.csv")
    p2 = os.path.join(args.results, f"{args.prefix}{sfx}_axes.csv")
    per.to_csv(p1, index=False)
    axes_df.to_csv(p2, index=False)
    print(f"\nWrote {p1}\nWrote {p2}")

    print("\nMARGINAL coverage: (I) primary, (R) refusal = miss, "
          "(S) served-only, reference only")
    print(axes_df[["axis", "marginal_I", "marginal_I_ci_lo", "marginal_I_ci_hi",
                   "marginal_R", "marginal_R_ci_lo", "marginal_R_ci_hi",
                   "marginal_S_reference", "unservable_frac",
                   "set_size_certified", "set_size_uncertified"]].round(4)
          .to_string(index=False))

    print("\nHEADLINE AND WORST CLASSES after correction:")
    h = per[per.is_headline | per.is_worst_paper]
    print(h[["axis", "class", "is_worst_paper", "coverage", "ci95_hi",
             "bonf_hi_paper", "bonf22_hi", "simt_hi_paper", "simt_hi_broad",
             "p_perc_holm_paper", "p_perc_holm_broad"]].round(4)
          .to_string(index=False))

    if args.compare_to:
        old = pd.read_csv(args.compare_to)
        keep = ["coverage", "n_cal", "n_test", "ci95_lo", "ci95_hi",
                "bonf_lo_paper", "bonf_hi_paper", "bonf22_lo", "bonf22_hi",
                "simt_lo_paper", "simt_hi_paper", "simt_lo_broad",
                "simt_hi_broad", "p_perc_holm_paper", "is_worst_paper",
                "in_paper_family", "m_paper", "m_broad"]
        # every (axis, class) that is in the paper family or headline list
        # in EITHER run, so classes that enter or leave the family show up
        kk = ["axis", "class"]
        keys = pd.concat([
            per.loc[per.in_paper_family | per.is_headline, kk],
            old.loc[old.in_paper_family | old.is_headline, kk]]
        ).drop_duplicates()
        cmp_df = (keys.merge(per[kk + keep], on=kk, how="left")
                  .merge(old[kk + keep], on=kk, how="left",
                         suffixes=("", "_earlier")))
        order = {s[1]: i for i, s in enumerate(SPLITS)}
        cmp_df = cmp_df.sort_values(
            ["axis", "class"], key=lambda s: s.map(order) if s.name == "axis"
            else s).reset_index(drop=True)
        cmp_df["coverage_change"] = cmp_df.coverage - cmp_df.coverage_earlier
        cmp_df["simt_hi_paper_change"] = (cmp_df.simt_hi_paper
                                          - cmp_df.simt_hi_paper_earlier)
        p3 = os.path.join(args.results, f"{args.prefix}{sfx}_vs_earlier.csv")
        cmp_df.to_csv(p3, index=False)
        print(f"\ncompared with {args.compare_to}:")
        print(cmp_df[["axis", "class", "n_cal", "n_cal_earlier", "n_test",
                      "n_test_earlier", "coverage", "coverage_earlier",
                      "simt_hi_paper", "simt_hi_paper_earlier"]].round(4)
              .to_string(index=False))
        print(f"Wrote {p3}")

    if args.fig:
        plot(fig_data, null, args.fig)


def plot(fig_data, null, out):
    """Per axis, paper-family classes: pointwise vs Bonferroni vs band."""
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 6.4))
    for ax, (label, key, members, theta, lo, hi, fam, n_test) in zip(
            axs.ravel(), fig_data):
        o = members[np.argsort(theta[members])]
        pos = {k: i for i, k in enumerate(members)}
        y = np.arange(len(o))
        for i, k in enumerate(o):
            j = pos[k]
            ax.hlines(i, fam["simt_lo"][j], fam["simt_hi"][j],
                      color="#c9c8c2", lw=7, zorder=1)
            ax.hlines(i, fam["bonf_lo"][j], fam["bonf_hi"][j],
                      color="#2a78d6", lw=2.6, zorder=2)
            ax.hlines(i, lo[k], hi[k], color="#0b0b0b", lw=1.0, zorder=3)
            ax.plot(theta[k], i, "o", color="#eb6834", ms=5, zorder=4)
        ax.axvline(null, color="0.3", ls=":", lw=1)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{CLASSES_22[k].replace('_', ' ')} "
                            f"({n_test[k]:,})" for k in o], fontsize=7)
        ax.set_title(f"{label}  (m = {len(members)}; test points in "
                     "brackets)", fontsize=9)
        ax.set_xlabel("label-conditional coverage", fontsize=8)
        ax.tick_params(axis="x", labelsize=7)
        ax.grid(axis="x", alpha=0.25, lw=0.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color="#c9c8c2", lw=7,
                label="95% simultaneous band (standardised sup-t, over the m "
                      "classes shown)"),
         Line2D([], [], color="#2a78d6", lw=2.6,
                label="Bonferroni 1 - 0.05/m percentile"),
         Line2D([], [], color="#0b0b0b", lw=1.0,
                label="95% pointwise (Table 1 procedure)"),
         Line2D([], [], color="#eb6834", marker="o", lw=0, label="coverage")]
    fig.legend(handles=h, loc="lower center", ncol=2, fontsize=8,
               frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, dpi=170)
    root, ext = os.path.splitext(out)
    if ext.lower() == ".png":
        fig.savefig(root + ".pdf")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
