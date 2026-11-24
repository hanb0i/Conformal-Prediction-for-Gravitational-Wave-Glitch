"""
Unattainable Mondrian thresholds: three conventions, reported side by side.

When a class k has too few calibration points for the requested level --
ceil((n_k+1)(1-alpha)) > n_k, which at alpha = 0.1 means n_k < 9 -- split
conformal prediction has no finite threshold for it. There are several
answers to "what then?" (count those target points as misses, drop them from
the denominator, or give the class an infinite threshold), and a comparison
should use one of them consistently. This script computes all three on
exactly the splits behind Table 1:

  (R) refuse    class k has no threshold, so it never enters a prediction set
                (operationally q_k = -inf). Points whose TRUE class is k are
                therefore misses in the inclusive marginal. This is what
                cp_shift.coverage's `marginal_all` and cp_shift.avg_set_size
                compute.
  (S) served    same prediction sets as (R), but points whose true class is
                unservable are dropped from the coverage denominator. This is
                cp_shift.coverage's `marginal`, i.e. the first-round Table 1
                (convention S); the revision's Table 1 uses (I) and (R).
  (I) infinite  q_k = +inf: class k enters EVERY test point's prediction set.
                This is the standard conservative split-conformal convention
                (the quantile of the calibration scores together with +inf),
                and it is what weighted_cp.py does when a weighted quantile is
                unattainable. Class k is then trivially covered, and every set
                grows by one label per unservable class.

Supplementary (A), top-label abstention: the one REFUSAL rule a pipeline can
actually implement, because at deployment the true label is unknown and only
the set U of classes without a threshold (known from calibration alone) and
the classifier's top label are available. Points whose top-scoring class is in
U are abstained on (routed to human review); every other point gets the (R)/(S)
prediction set, and coverage is measured over the points not abstained on.

The prediction sets of (R) and (S) are identical; they differ only in the
coverage denominator. (I) differs in both coverage and set size. Per-class
coverage of a SERVABLE class is identical under all three, so the worst-class
headline cannot depend on the convention; this is asserted, not assumed.

Everything is computed for the five configurations of cp_shift.py --truth agree
(pooled natural-prior control and the four shift axes) at each alpha in
--alphas, with the calibration+test bootstrap of cp_shift.bootstrap_ci. The
data loading, filtering, splitting and the bootstrap's random-number sequence
are replicated from cp_shift.py line for line and the replication is CHECKED
against results/*_agree_ci.csv and results/summary_agree_ci.csv at alpha = 0.1
(the run behind paper Table 1); the script stops if it does not match.

Audit mode (on by default, --skip-audit to omit) re-evaluates, under the three
conventions, the other paper numbers that depend on unattainable thresholds:

  * weighted_cp.py's unweighted and oracle_target baselines (plurality-label
    sample, the sample weighted_cp.py uses) at the alphas behind the
    uncleaned-table efficiency comparison, and the oracle frontier;
  * weighted_cp.py's label-free weighted estimator for the configurations the
    paper quotes (scores/gbm and both/gbm H1->L1, both/gbm L1->H1), with the
    domain weights recomputed by weighted_cp.domain_weights itself;
  * transfer_curve.py's six agreement-subset settings (target_only at small n).

Each re-evaluation first reproduces the number already on disk and stops if it
cannot. Nothing here edits any existing result file; outputs are
results/rev_E1_*.csv and figs_rev/E1_*.png/.pdf.

Cleaned sample. With --data data/analysis_clean.pkl
(clean_sample.py: classifier-training glitches and re-uploads removed) the
agreement subset must be 150,661 rows (H1 81,152, L1 69,509); the expected
count follows --data (see KNOWN_COUNTS, or pass --expect-rows) and the script
stops on a mismatch. The paper-reproduction check and the audits only make
sense on the uncleaned sample (data/analysis.pkl): on any other --data the
check runs only against a directory given with --check-dir (e.g. the output
of cp_shift.py --data <same> --truth agree --tag <t>), and the audits are
skipped. Additional outputs, written for every --data:

  rev_<tag>_table1.md                Table 1 (alpha 0.1) in markdown, primary
                                     convention (I), (R) alongside, (S) for
                                     reference, certified + uncertified sizes
  rev_<tag>_perclass_fig1.csv        per-class coverage + 95% CI under S/R/I
                                     for every class with >= 30 test points
  rev_<tag>_named_classes.csv        the classes always reported
  rev_<tag>_emergence.csv            1080Lines / class-emergence numbers
  rev_<tag>_null_control.csv         exchangeable null: worst eligible class
                                     over --null-seeds pooled random splits
  rev_<tag>_null_axis_matched.csv    supplementary null: each axis's own
                                     data re-split at random, same sizes
  rev_<tag>_null_summary.csv         distribution summaries of both nulls
  rev_<tag>_null_vs_axes.csv         each axis's worst class against the null
  rev_<tag>_vs_first_round.csv       every Table-1 quantity against
                                     rev_<--compare-tag>_*.csv

Usage:
    python3 conventions.py --bootstrap 500 --seed 0
    python3 conventions.py --data data/analysis_clean.pkl --bootstrap 1000 \\
        --seed 0 --tag C1
"""

import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cp_shift import (CLASSES_22, nonconformity, mondrian_quantiles, coverage,
                      avg_set_size)

N_CLASSES = len(CLASSES_22)
IDX = {c: i for i, c in enumerate(CLASSES_22)}
CONVENTIONS = ("S", "R", "I")
TABLE_CONVENTIONS = ("S", "R", "I", "A")
CONV_NAME = {"S": "served-only", "R": "refuse (count as miss)",
             "I": "infinite threshold (include everywhere)",
             "A": "top-label abstention (supplementary)"}

# Order and keys exactly as cp_shift.main() builds them; the key also seeds the
# bootstrap generator there, so it must be spelled identically.
CONFIGS = [
    ("control_natural", "pooled random split (exchangeable control)"),
    ("detector_h1_to_l1", "H1 -> L1"),
    ("detector_l1_to_h1", "L1 -> H1"),
    ("temporal_o3a_to_o3b", "O3a -> O3b"),
    ("temporal_o1_to_o2", "O1 -> O2"),
]

# Paper Table 1, for the reproduction check (results/summary_agree_ci.csv).
PAPER_TAG = "agree_ci"

# Expected agreement-subset size per --data file (total, per detector).
# data/analysis.pkl is the uncleaned table; data/analysis_clean.pkl is the
# cleaned one.
SUBMITTED_DATA = "analysis.pkl"
KNOWN_COUNTS = {
    "analysis.pkl": (166_768, {"H1": 93_122, "L1": 73_646}),
    "analysis_clean.pkl": (150_661, {"H1": 81_152, "L1": 69_509}),
}

# Classes reported on every axis regardless of rank.
NAMED_CLASSES = {
    "detector_h1_to_l1": ["Blip", "Power_Line"],
    "detector_l1_to_h1": ["Whistle"],
    "temporal_o3a_to_o3b": ["Low_Frequency_Lines"],
    "temporal_o1_to_o2": ["Low_Frequency_Burst"],
}
EMERGING = "1080Lines"


def check_counts(df, args):
    """Stop unless the agreement subset has the size expected for --data."""
    base = os.path.basename(args.data)
    known = KNOWN_COUNTS.get(base)
    got_ifo = {k: int(v) for k, v in df.groupby("ifo").size().items()}
    if args.expect_rows == 0:
        print("row-count check disabled (--expect-rows 0)")
        return
    if args.expect_rows is None:
        if known is None:
            print(f"no expected agreement-subset size for {base}; pass "
                  "--expect-rows to check it")
            return
        exp_total, exp_ifo = known
    else:
        exp_total = args.expect_rows
        exp_ifo = known[1] if known and known[0] == exp_total else None
    ok = len(df) == exp_total and (exp_ifo is None or got_ifo == exp_ifo)
    print(f"row-count check ({base}): {len(df):,} rows {got_ifo}; expected "
          f"{exp_total:,}" + (f" {exp_ifo}" if exp_ifo else "")
          + f" -> {'MATCH' if ok else 'MISMATCH'}")
    if not ok:
        sys.exit("Agreement subset has the wrong size for --data. Stopping.")


# ---------------------------------------------------------------- data / splits

def load_agree(data, ds_labels, min_votes, min_frac):
    """
    The agreement subset, built by the same steps in the same order as
    cp_shift.main() --truth agree (merge DS, ds_scoreable, plurality == DS,
    vol_label present, vote count, plurality fraction, scoreable class). Row
    ORDER matters because the pooled control is df.sample(frac=1, seed), so the
    sequence of operations is copied rather than re-expressed.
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
    n3 = len(df)
    df = df[df.vol_label == df.ds_label22].copy()
    print(f"dropped {n3 - len(df):,} rows where plurality and DS disagree; "
          f"{len(df):,} remain")
    sel = df["vol_label"].notna()
    print(f"rows with vol_label: {int(sel.sum()):,}")
    df = df[sel].copy()
    n0 = len(df)
    df = df[df.vol_votes >= min_votes]
    print(f"dropped {n0 - len(df):,} rows with < {min_votes} volunteer votes")
    if min_frac > 0:
        n2 = len(df)
        df = df[df.vol_frac >= min_frac]
        print(f"dropped {n2 - len(df):,} rows with plurality fraction "
              f"< {min_frac}")
    inx = df["vol_label"].isin(CLASSES_22)
    if not inx.all():
        print(f"dropped {int((~inx).sum()):,} rows whose vol_label has no "
              "score column")
    df = df[inx].copy()
    df["truth"] = df["vol_label"]
    print(f"usable rows: {len(df):,}   classes present: {df.truth.nunique()}")
    print("  by detector: " + ", ".join(
        f"{k} {v:,}" for k, v in df.groupby("ifo").size().items()))
    return df


def build_splits(df, seed, cal_frac):
    """(key -> (cal, test)) exactly as cp_shift.main() builds them."""
    sh = df.sample(frac=1.0, random_state=seed)
    cut = int(cal_frac * len(sh))
    h1, l1 = df[df.ifo == "H1"], df[df.ifo == "L1"]
    out = {"control_natural": (sh.iloc[:cut], sh.iloc[cut:]),
           "detector_h1_to_l1": (h1, l1),
           "detector_l1_to_h1": (l1, h1),
           "temporal_o3a_to_o3b": (df[df.run == "O3a"], df[df.run == "O3b"]),
           "temporal_o1_to_o2": (df[df.run == "O1"], df[df.run == "O2"])}
    for k, (c, t) in out.items():
        if len(c) == 0 or len(t) == 0:
            sys.exit(f"{k}: empty calibration or test split. Stopping.")
        print(f"  {k:<22} n_cal {len(c):>7,}   n_test {len(t):>7,}")
    return out


def arrays(frame):
    s = frame[CLASSES_22].to_numpy(float)
    y = frame["truth"].map(IDX).to_numpy(int)
    return s, y


# ------------------------------------------------------------- the conventions

def nc_matrix(test_s, measure=nonconformity):
    """Nonconformity of every label for every test point, (n_test, 22)."""
    return np.column_stack([measure(test_s, k) for k in range(N_CLASSES)])


def conv_eval(Q, nc, y, nocal=None, abstain=None):
    """
    All three conventions from one threshold matrix.

    Q   (n_test, 22) thresholds, NaN where unattainable. A per-class Mondrian
        threshold is a broadcast row; a weighted one varies by test point.
    nc  (n_test, 22) nonconformity of every label.
    nocal  optional bool (22,): classes with NO calibration point. Only used to
        build the 'as coded' variant of weighted_cp.py, which treats those as
        (R) while treating every other unattainable threshold as (I).

    abstain  optional bool (n_test,): points abstained on under (A).

    Returns a dict of per-point arrays and the summary numbers per convention.
    """
    n = len(y)
    fin = ~np.isnan(Q)
    with np.errstate(invalid="ignore"):
        inset_fin = nc <= Q                       # NaN compares False
    rows = np.arange(n)
    served = fin[rows, y]
    cov_fin = inset_fin[rows, y]
    size_R = inset_fin.sum(axis=1)                # (R) and (S) share sets
    size_I = (inset_fin | ~fin).sum(axis=1)
    cov_I = cov_fin | ~served
    out = {"served": served, "cov_fin": cov_fin, "cov_I": cov_I,
           "size_R": size_R, "size_I": size_I}
    if abstain is not None:
        out["abstain"] = abstain
    if nocal is not None:
        inf_ok = ~fin & ~nocal[None, :]           # inf threshold, has cal pts
        out["size_coded"] = (inset_fin | inf_ok).sum(axis=1)
        out["cov_coded"] = cov_fin | inf_ok[rows, y]
    return out


def summarise_conv(ev, y, n_cal, extra_cols=None):
    """Summary rows (one per convention) from conv_eval output."""
    served = ev["served"]
    res = {}
    convs = TABLE_CONVENTIONS if "abstain" in ev else CONVENTIONS
    for c in convs:
        if c == "S":
            cov = ev["cov_fin"][served]
            sets = ev["size_R"]
        elif c == "R":
            cov = ev["cov_fin"]
            sets = ev["size_R"]
        elif c == "I":
            cov = ev["cov_I"]
            sets = ev["size_I"]
        else:
            cov = ev["cov_fin"][~ev["abstain"]]
            sets = ev["size_R"]
        if c == "S":
            native = sets[served]
        elif c == "A":
            native = sets[~ev["abstain"]]
        else:
            native = sets
        res[c] = {
            "marginal": float(cov.mean()) if len(cov) else np.nan,
            "set_mean_all": float(sets.mean()),
            "set_median_all": float(np.median(sets)),
            "set_mean_served": (float(sets[served].mean()) if served.any()
                                else np.nan),
            "set_median_served": (float(np.median(sets[served]))
                                  if served.any() else np.nan),
            "set_mean_native": float(native.mean()) if len(native) else np.nan,
            "empty_frac_all": float((sets == 0).mean()),
            "empty_frac_served": (float((sets[served] == 0).mean())
                                  if served.any() else np.nan),
            "n_test_in_denominator": int(len(cov)),
        }
        if c == "A":
            res[c]["abstain_frac"] = float(ev["abstain"].mean())
    return res


def per_class(ev, y):
    """Per-class coverage under each convention (NaN where no test point)."""
    convs = TABLE_CONVENTIONS if "abstain" in ev else CONVENTIONS
    out = {c: np.full(N_CLASSES, np.nan) for c in convs}
    sup = np.bincount(y, minlength=N_CLASSES)
    for k in range(N_CLASSES):
        m = y == k
        if not m.any():
            continue
        sv = ev["served"][m]
        out["R"][k] = ev["cov_fin"][m].mean()
        out["I"][k] = ev["cov_I"][m].mean()
        out["S"][k] = ev["cov_fin"][m][sv].mean() if sv.any() else np.nan
        if "A" in out:
            keep = ~ev["abstain"][m]
            out["A"][k] = (ev["cov_fin"][m][keep].mean() if keep.any()
                           else np.nan)
    return out, sup


# ------------------------------------------------------------------ bootstrap

def bootstrap_conventions(cal_s, cal_y, test_s, test_y, alpha, n_boot, rng,
                          measure=nonconformity, abstain=None):
    """
    cp_shift.bootstrap_ci(mode="both"), extended to all three conventions.

    The random-number sequence is IDENTICAL to cp_shift.bootstrap_ci: per
    replicate, one rng.integers(0, n_k, n_k) per class with an attainable
    order statistic (in class order), then one rng.integers(0, n, n) for the
    test set. With the same generator the per-class intervals and the (S)
    marginal interval therefore reproduce cp_shift's to the last digit, which
    main() checks. Unservable classes stay unservable in every replicate
    because n_k is held fixed, exactly as in cp_shift, so the abstention mask
    of (A), which depends only on U and the test scores, is fixed too.
    """
    nc = nc_matrix(test_s, measure)
    n = len(test_y)
    test_nc = nc[np.arange(n), test_y]

    cal_nc, jstar = [], np.zeros(N_CLASSES, dtype=int)
    for k in range(N_CLASSES):
        m = cal_y == k
        s = np.sort(measure(cal_s[m], k)) if m.any() else np.empty(0)
        cal_nc.append(s)
        j = int(np.ceil((len(s) + 1) * (1 - alpha)))
        jstar[k] = j if (len(s) and j <= len(s)) else -1
    U = jstar < 0
    nU = int(U.sum())

    convs = CONVENTIONS if abstain is None else TABLE_CONVENTIONS
    draws = np.full((n_boot, N_CLASSES), np.nan)
    marg = {c: np.full(n_boot, np.nan) for c in convs}
    size = {c: np.full(n_boot, np.nan) for c in convs}
    for b in range(n_boot):
        q = np.full(N_CLASSES, np.nan)
        for k in range(N_CLASSES):
            if jstar[k] < 0:
                continue
            nk = len(cal_nc[k])
            samp = cal_nc[k][rng.integers(0, nk, nk)]
            q[k] = np.partition(samp, jstar[k] - 1)[jstar[k] - 1]
        take = rng.integers(0, n, n)

        yy, tnc = test_y[take], test_nc[take]
        qy = q[yy]
        with np.errstate(invalid="ignore"):
            hit = tnc <= qy
        valid = ~np.isnan(qy)
        sup = np.bincount(yy, minlength=N_CLASSES)
        hits = np.bincount(yy, weights=hit, minlength=N_CLASSES)
        with np.errstate(invalid="ignore", divide="ignore"):
            cond = np.where(sup > 0, hits / np.maximum(sup, 1), np.nan)
        cond[np.isnan(q)] = np.nan
        draws[b] = cond
        marg["S"][b] = hit[valid].mean() if valid.any() else np.nan
        marg["R"][b] = hit.mean()
        marg["I"][b] = (hit | ~valid).mean()

        with np.errstate(invalid="ignore"):
            sz = (nc <= q[None, :]).sum(axis=1)   # (R)/(S) set size, all pts
        szt, vt = sz[take], valid
        size["R"][b] = szt.mean()
        size["S"][b] = szt[vt].mean() if vt.any() else np.nan
        size["I"][b] = szt.mean() + nU
        if abstain is not None:
            keep = ~abstain[take]
            marg["A"][b] = hit[keep].mean() if keep.any() else np.nan
            size["A"][b] = szt[keep].mean() if keep.any() else np.nan

    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        # classes with no attainable threshold are NaN in every replicate
        warnings.filterwarnings("ignore", "All-NaN slice")
        lo = np.nanpercentile(draws, 2.5, axis=0)
        hi = np.nanpercentile(draws, 97.5, axis=0)
    mci = {c: tuple(np.nanpercentile(marg[c], [2.5, 97.5])) for c in convs}
    sci = {c: tuple(np.nanpercentile(size[c], [2.5, 97.5])) for c in convs}
    return lo, hi, mci, sci


def bootstrap_rng(seed, key):
    """The generator cp_shift.main() hands to bootstrap_ci for this config."""
    return np.random.default_rng(
        seed + int.from_bytes(key.encode(), "little") % 10_000)


# ---------------------------------------------------------------- main sweep

def worst_class(cond, n_cal, n_test, min_cal, min_test, exclude):
    ok = (~np.isnan(cond) & (n_cal >= min_cal) & (n_test >= min_test)
          & ~np.isin(np.array(CLASSES_22), exclude))
    if not ok.any():
        return None
    k = int(np.flatnonzero(ok)[np.argmin(cond[ok])])
    return k, int(ok.sum())


def run_table(args, splits):
    """The three conventions on the Table-1 splits, for every alpha."""
    long_rows, pc_rows, u_rows = [], [], []
    alphas = [float(a) for a in args.alphas.split(",")]
    for alpha in alphas:
        for key, label in CONFIGS:
            t0 = time.time()
            cal, test = splits[key]
            cal_s, cal_y = arrays(cal)
            test_s, test_y = arrays(test)
            q, n_cal = mondrian_quantiles(cal_s, cal_y, N_CLASSES, alpha)
            cond, marg_S, sup, n_uns, marg_R = coverage(test_s, test_y, q,
                                                        N_CLASSES)
            nc = nc_matrix(test_s)
            Q = np.broadcast_to(q, nc.shape)
            U = np.isnan(q)
            # deployment-visible: the pipeline knows U from calibration
            # alone, and sees the classifier's top label, not the truth.
            top = np.argmax(test_s, axis=1)
            top_in_U = U[top]
            ev = conv_eval(Q, nc, test_y, abstain=top_in_U)
            sm = summarise_conv(ev, test_y, n_cal)
            pcov, sup2 = per_class(ev, test_y)

            # --- consistency with cp_shift, to the last digit
            checks = {
                "S marginal == cp_shift marginal":
                    np.isclose(sm["S"]["marginal"], marg_S, rtol=0, atol=1e-12),
                "R marginal == cp_shift marginal_all":
                    np.isclose(sm["R"]["marginal"], marg_R, rtol=0, atol=1e-12),
                "R set size == cp_shift avg_set_size":
                    np.isclose(sm["R"]["set_mean_all"],
                               avg_set_size(test_s, q), rtol=0, atol=1e-12),
                "unservable count == cp_shift":
                    int((~ev["served"]).sum()) == n_uns,
                "per-class S == cp_shift conditional":
                    np.allclose(pcov["S"], cond, equal_nan=True, atol=1e-12),
                "servable classes identical under S/R/I":
                    (np.allclose(pcov["S"][~U], pcov["R"][~U], equal_nan=True)
                     and np.allclose(pcov["S"][~U], pcov["I"][~U],
                                     equal_nan=True)),
            }
            bad = [k for k, v in checks.items() if not v]
            if bad:
                sys.exit(f"{key} alpha {alpha}: consistency check failed: "
                         f"{bad}. Stopping.")

            lo = hi = None
            mci = {c: (np.nan, np.nan) for c in TABLE_CONVENTIONS}
            sci = dict(mci)
            if args.bootstrap:
                lo, hi, mci, sci = bootstrap_conventions(
                    cal_s, cal_y, test_s, test_y, alpha, args.bootstrap,
                    bootstrap_rng(args.seed, key), abstain=top_in_U)
            uns = ~ev["served"]

            wc = worst_class(pcov["S"], n_cal, sup, args.worst_min_cal,
                             args.worst_min_test, args.worst_exclude)
            if wc is not None:
                for c in CONVENTIONS:   # identical by the check above (not A)
                    if not np.isclose(pcov[c][wc[0]], pcov["S"][wc[0]]):
                        sys.exit("worst class differs across conventions")
            k80 = IDX["1080Lines"]
            ulist = ";".join(f"{CLASSES_22[k]}(cal {n_cal[k]}, test {sup[k]})"
                             for k in np.flatnonzero(U))
            ulist_t = ";".join(f"{CLASSES_22[k]}(cal {n_cal[k]}, test {sup[k]})"
                               for k in np.flatnonzero(U & (sup > 0)))
            for c in TABLE_CONVENTIONS:
                r = {"config": key, "label": label, "alpha": alpha,
                     "convention": c, "convention_name": CONV_NAME[c],
                     "n_cal": len(cal_y), "n_test": len(test_y),
                     "n_unservable": int(uns.sum()),
                     "unservable_frac": float(uns.mean()),
                     "n_unservable_classes": int(U.sum()),
                     "unservable_classes_with_test": int((U & (sup > 0)).sum()),
                     "unservable_classes": ulist,
                     "unservable_classes_with_test_list": ulist_t}
                r.update(sm[c])
                r["marginal_ci_lo"], r["marginal_ci_hi"] = mci[c]
                r["set_mean_native_ci_lo"], r["set_mean_native_ci_hi"] = sci[c]
                if wc is not None:
                    k = wc[0]
                    ci_ok = lo is not None and c != "A"
                    r.update({"worst_class": CLASSES_22[k],
                              "worst_cov": pcov[c][k],
                              "worst_ci_lo": lo[k] if ci_ok else np.nan,
                              "worst_ci_hi": hi[k] if ci_ok else np.nan,
                              "worst_n_cal": int(n_cal[k]),
                              "worst_n_test": int(sup[k]),
                              "worst_n_eligible": wc[1]})
                # What a truly-unservable point actually receives under the
                # (R)/(S) sets: an empty set (an honest non-answer) or a
                # non-empty set that cannot contain its class (a silent miss).
                r.update({"unservable_empty_set_frac":
                              (float((ev["size_R"][uns] == 0).mean())
                               if uns.any() else np.nan),
                          "unservable_mean_set_R":
                              (float(ev["size_R"][uns].mean())
                               if uns.any() else np.nan),
                          "uncertified_labels_per_set_I":
                              sm["I"]["set_mean_all"] - sm["R"]["set_mean_all"]})
                r.update({"cov_1080Lines": pcov[c][k80],
                          "n_cal_1080Lines": int(n_cal[k80]),
                          "n_test_1080Lines": int(sup[k80]),
                          "frac_top_label_in_U": float(top_in_U.mean()),
                          "frac_unservable_with_top_in_U":
                              (float(top_in_U[uns].mean()) if uns.any()
                               else np.nan),
                          "seed": args.seed, "bootstrap": args.bootstrap,
                          "bootstrap_mode": "both"})
                long_rows.append(r)
            for k in range(N_CLASSES):
                lo_k = lo[k] if lo is not None else np.nan
                hi_k = hi[k] if hi is not None else np.nan
                if U[k] and sup[k] > 0 and lo is not None:
                    # n_k is held fixed in the bootstrap, so k has no finite
                    # threshold in ANY replicate: its targets are covered in
                    # every replicate under (I) and missed in every one under
                    # (R). The interval is degenerate, not missing.
                    ci_I, ci_R = (1.0, 1.0), (0.0, 0.0)
                else:
                    ci_I = ci_R = (lo_k, hi_k)
                pc_rows.append({
                    "config": key, "alpha": alpha, "class": CLASSES_22[k],
                    "n_cal": int(n_cal[k]), "n_test": int(sup[k]),
                    "unservable": bool(U[k]), "quantile": q[k],
                    "cov_S": pcov["S"][k], "cov_R": pcov["R"][k],
                    "cov_I": pcov["I"][k], "cov_A": pcov["A"][k],
                    "ci_lo": lo_k, "ci_hi": hi_k,
                    "ci_lo_I": ci_I[0], "ci_hi_I": ci_I[1],
                    "ci_lo_R": ci_R[0], "ci_hi_R": ci_R[1]})
                if U[k]:
                    mk = test_y == k
                    u_rows.append({
                        "config": key, "alpha": alpha, "class": CLASSES_22[k],
                        "n_cal": int(n_cal[k]), "n_test": int(sup[k]),
                        "test_frac": float(mk.mean()),
                        "frac_of_class_with_top_label_k":
                            float((top[mk] == k).mean()) if mk.any() else np.nan,
                        "n_test_top_label_k": int((top == k).sum()),
                        "frac_of_class_top_label_in_U":
                            float(top_in_U[mk].mean()) if mk.any() else np.nan,
                        "frac_of_class_empty_certified_set":
                            (float((ev["size_R"][mk] == 0).mean())
                             if mk.any() else np.nan),
                        "mean_certified_set_of_class":
                            (float(ev["size_R"][mk].mean()) if mk.any()
                             else np.nan)})
            print(f"  alpha {alpha:<5} {key:<22} S {sm['S']['marginal']:.4f}  "
                  f"R {sm['R']['marginal']:.4f}  I {sm['I']['marginal']:.4f}  "
                  f"unserv {uns.mean():.4f}  |U| {int(U.sum())}  "
                  f"size R {sm['R']['set_mean_all']:.3f} "
                  f"I {sm['I']['set_mean_all']:.3f}  "
                  f"A {sm['A']['marginal']:.4f} (abstain "
                  f"{sm['A']['abstain_frac']:.4f})  "
                  f"({time.time() - t0:.1f}s)")
    return (pd.DataFrame(long_rows), pd.DataFrame(pc_rows),
            pd.DataFrame(u_rows))


def check_against_paper(args, long, pc):
    """
    Stop unless alpha = 0.1 reproduces <check_dir>/*_<check_tag>.csv exactly.

    On the uncleaned sample the default target is results/*_agree_ci.csv
    (paper Table 1). On any other --data there is no default: pass --check-dir
    (and --check-tag) pointing at cp_shift.py --truth agree output for the
    same --data, seed and bootstrap count.
    """
    if args.check_dir is None:
        print("\n(no --check-dir for this --data; cp_shift reproduction check "
              "skipped)")
        return
    tag = args.check_tag
    summ_path = os.path.join(args.check_dir, f"summary_{tag}.csv")
    if not os.path.exists(summ_path):
        print(f"(no {summ_path}; reproduction check skipped)")
        return
    summ = pd.read_csv(summ_path).set_index("config")
    a = long[(long.alpha == 0.1) & (long.convention == "S")].set_index("config")
    ar = long[(long.alpha == 0.1) & (long.convention == "R")].set_index("config")
    print("\nReproduction check against "
          f"{summ_path} and {args.check_dir}/<config>_{tag}.csv:")
    for key, _ in CONFIGS:
        s = summ.loc[key]
        ok = {
            "n_cal": int(s.n_cal) == int(a.loc[key, "n_cal"]),
            "n_test": int(s.n_test) == int(a.loc[key, "n_test"]),
            "marginal": np.isclose(s.marginal, a.loc[key, "marginal"],
                                   rtol=0, atol=1e-12),
            "unservable_n": int(s.unservable_n) == int(a.loc[key,
                                                            "n_unservable"]),
            "avg_set_size": np.isclose(s.avg_set_size,
                                       ar.loc[key, "set_mean_all"],
                                       rtol=0, atol=1e-12),
        }
        if args.bootstrap == int(s.bootstrap):
            ok["marginal_ci"] = (np.isclose(s.marginal_ci_lo,
                                            a.loc[key, "marginal_ci_lo"],
                                            rtol=0, atol=1e-12)
                                 and np.isclose(s.marginal_ci_hi,
                                                a.loc[key, "marginal_ci_hi"],
                                                rtol=0, atol=1e-12))
            per = pd.read_csv(os.path.join(args.check_dir,
                                           f"{key}_{tag}.csv"))
            mine = pc[(pc.config == key) & (pc.alpha == 0.1)].reset_index()
            ok["per-class cov+CI"] = (
                np.allclose(per.coverage, mine.cov_S, equal_nan=True, atol=1e-12)
                and np.allclose(per.ci_lo, mine.ci_lo, equal_nan=True,
                                atol=1e-12)
                and np.allclose(per.ci_hi, mine.ci_hi, equal_nan=True,
                                atol=1e-12))
        else:
            print(f"  (--bootstrap {args.bootstrap} != {int(s.bootstrap)}: "
                  "CI reproduction not checked)")
        bad = [k for k, v in ok.items() if not v]
        print(f"  {key:<22} " + ("MATCH " + ", ".join(ok) if not bad
                                 else f"MISMATCH {bad}"))
        if bad:
            sys.exit("Reproduction of paper Table 1 failed. Stopping.")


def candidate_table1(long, alpha=0.1):
    """Wide candidate replacement for paper Table 1."""
    d = long[long.alpha == alpha]
    rows = []
    for key, label in CONFIGS:
        g = d[d.config == key].set_index("convention")
        s, r, i, a = g.loc["S"], g.loc["R"], g.loc["I"], g.loc["A"]
        rows.append({
            "shift": label, "config": key, "n_cal": int(s.n_cal),
            "n_test": int(s.n_test),
            "marg_served": s.marginal, "marg_served_lo": s.marginal_ci_lo,
            "marg_served_hi": s.marginal_ci_hi,
            "marg_refuse": r.marginal, "marg_refuse_lo": r.marginal_ci_lo,
            "marg_refuse_hi": r.marginal_ci_hi,
            "marg_inf": i.marginal, "marg_inf_lo": i.marginal_ci_lo,
            "marg_inf_hi": i.marginal_ci_hi,
            "unservable_frac": s.unservable_frac,
            "n_unservable_classes": int(s.n_unservable_classes),
            "marg_abstain": a.marginal, "abstain_frac": a.abstain_frac,
            "set_mean_refuse": r.set_mean_all,
            "set_mean_inf": i.set_mean_all,
            "set_median_refuse": r.set_median_all,
            "set_median_inf": i.set_median_all,
            "empty_frac_refuse": r.empty_frac_all,
            "worst_class": s.worst_class, "worst_cov": s.worst_cov,
            "worst_ci_lo": s.worst_ci_lo, "worst_ci_hi": s.worst_ci_hi,
            "worst_n_cal": s.worst_n_cal, "worst_n_test": s.worst_n_test,
            "worst_n_eligible": s.worst_n_eligible,
            "alpha": alpha,
            # added with the clean-sample outputs; columns above unchanged
            "n_unservable_points": int(s.n_unservable),
            "unservable_classes_with_test": s.unservable_classes_with_test_list,
            "unservable_classes_all": s.unservable_classes,
            "set_certified": r.set_mean_all,
            "set_certified_lo": r.set_mean_native_ci_lo,
            "set_certified_hi": r.set_mean_native_ci_hi,
            "set_uncertified": int(s.n_unservable_classes),
            "set_inf_lo": i.set_mean_native_ci_lo,
            "set_inf_hi": i.set_mean_native_ci_hi,
            "marg_abstain_lo": a.marginal_ci_lo,
            "marg_abstain_hi": a.marginal_ci_hi,
            "worst_cov_inf": i.worst_cov, "worst_cov_refuse": r.worst_cov,
            "worst_cov_abstain": a.worst_cov})
    return pd.DataFrame(rows)


# ------------------------------------------------------ clean-sample outputs

def fmt_ci(v, lo, hi, d=3):
    if pd.isna(v):
        return "—"
    if pd.isna(lo) or pd.isna(hi):
        return f"{v:.{d}f}"
    return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def write_table1_md(t1, null_sum, path, data_name, n_boot, seed):
    """Markdown Table 1: (I) primary, (R) alongside, (S) for reference."""
    alpha = float(t1.alpha.iloc[0])
    ns = None
    if null_sum is not None and len(null_sum):
        m = null_sum[(null_sum.null == "pooled_control")
                     & np.isclose(null_sum.alpha, alpha)]
        ns = m.iloc[0] if len(m) else None
    L = [f"Table 1 (alpha = {alpha}), {data_name}, agreement subset, seed "
         f"{seed}, {n_boot} calibration+test bootstrap replicates.", "",
         "| Shift | Marginal (I) [95% CI] | Marginal (R) [95% CI] | (S) ref. "
         "| No finite threshold (frac. of targets; classes) | Mean set (I) = "
         "certified + uncertified | Abstain (A): rate / cov. | Worst class "
         "| Cov. [95% CI] | n_cal | n_test | m |",
         "|---|---|---|---|---|---|---|---|---|---:|---:|---:|"]
    for _, r in t1.iterrows():
        ucls = (r.unservable_classes_with_test or "none")
        if isinstance(ucls, float):
            ucls = "none"
        ucls = ucls.replace(";", "; ")
        L.append(
            f"| {r['shift']} | {fmt_ci(r.marg_inf, r.marg_inf_lo, r.marg_inf_hi)}"
            f" | {fmt_ci(r.marg_refuse, r.marg_refuse_lo, r.marg_refuse_hi)}"
            f" | {r.marg_served:.3f} | {100 * r.unservable_frac:.2f}%; {ucls}"
            f" | {r.set_mean_inf:.2f} = {r.set_certified:.2f} + "
            f"{int(r.set_uncertified)}"
            f" | {100 * r.abstain_frac:.2f}% / {r.marg_abstain:.3f}"
            f" | {r.worst_class} | "
            f"{fmt_ci(r.worst_cov, r.worst_ci_lo, r.worst_ci_hi)}"
            f" | {int(r.worst_n_cal):,} | {int(r.worst_n_test):,}"
            f" | {int(r.worst_n_eligible)} |")
    L += ["",
          "(I): a class with no attainable threshold gets an infinite one, so "
          "it is in every set and its targets are covered (primary). (R): the "
          "same targets counted as misses. (S): served-only, for reference "
          "only, never used for comparisons. Certified = labels with a finite "
          "threshold; uncertified = labels included only through an infinite "
          "threshold (|U|, the same for every test point). (A): abstain when "
          "the classifier's top label has no threshold; coverage over the "
          "points not abstained on. Worst class: lowest coverage among "
          "classes with >= 500 calibration and >= 500 test points, Koi_Fish "
          "excluded; m = number of eligible classes. Its coverage is the same "
          "under (I), (R) and (S) because every eligible class has a finite "
          "threshold."]
    if ns is not None:
        L += ["",
              f"Exchangeable null ({int(ns.n_seeds)} pooled random splits, "
              "same eligibility rule): worst eligible class mean "
              f"{ns.worst_mean:.3f} (sd {ns.worst_sd:.3f}, range "
              f"{ns.worst_min:.3f}-{ns.worst_max:.3f}); below "
              f"{ns.below_threshold:.2f} in {100 * ns.frac_below:.0f}% of "
              f"splits; m = {int(ns.m_min)}-{int(ns.m_max)}."]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"Wrote {path}")


def perclass_fig1(pc, min_test=30, args=None):
    """Per-class coverage + CI for classes with >= min_test test points."""
    d = pc[pc.n_test >= min_test].copy()
    axes = [k for k, _ in CONFIGS if k != "control_natural"]
    rows = []
    for alpha, g in d.groupby("alpha"):
        on_axes = g[g.config.isin(axes)].groupby("class").config.nunique()
        all4 = set(on_axes[on_axes == len(axes)].index)
        rows.append(g.assign(in_all_four_axes=g["class"].isin(all4)))
    d = pd.concat(rows)
    excl = args.worst_exclude if args is not None else ["Koi_Fish"]
    mc = args.worst_min_cal if args is not None else 500
    mt = args.worst_min_test if args is not None else 500
    d["eligible_worst_rule"] = ((d.n_cal >= mc) & (d.n_test >= mt)
                                & ~d["class"].isin(excl) & ~d.unservable)
    d["certified"] = ~d.unservable
    d["ci_hi_below_nominal"] = d.ci_hi_I < 1 - d.alpha
    d["ci_lo_above_nominal"] = d.ci_lo_I > 1 - d.alpha
    d["axis_label"] = d.config.map(dict(CONFIGS))
    keep = ["config", "axis_label", "alpha", "class", "n_cal", "n_test",
            "certified", "quantile", "cov_I", "ci_lo_I", "ci_hi_I", "cov_R",
            "ci_lo_R", "ci_hi_R", "cov_S", "ci_lo", "ci_hi",
            "eligible_worst_rule", "in_all_four_axes", "ci_hi_below_nominal",
            "ci_lo_above_nominal"]
    return d[keep].rename(columns={"ci_lo": "ci_lo_S", "ci_hi": "ci_hi_S"})


def named_classes(pc, long, args):
    """The classes always reported, with rank among eligible classes."""
    rows = []
    for key, classes in NAMED_CLASSES.items():
        for alpha in sorted(pc.alpha.unique()):
            g = pc[(pc.config == key) & (pc.alpha == alpha)]
            elig = g[(g.n_cal >= args.worst_min_cal)
                     & (g.n_test >= args.worst_min_test)
                     & ~g["class"].isin(args.worst_exclude) & ~g.unservable]
            order = elig.sort_values("cov_I")["class"].tolist()
            hw = long[(long.config == key) & (long.alpha == alpha)
                      & (long.convention == "I")].worst_class.iloc[0]
            for c in classes:
                r = g[g["class"] == c].iloc[0]
                rows.append({"config": key, "axis_label": dict(CONFIGS)[key],
                             "alpha": alpha, "class": c,
                             "n_cal": int(r.n_cal), "n_test": int(r.n_test),
                             "certified": not bool(r.unservable),
                             "cov_I": r.cov_I, "ci_lo": r.ci_lo_I,
                             "ci_hi": r.ci_hi_I, "cov_R": r.cov_R,
                             "dev_from_nominal": r.cov_I - (1 - alpha),
                             "eligible_worst_rule": c in order,
                             "rank_among_eligible": (order.index(c) + 1
                                                     if c in order else np.nan),
                             "n_eligible": len(order),
                             "headline_worst_class": hw,
                             "is_headline_worst": c == hw})
    return pd.DataFrame(rows)


def emergence(long, pc, us):
    """Class emergence (1080Lines) on every config and alpha."""
    rows = []
    for (key, alpha), g in long[long.convention == "I"].groupby(
            ["config", "alpha"], sort=False):
        r = g.iloc[0]
        p = pc[(pc.config == key) & (pc.alpha == alpha)
               & (pc["class"] == EMERGING)].iloc[0]
        u = (us[(us.config == key) & (us.alpha == alpha)
                & (us["class"] == EMERGING)] if len(us) else us)
        cert = long[(long.config == key) & (long.alpha == alpha)
                    & (long.convention == "R")].iloc[0]
        rows.append({
            "config": key, "axis_label": r.label, "alpha": alpha,
            "n_cal_total": int(r.n_cal), "n_test_total": int(r.n_test),
            "n_cal_1080Lines": int(p.n_cal), "n_test_1080Lines": int(p.n_test),
            "test_frac_1080Lines": p.n_test / r.n_test,
            "certified_1080Lines": not bool(p.unservable),
            "cov_1080Lines_I": p.cov_I, "cov_1080Lines_R": p.cov_R,
            "cov_1080Lines_ci_lo_I": p.ci_lo_I,
            "cov_1080Lines_ci_hi_I": p.ci_hi_I,
            "unservable_frac_all_classes": r.unservable_frac,
            "n_uncertified_labels": int(r.n_unservable_classes),
            "uncertified_classes": r.unservable_classes,
            "set_certified_mean": cert.set_mean_all,
            "set_inf_mean": r.set_mean_all,
            "set_certified_median": cert.set_median_all,
            "set_inf_median": r.set_median_all,
            "uncertified_labels_from_1080Lines": int(bool(p.unservable)),
            "uncertified_labels_from_others":
                int(r.n_unservable_classes) - int(bool(p.unservable)),
            "frac_1080Lines_targets_top_label_1080Lines":
                (u.frac_of_class_with_top_label_k.iloc[0] if len(u)
                 else np.nan),
            "frac_1080Lines_targets_empty_certified_set":
                (u.frac_of_class_empty_certified_set.iloc[0] if len(u)
                 else np.nan),
            "abstain_frac_A": long[(long.config == key) & (long.alpha == alpha)
                                   & (long.convention == "A")
                                   ].abstain_frac.iloc[0]})
    return pd.DataFrame(rows)


def _worst_eligible(cond, n_cal, sup, args):
    ok = (~np.isnan(cond) & (n_cal >= args.worst_min_cal)
          & (sup >= args.worst_min_test)
          & ~np.isin(np.array(CLASSES_22), args.worst_exclude))
    return ok


def _null_row(cal_s, cal_y, test_s, test_y, alpha, args, rng=None,
              n_boot=0):
    """Worst eligible class (and friends) for one calibration/test split."""
    q, n_cal = mondrian_quantiles(cal_s, cal_y, N_CLASSES, alpha)
    cond, marg_S, sup, n_uns, marg_R = coverage(test_s, test_y, q, N_CLASSES)
    ok = _worst_eligible(cond, n_cal, sup, args)
    U = np.isnan(q)
    uns = U[test_y]
    r = {"alpha": alpha, "n_cal": len(cal_y), "n_test": len(test_y),
         "m_eligible": int(ok.sum()), "marg_S": marg_S, "marg_R": marg_R,
         "marg_I": float(marg_R + uns.mean()),
         "unservable_frac": float(uns.mean()),
         "n_uncertified_labels": int(U.sum())}
    if not ok.any():
        return r, None
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(cond[idx], kind="stable")]
    k = int(order[0])
    r.update({"worst_class": CLASSES_22[k], "worst_cov": float(cond[k]),
              "worst_n_cal": int(n_cal[k]), "worst_n_test": int(sup[k]),
              "second_class": CLASSES_22[order[1]] if len(order) > 1 else "",
              "second_cov": float(cond[order[1]]) if len(order) > 1
              else np.nan,
              "n_eligible_below_nominal_point":
                  int((cond[ok] < 1 - alpha).sum()),
              "n_eligible_5pp_below": int((cond[ok] < 1 - alpha - 0.05).sum())})
    if n_boot:
        lo, hi, mci, _ = bootstrap_conventions(cal_s, cal_y, test_s, test_y,
                                               alpha, n_boot, rng)
        r.update({"worst_ci_lo": float(lo[k]), "worst_ci_hi": float(hi[k]),
                  "worst_ci_excludes_nominal": bool(hi[k] < 1 - alpha),
                  "n_eligible_ci_below_nominal":
                      int((hi[ok] < 1 - alpha).sum()),
                  "n_eligible_ci_above_nominal":
                      int((lo[ok] > 1 - alpha).sum()),
                  "marg_I_ci_lo": mci["I"][0], "marg_I_ci_hi": mci["I"][1]})
    return r, (lo, hi) if n_boot else None


def exchangeable_null(args, df, alphas):
    """
    Pooled random-split control re-drawn with seeds 0..N-1 (the split of
    cp_shift.main: df.sample(frac=1, random_state=s), first cal_frac to
    calibration). At the alphas in --null-boot-alphas each split also gets the
    calibration+test bootstrap with the generator cp_shift would use for that
    seed, so seed == --seed reproduces the main table's control row exactly
    (checked by the caller).
    """
    boot_alphas = [float(a) for a in args.null_boot_alphas.split(",")
                   if a.strip()]
    rows = []
    for alpha in alphas:
        t0 = time.time()
        nb = args.bootstrap if any(np.isclose(alpha, b)
                                   for b in boot_alphas) else 0
        for s in range(args.null_seeds):
            sh = df.sample(frac=1.0, random_state=s)
            cut = int(args.cal_frac * len(sh))
            cal_s, cal_y = arrays(sh.iloc[:cut])
            test_s, test_y = arrays(sh.iloc[cut:])
            r, _ = _null_row(cal_s, cal_y, test_s, test_y, alpha, args,
                             bootstrap_rng(s, "control_natural"), nb)
            r.update({"null": "pooled_control", "config": "control_natural",
                      "seed": s, "bootstrap": nb})
            rows.append(r)
        print(f"  null pooled_control alpha {alpha}: {args.null_seeds} seeds, "
              f"bootstrap {nb} ({time.time() - t0:.0f}s)")
    return pd.DataFrame(rows)


def axis_matched_null(args, splits, alphas):
    """
    Supplementary null: each axis's own calibration and test rows pooled and
    re-split at random into sets of the shift's sizes (rng = default_rng(seed));
    class counts are not held fixed. The two sets are exchangeable by
    construction, so this gives the distribution of the worst eligible class
    under no shift.
    """
    rows = []
    for key, _ in CONFIGS:
        if key == "control_natural":
            continue
        cal, test = splits[key]
        pool = pd.concat([cal, test])
        ps, py = arrays(pool)
        n_cal = len(cal)
        t0 = time.time()
        for alpha in alphas:
            for s in range(args.axis_null_seeds):
                perm = np.random.default_rng(s).permutation(len(pool))
                ci, ti = perm[:n_cal], perm[n_cal:]
                r, _ = _null_row(ps[ci], py[ci], ps[ti], py[ti], alpha, args)
                r.update({"null": f"axis_matched:{key}", "config": key,
                          "seed": s, "bootstrap": 0})
                rows.append(r)
        print(f"  null axis_matched {key}: {args.axis_null_seeds} seeds x "
              f"{len(alphas)} alphas ({time.time() - t0:.0f}s)")
    return pd.DataFrame(rows)


def summarise_null(nd):
    rows = []
    for (null, alpha), g in nd.groupby(["null", "alpha"], sort=False):
        w = g.worst_cov.dropna()
        thr = round(1 - alpha - 0.01, 4)
        r = {"null": null, "alpha": alpha, "n_seeds": len(g),
             "worst_mean": w.mean(), "worst_sd": w.std(ddof=1),
             "worst_min": w.min(), "worst_max": w.max(),
             "worst_median": w.median(),
             "worst_p025": w.quantile(0.025), "worst_p975": w.quantile(0.975),
             "below_threshold": thr, "frac_below": float((w < thr).mean()),
             "frac_below_nominal": float((w < 1 - alpha).mean()),
             "m_min": int(g.m_eligible.min()), "m_max": int(g.m_eligible.max()),
             "m_mode": int(g.m_eligible.mode().iloc[0]),
             "n_distinct_worst_classes": int(g.worst_class.nunique()),
             "worst_class_counts": ";".join(
                 f"{c}:{n}" for c, n in g.worst_class.value_counts().items()),
             "marg_I_mean": g.marg_I.mean(), "marg_I_sd": g.marg_I.std(ddof=1),
             "mean_n_eligible_below_nominal_point":
                 g.n_eligible_below_nominal_point.mean()}
        if "worst_ci_hi" in g and g.worst_ci_hi.notna().any():
            gb = g[g.worst_ci_hi.notna()]
            r.update({
                "n_seeds_bootstrapped": len(gb),
                "frac_worst_ci_excludes_nominal":
                    float(gb.worst_ci_excludes_nominal.astype(bool).mean()),
                "mean_n_eligible_ci_below_nominal":
                    gb.n_eligible_ci_below_nominal.mean(),
                "max_n_eligible_ci_below_nominal":
                    int(gb.n_eligible_ci_below_nominal.max()),
                "frac_seeds_any_eligible_ci_below_nominal":
                    float((gb.n_eligible_ci_below_nominal > 0).mean()),
                "mean_n_eligible_ci_above_nominal":
                    gb.n_eligible_ci_above_nominal.mean()})
        rows.append(r)
    return pd.DataFrame(rows)


def null_vs_axes(long, fig1, nd, ns):
    """Each axis's worst class against the pooled and axis-matched nulls."""
    rows = []
    for key, label in CONFIGS:
        for alpha in sorted(long.alpha.unique()):
            r = long[(long.config == key) & (long.alpha == alpha)
                     & (long.convention == "I")].iloc[0]
            el = fig1[(fig1.config == key) & (fig1.alpha == alpha)
                      & fig1.eligible_worst_rule]
            out = {"config": key, "axis_label": label, "alpha": alpha,
                   "worst_class": r.worst_class, "worst_cov": r.worst_cov,
                   "worst_ci_lo": r.worst_ci_lo, "worst_ci_hi": r.worst_ci_hi,
                   "m_eligible": int(r.worst_n_eligible),
                   "n_eligible_ci_below_nominal":
                       int(el.ci_hi_below_nominal.sum()),
                   "eligible_ci_below_nominal": ";".join(
                       el[el.ci_hi_below_nominal]["class"])}
            for null in ("pooled_control", f"axis_matched:{key}"):
                tag = "pooled" if null == "pooled_control" else "matched"
                s = ns[(ns.null == null) & np.isclose(ns.alpha, alpha)]
                g = nd[(nd.null == null) & np.isclose(nd.alpha, alpha)]
                if not len(s):
                    continue
                s = s.iloc[0]
                out.update({
                    f"{tag}_null_n_seeds": int(s.n_seeds),
                    f"{tag}_null_worst_mean": s.worst_mean,
                    f"{tag}_null_worst_sd": s.worst_sd,
                    f"{tag}_null_worst_min": s.worst_min,
                    f"{tag}_gap_to_null_mean": r.worst_cov - s.worst_mean,
                    f"{tag}_n_null_le_axis":
                        int((g.worst_cov <= r.worst_cov).sum()),
                    # (1 + #{null <= observed}) / (1 + N): permutation p-value
                    f"{tag}_perm_p": ((1 + int((g.worst_cov
                                                <= r.worst_cov).sum()))
                                      / (1 + len(g)))})
            rows.append(out)
    return pd.DataFrame(rows)


def compare_first_round(long, pc, args, pre):
    """Every Table-1 quantity on this --data against the --compare-tag run."""
    if args.first_round_tag == args.tag:
        print("(--compare-tag equals --tag; comparison skipped)")
        return None
    old_p = os.path.join(args.first_round_dir, f"rev_{args.first_round_tag}_"
                                               "conventions.csv")
    oldpc_p = os.path.join(args.first_round_dir, f"rev_{args.first_round_tag}_"
                                                 "perclass.csv")
    if not (os.path.exists(old_p) and os.path.exists(oldpc_p)):
        print(f"(no {old_p}; comparison with earlier outputs skipped)")
        return None
    old, oldpc = pd.read_csv(old_p), pd.read_csv(oldpc_p)
    qty = ["n_cal", "n_test", "marginal", "marginal_ci_lo", "marginal_ci_hi",
           "unservable_frac", "n_unservable_classes", "set_mean_all",
           "set_median_all", "set_mean_native_ci_lo", "set_mean_native_ci_hi",
           "empty_frac_all", "worst_class", "worst_cov", "worst_ci_lo",
           "worst_ci_hi", "worst_n_cal", "worst_n_test", "worst_n_eligible",
           "cov_1080Lines", "n_cal_1080Lines", "n_test_1080Lines",
           "abstain_frac", "unservable_classes"]
    rows = []
    for _, n in long.iterrows():
        o = old[(old.config == n.config) & np.isclose(old.alpha, n.alpha)
                & (old.convention == n.convention)]
        if not len(o):
            continue
        o = o.iloc[0]
        for c in qty:
            if c not in o or c not in n:
                continue
            a, b = o[c], n[c]
            num = isinstance(a, (int, float, np.number)) and isinstance(
                b, (int, float, np.number))
            rows.append({"config": n.config, "alpha": n.alpha,
                         "convention": n.convention, "class": "",
                         "quantity": c, "first_round": a, "clean": b,
                         "diff": (b - a) if num else np.nan,
                         "changed": (not np.isclose(a, b, atol=5e-4,
                                                    equal_nan=True)
                                     if num else str(a) != str(b))})
    for key, classes in NAMED_CLASSES.items():
        for c in classes + ["1080Lines"]:
            for alpha in sorted(pc.alpha.unique()):
                n = pc[(pc.config == key) & (pc.alpha == alpha)
                       & (pc["class"] == c)].iloc[0]
                o = oldpc[(oldpc.config == key) & np.isclose(oldpc.alpha, alpha)
                          & (oldpc["class"] == c)]
                if not len(o):
                    continue
                o = o.iloc[0]
                for qn, qo in (("n_cal", "n_cal"), ("n_test", "n_test"),
                               ("cov_I", "cov_I"), ("cov_R", "cov_R"),
                               ("ci_lo", "ci_lo"), ("ci_hi", "ci_hi")):
                    a, b = o[qo], n[qn]
                    rows.append({"config": key, "alpha": alpha,
                                 "convention": "I" if qn != "cov_R" else "R",
                                 "class": c, "quantity": qn,
                                 "first_round": a, "clean": b, "diff": b - a,
                                 "changed": not np.isclose(a, b, atol=5e-4,
                                                           equal_nan=True)})
    out = pd.DataFrame(rows)
    out.to_csv(pre + "vs_first_round.csv", index=False)
    print(f"Wrote {pre}vs_first_round.csv ({int(out.changed.sum())} of "
          f"{len(out)} quantities differ by more than 5e-4)")
    return out


# ------------------------------------------------------------------- audit: A
# weighted_cp.py baselines. weighted_cp.py builds its OWN sample (plurality
# labels, mv5/mf0.8, no DS agreement filter; weighted_cp.py:426-430) and its
# oracle split (weighted_cp.py:530-533); both are copied here.

def load_plurality(data, min_votes, min_frac):
    """weighted_cp.py:426-430, verbatim in effect."""
    df = pd.read_pickle(data)
    n0 = len(df)
    df = df[df.vol_label.notna() & df.vol_label.isin(CLASSES_22)]
    print(f"plurality sample: {len(df):,} of {n0:,} rows have a scoreable "
          "vol_label")
    n1 = len(df)
    df = df[(df.vol_votes >= min_votes) & (df.vol_frac >= min_frac)].copy()
    print(f"  dropped {n1 - len(df):,} rows below mv{min_votes}/mf{min_frac}; "
          f"{len(df):,} remain")
    df["truth"] = df.vol_label
    return df


def unweighted_eval(cal_s, cal_y, test_s, test_y, alpha):
    q, n_cal = mondrian_quantiles(cal_s, cal_y, N_CLASSES, alpha)
    nc = nc_matrix(test_s)
    ev = conv_eval(np.broadcast_to(q, nc.shape), nc, test_y)
    sm = summarise_conv(ev, test_y, n_cal)
    _, marg_S, _, n_uns, marg_R = coverage(test_s, test_y, q, N_CLASSES)
    assert np.isclose(sm["S"]["marginal"], marg_S, atol=1e-12)
    assert np.isclose(sm["R"]["marginal"], marg_R, atol=1e-12)
    U = np.isnan(q)
    return sm, ev, q, n_cal, U


def audit_weighted_baselines(args, plur):
    rows = []
    frontier = [0.02, 0.03, 0.04, 0.05, 0.064, 0.08, 0.087, 0.1, 0.13, 0.16,
                0.2]
    # Fine grid for matching the weighted estimator's realised marginal under
    # EACH convention without interpolating.
    fine = sorted(set(np.round(np.arange(0.020, 0.2505, 0.001), 3).tolist())
                  - set(frontier))
    for src_name, tgt_name in (("H1", "L1"), ("L1", "H1")):
        src = plur[plur.ifo == src_name]
        tgt = plur[plur.ifo == tgt_name]
        src_s, src_y = arrays(src)
        tgt_s, tgt_y = arrays(tgt)
        rng = np.random.default_rng(args.seed)           # weighted_cp.py:530
        perm = rng.permutation(len(tgt))
        half = len(tgt) // 2
        ci, ti = perm[:half], perm[half:]
        print(f"\n{src_name}->{tgt_name}: source {len(src):,}, target "
              f"{len(tgt):,}; oracle cal {len(ci):,} / test {len(ti):,}")
        for alpha in frontier + fine:
            for method, (cs, cy, ts, ty) in (
                    ("unweighted", (src_s, src_y, tgt_s, tgt_y)),
                    ("oracle_target", (tgt_s[ci], tgt_y[ci], tgt_s[ti],
                                       tgt_y[ti]))):
                if method == "unweighted" and alpha not in (0.1, 0.087, 0.064):
                    continue
                grid = "fine" if alpha in fine else "frontier"
                sm, ev, q, n_cal, U = unweighted_eval(cs, cy, ts, ty, alpha)
                for c in CONVENTIONS:
                    r = {"source": src_name, "target": tgt_name,
                         "method": method, "alpha": alpha, "grid": grid,
                         "convention": c,
                         "n_cal": len(cy), "n_test": len(ty),
                         "unservable_frac": float((~ev["served"]).mean()),
                         "n_unservable_classes": int(U.sum()),
                         "unservable_classes": ";".join(
                             f"{CLASSES_22[k]}({n_cal[k]})"
                             for k in np.flatnonzero(U))}
                    r.update(sm[c])
                    rows.append(r)
    out = pd.DataFrame(rows)

    # Reproduce what is on disk before reporting anything new.
    def find(method, src, alpha, conv):
        m = out[(out.method == method) & (out.source == src)
                & np.isclose(out.alpha, alpha) & (out.convention == conv)]
        return m.iloc[0]
    checks = []
    p = os.path.join(args.results, "weighted_cp_cvfix_scores_gbm.csv")
    if os.path.exists(p):
        w = pd.read_csv(p).set_index("method")
        for meth in ("unweighted", "oracle_target"):
            checks.append((p, meth, "marginal", w.loc[meth, "marginal"],
                           find(meth, "H1", 0.1, "S").marginal))
            checks.append((p, meth, "marginal_all", w.loc[meth, "marginal_all"],
                           find(meth, "H1", 0.1, "R").marginal))
            checks.append((p, meth, "avg_set_size", w.loc[meth, "avg_set_size"],
                           find(meth, "H1", 0.1, "R").set_mean_all))
    p = os.path.join(args.results, "weighted_cp_eff_match_sg.csv")
    if os.path.exists(p):
        w = pd.read_csv(p).set_index("method")
        checks.append((p, "oracle_target", "marginal",
                       w.loc["oracle_target", "marginal"],
                       find("oracle_target", "H1", 0.087, "S").marginal))
        checks.append((p, "oracle_target", "avg_set_size",
                       w.loc["oracle_target", "avg_set_size"],
                       find("oracle_target", "H1", 0.087, "R").set_mean_all))
    p = os.path.join(args.results, "weighted_cp_cvfix_both_gbm_reverse.csv")
    if os.path.exists(p):
        w = pd.read_csv(p).set_index("method")
        for meth in ("unweighted", "oracle_target"):
            checks.append((p, meth, "marginal", w.loc[meth, "marginal"],
                           find(meth, "L1", 0.1, "S").marginal))
            checks.append((p, meth, "marginal_all", w.loc[meth, "marginal_all"],
                           find(meth, "L1", 0.1, "R").marginal))
            checks.append((p, meth, "avg_set_size", w.loc[meth, "avg_set_size"],
                           find(meth, "L1", 0.1, "R").set_mean_all))
    p = os.path.join(args.results, "oracle_frontier.csv")
    if os.path.exists(p):
        fr = pd.read_csv(p)
        for _, f in fr.iterrows():
            checks.append((p, f"oracle a={f.alpha}", "marginal", f.marginal,
                           find("oracle_target", "H1", f.alpha, "S").marginal))
            checks.append((p, f"oracle a={f.alpha}", "avg_set_size",
                           f.avg_set_size,
                           find("oracle_target", "H1", f.alpha,
                                "R").set_mean_all))
    print("\nReproduction of weighted_cp.py baselines on disk:")
    for path, meth, col, disk, mine in checks:
        ok = np.isclose(disk, mine, rtol=0, atol=1e-9)
        print(f"  {'MATCH' if ok else 'MISMATCH':8s} {os.path.basename(path)} "
              f"{meth} {col}: disk {disk:.6f} here {mine:.6f}")
        if not ok:
            sys.exit("weighted_cp baseline reproduction failed. Stopping.")
    return out


# ------------------------------------------------------------------- audit: B
# weighted_cp.py's label-free weighted estimator. The domain weights are
# recomputed with weighted_cp's own functions; only the read-out of the
# per-point thresholds differs, so the three conventions can be applied.

def weighted_Q(cal_s, cal_y, cal_w, test_s, test_w, alpha):
    """
    Per-point weighted Mondrian thresholds, (n_test, 22), NaN where the
    weighted quantile is unattainable. Same arithmetic as
    weighted_cp.weighted_mondrian_coverage (weighted_cp.py:266-276), which
    writes +inf where this writes NaN. Also returns the mask of classes with
    no calibration point (weighted_cp.py:264, 299).
    """
    Q = np.full((len(test_w), N_CLASSES), np.nan)
    nocal = np.zeros(N_CLASSES, dtype=bool)
    for k in range(N_CLASSES):
        cm = cal_y == k
        if cm.sum() == 0:
            nocal[k] = True
            continue
        s = nonconformity(cal_s[cm], k)
        w = cal_w[cm]
        order = np.argsort(s)
        s, w = s[order], w[order]
        cw = np.cumsum(w)
        need = (1 - alpha) * (cw[-1] + test_w)
        j = np.searchsorted(cw, need, side="left")
        finite = j < len(s)
        Q[finite, k] = s[j[finite]]
    return Q, nocal


def audit_weighted(args, plur):
    try:
        import weighted_cp as W
    except Exception as e:  # pragma: no cover - concurrent edits elsewhere
        print(f"weighted_cp import failed ({e}); weighted audit skipped")
        return pd.DataFrame(), pd.DataFrame()
    configs = [("scores", "gbm", "H1", "L1", "weighted_cp_cvfix_scores_gbm.csv"),
               ("both", "gbm", "H1", "L1", "weighted_cp_cvfix_both_gbm.csv"),
               ("both", "gbm", "L1", "H1",
                "weighted_cp_cvfix_both_gbm_reverse.csv")]
    rows, pcs = [], []
    alpha = 0.1
    for feats, clf, sname, tname, disk in configs:
        t0 = time.time()
        src, tgt = plur[plur.ifo == sname], plur[plur.ifo == tname]
        src_s, src_y = arrays(src)
        tgt_s, tgt_y = arrays(tgt)
        print(f"\nweighted audit: {feats}/{clf} {sname}->{tname}")
        Xs, Xt, _ = W.build_design(src, tgt, feats, list(W.PHYS))
        w_s, w_t, acc = W.domain_weights(Xs, Xt, args.seed, clf, shuffle=True)
        Q, nocal = weighted_Q(src_s, src_y, w_s, tgt_s, w_t, alpha)
        nc = nc_matrix(tgt_s)
        ev = conv_eval(Q, nc, tgt_y, nocal=nocal)
        sm = summarise_conv(ev, tgt_y, None)
        # weighted_cp.py's own read-out, for the reproduction check
        cond_w, marg_w, sup_w, serv_w = W.weighted_mondrian_coverage(
            src_s, src_y, w_s, tgt_s, tgt_y, w_t, alpha, nonconformity)
        size_w = W.weighted_avg_set_size(src_s, src_y, w_s, tgt_s, w_t, alpha,
                                         nonconformity)
        coded_marg = float(ev["cov_coded"].mean())
        coded_size = float(ev["size_coded"].mean())
        if not (np.isclose(coded_marg, marg_w, atol=1e-12)
                and np.isclose(coded_size, size_w, atol=1e-12)
                and np.array_equal(serv_w, ev["served"])):
            sys.exit("weighted read-out does not reproduce "
                     "weighted_mondrian_coverage. Stopping.")
        p = os.path.join(args.results, disk)
        if os.path.exists(p):
            d = pd.read_csv(p).set_index("method").loc["weighted_labelfree"]
            same = (np.isclose(d.marginal, marg_w, atol=1e-9)
                    and np.isclose(d.avg_set_size, size_w, atol=1e-9))
            print(f"  {'MATCH' if same else 'MISMATCH'} {disk}: marginal "
                  f"disk {d.marginal:.6f} here {marg_w:.6f}; set size disk "
                  f"{d.avg_set_size:.4f} here {size_w:.4f}")
            if not same:
                print("  (weights differ from the run on disk -- reported "
                      "numbers below are for THIS run, not the disk file)")
        # per-class, per convention, with weighted_cp's summary rule
        cal_ess = W.class_ess(src_y, w_s, N_CLASSES)
        pcov, sup = per_class(ev, tgt_y)
        coded = np.array([ev["cov_coded"][tgt_y == k].mean()
                          if (tgt_y == k).any() else np.nan
                          for k in range(N_CLASSES)])
        uns_k = np.array([(~ev["served"][tgt_y == k]).mean()
                          if (tgt_y == k).any() else np.nan
                          for k in range(N_CLASSES)])
        scored = (sup >= 30) & (cal_ess >= 100)
        conv_all = dict(pcov)
        conv_all["coded"] = coded
        for c, cov in conv_all.items():
            ok = scored & ~np.isnan(cov)
            dev = cov - (1 - alpha)
            wk = int(np.flatnonzero(ok)[np.argmin(dev[ok])])
            r = {"features": feats, "clf": clf, "source": sname,
                 "target": tname, "alpha": alpha, "convention": c,
                 "domain_clf_acc": acc,
                 "unservable_frac": float((~ev["served"]).mean()),
                 "classes_without_cal": ";".join(
                     np.array(CLASSES_22)[nocal].tolist()),
                 "worst_class": CLASSES_22[wk],
                 "worst_class_dev": float(dev[wk]),
                 "n_below_5pp": int((dev[ok] < -0.05).sum()),
                 "classes_scored": int(ok.sum())}
            if c == "coded":
                r.update({"marginal": coded_marg, "set_mean_all": coded_size})
            else:
                r.update(sm[c])
            rows.append(r)
        for k in range(N_CLASSES):
            pcs.append({"features": feats, "clf": clf, "source": sname,
                        "target": tname, "class": CLASSES_22[k],
                        "n_cal": int((src_y == k).sum()), "n_test": int(sup[k]),
                        "cal_ess": cal_ess[k], "frac_inf_threshold": uns_k[k],
                        "cov_coded": coded[k], "cov_S": pcov["S"][k],
                        "cov_R": pcov["R"][k], "cov_I": pcov["I"][k],
                        "scored": bool(scored[k])})
        print(f"  coded {coded_marg:.4f} / S {sm['S']['marginal']:.4f} / "
              f"R {sm['R']['marginal']:.4f} / I {sm['I']['marginal']:.4f}; "
              f"inf-threshold frac {(~ev['served']).mean():.4f}; "
              f"set coded {coded_size:.3f} R {sm['R']['set_mean_all']:.3f} "
              f"I {sm['I']['set_mean_all']:.3f}  ({time.time() - t0:.0f}s)")
    return pd.DataFrame(rows), pd.DataFrame(pcs)


def match_efficiency(wt, base):
    """
    Weighted vs oracle set size at matched marginal coverage, per convention.

    For every weighted configuration and convention, the oracle (same
    convention, same source/target) is read at the grid alpha whose realised
    marginal is closest to the weighted one ('closest'), and at the alpha
    with the smallest set size among those whose marginal is at least the
    weighted one ('dominating'). 'paper' is the pairing of the uncleaned-table
    comparison: the weighted estimator as coded against the oracle at alpha 0.087
    under the cp_shift read-out (sets of convention R, served-only marginal).
    """
    rows = []
    for _, w in wt.iterrows():
        conv = w.convention if w.convention != "coded" else "R"
        o = base[(base.method == "oracle_target") & (base.source == w.source)
                 & (base.convention == conv)]
        close = o.iloc[int(np.argmin(np.abs(o.marginal - w.marginal)))]
        dom = o[o.marginal >= w.marginal]
        dom = dom.iloc[int(np.argmin(dom.set_mean_native))] if len(dom) else None
        w_size = w.set_mean_native if w.convention not in ("coded",) \
            else w.set_mean_all
        r = {"features": w.features, "source": w.source, "target": w.target,
             "weighted_convention": w.convention, "oracle_convention": conv,
             "weighted_marginal": w.marginal, "weighted_set": w_size,
             "oracle_alpha_closest": close.alpha,
             "oracle_marginal_closest": close.marginal,
             "oracle_set_closest": close.set_mean_native,
             "ratio_closest": w_size / close.set_mean_native,
             "oracle_n_unservable_classes_closest":
                 int(close.n_unservable_classes)}
        if dom is not None:
            r.update({"oracle_alpha_dominating": dom.alpha,
                      "oracle_marginal_dominating": dom.marginal,
                      "oracle_set_dominating": dom.set_mean_native,
                      "ratio_dominating": w_size / dom.set_mean_native})
        rows.append(r)
        if w.convention == "coded":
            p = o[np.isclose(o.alpha, 0.087)].iloc[0]
            rows.append({"features": w.features, "source": w.source,
                         "target": w.target,
                         "weighted_convention": "coded (paper pairing)",
                         "oracle_convention": "R sets / S marginal",
                         "weighted_marginal": w.marginal,
                         "weighted_set": w.set_mean_all,
                         "oracle_alpha_closest": 0.087,
                         "oracle_marginal_closest": base[
                             (base.method == "oracle_target")
                             & (base.source == w.source)
                             & (base.convention == "S")
                             & np.isclose(base.alpha, 0.087)].marginal.iloc[0],
                         "oracle_set_closest": p.set_mean_all,
                         "ratio_closest": w.set_mean_all / p.set_mean_all,
                         "oracle_n_unservable_classes_closest":
                             int(p.n_unservable_classes)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- audit: C
# transfer_curve.py, agreement subset. The sampling loop is copied from
# transfer_curve.py:126-152 (not imported because
# main() is monolithic). GRID copied from transfer_curve.py:42.

TC_GRID = [0, 25, 50, 100, 200, 400, 800, 1600, 3200, 6400, 12800, 25600,
           51200]
TC_SETTINGS = [  # (disk tag, axis, source, target, alpha) -- run_all.sh:147-161
    ("agree", "ifo", "H1", "L1", 0.1),
    ("agree_a0.05", "ifo", "H1", "L1", 0.05),
    ("agree_a0.2", "ifo", "H1", "L1", 0.2),
    ("agree_reverse", "ifo", "L1", "H1", 0.1),
    ("agree_o3a_o3b", "run", "O3a", "O3b", 0.1),
    ("agree_o1_o2", "run", "O1", "O2", 0.1),
]
TC_ALPHA = {t[0]: t[4] for t in TC_SETTINGS}


def load_agree_tc(data, ds_labels, min_votes, min_frac):
    """transfer_curve.py:89-106 (--truth agree), same steps in the same order."""
    df = pd.read_pickle(data)
    df = df[df.vol_label.notna() & df.vol_label.isin(CLASSES_22)]
    ds = pd.read_pickle(ds_labels)
    n0 = len(df)
    df = df.merge(ds[["gravityspy_id", "ds_label22", "ds_scoreable"]],
                  on="gravityspy_id", how="inner")
    df = df[df.ds_scoreable & (df.vol_label == df.ds_label22)]
    print(f"transfer-curve agreement subset: {len(df):,} of {n0:,} rows")
    df = df[(df.vol_votes >= min_votes) & (df.vol_frac >= min_frac)].copy()
    df["truth"] = df.vol_label
    print(f"  usable rows {len(df):,}")
    return df


def audit_transfer(args, df, seeds=5):
    rows = []
    for tag, axis, sname, tname, alpha in TC_SETTINGS:
        t0 = time.time()
        src, tgt = df[df[axis] == sname], df[df[axis] == tname]
        src_s, src_y = arrays(src)
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(tgt))
            half = len(tgt) // 2
            pool, test = tgt.iloc[perm[:half]], tgt.iloc[perm[half:]]
            pool_s, pool_y = arrays(pool)
            test_s, test_y = arrays(test)
            nc = nc_matrix(test_s)
            for n in TC_GRID:
                if n > len(pool):
                    continue
                take = (rng.choice(len(pool), size=n, replace=False) if n
                        else np.array([], dtype=int))
                for strategy in ("augmented", "target_only"):
                    if strategy == "augmented":
                        cs = np.vstack([src_s, pool_s[take]]) if n else src_s
                        cy = (np.concatenate([src_y, pool_y[take]]) if n
                              else src_y)
                    else:
                        if n == 0:
                            continue
                        cs, cy = pool_s[take], pool_y[take]
                    q, n_cal = mondrian_quantiles(cs, cy, N_CLASSES, alpha)
                    ev = conv_eval(np.broadcast_to(q, nc.shape), nc, test_y)
                    sm = summarise_conv(ev, test_y, n_cal)
                    pcov, sup = per_class(ev, test_y)
                    U = np.isnan(q)
                    for c in CONVENTIONS:
                        dev = pcov[c] - (1 - alpha)
                        ok = ~np.isnan(pcov[c]) & (sup >= 30)
                        if c == "S":
                            ok &= ~U      # transfer_curve.py:51 (cond is NaN)
                        rows.append({
                            "tag": tag, "source": sname, "target": tname,
                            "alpha": alpha, "strategy": strategy,
                            "n_target": n, "seed": seed, "convention": c,
                            "marginal": sm[c]["marginal"],
                            "set_mean_all": sm[c]["set_mean_all"],
                            "set_mean_native": sm[c]["set_mean_native"],
                            "unservable_frac": float((~ev["served"]).mean()),
                            "n_unservable_classes": int(U.sum()),
                            "worst_dev": (float(np.min(dev[ok])) if ok.any()
                                          else np.nan),
                            "n_below_5pp": int((dev[ok] < -0.05).sum())})
        print(f"  transfer {tag}: done ({time.time() - t0:.0f}s)")
    out = pd.DataFrame(rows)

    print("\nReproduction of transfer_curve.py outputs on disk (convention S):")
    for tag, *_ in TC_SETTINGS:
        p = os.path.join(args.results, f"transfer_curve_{tag}.csv")
        if not os.path.exists(p):
            print(f"  (no {p})")
            continue
        disk = pd.read_csv(p)
        mine = out[(out.tag == tag) & (out.convention == "S")]
        m = disk.merge(mine, on=["strategy", "n_target", "seed"],
                       suffixes=("_d", "_m"))
        # cp_shift.avg_set_size returns NaN when NO class has a threshold
        # (cp_shift.py:158-160); the (R)/(S) sets are then all empty, so the
        # value here is 0. Those rows are checked for exactly that.
        allU = m.set_size.isna()
        ok = (len(m) == len(disk)
              and np.allclose(m.marginal_d, m.marginal_m, atol=1e-12,
                              equal_nan=True)
              and np.allclose(m.unservable_frac_d, m.unservable_frac_m,
                              atol=1e-12)
              and np.allclose(m.set_size[~allU], m.set_mean_all[~allU],
                              atol=1e-12)
              and bool((m.set_mean_all[allU] == 0).all())
              and bool((m.n_unservable_classes[allU] == N_CLASSES).all())
              and np.allclose(m.worst_dev_d, m.worst_dev_m, atol=1e-12,
                              equal_nan=True))
        print(f"  {'MATCH' if ok else 'MISMATCH'} {os.path.basename(p)} "
              f"({len(m)} of {len(disk)} rows; {int(allU.sum())} rows with "
              "no class served, where transfer_curve's set_size is NaN)")
        if not ok:
            sys.exit("transfer_curve reproduction failed. Stopping.")
    return out


def transfer_summary(agg):
    """
    The transfer-curve claims, re-read under each convention, from the
    seed-averaged curve (means over 5 seeds, as in the uncleaned-table run):
      best_aug          highest augmented marginal over the grid
      overtake_n        first n at which target_only's marginal exceeds it
      n100_*            target_only at n = 100 vs augmented at n = 25,600
      n_star            first n with target_only marginal >= 1 - alpha AND
                        unservable < 1% (the earlier definition)
    """
    rows = []
    for (tag, conv), g in agg.groupby(["tag", "convention"]):
        alpha = TC_ALPHA[tag]
        aug = g[g.strategy == "augmented"].sort_values("n_target")
        to = g[g.strategy == "target_only"].sort_values("n_target")
        best = aug.loc[aug.marginal.idxmax()]
        over = to[to.marginal > best.marginal]
        star = to[(to.marginal >= 1 - alpha) & (to.unservable < 0.01)]
        a0 = aug[aug.n_target == 0].iloc[0]
        r = {"tag": tag, "alpha": alpha, "convention": conv,
             "aug_n0_marginal": a0.marginal, "aug_n0_set": a0.set_mean,
             "best_aug_marginal": best.marginal,
             "best_aug_n": int(best.n_target),
             "overtake_n": int(over.n_target.iloc[0]) if len(over) else np.nan}
        for n in (100, 1600, 3200):
            t = to[to.n_target == n]
            if len(t):
                r[f"to_n{n}_marginal"] = t.marginal.iloc[0]
                r[f"to_n{n}_set"] = t.set_mean.iloc[0]
                r[f"to_n{n}_unservable"] = t.unservable.iloc[0]
                r[f"to_n{n}_uncert_classes"] = t.n_unserv_classes.iloc[0]
        a256 = aug[aug.n_target == 25600]
        if len(a256):
            r["aug_n25600_marginal"] = a256.marginal.iloc[0]
            r["aug_n25600_set"] = a256.set_mean.iloc[0]
        if len(star):
            st = star.iloc[0]
            r.update({"n_star": int(st.n_target), "n_star_marginal": st.marginal,
                      "n_star_set": st.set_mean,
                      "n_star_worst_dev": st.worst_dev})
        rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- figure

def figure(long, out_base, alpha=0.1, data_name=""):
    """Marginal coverage and mean set size per axis under each convention."""
    d = long[long.alpha == alpha]
    labels = [lab for _, lab in CONFIGS]
    keys = [k for k, _ in CONFIGS]
    col = {"S": "#2a78d6", "R": "#eb6834", "I": "#1baf7a"}
    mk = {"S": "o", "R": "s", "I": "D"}
    off = {"S": 0.2, "R": 0.0, "I": -0.2}     # top-to-bottom = legend order
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6),
                             gridspec_kw={"width_ratios": [1.35, 1.0]})
    y = np.arange(len(keys))[::-1]
    for c in CONVENTIONS:
        g = d[d.convention == c].set_index("config").loc[keys]
        xerr = np.vstack([g.marginal - g.marginal_ci_lo,
                          g.marginal_ci_hi - g.marginal])
        axes[0].errorbar(g.marginal, y + off[c], xerr=xerr, fmt=mk[c], ms=6,
                         color=col[c], ecolor=col[c], elinewidth=1.4,
                         capsize=0, label=CONV_NAME[c])
        sz = g.set_mean_native
        axes[1].scatter(sz, y + off[c], marker=mk[c], s=40, color=col[c],
                        label=CONV_NAME[c], zorder=3)
    axes[0].axvline(1 - alpha, color="#52514e", ls="--", lw=1)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8.5)
    axes[0].set_xlabel("marginal coverage (95% bootstrap interval)", fontsize=9)
    axes[0].grid(axis="x", alpha=0.25)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([])
    axes[1].set_xlabel("mean prediction-set size (labels of 22)", fontsize=9)
    axes[1].grid(axis="x", alpha=0.25)
    for ax in axes:
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=8)
    src = f" ({data_name})" if data_name else ""
    fig.suptitle(f"Unservable-class conventions, agreement subset{src}, "
                 f"$\\alpha$ = {alpha} (dashed: nominal; set size for "
                 "served-only is over served points)", fontsize=9.5)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, fontsize=8,
               frameon=False, bbox_to_anchor=(0.5, 0.95))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_base}.{ext}", dpi=200)
    print(f"Wrote {out_base}.png/.pdf")


def figure_perclass(fig1, out_base, alpha=0.1, data_name="", min_test=30):
    """
    Draft small-multiples Figure 1: per-class coverage under (I) with the
    95% calibration+test bootstrap interval, one panel per configuration
    (control first), classes in one fixed order (pooled-control frequency)
    so rows line up across panels. A class appears in a panel only if it has
    >= min_test test points there. Filled blue: eligible for the worst-class
    rule (>= 500 cal and >= 500 test, not Koi_Fish); hollow blue: certified
    but not eligible (below that support, or Koi_Fish, which is excluded by
    rule whatever its support); orange: the headline worst class; gray
    triangle at 1.0: uncertified (no finite threshold, covered only through
    (I)).
    """
    d = fig1[np.isclose(fig1.alpha, alpha)]
    ink, ink2, grid = "#0b0b0b", "#52514e", "#d9d8d4"
    blue, orange, gray = "#2a78d6", "#eb6834", "#8a8985"
    ctrl = d[d.config == "control_natural"].set_index("class").n_test
    present = d["class"].unique().tolist()
    order = sorted(present, key=lambda c: -ctrl.get(c, 0))
    ypos = {c: i for i, c in enumerate(order[::-1])}
    keys = [k for k, _ in CONFIGS]
    worst = {}
    for k in keys:
        g = d[(d.config == k) & d.eligible_worst_rule]
        if len(g):
            worst[k] = g.loc[g.cov_I.idxmin(), "class"]
    lo_all = d[d.certified].ci_lo_I.min()
    xmin = max(0.0, np.floor(lo_all * 10) / 10)
    fig, axes = plt.subplots(1, len(keys), figsize=(10.0, 4.6), sharey=True)
    for ax, (k, lab) in zip(axes, CONFIGS):
        g = d[d.config == k]
        for _, r in g.iterrows():
            y = ypos[r["class"]]
            if not r.certified:
                ax.plot(1.0, y, marker="^", ms=5, color=gray, ls="none",
                        zorder=3)
                continue
            is_w = worst.get(k) == r["class"]
            c = orange if is_w else blue
            filled = bool(r.eligible_worst_rule)
            ax.plot([r.ci_lo_I, r.ci_hi_I], [y, y], color=c, lw=1.4,
                    solid_capstyle="round", zorder=2)
            ax.plot(r.cov_I, y, marker="o", ms=4.5, ls="none", zorder=3,
                    color=c, markerfacecolor=c if filled else "white",
                    markeredgewidth=1.2)
            if is_w:
                ax.annotate(f"{r.cov_I:.3f}", (r.ci_lo_I, y), xytext=(-3, 0),
                            textcoords="offset points", ha="right",
                            va="center", fontsize=7, color=ink)
        ax.axvline(1 - alpha, color=ink2, ls="--", lw=0.9, zorder=1)
        ax.set_xlim(xmin, 1.02)
        ax.set_title(lab.replace("pooled random split (exchangeable control)",
                                 "pooled random split\n(exchangeable control)"),
                     fontsize=8.5, color=ink)
        ax.grid(axis="x", color=grid, lw=0.6)
        ax.tick_params(labelsize=7, colors=ink2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(grid)
    axes[0].set_yticks(list(ypos.values()))
    axes[0].set_yticklabels(list(ypos.keys()), fontsize=7.5, color=ink)
    axes[len(keys) // 2].set_xlabel(
        f"per-class coverage, convention (I), 95% bootstrap interval "
        f"(dashed: nominal {1 - alpha:.2f})", fontsize=8.5, color=ink)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=blue, marker="o", ms=4.5, lw=1.4,
                label=">= 500 cal and test points (worst-class rule)"),
         Line2D([], [], color=blue, marker="o", ms=4.5, lw=1.4,
                markerfacecolor="white",
                label="certified, not eligible (< 500 cal or test, or Koi_Fish)"),
         Line2D([], [], color=orange, marker="o", ms=4.5, lw=1.4,
                label="headline worst class"),
         Line2D([], [], color=gray, marker="^", ms=5, ls="none",
                label="uncertified (no finite threshold)")]
    fig.legend(handles=h, loc="upper center", ncol=4, fontsize=7.5,
               frameon=False, bbox_to_anchor=(0.5, 0.995))
    src = f"{data_name}, " if data_name else ""
    fig.text(0.5, 0.925, f"{src}agreement subset, alpha = {alpha}; classes "
             f"with >= {min_test} test points in that panel", ha="center",
             fontsize=7.5, color=ink2)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_base}.{ext}", dpi=200)
    plt.close(fig)
    print(f"Wrote {out_base}.png/.pdf")


# ----------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/analysis.pkl")
    ap.add_argument("--ds-labels", default="data/ds_labels.pkl")
    ap.add_argument("--results", default="results")
    ap.add_argument("--figs", default="figs_rev")
    ap.add_argument("--alphas", default="0.05,0.1,0.2")
    ap.add_argument("--min-votes", type=int, default=5)
    ap.add_argument("--min-frac", type=float, default=0.8)
    ap.add_argument("--cal-frac", type=float, default=0.5)
    ap.add_argument("--bootstrap", type=int, default=500,
                    help="calibration+test bootstrap replicates (cp_shift "
                         "mode 'both'); 500 reproduces paper Table 1's CIs")
    ap.add_argument("--worst-min-cal", type=int, default=500)
    ap.add_argument("--worst-min-test", type=int, default=500)
    ap.add_argument("--worst-exclude", default="Koi_Fish",
                    help="comma-separated classes excluded from the "
                         "worst-class rule")
    ap.add_argument("--skip-audit", action="store_true",
                    help="skip the weighted_cp / transfer_curve re-evaluation")
    ap.add_argument("--skip-weighted", action="store_true",
                    help="skip only the weighted estimator (domain-classifier "
                         "fits), keeping the cheap baselines")
    ap.add_argument("--figure-only", action="store_true",
                    help="redraw figs_rev/<tag>_conventions from "
                         "results/rev_<tag>_conventions.csv and stop")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="E1")
    ap.add_argument("--expect-rows", type=int, default=None,
                    help="expected agreement-subset size; default from "
                         "KNOWN_COUNTS for the --data basename (166,768 for "
                         "analysis.pkl, 150,661 for analysis_clean.pkl); 0 "
                         "disables the check")
    ap.add_argument("--check-dir", default=None,
                    help="directory holding cp_shift.py --truth agree output "
                         "(summary_<check-tag>.csv, <config>_<check-tag>.csv) "
                         "to reproduce at alpha 0.1; default 'results' on the "
                         "uncleaned sample, none otherwise")
    ap.add_argument("--check-tag", default=PAPER_TAG)
    ap.add_argument("--null-seeds", type=int, default=40,
                    help="pooled random splits for the exchangeable null of "
                         "the worst class (0 skips both nulls)")
    ap.add_argument("--null-boot-alphas", default="0.1",
                    help="alphas at which each null split also gets the "
                         "--bootstrap interval")
    ap.add_argument("--axis-null-seeds", type=int, default=200,
                    help="random re-splits per axis for the supplementary "
                         "axis-matched null (0 skips it)")
    ap.add_argument("--compare-tag", "--first-round-tag",
                    dest="first_round_tag", metavar="TAG", default="E1",
                    help="tag of the earlier outputs to compare against")
    ap.add_argument("--compare-dir", "--first-round-dir",
                    dest="first_round_dir", metavar="DIR", default="results")
    args = ap.parse_args()
    args.worst_exclude = [c.strip() for c in args.worst_exclude.split(",")
                          if c.strip()]
    submitted = (os.path.basename(args.data) == SUBMITTED_DATA)
    if args.check_dir is None and submitted:
        args.check_dir = args.results
    if not submitted and not args.skip_audit:
        print(f"--data {args.data} is not the uncleaned sample: the audits "
              "reproduce files computed on it, so they are skipped")
        args.skip_audit = True
    print(f"seed {args.seed}  alphas {args.alphas}  bootstrap "
          f"{args.bootstrap} (mode both)  worst-class rule: >= "
          f"{args.worst_min_cal} cal, >= {args.worst_min_test} test, "
          f"excluding {args.worst_exclude}")

    os.makedirs(args.results, exist_ok=True)
    os.makedirs(args.figs, exist_ok=True)
    pre = os.path.join(args.results, f"rev_{args.tag}_")
    if args.figure_only:
        figure(pd.read_csv(pre + "conventions.csv"),
               os.path.join(args.figs, f"{args.tag}_conventions"),
               data_name=os.path.basename(args.data))
        if os.path.exists(pre + "perclass_fig1.csv"):
            figure_perclass(pd.read_csv(pre + "perclass_fig1.csv"),
                            os.path.join(args.figs, f"{args.tag}_fig1_perclass"),
                            data_name=os.path.basename(args.data))
        return

    df = load_agree(args.data, args.ds_labels, args.min_votes, args.min_frac)
    check_counts(df, args)
    splits = build_splits(df, args.seed, args.cal_frac)

    print("\n=== Table-1 splits under the three conventions ===")
    long, pc, us = run_table(args, splits)
    check_against_paper(args, long, pc)
    long.to_csv(pre + "conventions.csv", index=False)
    pc.to_csv(pre + "perclass.csv", index=False)
    us.to_csv(pre + "unservable_classes.csv", index=False)
    t1 = candidate_table1(long)
    t1.to_csv(pre + "table1.csv", index=False)
    print(f"Wrote {pre}conventions.csv, perclass.csv, unservable_classes.csv, "
          "table1.csv")
    data_name = os.path.basename(args.data)
    figure(long, os.path.join(args.figs, f"{args.tag}_conventions"),
           data_name=data_name)

    fig1 = perclass_fig1(pc, 30, args)
    fig1.to_csv(pre + "perclass_fig1.csv", index=False)
    figure_perclass(fig1, os.path.join(args.figs, f"{args.tag}_fig1_perclass"),
                    data_name=data_name)
    nm = named_classes(pc, long, args)
    nm.to_csv(pre + "named_classes.csv", index=False)
    em = emergence(long, pc, us)
    em.to_csv(pre + "emergence.csv", index=False)
    print(f"Wrote {pre}perclass_fig1.csv ({len(fig1)} rows), "
          f"named_classes.csv, emergence.csv")
    print("\nNamed classes:")
    print(nm.round(4).to_string(index=False))
    print("\nClass emergence (1080Lines):")
    print(em.drop(columns=["uncertified_classes"]).round(4)
          .to_string(index=False))

    alphas = [float(a) for a in args.alphas.split(",")]
    ns = None
    if args.null_seeds:
        print("\n=== Exchangeable null for the worst class ===")
        nd = exchangeable_null(args, df, alphas)
        # seed == --seed is the main table's control split: must reproduce it
        for alpha in alphas:
            a = nd[(nd.seed == args.seed) & np.isclose(nd.alpha, alpha)]
            b = long[(long.config == "control_natural")
                     & np.isclose(long.alpha, alpha)
                     & (long.convention == "I")]
            if not (len(a) and len(b)):
                continue
            a, b = a.iloc[0], b.iloc[0]
            ok = (a.worst_class == b.worst_class
                  and np.isclose(a.worst_cov, b.worst_cov, atol=1e-12)
                  and int(a.m_eligible) == int(b.worst_n_eligible)
                  and np.isclose(a.marg_I, b.marginal, atol=1e-12))
            if a.bootstrap == args.bootstrap and args.bootstrap:
                ok = ok and (np.isclose(a.worst_ci_lo, b.worst_ci_lo,
                                        atol=1e-12)
                             and np.isclose(a.worst_ci_hi, b.worst_ci_hi,
                                            atol=1e-12))
            print(f"  null seed {args.seed} alpha {alpha} vs main control row: "
                  f"{'MATCH' if ok else 'MISMATCH'}")
            if not ok:
                sys.exit("Null seed does not reproduce the control row. "
                         "Stopping.")
        if args.axis_null_seeds:
            nd = pd.concat([nd, axis_matched_null(args, splits, alphas)],
                           ignore_index=True)
        ns = summarise_null(nd)
        nd[nd.null == "pooled_control"].to_csv(pre + "null_control.csv",
                                               index=False)
        if args.axis_null_seeds:
            nd[nd.null != "pooled_control"].to_csv(
                pre + "null_axis_matched.csv", index=False)
        ns.to_csv(pre + "null_summary.csv", index=False)
        nva = null_vs_axes(long, fig1, nd, ns)
        nva.to_csv(pre + "null_vs_axes.csv", index=False)
        print(f"Wrote {pre}null_control.csv, null_axis_matched.csv, "
              "null_summary.csv, null_vs_axes.csv")
        print(ns.drop(columns=["worst_class_counts"]).round(4)
              .to_string(index=False))
        print(nva.round(4).to_string(index=False))
    write_table1_md(t1, ns, pre + "table1.md", data_name, args.bootstrap,
                    args.seed)
    compare_first_round(long, pc, args, pre)

    show = ["config", "alpha", "convention", "marginal", "marginal_ci_lo",
            "marginal_ci_hi", "unservable_frac", "n_unservable_classes",
            "set_mean_all", "set_median_all", "set_mean_served",
            "empty_frac_all", "worst_class", "worst_cov", "cov_1080Lines"]
    print("\n" + long[show].round(4).to_string(index=False))
    print("\nCandidate Table 1:")
    print(t1.drop(columns=["config"]).round(4).to_string(index=False))
    del df, splits

    if args.skip_audit:
        return
    print("\n=== Audit A: weighted_cp.py baselines under the conventions ===")
    plur = load_plurality(args.data, args.min_votes, args.min_frac)
    plur_counts = plur[plur.ifo == "H1"].truth.value_counts().to_dict()
    base = audit_weighted_baselines(args, plur)
    base.to_csv(pre + "audit_weighted_baselines.csv", index=False)
    fr = base[(base.method == "oracle_target") & (base.grid == "frontier")
              & (base.source == "H1")]
    print("\nOracle frontier H1->L1 (weighted_cp.py alphas) per convention:")
    print(fr.pivot_table(index="alpha", columns="convention",
                         values=["marginal", "set_mean_native"]).round(4)
          .to_string())
    print(base[["source", "method", "alpha", "convention", "marginal",
                "set_mean_all", "unservable_frac", "n_unservable_classes",
                "unservable_classes"]].round(4).to_string(index=False))
    if not args.skip_weighted:
        print("\n=== Audit B: weighted_cp.py label-free estimator ===")
        wt, wpc = audit_weighted(args, plur)
        if len(wt):
            wt.to_csv(pre + "audit_weighted.csv", index=False)
            wpc.to_csv(pre + "audit_weighted_perclass.csv", index=False)
            print(wt[["features", "source", "convention", "marginal",
                      "set_mean_all", "unservable_frac", "worst_class",
                      "worst_class_dev", "n_below_5pp",
                      "classes_scored"]].round(4).to_string(index=False))
            eff = match_efficiency(wt, base)
            eff.to_csv(pre + "audit_efficiency.csv", index=False)
            print("\nWeighted vs oracle at matched coverage, per convention:")
            print(eff.round(4).to_string(index=False))
    # The uncleaned-table frontier comparison, checked for
    # every H1->L1 configuration already on disk. Their as-coded numbers
    # are convention (I) exactly when every class has a source calibration
    # point (weighted_cp.py:264-265 is then never taken); checked here.
    h1_nocal = [c for c in CLASSES_22 if not (plur_counts.get(c, 0) > 0)]
    if h1_nocal:
        print(f"H1 source lacks classes {h1_nocal}: disk configs are not pure "
              "(I); frontier comparison skipped")
    else:
        rows = []
        for f in ("scores", "physical", "both"):
            for clf in ("logistic", "gbm"):
                p = os.path.join(args.results, f"weighted_cp_cvfix_{f}_{clf}.csv")
                if not os.path.exists(p):
                    continue
                w = pd.read_csv(p).set_index("method").loc["weighted_labelfree"]
                for conv in ("I", "R"):
                    o = base[(base.method == "oracle_target")
                             & (base.source == "H1") & (base.convention == conv)]
                    k = int(np.argmin(np.abs(o.marginal - w.marginal)))
                    rows.append({"config": f"{f}/{clf}", "file": p,
                                 "weighted_marginal_coded": w.marginal,
                                 "weighted_set_coded": w.avg_set_size,
                                 "weighted_unservable_frac": w.unservable_frac,
                                 "oracle_convention": conv,
                                 "oracle_alpha": o.alpha.iloc[k],
                                 "oracle_marginal": o.marginal.iloc[k],
                                 "oracle_set": o.set_mean_native.iloc[k],
                                 "weighted_above_frontier":
                                     bool(w.avg_set_size
                                          > o.set_mean_native.iloc[k])})
        fr_cmp = pd.DataFrame(rows)
        fr_cmp.to_csv(pre + "audit_frontier_configs.csv", index=False)
        print("\nEvery weighted configuration on disk vs the oracle frontier "
              "(closest grid alpha):")
        print(fr_cmp.drop(columns="file").round(4).to_string(index=False))
    del plur

    print("\n=== Audit C: transfer_curve.py under the conventions ===")
    tdf = load_agree_tc(args.data, args.ds_labels, args.min_votes,
                        args.min_frac)
    tc = audit_transfer(args, tdf)
    tc.to_csv(pre + "audit_transfer.csv", index=False)
    agg = tc.groupby(["tag", "strategy", "n_target", "convention"]).agg(
        marginal=("marginal", "mean"), marginal_sd=("marginal", "std"),
        set_mean=("set_mean_all", "mean"),
        unservable=("unservable_frac", "mean"),
        n_unserv_classes=("n_unservable_classes", "mean"),
        worst_dev=("worst_dev", "mean"),
        n_below_5pp=("n_below_5pp", "mean")).reset_index()
    agg.to_csv(pre + "audit_transfer_agg.csv", index=False)
    ts = transfer_summary(agg)
    ts.to_csv(pre + "audit_transfer_summary.csv", index=False)
    print(f"Wrote {pre}audit_transfer.csv, audit_transfer_agg.csv, "
          "audit_transfer_summary.csv")
    print(ts.round(4).to_string(index=False))
    sel = agg[(agg.tag == "agree") & agg.n_target.isin(
        [0, 25, 100, 200, 400, 1600, 3200, 25600])]
    print(sel.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
