"""
Adaptive conformal inference (ACI) as an online baseline for Mondrian CP
under detector and observing-run shift.

Why this exists
---------------
Adaptive conformal inference (Gibbs & Candes, NeurIPS 2021) is the natural
comparison for run-to-run drift. ACI does not try to fix
the calibration set. It streams the target data, observes after each
prediction whether the true label was in the set, and moves the working
miscoverage level

    alpha_{t+1} = alpha_t + gamma * (alpha - err_t),   err_t = 1{y_t not in C_t}

so that, for ANY sequence of data, the long-run miss rate satisfies

    | (1/T) sum_t err_t - alpha | <= (max(alpha_1, 1 - alpha_1) + gamma) / (gamma T).

That guarantee is long-run and needs the true label of every point it is
averaged over, so ACI consumes one target label per prediction. This script
measures what it buys, and at what label cost, against the static strategies
of the paper (source calibration, Table 1; target-only calibration, Sec. 5).

Variants
--------
  marginal   one class-agnostic alpha_t and one threshold from the pooled
             true-label nonconformity scores (ACI as in the paper).
  classcond  label-conditional ACI: one alpha_t^k per class, updated only
             when a point whose TRUE class is k arrives, with per-class
             (Mondrian) thresholds. The ACI bound then holds per class, with
             T replaced by T_k, the number of class-k points with feedback.

Calibration scores
------------------
  source         the source-domain calibration set, fixed (as deployed).
  source+window  the source set plus the most recent --window revealed target
                 labels (a FIFO window of target points).
  window         the window alone, no source (an extra variant, outside the
                 task brief: online target-only calibration plus ACI).

Thresholds
----------
At level a and n calibration scores the threshold is the
ceil((n+1)(1-a))-th smallest score -- the same order statistic cp_shift.py
uses, so at a = alpha, static source calibration and t = 1 of classcond ACI
give identical thresholds. Edge cases follow the ACI paper and are counted:

  a <= 0                      threshold +inf: the set is full (code FULL)
  a >= 1                      threshold -inf: the set is empty (code EMPTY)
  0 < a < 1, ceil(...) > n    no finite order statistic exists; threshold +inf
                              (code UNATTAINABLE). This includes classes with
                              n_k = 0.

ACI cannot use cp_shift's "unservable" (NaN) convention: its update needs an
err_t at every step, and the ACI analysis requires a full set at a <= 0. So
every ACI prediction set here is on convention (I) (an infinite threshold
includes the class in every set), which is also the paper's primary
convention for the static methods. Every method, static or ACI, is reported
the same way:

  marginal_inclusive   (I): coverage of the prediction sets as issued.
  marginal_R           (R): a point counts as a miss when its true class had
                       no finite threshold at prediction time. For a static
                       method this is refusal-as-miss (cp_shift
                       `marginal_all`); for ACI it also counts the a <= 0
                       steps, so it is a strict accounting, not a different
                       ACI run (an ACI run under refusal would never recover:
                       each refusal lowers alpha_k further).
  frac_true_class_inf  fraction of evaluated points whose true class had no
                       finite threshold (static: the unservable fraction).
  mean_set_size        (I) set size = mean_set_size_certified (classes in the
                       set through a finite threshold) + mean_set_size_
                       uncertified (classes in it only through +inf).
  marginal_served      (S) served-only marginal (Table 1), static methods
                       only, for reference; never used for comparisons.

Feedback
--------
Target points are streamed in event_time order (ties broken by gravityspy_id)
and the true label of each is revealed after its prediction (full feedback).
With --budgets, a second set of runs reveals labels only at B uniformly random
stream positions (sparse feedback, labels consumed = B; all calibration
modes; the window then holds revealed labels only), so ACI can be compared
with target-only calibration at an equal label budget. A shuffled-order
control (source calibration) reruns ACI on a random permutation of the
stream: the long-run guarantee is order-free, so any difference in local
(block) coverage measures drift WITHIN the target that ordered ACI tracks.
Coverage is always evaluated on every stream point.

Static comparators: source Mondrian (Table 1), a single-threshold
(non-Mondrian) source split CP, and, for each label budget n:

  static_target_first{n}       target-only Mondrian on the FIRST n stream
                               points (time-ordered), evaluated on t >= n.
  static_causalsource{n}       source Mondrian on the source rows with
                               event_time <= that of target point n (the
                               source labels that exist when the n-th target
                               label does), evaluated on t >= n. On the
                               temporal axes the whole source run precedes the
                               target run, so this equals the full source (the
                               script checks and prints it); on H1->L1 it is
                               a strict subset of H1.
  static_causalpooled{n}       causal source plus the first n target labels,
                               evaluated on t >= n (supplementary).
  static_source_evalafter{n}   full-span source (Table 1), evaluated on t >= n
                               (reference only: on H1->L1 it uses H1 labels
                               from after the points it predicts).
  static_target_random{n}      target-only Mondrian on n RANDOM stream points
                               (--seed), evaluated on the later points t >= n
                               that were not drawn (non-causal; analogous to,
                               not identical with, transfer_curve.py).

Exchangeable null (--null-seeds, default 50): the same random-n target-only
calibration repeated with default_rng(10000 + s), s = 0..null_seeds-1, gives
the distribution of the worst class (and of every per-class coverage) when the
n labels are exchangeable with the points they are evaluated on. It is the
finite-sample and multiplicity baseline for every worst-class figure that
rests on n target labels (first-n, causal source, random-n, sparse ACI). A
null at n = T/2, evaluated on the undrawn half, is the within-target
exchangeable reference for large-calibration figures.

Within-run drift: static source coverage over blocks of --block stream
points, restarted at every observing-run boundary, next to the same block
statistics after the covered/missed indicators are permuted within each run
(--drift-perms permutations; same per-run coverage, no time structure).

Outputs (<results>/rev_<tag>_*.csv): summary (one row per method), perclass,
blocks and blocks_perclass (blocks of the whole stream), running (tracked
classes arrival by arrival), drift_blocks and drift_summary (within-run
blocks), null, null_perclass and null_summary (exchangeable null),
budget_comparison and budget_classes (every method on t >= n next to the
null at the same n); with --aggregate, seeds_summary. Figures
(<figs>/<tag>_*.png, .pdf): blocks, gamma, worstclass_running, and, with
--aggregate, budget.

Data path
---------
The sample is built by replaying cp_shift.py --truth agree --min-votes 5
--min-frac 0.8 step by step, with the same source/target definitions
(detector: ifo; temporal: run, both detectors pooled). The expected row count
depends on --data (data/analysis.pkl 166,768; data/analysis_clean.pkl
150,661, built by clean_sample.py; override with --expect-rows) and the
script stops on a mismatch. Static source Mondrian is checked against
cp_shift.py's per-class files in --ref-results with suffix --ref-tag (default
results/*_agree_ci.csv, which are for data/analysis.pkl; for the cleaned
sample, run cp_shift.py --data data/analysis_clean.pkl --truth agree
--min-votes 5 --min-frac 0.8 --tag agree_clean --results DIR first and pass
--ref-results DIR --ref-tag agree_clean).

Usage:
    python3 aci.py --seed 0
    python3 aci.py --data data/analysis_clean.pkl --tag C7 \\
        --ref-results DIR --ref-tag agree_clean --seed 0
    python3 aci.py --data data/analysis_clean.pkl --tag C7_seed1 --seed 1 \\
        --ref-results DIR --ref-tag agree_clean --null-seeds 0 --no-plots
    python3 aci.py --aggregate C7,C7_seed1,C7_seed2,C7_seed3,C7_seed4 --tag C7
    python3 aci.py --axes h1_to_l1 --gammas 0.005 --no-sparse --no-plots
"""

import argparse
import bisect
import os
import re
import sys
import time
from collections import deque

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cp_shift import (CLASSES_22, CIRCULARITY, mondrian_quantiles, coverage,
                      avg_set_size, nonconformity)

# axis key -> (column, source value, target value, cp_shift result key)
AXES = {
    "h1_to_l1": ("ifo", "H1", "L1", "detector_h1_to_l1"),
    "l1_to_h1": ("ifo", "L1", "H1", "detector_l1_to_h1"),
    "o3a_to_o3b": ("run", "O3a", "O3b", "temporal_o3a_to_o3b"),
    "o1_to_o2": ("run", "O1", "O2", "temporal_o1_to_o2"),
}
AXIS_LABEL = {"h1_to_l1": "H1→L1", "l1_to_h1": "L1→H1",
              "o3a_to_o3b": "O3a→O3b", "o1_to_o2": "O1→O2"}

# Classes whose cumulative coverage is tracked arrival by arrival: the
# always-reported classes of each axis (the Table 1 worst class on the
# uncleaned table, Blip on H1->L1) and 1080Lines on O1->O2 (class emergence). The
# headline worst class of the static source on the data actually loaded
# (>= --min-test source calibration and test points, excluding
# --exclude) is added at run time, so it is never assumed.
TRACK = {"h1_to_l1": ["Power_Line", "Blip"], "l1_to_h1": ["Whistle"],
         "o3a_to_o3b": ["Low_Frequency_Lines"],
         "o1_to_o2": ["Low_Frequency_Burst", "1080Lines"]}
TRACK_M = [50, 100, 200, 500, 1000, 2000]

# Expected agreement-subset size for the default filters (--min-votes 5
# --min-frac 0.8), keyed by the basename of --data.
EXPECTED_ROWS = {"analysis.pkl": 166_768, "analysis_clean.pkl": 150_661}

FINITE, FULL, EMPTY, UNATTAINABLE = 0, 1, 2, 3
K = len(CLASSES_22)


# ------------------------------------------------------------------- data

def load_agreement(args):
    """Replay cp_shift.py --truth agree filters, printing every row count."""
    if not os.path.exists(args.data):
        sys.exit(f"{args.data} not found. Run build_dataset.py first.")
    if not os.path.exists(args.ds_labels):
        sys.exit(f"{args.ds_labels} not found. Run label_model.py first.")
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
    n2 = len(df)
    df = df[df.vol_label == df.ds_label22].copy()
    print(f"dropped {n2 - len(df):,} rows where plurality and DS disagree; "
          f"{len(df):,} remain")
    n3 = len(df)
    df = df[df.vol_label.notna()]
    print(f"dropped {n3 - len(df):,} rows without vol_label")
    n4 = len(df)
    df = df[df.vol_votes >= args.min_votes]
    print(f"dropped {n4 - len(df):,} rows with < {args.min_votes} votes")
    n5 = len(df)
    df = df[df.vol_frac >= args.min_frac]
    print(f"dropped {n5 - len(df):,} rows with plurality fraction "
          f"< {args.min_frac}")
    n6 = len(df)
    df = df[df.vol_label.isin(CLASSES_22)].copy()
    print(f"dropped {n6 - len(df):,} rows whose vol_label has no score column")
    df["truth"] = df.vol_label
    print(f"usable rows: {len(df):,}   by detector: " + ", ".join(
        f"{k} {v:,}" for k, v in df.groupby("ifo").size().items()))
    expect = args.expect_rows
    if expect is None and args.min_votes == 5 and args.min_frac == 0.8:
        expect = EXPECTED_ROWS.get(os.path.basename(args.data))
    if expect is None:
        print("  (no expected row count for this --data / filter setting; "
              "pass --expect-rows to check one)")
    elif len(df) != expect:
        sys.exit(f"row count {len(df):,} differs from the expected "
                 f"{expect:,} for {args.data}. Stopping.")
    else:
        print(f"  row count matches the expected {expect:,} for {args.data}")
    if df.gravityspy_id.duplicated().any():
        sys.exit("gravityspy_id not unique after the filters. Stopping.")
    return df


def split_axis(df, axis):
    col, s, t, _ = AXES[axis]
    src = df[df[col] == s]
    tgt = df[df[col] == t]
    if src.empty or tgt.empty:
        sys.exit(f"{axis}: empty source ({len(src):,}) or target "
                 f"({len(tgt):,}). Stopping.")
    # Stream order: event_time, ties broken deterministically by id.
    tgt = tgt.sort_values(["event_time", "gravityspy_id"], kind="mergesort")
    n_tie = int(tgt.event_time.duplicated().sum())
    n_rep = int(tgt.duplicated(["ifo", "event_time"]).sum())
    print(f"\n[{axis}] source {s}: {len(src):,} rows; target {t}: "
          f"{len(tgt):,} rows streamed by event_time "
          f"({n_tie:,} tied timestamps, broken by gravityspy_id; "
          f"{n_rep:,} rows share ifo and event_time with an earlier row)")
    if set(src.gravityspy_id) & set(tgt.gravityspy_id):
        sys.exit(f"{axis}: source and target share gravityspy_ids. Stopping.")
    comp = tgt.groupby(["ifo", "run"]).size()
    print("  stream composition: "
          + ", ".join(f"{a}/{b} {v:,}" for (a, b), v in comp.items()))
    return src, tgt


def to_arrays(frame):
    idx = {c: i for i, c in enumerate(CLASSES_22)}
    s = frame[CLASSES_22].to_numpy(float)
    y = frame["truth"].map(idx).to_numpy(int)
    nc = np.column_stack([nonconformity(s, k) for k in range(K)])
    return s, y, nc


# -------------------------------------------------------------- ACI core

def kth_union(a, b, k):
    """k-th smallest (1-indexed) of the union of ascending sequences a, b."""
    na, nb = len(a), len(b)
    if nb == 0:
        return a[k - 1]
    if na == 0:
        return b[k - 1]
    lo, hi = max(0, k - nb), min(k, na)
    while lo <= hi:
        i = (lo + hi) // 2
        j = k - i
        a_left = a[i - 1] if i > 0 else -np.inf
        a_right = a[i] if i < na else np.inf
        b_left = b[j - 1] if j > 0 else -np.inf
        b_right = b[j] if j < nb else np.inf
        if a_left > b_right:
            hi = i - 1
        elif b_left > a_right:
            lo = i + 1
        else:
            return max(a_left, b_left)
    raise RuntimeError("kth_union: inputs not sorted")


def threshold(src, win, a):
    """Conformal threshold at working level a, with the ACI edge cases."""
    if a <= 0:
        return np.inf, FULL
    if a >= 1:
        return -np.inf, EMPTY
    n = len(src) + len(win)
    j = int(np.ceil((n + 1) * (1 - a)))
    if j > n:
        return np.inf, UNATTAINABLE
    return float(kth_union(src, win, j)), FINITE


def run_aci(nc, y, src_nc, src_y, conditional, alpha, gamma, window,
            use_source, labelled):
    """
    Stream the target and run ACI.

    nc        (T, K) nonconformity A(x, y) = 1 - f_y(x) for every label
    y         (T,) true class index
    src_*     source true-label nonconformity and class
    labelled  sorted stream indices whose label is revealed after prediction

    Returns per-step thresholds Q (T, S), working levels A (T, S) and
    threshold codes C (T, S) as they stood at prediction time, with S = K for
    classcond and S = 1 for marginal, plus the per-stratum feedback counts.
    """
    T = len(y)
    S = K if conditional else 1
    if use_source:
        if conditional:
            src = [np.sort(src_nc[src_y == k]) for k in range(K)]
        else:
            src = [np.sort(src_nc)]
    else:
        src = [np.empty(0) for _ in range(S)]
    win = [[] for _ in range(S)]
    fifo = deque()
    a = np.full(S, float(alpha))
    q = np.empty(S)
    code = np.empty(S, dtype=np.int8)
    for s in range(S):
        q[s], code[s] = threshold(src[s], win[s], a[s])

    Q = np.empty((T, S))
    A = np.empty((T, S), dtype=np.float32)
    C = np.empty((T, S), dtype=np.int8)
    n_feedback = np.zeros(S, dtype=int)
    prev = 0
    for t in labelled:
        Q[prev:t + 1] = q
        A[prev:t + 1] = a
        C[prev:t + 1] = code
        k = y[t]
        s = k if conditional else 0
        score = nc[t, k]
        err = 1.0 if score > q[s] else 0.0
        a[s] += gamma * (alpha - err)
        n_feedback[s] += 1
        changed = [s]
        if window > 0:
            bisect.insort(win[s], score)
            fifo.append((s, score))
            if len(fifo) > window:
                s_old, v_old = fifo.popleft()
                i = bisect.bisect_left(win[s_old], v_old)
                del win[s_old][i]
                if s_old != s:
                    changed.append(s_old)
        for c in changed:
            q[c], code[c] = threshold(src[c], win[c], a[c])
        prev = t + 1
    if prev < T:
        Q[prev:] = q
        A[prev:] = a
        C[prev:] = code
    return Q, A, C, n_feedback


# --------------------------------------------------------------- metrics

def per_class(covered, y, mask):
    yy = y[mask]
    n = np.bincount(yy, minlength=K)
    h = np.bincount(yy, weights=covered[mask].astype(float), minlength=K)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = np.where(n > 0, h / np.maximum(n, 1), np.nan)
    return n, cov


def class_summary(n, cov, n_cal_src, alpha, min_test, exclude, prefix,
                  fr_inf=None, cov_R=None, n_support=None):
    """
    Worst class and count below nominal among classes with >= min_test
    evaluated points, excluding `exclude`.

    cov     per-class coverage under (I) (sets as issued)
    fr_inf  per-class fraction of evaluated points whose true class had no
            finite threshold (included only through +inf)
    cov_R   per-class coverage under (R) (those points counted as misses)

    Under (I) a class with no finite threshold is covered trivially and can
    never be the worst class, so the count of such classes is reported next
    to the worst class, and the worst class under (R) separately.
    """
    target = 1 - alpha
    names = np.array(CLASSES_22)
    keep = np.array([c not in exclude for c in CLASSES_22])
    out = {}
    # Eligibility counts: the evaluated counts by default, or n_support
    # (e.g. per-class counts of the whole stream) when given.
    n_el = n if n_support is None else n_support
    ok = keep & (n_el >= min_test) & ~np.isnan(cov)
    if ok.any():
        i = np.flatnonzero(ok)[np.argmin(cov[ok])]
        out[f"{prefix}worst_class"] = names[i]
        out[f"{prefix}worst_cov"] = cov[i]
        out[f"{prefix}worst_n"] = int(n[i])
        out[f"{prefix}n_below_5pp"] = int((cov[ok] < target - 0.05).sum())
        out[f"{prefix}n_classes_eval"] = int(ok.sum())
        if fr_inf is not None:
            out[f"{prefix}worst_frac_inf"] = fr_inf[i]
            mostly = ok & (fr_inf > 0.5)
            out[f"{prefix}n_classes_mostly_inf"] = int(mostly.sum())
            out[f"{prefix}classes_mostly_inf"] = ";".join(names[mostly])
    if cov_R is not None:
        okR = keep & (n_el >= min_test) & ~np.isnan(cov_R)
        if okR.any():
            i = np.flatnonzero(okR)[np.argmin(cov_R[okR])]
            out[f"{prefix}worst_R_class"] = names[i]
            out[f"{prefix}worst_R_cov"] = cov_R[i]
            out[f"{prefix}n_below_5pp_R"] = int(
                (cov_R[okR] < target - 0.05).sum())
    # Table-1 rule: >= min_test source calibration AND test points.
    ok2 = ok & (n_cal_src >= min_test)
    if ok2.any():
        i = np.flatnonzero(ok2)[np.argmin(cov[ok2])]
        out[f"{prefix}t1_worst_class"] = names[i]
        out[f"{prefix}t1_worst_cov"] = cov[i]
        out[f"{prefix}t1_worst_n"] = int(n[i])
    # cp_shift gate rule: >= 30 test points, every class (incl. Koi_Fish).
    ok3 = (n >= 30) & ~np.isnan(cov)
    out[f"{prefix}n_below_5pp_ge30_allclasses"] = int(
        (cov[ok3] < target - 0.05).sum())
    return out


def block_table(covered, size, mask, block, et, covered_R):
    """Coverage over consecutive blocks of the stream index, under (I)
    (`coverage`) and (R) (`coverage_R`)."""
    T = len(covered)
    b = np.arange(T) // block
    rows = []
    for j in np.unique(b):
        m = (b == j) & mask
        if not m.any():
            continue
        rows.append({"block": int(j), "t_start": int(j * block),
                     "t_end": int(min((j + 1) * block, T) - 1),
                     "event_time_start": float(et[j * block]),
                     "event_time_end": float(et[min((j + 1) * block, T) - 1]),
                     "n": int(m.sum()), "coverage": covered[m].mean(),
                     "coverage_R": covered_R[m].mean(),
                     "mean_set_size": size[m].mean()})
    return pd.DataFrame(rows)


def segment_spans(seg):
    """(label, start, end) of the contiguous runs of a label array."""
    T = len(seg)
    cuts = np.flatnonzero(seg[1:] != seg[:-1]) + 1
    starts = np.concatenate([[0], cuts])
    ends = np.concatenate([cuts, [T]])
    return [(seg[s0], int(s0), int(s1)) for s0, s1 in zip(starts, ends)]


def segment_block_spans(seg, block, min_n):
    """Blocks of `block` points restarted at every segment boundary:
    list of (segment, block_in_segment, b0, b1, full)."""
    out = []
    for lab, s0, s1 in segment_spans(seg):
        for j, b0 in enumerate(range(s0, s1, block)):
            b1 = min(b0 + block, s1)
            out.append((lab, j, b0, b1, (b1 - b0) >= min_n))
    return out


def segment_blocks(covered, covered_R, seg, block, min_n, et):
    """Blocks of `block` consecutive stream points restarted at every segment
    boundary (seg: (T,) segment label, constant on contiguous runs). Blocks
    with fewer than min_n points (segment tails) are reported but flagged."""
    rows = []
    for lab, j, b0, b1, full in segment_block_spans(seg, block, min_n):
        rows.append({"segment": lab, "block_in_segment": j,
                     "t_start": b0, "t_end": b1 - 1, "n": b1 - b0,
                     "event_time_start": float(et[b0]),
                     "event_time_end": float(et[b1 - 1]),
                     "full": full,
                     "coverage": covered[b0:b1].mean(),
                     "coverage_R": covered_R[b0:b1].mean()})
    return pd.DataFrame(rows)


def drift_null(covered, seg, block, min_n, n_perm, seed):
    """
    Block-coverage spread with no time structure inside a run: the
    covered/missed indicators are permuted within each segment (which keeps
    each run's overall coverage and size) and the full blocks recomputed.
    Returns one row per segment plus 'ALL' (blocks of every segment pooled).
    """
    rng = np.random.default_rng(seed)
    spans = segment_spans(seg)
    blocks_ = segment_block_spans(seg, block, min_n)
    labs = [lab for lab, _, _ in spans] + ["ALL"]
    acc = {lab: {"range": [], "sd": [], "min": [], "max": []} for lab in labs}
    c0 = covered.astype(float)
    for _ in range(n_perm):
        c = c0.copy()
        for lab, s0, s1 in spans:
            c[s0:s1] = rng.permutation(c[s0:s1])
        vals = {lab: [] for lab in labs}
        for lab, j, b0, b1, full in blocks_:
            if full:
                v = c[b0:b1].mean()
                vals[lab].append(v)
                vals["ALL"].append(v)
        for lab in labs:
            v = np.asarray(vals[lab])
            if len(v) >= 2:
                acc[lab]["range"].append(v.max() - v.min())
                acc[lab]["sd"].append(v.std(ddof=1))
                acc[lab]["min"].append(v.min())
                acc[lab]["max"].append(v.max())
    rows = []
    for lab in labs:
        a = {k: np.asarray(v) for k, v in acc[lab].items()}
        if not len(a["range"]):
            rows.append({"segment": lab, "null_n_perm": 0})
            continue
        rows.append({"segment": lab, "null_n_perm": len(a["range"]),
                     "null_range_mean": a["range"].mean(),
                     "null_range_p95": np.quantile(a["range"], 0.95),
                     "null_sd_mean": a["sd"].mean(),
                     "null_sd_p95": np.quantile(a["sd"], 0.95),
                     "null_min_mean": a["min"].mean(),
                     "null_min_p05": np.quantile(a["min"], 0.05),
                     "null_max_mean": a["max"].mean(),
                     "null_max_p95": np.quantile(a["max"], 0.95)})
    return pd.DataFrame(rows)


def drift_summary(dr, dn):
    """Per (axis, method, segment) block-coverage range of the full blocks,
    next to the permutation reference."""
    rows = []
    for (axis, method), g in dr.groupby(["axis", "method"], sort=False):
        groups = [(lab, h) for lab, h in g.groupby("segment", sort=False)]
        groups.append(("ALL", g))
        for lab, h in groups:
            f = h[h.full]
            r = {"axis": axis, "method": method, "segment": lab,
                 "n_points": int(h.n.sum()), "n_blocks_full": len(f)}
            if len(f):
                imin = f.coverage.idxmin()
                r.update({
                    "n_points_full_blocks": int(f.n.sum()),
                    "coverage_segment": float(
                        (h.coverage * h.n).sum() / h.n.sum()),
                    "block_cov_min": f.coverage.min(),
                    "block_cov_max": f.coverage.max(),
                    "block_cov_range": f.coverage.max() - f.coverage.min(),
                    "block_cov_sd": (f.coverage.std(ddof=1) if len(f) > 1
                                     else np.nan),
                    "block_cov_R_min": f.coverage_R.min(),
                    "block_cov_R_max": f.coverage_R.max(),
                    "min_block_segment": f.loc[imin, "segment"],
                    "min_block_t_start": int(f.loc[imin, "t_start"]),
                    "min_block_event_time_start": float(
                        f.loc[imin, "event_time_start"]),
                    "frac_blocks_below_0.85": (f.coverage < 0.85).mean()})
            rows.append(r)
    out = pd.DataFrame(rows)
    if dn is not None and len(dn):
        out = out.merge(dn, on=["axis", "method", "segment"], how="left")
    return out


def block_class_table(covered, y, mask, block, classes_keep):
    T = len(covered)
    b = np.arange(T) // block
    rows = []
    for k in classes_keep:
        for j in np.unique(b):
            m = (b == j) & mask & (y == k)
            if not m.any():
                continue
            rows.append({"block": int(j), "class": CLASSES_22[k],
                         "n": int(m.sum()), "coverage": covered[m].mean()})
    return pd.DataFrame(rows)


def block_summary(bt, block, alpha):
    full = bt[bt.n >= block // 2]
    if full.empty:
        return {}
    return {"n_blocks": len(full),
            "block_cov_min": full.coverage.min(),
            "block_cov_max": full.coverage.max(),
            "block_cov_sd": full.coverage.std(ddof=1),
            "block_cov_R_min": full.coverage_R.min(),
            "block_cov_R_max": full.coverage_R.max(),
            "frac_blocks_below_0.85": (full.coverage < 0.85).mean(),
            "frac_blocks_below_0.80": (full.coverage < 0.80).mean(),
            "frac_blocks_within_2pp": (
                (full.coverage - (1 - alpha)).abs() <= 0.02).mean()}


def null_summary(nl):
    """Distribution of the random-n worst class (and marginals) per
    (axis, n, evaluation set)."""
    rows = []
    for (axis, n, how), g in nl.groupby(["axis", "n", "eval"], sort=False):
        w = g.worst_cov
        wc = g.worst_class.value_counts()
        rows.append({
            "axis": axis, "n": int(n), "eval": how, "n_seeds": len(g),
            "n_eval_mean": g.n_eval.mean(),
            "worst_mean": w.mean(), "worst_sd": w.std(ddof=1),
            "worst_min": w.min(), "worst_p05": w.quantile(0.05),
            "worst_p50": w.quantile(0.5), "worst_p95": w.quantile(0.95),
            "worst_max": w.max(),
            "frac_seeds_worst_below_0.85": (w < 0.85).mean(),
            "n_below_5pp_mean": g.n_below_5pp.mean(),
            "worst_R_mean": g.worst_R_cov.mean(),
            "worst_R_p05": g.worst_R_cov.quantile(0.05),
            "marginal_inclusive_mean": g.marginal_inclusive.mean(),
            "marginal_inclusive_sd": g.marginal_inclusive.std(ddof=1),
            "marginal_R_mean": g.marginal_R.mean(),
            "frac_true_class_inf_mean": g.frac_true_class_inf.mean(),
            "frac_true_class_inf_max": g.frac_true_class_inf.max(),
            "mean_set_size_mean": g.mean_set_size.mean(),
            "mean_set_size_certified_mean": g.mean_set_size_certified.mean(),
            "mean_set_size_uncertified_mean":
                g.mean_set_size_uncertified.mean(),
            "worst_classes": ";".join(f"{c}:{v}" for c, v in wc.items())})
    return pd.DataFrame(rows)


def null_compare(value, nl_w):
    """Position of one worst-class value within the null draws."""
    nl_w = np.asarray(nl_w, float)
    if not len(nl_w) or value is None or np.isnan(value):
        return {}
    sd = nl_w.std(ddof=1)
    return {"null_worst_mean": nl_w.mean(), "null_worst_sd": sd,
            "null_worst_p05": np.quantile(nl_w, 0.05),
            "null_worst_p50": np.quantile(nl_w, 0.5),
            "null_worst_p95": np.quantile(nl_w, 0.95),
            "null_frac_below_0.85": (nl_w < 0.85).mean(),
            "worst_z_vs_null": (value - nl_w.mean()) / sd if sd > 0
            else np.nan,
            "frac_null_le_worst": (nl_w <= value).mean()}


# Methods of the label-budget comparison, in display order:
# (method name template, short label, causal?, fields prefix: '' for static
# methods already evaluated on t >= n, 'after{n}_' for ACI on every point).
def budget_methods(n, gammas):
    out = [(f"static_source_evalafter{n}_mondrian",
            "static source, full span (reference)", "no (H1->L1)", ""),
           (f"static_causalsource{n}_mondrian",
            "static source, causal (rows up to target label n)", "yes", ""),
           (f"static_target_first{n}_mondrian",
            "static target-only, first n (time order)", "yes", ""),
           (f"static_causalpooled{n}_mondrian",
            "static causal source + first n target", "yes", ""),
           (f"static_target_random{n}_mondrian",
            "static target-only, random n (seed)", "no", "")]
    for g in gammas:
        out.append((f"aci_classcond_source_g{g:g}_budget{n}",
                    f"ACI label-cond., source, n labels at random times, "
                    f"γ={g:g}", "yes", f"after{n}_"))
    for g in gammas:
        out.append((f"aci_classcond_source_g{g:g}",
                    f"ACI label-cond., source, full feedback, γ={g:g}",
                    "yes", f"after{n}_"))
    return out


BUDGET_FIELDS = ["marginal_inclusive", "marginal_R", "frac_true_class_inf",
                 "mean_set_size", "mean_set_size_certified",
                 "mean_set_size_uncertified", "worst_class", "worst_cov",
                 "worst_n", "n_below_5pp", "n_classes_eval",
                 "n_classes_mostly_inf", "classes_mostly_inf",
                 "worst_R_class", "worst_R_cov", "n_below_5pp_R"]


def budget_comparison(sm, pc, nl, npc, budgets, gammas, track_all):
    """
    Every method evaluated on the later points t >= n of the stream, next to
    the exchangeable null at the same n ('later_undrawn'). Returns the
    method-level table and the per-class table for the tracked classes.
    """
    rows, crows = [], []
    for axis in sm.axis.unique():
        for n in budgets:
            nlw = nl[(nl.axis == axis) & (nl["n"] == n)
                     & (nl["eval"] == "later_undrawn")]
            for method, label, causal, pre in budget_methods(n, gammas):
                r = sm[(sm.axis == axis) & (sm.method == method)]
                if r.empty:
                    continue
                r = r.iloc[0]
                row = {"axis": axis, "n": n, "method": method, "label": label,
                       "causal": causal,
                       "labels_consumed_total": r.get("labels_consumed"),
                       "n_cal": r.get("n_cal", np.nan),
                       "eval_set": ("t>=n, not drawn" if "random" in method
                                    else "t>=n"),
                       "n_eval": (r["n_eval"] if pre == ""
                                  else r.get(f"{pre}n_eval", np.nan)),
                       "marginal_served": (r.get("marginal_served", np.nan)
                                           if pre == "" else np.nan)}
                for f in BUDGET_FIELDS:
                    row[f] = r.get(f"{pre}{f}", np.nan)
                row.update(null_compare(row["worst_cov"], nlw.worst_cov))
                rows.append(row)
                # Per tracked class: coverage on the same points vs the
                # class's own null distribution at the same n.
                p = pc[(pc.axis == axis) & (pc.method == method)]
                for cname in track_all.get(axis, []):
                    q = p[p["class"] == cname]
                    if q.empty:
                        continue
                    q = q.iloc[0]
                    if pre == "":
                        cv, cR, fi, nt = (q.coverage, q.coverage_R,
                                          q.frac_points_threshold_inf,
                                          q.n_test)
                    else:
                        cv = q[f"coverage_after{n}"]
                        cR = q[f"coverage_R_after{n}"]
                        fi = q[f"frac_points_threshold_inf_after{n}"]
                        nt = q[f"n_after{n}"]
                    nc_ = npc[(npc.axis == axis) & (npc["n"] == n)
                              & (npc["eval"] == "later_undrawn")
                              & (npc["class"] == cname)]
                    cn = nc_.coverage.dropna().to_numpy()
                    crow = {"axis": axis, "n": n, "method": method,
                            "label": label, "class": cname, "n_test": nt,
                            "coverage": cv, "coverage_R": cR,
                            "frac_points_threshold_inf": fi}
                    if len(cn):
                        crow.update({
                            "null_n_seeds": len(cn),
                            "null_frac_seeds_with_threshold":
                                nc_.threshold_finite.mean(),
                            "null_cov_mean": cn.mean(),
                            "null_cov_sd": cn.std(ddof=1),
                            "null_cov_p05": np.quantile(cn, 0.05),
                            "null_cov_p95": np.quantile(cn, 0.95),
                            "frac_null_le_coverage": (cn <= cv).mean()
                            if not np.isnan(cv) else np.nan})
                    crows.append(crow)
    return pd.DataFrame(rows), pd.DataFrame(crows)


# ------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n")[1],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/analysis.pkl")
    ap.add_argument("--ds-labels", default="data/ds_labels.pkl")
    ap.add_argument("--results", default="results")
    ap.add_argument("--ref-results", default="results",
                    help="where cp_shift.py's per-class files live, for the "
                         "Table 1 cross-check (read only); '' skips it")
    ap.add_argument("--ref-tag", default="agree_ci",
                    help="suffix of those files: <key>_<ref-tag>.csv")
    ap.add_argument("--expect-rows", type=int, default=None,
                    help="expected agreement-subset size; default from "
                         "EXPECTED_ROWS by the basename of --data when the "
                         "filters are the defaults")
    ap.add_argument("--null-seeds", type=int, default=50,
                    help="seeds for the exchangeable random-n null (0 skips)")
    ap.add_argument("--null-half", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="also compute the null at n = T/2 (evaluated on the "
                         "undrawn half)")
    ap.add_argument("--null-classes", choices=["evaluated", "stream"],
                    default="evaluated",
                    help="classes eligible for the null's worst class: "
                         "'evaluated' needs --min-test points in the "
                         "evaluated part of each draw; 'stream' uses the "
                         "per-class counts of the whole target stream, the "
                         "set used for the observed worst class")
    ap.add_argument("--null-only", action="store_true",
                    help="stop after the exchangeable null and write only "
                         "null, null_perclass and null_summary")
    ap.add_argument("--drift-perms", type=int, default=200,
                    help="within-run permutations for the block-coverage "
                         "reference (0 skips)")
    ap.add_argument("--figs", default="figs_rev")
    ap.add_argument("--tag", default="E4b",
                    help="outputs go to <results>/rev_<tag>_*.csv and "
                         "<figs>/<tag>_*.png and .pdf")
    ap.add_argument("--alpha", type=float, default=0.1,
                    help="target miscoverage; also the initial alpha_1")
    ap.add_argument("--gammas", default="0.001,0.005,0.01,0.05",
                    help="ACI step sizes")
    ap.add_argument("--report-gammas", default="0.005,0.01",
                    help="step sizes shown in the budget comparison and "
                         "figures")
    ap.add_argument("--axes", default="h1_to_l1,o3a_to_o3b,o1_to_o2",
                    help=f"comma list from {sorted(AXES)}")
    ap.add_argument("--window", type=int, default=3200,
                    help="sliding window of most recent revealed target "
                         "labels, for the source+window and window "
                         "calibration modes")
    ap.add_argument("--calibs", default="source,source+window,window",
                    help="calibration-score modes for ACI")
    ap.add_argument("--block", type=int, default=2000,
                    help="consecutive-block length for local coverage")
    ap.add_argument("--budgets", default="1600,3200",
                    help="label budgets for the static target-only baseline "
                         "(first n stream points; evaluated on the rest) and "
                         "for sparse-feedback ACI")
    ap.add_argument("--no-sparse", action="store_true",
                    help="skip the sparse-feedback ACI runs")
    ap.add_argument("--no-shuffle-control", action="store_true",
                    help="skip ACI on a randomly permuted stream (separates "
                         "drift within the target from the static offset)")
    ap.add_argument("--min-votes", type=int, default=5)
    ap.add_argument("--min-frac", type=float, default=0.8)
    ap.add_argument("--min-test", type=int, default=500,
                    help="support floor for the worst-class summary")
    ap.add_argument("--exclude", default="Koi_Fish",
                    help="classes excluded from worst-class summaries")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--aggregate", default="",
                    help="comma list of tags of finished runs (e.g. "
                         "'C7,C7_seed1'); skip the analysis and write "
                         "<results>/rev_<tag>_seeds_summary.csv with the "
                         "across-seed mean/min/max of each method, next to "
                         "the exchangeable null of the first tag")
    args = ap.parse_args()
    report_gammas = [float(g) for g in args.report_gammas.split(",") if g]
    if args.aggregate:
        aggregate_seeds(args, report_gammas)
        return

    alpha = args.alpha
    gammas = [float(g) for g in args.gammas.split(",") if g]
    axes = [a for a in args.axes.split(",") if a]
    calibs = [c for c in args.calibs.split(",") if c]
    budgets = [int(b) for b in args.budgets.split(",") if b]
    exclude = {c for c in args.exclude.split(",") if c}
    report_gammas = [g for g in report_gammas if g in gammas]
    for a in axes:
        if a not in AXES:
            sys.exit(f"unknown axis {a!r}; choose from {sorted(AXES)}")
    for c in calibs:
        if c not in ("source", "source+window", "window"):
            sys.exit(f"unknown calibration mode {c!r}")
    print(f"data = {args.data}   seed = {args.seed}   alpha = {alpha}   "
          f"gammas = {gammas}   window = {args.window}   block = {args.block}")
    print(f"CIRCULARITY: {CIRCULARITY['agree']}")

    df = load_agreement(args)
    os.makedirs(args.results, exist_ok=True)
    pre = os.path.join(args.results, f"rev_{args.tag}_")

    summary, perclass, blocks, blockcls, running = [], [], [], [], []
    nulls, null_pc, drift, drift_nulls = [], [], [], []
    traces = {}
    headline = {}
    track_all = {}
    bounds = {}

    for axis in axes:
        src, tgt = split_axis(df, axis)
        src_s, src_y, src_ncall = to_arrays(src)
        src_nc = src_ncall[np.arange(len(src_y)), src_y]
        src_et = src.event_time.to_numpy(float)
        tgt_s, y, nc = to_arrays(tgt)
        et = tgt.event_time.to_numpy(float)
        T = len(y)
        n_cal_src = np.bincount(src_y, minlength=K)
        tgt_n = np.bincount(y, minlength=K)
        big = [k for k in range(K) if tgt_n[k] >= args.min_test]
        everything = np.ones(T, dtype=bool)
        tidx = np.arange(T)
        track = list(TRACK.get(axis, []))
        seg = tgt.run.astype(str).to_numpy()
        spans = segment_spans(seg)
        if len(spans) != len(set(seg)):
            sys.exit(f"{axis}: observing runs are not contiguous in the "
                     "event-time stream. Stopping.")
        bounds[axis] = [(s0, lab) for lab, s0, _ in spans]
        print("  run segments of the stream: " + ", ".join(
            f"{lab} t={s0:,}-{s1 - 1:,}" for lab, s0, s1 in spans))

        def record(method, family, inset, infm, mask, extra,
                   bound_T=None, gamma=None, cond_served=None, labelled=None,
                   inf_frac=None):
            """
            Summary row, per-class rows and block rows for one method.

            inset  (T, K) prediction sets as issued (convention I)
            infm   +inf-threshold indicator, broadcastable to (T, K): which
                   classes were in the set only through an infinite threshold
            """
            covered = inset[tidx, y]
            size = inset.sum(1)
            inf_b = np.broadcast_to(infm, (T, K))
            size_unc = (inset & inf_b).sum(1)
            true_inf = inf_b[tidx, y]
            covered_R = covered & ~true_inf
            n, cov = per_class(covered, y, mask)
            _, cov_R = per_class(covered_R, y, mask)
            _, fr_inf = per_class(true_inf, y, mask)
            row = {"axis": axis, "method": method, "family": family,
                   "n_eval": int(mask.sum()),
                   "marginal_inclusive": covered[mask].mean(),
                   "marginal_R": covered_R[mask].mean(),
                   "frac_true_class_inf": true_inf[mask].mean(),
                   "mean_set_size": size[mask].mean(),
                   "mean_set_size_certified": (size - size_unc)[mask].mean(),
                   "mean_set_size_uncertified": size_unc[mask].mean(),
                   "frac_empty_set": (size[mask] == 0).mean(),
                   "frac_full_set": (size[mask] == K).mean()}
            row.update(class_summary(n, cov, n_cal_src, alpha, args.min_test,
                                     exclude, "", fr_inf, cov_R))
            after = {}
            for b in budgets:
                m2 = mask & (tidx >= b)
                if m2.sum() == 0:
                    continue
                n2, cov2 = per_class(covered, y, m2)
                _, covR2 = per_class(covered_R, y, m2)
                _, fr2 = per_class(true_inf, y, m2)
                after[b] = (n2, cov2, covR2, fr2)
                row[f"after{b}_n_eval"] = int(m2.sum())
                row[f"after{b}_marginal_inclusive"] = covered[m2].mean()
                row[f"after{b}_marginal_R"] = covered_R[m2].mean()
                row[f"after{b}_frac_true_class_inf"] = true_inf[m2].mean()
                row[f"after{b}_mean_set_size"] = size[m2].mean()
                row[f"after{b}_mean_set_size_certified"] = (
                    size - size_unc)[m2].mean()
                row[f"after{b}_mean_set_size_uncertified"] = size_unc[m2].mean()
                row.update(class_summary(n2, cov2, n_cal_src, alpha,
                                         args.min_test, exclude,
                                         f"after{b}_", fr2, covR2))
            bt = block_table(covered, size, mask, args.block, et, covered_R)
            row.update(block_summary(bt, args.block, alpha))
            row.update(extra)
            row["seed"] = args.seed
            row["alpha"] = alpha
            summary.append(row)
            for k in range(K):
                pr = {"axis": axis, "method": method, "class": CLASSES_22[k],
                      "n_cal_source": int(n_cal_src[k]), "n_test": int(n[k]),
                      "coverage": cov[k], "coverage_R": cov_R[k],
                      "frac_points_threshold_inf": fr_inf[k],
                      "deviation": cov[k] - (1 - alpha)}
                if cond_served is not None:
                    # cp_shift convention: NaN where no finite threshold.
                    pr["coverage_served"] = cond_served[k]
                if inf_frac is not None:
                    # Fraction of ALL steps at which class k's threshold was
                    # +inf (alpha_k <= 0 or unattainable): k was in every set.
                    pr["frac_steps_threshold_inf"] = inf_frac[k]
                for b, (n2, cov2, covR2, fr2) in after.items():
                    pr[f"n_after{b}"] = int(n2[k])
                    pr[f"coverage_after{b}"] = cov2[k]
                    pr[f"coverage_R_after{b}"] = covR2[k]
                    pr[f"frac_points_threshold_inf_after{b}"] = fr2[k]
                if bound_T is not None and gamma is not None:
                    # Per-class ACI bound: label-conditional variant only.
                    tk = bound_T[k]
                    pr["n_feedback"] = int(tk)
                    pr["aci_bound"] = ((max(alpha, 1 - alpha) + gamma)
                                       / (gamma * tk) if tk else np.inf)
                perclass.append(pr)
            bt.insert(0, "method", method)
            bt.insert(0, "axis", axis)
            blocks.append(bt)
            bc = block_class_table(covered, y, mask, args.block, big)
            bc.insert(0, "method", method)
            bc.insert(0, "axis", axis)
            blockcls.append(bc)
            # Arrival-by-arrival coverage of the tracked classes.
            # Labels revealed BEFORE the prediction at each stream index.
            lab_cum = (np.cumsum(labelled) - labelled if labelled is not None
                       else np.zeros(T, dtype=int))
            for cname in track:
                k = CLASSES_22.index(cname)
                pos = np.flatnonzero((y == k) & mask)
                if not len(pos):
                    continue
                cv = covered[pos].astype(float)
                cum = np.cumsum(cv)
                for m in TRACK_M + [len(pos)]:
                    if m > len(pos):
                        continue
                    running.append({
                        "axis": axis, "method": method, "class": cname,
                        "arrivals": m, "n_class_total": len(pos),
                        "stream_index": int(pos[m - 1]),
                        "labels_consumed_by_then": int(
                            lab_cum[pos[m - 1]] if labelled is not None
                            else extra.get("labels_consumed", 0)),
                        "cum_coverage": cum[m - 1] / m,
                        "tail_coverage_after": (
                            (cum[-1] - cum[m - 1]) / (len(pos) - m)
                            if m < len(pos) else np.nan)})
            return row

        def static_eval(method, q, mask, extra0):
            """Record a static Mondrian method with thresholds q (NaN where
            unattainable), evaluated on mask, under (I), (R) and (S)."""
            cond_t, ms, _, nu, ma = coverage(tgt_s[mask], y[mask], q, K)
            ss = avg_set_size(tgt_s[mask], q)
            noq = np.isnan(q)
            ins = nc <= np.where(noq, np.inf, q)[None, :]
            extra = dict(extra0)
            extra.update({"marginal_served": ms, "marginal_all": ma,
                          "unservable_frac": nu / mask.sum(),
                          "mean_set_size_served": ss,
                          "classes_served": int((~noq).sum())})
            rr = record(method, "static", ins, noq, mask, extra,
                        cond_served=cond_t)
            # (R) must be cp_shift's marginal_all, and the certified size its
            # served set size: the two accountings describe the same sets.
            if abs(rr["marginal_R"] - ma) > 1e-12 or (
                    not np.isnan(ss)
                    and abs(rr["mean_set_size_certified"] - ss) > 1e-9):
                sys.exit(f"{method}: (R) or certified size disagrees with "
                         "cp_shift.coverage / avg_set_size. Stopping.")
            print(f"  {method:<40} n_eval {int(mask.sum()):,}  (I) "
                  f"{rr['marginal_inclusive']:.4f}  (R) {ma:.4f}  (S) "
                  f"{ms:.4f}  no-threshold {nu / mask.sum():.4f}  size "
                  f"{rr['mean_set_size_certified']:.2f}+"
                  f"{rr['mean_set_size_uncertified']:.2f}  worst "
                  f"{rr.get('worst_class')} {rr.get('worst_cov', np.nan):.3f}"
                  f"  worst(R) {rr.get('worst_R_class')} "
                  f"{rr.get('worst_R_cov', np.nan):.3f}")
            return rr, ins, noq

        # ---- headline worst class of the static source, on THIS sample:
        # >= min_test source calibration and test points, excluding
        # --exclude, lowest served per-class coverage.
        q_src, ncal = mondrian_quantiles(src_s, src_y, K, alpha)
        cond_src = coverage(tgt_s, y, q_src, K)[0]
        ok = np.array([(n_cal_src[k] >= args.min_test
                        and tgt_n[k] >= args.min_test
                        and CLASSES_22[k] not in exclude
                        and not np.isnan(cond_src[k])) for k in range(K)])
        kw = np.flatnonzero(ok)[np.argmin(cond_src[ok])]
        headline[axis] = CLASSES_22[kw]
        order = np.flatnonzero(ok)[np.argsort(cond_src[ok])]
        print(f"  headline worst class (>= {args.min_test} cal and test, "
              f"excl. {sorted(exclude)}): {CLASSES_22[kw]} "
              f"{cond_src[kw]:.4f} (n_cal {n_cal_src[kw]:,}, n_test "
              f"{tgt_n[kw]:,}); next: " + ", ".join(
                  f"{CLASSES_22[k]} {cond_src[k]:.4f}" for k in order[1:4]))
        if CLASSES_22[kw] not in track:
            track.append(CLASSES_22[kw])
        track_all[axis] = track

        # ---- static source Mondrian (Table 1), three conventions
        rr, inset_src, noq_src = static_eval(
            "static_source_mondrian", q_src, everything,
            {"labels_consumed": 0, "n_cal": len(src_y)})
        # Cross-check against cp_shift.py's per-class file for this sample.
        ref = os.path.join(args.ref_results,
                           f"{AXES[axis][3]}_{args.ref_tag}.csv")
        if not args.ref_results:
            print("  Table 1 cross-check skipped (--ref-results '')")
        elif os.path.exists(ref):
            r = pd.read_csv(ref).set_index("class").reindex(CLASSES_22)
            d = np.nanmax(np.abs(r.coverage.to_numpy() - cond_src))
            same_nan = np.array_equal(np.isnan(r.coverage.to_numpy()),
                                      np.isnan(cond_src))
            print(f"  cross-check vs {ref}: max |coverage diff| = {d:.2e}, "
                  f"NaN pattern identical: {same_nan}")
            if d > 1e-9 or not same_nan:
                sys.exit("Static source Mondrian does not reproduce "
                         f"{ref}. Stopping.")
        else:
            print(f"  Table 1 cross-check: {ref} not found, NOT checked")

        # ---- within-run drift of the static source: blocks of --block
        # points, restarted at every observing-run boundary of the stream.
        cov_src = inset_src[tidx, y]
        sb = segment_blocks(cov_src, cov_src & ~noq_src[y], seg, args.block,
                            args.block // 2, et)
        sb.insert(0, "method", "static_source_mondrian")
        sb.insert(0, "axis", axis)
        drift.append(sb)
        if args.drift_perms > 0:
            dn = drift_null(cov_src, seg, args.block, args.block // 2,
                            args.drift_perms, 12345)
            dn.insert(0, "method", "static_source_mondrian")
            dn.insert(0, "axis", axis)
            drift_nulls.append(dn)

        # ---- static source marginal (one threshold), comparator for (a)
        srt = np.sort(src_nc)
        j = int(np.ceil((len(srt) + 1) * (1 - alpha)))
        q_m = srt[j - 1] if j <= len(srt) else np.inf
        record("static_source_marginal", "static", nc <= q_m,
               np.full(K, np.isposinf(q_m)), everything,
               {"labels_consumed": 0, "threshold": q_m})

        # ---- label budgets: time-ordered target-only vs causal source vs
        # random target-only, all evaluated on the later points t >= n.
        rng = np.random.default_rng(args.seed)
        for b in budgets:
            if b >= T:
                print(f"  budget {b} >= stream length {T}: skipped")
                continue
            later = tidx >= b
            cut = et[b - 1]
            cs = src_et <= cut
            print(f"  [n = {b:,}] target point {b:,} has event_time "
                  f"{cut:.3f} (run {seg[b - 1]}); causal source: "
                  f"{int(cs.sum()):,} of {len(cs):,} source rows"
                  + (" (= the full source)" if cs.all() else "")
                  + "; source runs used: " + ", ".join(
                      f"{k_} {v_:,}" for k_, v_ in
                      src[cs].run.value_counts().sort_index().items()))
            static_eval(f"static_source_evalafter{b}_mondrian", q_src, later,
                        {"labels_consumed": 0, "n_cal": len(src_y)})
            q_cs, _ = mondrian_quantiles(src_s[cs], src_y[cs], K, alpha)
            static_eval(f"static_causalsource{b}_mondrian", q_cs, later,
                        {"labels_consumed": 0, "n_cal": int(cs.sum()),
                         "causal_cut_event_time": cut,
                         "causal_source_is_full": bool(cs.all())})
            first = np.arange(b)
            q_f, _ = mondrian_quantiles(tgt_s[first], y[first], K, alpha)
            static_eval(f"static_target_first{b}_mondrian", q_f, later,
                        {"labels_consumed": b, "n_cal": b})
            q_p, _ = mondrian_quantiles(
                np.vstack([src_s[cs], tgt_s[first]]),
                np.concatenate([src_y[cs], y[first]]), K, alpha)
            static_eval(f"static_causalpooled{b}_mondrian", q_p, later,
                        {"labels_consumed": b,
                         "n_cal": int(cs.sum()) + b})
            R = np.sort(rng.choice(T, size=b, replace=False))
            ev = later.copy()
            ev[R] = False
            q_r, _ = mondrian_quantiles(tgt_s[R], y[R], K, alpha)
            static_eval(f"static_target_random{b}_mondrian", q_r, ev,
                        {"labels_consumed": b, "n_cal": b,
                         "n_drawn_before_n": int((R < b).sum())})

        # ---- exchangeable null: random-n target-only over many seeds
        sizes = [(b, "later_undrawn") for b in budgets if b < T]
        if args.null_half:
            sizes.append((T // 2, "undrawn"))
        t0 = time.time()
        for b, how in (sizes if args.null_seeds > 0 else []):
            for s in range(args.null_seeds):
                R = np.random.default_rng(10000 + s).choice(T, size=b,
                                                            replace=False)
                ev = np.ones(T, dtype=bool)
                ev[R] = False
                if how == "later_undrawn":
                    ev &= tidx >= b
                q_r, _ = mondrian_quantiles(tgt_s[R], y[R], K, alpha)
                noq = np.isnan(q_r)
                ins = nc <= np.where(noq, np.inf, q_r)[None, :]
                covered = ins[tidx, y]
                true_inf = noq[y]
                covered_R = covered & ~true_inf
                n, cov = per_class(covered, y, ev)
                _, cov_R = per_class(covered_R, y, ev)
                _, fr = per_class(true_inf, y, ev)
                size = ins.sum(1)
                unc = int(noq.sum())
                row = {"axis": axis, "n": b, "eval": how, "seed": 10000 + s,
                       "n_eval": int(ev.sum()),
                       "marginal_inclusive": covered[ev].mean(),
                       "marginal_R": covered_R[ev].mean(),
                       "frac_true_class_inf": true_inf[ev].mean(),
                       "mean_set_size": size[ev].mean(),
                       "mean_set_size_uncertified": unc,
                       "mean_set_size_certified": size[ev].mean() - unc}
                cs_ = class_summary(
                    n, cov, n_cal_src, alpha, args.min_test, exclude, "",
                    fr, cov_R,
                    n_support=tgt_n if args.null_classes == "stream"
                    else None)
                row.update({k_: v for k_, v in cs_.items()
                            if not k_.startswith("t1_")})
                nulls.append(row)
                for k in range(K):
                    null_pc.append({"axis": axis, "n": b, "eval": how,
                                    "seed": 10000 + s,
                                    "class": CLASSES_22[k],
                                    "n_test": int(n[k]), "coverage": cov[k],
                                    "coverage_R": cov_R[k],
                                    "threshold_finite": bool(~noq[k])})
            nf = pd.DataFrame([r for r in nulls if r["axis"] == axis
                               and r["n"] == b and r["eval"] == how])
            print(f"  null n={b:,} ({how}, {args.null_seeds} seeds): worst "
                  f"class mean {nf.worst_cov.mean():.3f} sd "
                  f"{nf.worst_cov.std(ddof=1):.3f} p05 "
                  f"{nf.worst_cov.quantile(0.05):.3f}; (I) marginal mean "
                  f"{nf.marginal_inclusive.mean():.4f}; (R) "
                  f"{nf.marginal_R.mean():.4f}; no-threshold "
                  f"{nf.frac_true_class_inf.mean():.4f}")
        if args.null_seeds > 0:
            print(f"  null done in {time.time() - t0:.1f}s")
        if args.null_only:
            continue

        # ---- ACI runs
        plan = []
        for g in gammas:
            for cond_flag in (False, True):
                for cal in calibs:
                    plan.append(("full", g, cond_flag, cal, None))
        if not args.no_sparse:
            for g in gammas:
                for cond_flag in (False, True):
                    for cal in calibs:
                        for b in budgets:
                            plan.append(("sparse", g, cond_flag, cal, b))
        if not args.no_shuffle_control:
            for g in gammas:
                for cond_flag in (False, True):
                    plan.append(("shuffled", g, cond_flag, "source", None))

        for fb, g, cond_flag, cal, b in plan:
            t0 = time.time()
            var = "classcond" if cond_flag else "marginal"
            use_source = cal in ("source", "source+window")
            window = args.window if cal in ("source+window", "window") else 0
            perm = None
            if fb == "full":
                labelled = range(T)
                name = f"aci_{var}_{cal}_g{g:g}"
            elif fb == "sparse":
                rs = np.random.default_rng(args.seed + 1000 + b)
                labelled = np.sort(rs.choice(T, size=b, replace=False))
                name = f"aci_{var}_{cal}_g{g:g}_budget{b}"
            else:
                perm = np.random.default_rng(args.seed + 7).permutation(T)
                labelled = range(T)
                name = f"aci_{var}_{cal}_g{g:g}_shuffled"
            nc_s = nc if perm is None else nc[perm]
            y_s = y if perm is None else y[perm]
            Q, A, C, nfb = run_aci(nc_s, y_s, src_nc, src_y, cond_flag,
                                   alpha, g, window, use_source, labelled)
            if perm is not None:
                inv = np.empty(T, dtype=int)
                inv[perm] = np.arange(T)
                Q, A, C = Q[inv], A[inv], C[inv]   # back to event_time order
            if cond_flag:
                inset = nc <= Q
                infm = np.isposinf(Q)
                own = y
            else:
                inset = nc <= Q[:, [0]]
                infm = np.isposinf(Q[:, [0]])
                own = np.zeros(T, dtype=int)
            covered = inset[tidx, y]
            a_own = A[tidx, own]
            c_own = C[tidx, own]
            lab_mask = np.zeros(T, dtype=bool)
            lab_mask[np.asarray(labelled)] = True
            extra = {"feedback": fb, "variant": var, "calib": cal,
                     "gamma": g, "window": window,
                     "labels_consumed": int(lab_mask.sum()),
                     "marginal_on_feedback_points": covered[lab_mask].mean(),
                     "frac_steps_alpha_le0": (c_own == FULL).mean(),
                     "frac_steps_alpha_ge1": (c_own == EMPTY).mean(),
                     "frac_steps_unattainable": (c_own == UNATTAINABLE).mean(),
                     "alpha_own_min": float(a_own.min()),
                     "alpha_own_max": float(a_own.max()),
                     "aci_marginal_bound": (max(alpha, 1 - alpha) + g)
                     / (g * lab_mask.sum())}
            if cond_flag:
                extra["mean_classes_inf_threshold"] = np.isposinf(Q).sum(1).mean()
                extra["mean_classes_neginf_threshold"] = np.isneginf(Q).sum(1).mean()
            fam = {"full": "aci", "sparse": "aci_sparse",
                   "shuffled": "aci_shuffled"}[fb]
            # Self-check of the deterministic ACI bound on feedback points:
            # it must hold exactly, for any data order, or the code is wrong.
            miss = ~covered & lab_mask
            if cond_flag:
                nk = np.bincount(y[lab_mask], minlength=K)
                mk = np.bincount(y[miss], minlength=K)
                with np.errstate(invalid="ignore", divide="ignore"):
                    gap = np.abs(mk / np.maximum(nk, 1) - alpha)
                    bnd = (max(alpha, 1 - alpha) + g) / (g * np.maximum(nk, 1))
                viol = int(((gap > bnd + 1e-9) & (nk > 0)).sum())
            else:
                gap = abs(miss.sum() / lab_mask.sum() - alpha)
                viol = int(gap > extra["aci_marginal_bound"] + 1e-9)
            if viol:
                sys.exit(f"{name}: ACI bound violated in {viol} strata -- bug.")
            rr = record(name, fam, inset, infm, everything, extra,
                        bound_T=nfb if cond_flag else None, gamma=g,
                        labelled=lab_mask,
                        inf_frac=np.isposinf(Q).mean(0) if cond_flag else None)
            if cal == "source" and cond_flag and (
                    fb == "full" or (fb == "sparse" and b == max(budgets))):
                traces[(axis, fb, g)] = {"y": y, "covered": covered,
                                         "budget": b}
            print(f"  {name:<44} (I) {rr['marginal_inclusive']:.4f}  (R) "
                  f"{rr['marginal_R']:.4f}  size "
                  f"{rr['mean_set_size_certified']:.2f}+"
                  f"{rr['mean_set_size_uncertified']:.2f}  worst "
                  f"{rr.get('worst_class')} {rr.get('worst_cov', np.nan):.3f}  "
                  f"<5pp {rr.get('n_below_5pp')}  a<=0 "
                  f"{extra['frac_steps_alpha_le0']:.3f}  a>=1 "
                  f"{extra['frac_steps_alpha_ge1']:.3f}  "
                  f"[{time.time() - t0:.1f}s]")

    if args.null_only:
        nl = pd.DataFrame(nulls)
        for name, frame in (("null", nl), ("null_perclass",
                                           pd.DataFrame(null_pc)),
                            ("null_summary", null_summary(nl))):
            frame.to_csv(f"{pre}{name}.csv", index=False)
            print(f"Wrote {pre}{name}.csv ({len(frame):,} rows)")
        return
    sm = pd.DataFrame(summary)
    pc = pd.DataFrame(perclass)
    bl = pd.concat(blocks, ignore_index=True)
    bc = pd.concat(blockcls, ignore_index=True)
    rn = pd.DataFrame(running)
    dr = pd.concat(drift, ignore_index=True)
    dn = pd.concat(drift_nulls, ignore_index=True) if drift_nulls else None
    outputs = [("summary", sm), ("perclass", pc), ("blocks", bl),
               ("blocks_perclass", bc), ("running", rn),
               ("drift_blocks", dr), ("drift_summary", drift_summary(dr, dn))]
    ns = None
    if nulls:
        nl = pd.DataFrame(nulls)
        npc = pd.DataFrame(null_pc)
        ns = null_summary(nl)
        bcmp, bcls = budget_comparison(sm, pc, nl, npc, budgets,
                                       report_gammas, track_all)
        outputs += [("null", nl), ("null_perclass", npc),
                    ("null_summary", ns), ("budget_comparison", bcmp),
                    ("budget_classes", bcls)]
    for name, frame in outputs:
        path = f"{pre}{name}.csv"
        frame.to_csv(path, index=False)
        print(f"Wrote {path} ({len(frame):,} rows)")
    print("headline worst class per axis: "
          + ", ".join(f"{a} {c}" for a, c in headline.items()))

    if not args.no_plots:
        make_plots(sm, pc, bl, traces, axes, gammas, args, alpha, headline,
                   ns, bounds, report_gammas)


def null_key(method, axis, half_n):
    """Which null a method's worst class is compared with, and on which
    summary column: (n, eval set, column)."""
    m = re.search(r"(?:budget|first|random|causalsource|causalpooled|"
                  r"evalafter)(\d+)", method)
    if m:
        n = int(m.group(1))
        col = f"after{n}_worst_cov" if method.startswith("aci") else \
            "worst_cov"
        return n, "later_undrawn", col
    return half_n.get(axis), "undrawn", "worst_cov"


def aggregate_seeds(args, report_gammas):
    """Across-seed spread for every method (only seed-dependent ones vary:
    random-n target-only, sparse-feedback ACI and the shuffled control), next
    to the exchangeable null of the first tag."""
    tags = [t for t in args.aggregate.split(",") if t]
    frames = []
    for tag in tags:
        path = os.path.join(args.results, f"rev_{tag}_summary.csv")
        if not os.path.exists(path):
            sys.exit(f"{path} not found. Stopping.")
        f = pd.read_csv(path)
        print(f"read {path}: {len(f):,} rows, seed {f.seed.iloc[0]}")
        frames.append(f)
    al = pd.concat(frames, ignore_index=True)
    stats = [c for c in ["marginal_inclusive", "marginal_R",
                         "frac_true_class_inf", "mean_set_size",
                         "mean_set_size_certified",
                         "mean_set_size_uncertified", "worst_cov",
                         "n_below_5pp", "worst_R_cov", "after1600_worst_cov",
                         "after3200_worst_cov", "after1600_marginal_inclusive",
                         "after3200_marginal_inclusive", "block_cov_min"]
             if c in al.columns]
    g = al.groupby(["axis", "method"], sort=False)
    out = g[stats].agg(["mean", "min", "max"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out["n_seeds"] = g.seed.nunique()
    out["seeds"] = g.seed.apply(lambda x: ",".join(map(str, sorted(set(x)))))
    out["worst_classes"] = g.worst_class.apply(
        lambda x: ",".join(sorted(set(map(str, x)))))
    for b in (1600, 3200):
        c = f"after{b}_worst_class"
        if c in al.columns:
            out[f"after{b}_worst_classes"] = g[c].apply(
                lambda x: ",".join(sorted(set(map(str, x)))))
    out = out.reset_index()

    # Seed-independent methods must be identical across seeds.
    dep = out.method.str.contains("random|budget|shuffled")
    spread = np.zeros(len(out), dtype=bool)
    for s in stats:
        d = (out[f"{s}_max"] - out[f"{s}_min"]).abs()
        spread |= (d > 1e-12).to_numpy()
    n_bad = int((spread & ~dep.to_numpy()).sum())
    print(f"seed-independent methods with any spread across seeds: {n_bad} "
          f"(of {int((~dep).sum())}); seed-dependent methods with spread: "
          f"{int((spread & dep.to_numpy()).sum())} of {int(dep.sum())}")
    if n_bad:
        sys.exit("A seed-independent method differs across seeds. Stopping.")

    # Exchangeable null next to every worst-class figure.
    nlp = os.path.join(args.results, f"rev_{tags[0]}_null.csv")
    nl = pd.read_csv(nlp) if os.path.exists(nlp) else None
    if nl is not None:
        print(f"read {nlp}: {len(nl):,} null draws")
        half_n = {a: int(v) for a, v in
                  nl[nl["eval"] == "undrawn"].groupby("axis").n.first().items()}
        extra = []
        for _, r in out.iterrows():
            n, how, col = null_key(r.method, r.axis, half_n)
            e = {"null_n": n, "null_eval": how, "null_compared_column": col}
            if n is not None and f"{col}_mean" in out.columns:
                w = nl[(nl.axis == r.axis) & (nl["n"] == n)
                       & (nl["eval"] == how)].worst_cov
                e["compared_value_mean_over_seeds"] = r[f"{col}_mean"]
                e.update(null_compare(r[f"{col}_mean"], w))
            extra.append(e)
        out = pd.concat([out, pd.DataFrame(extra)], axis=1)
    else:
        print(f"{nlp} not found: no null columns")
    path = os.path.join(args.results, f"rev_{args.tag}_seeds_summary.csv")
    out.to_csv(path, index=False)
    print(f"Wrote {path} ({len(out):,} rows)")
    if not args.no_plots and nl is not None:
        plot_budget(al, nl, args, report_gammas)


# ------------------------------------------------------------------ plots

# Reference categorical palette (dataviz skill, light mode), fixed order.
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
       "#6250d6", "#e34948"]
INK, INK2, GRID, NULLC = "#0b0b0b", "#52514e", "#e4e3df", "#c9c8c2"
MARK = ["o", "s", "D", "^", "v", "P", "X", "*"]


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def save(fig, args, name):
    os.makedirs(args.figs, exist_ok=True)
    for ext in ("png", "pdf"):
        p = os.path.join(args.figs, f"{args.tag}_{name}.{ext}")
        fig.savefig(p, dpi=200, bbox_inches="tight")
        print(f"Wrote {p}")
    plt.close(fig)


def plot_budget(al, nl, args, report_gammas):
    """Worst-class coverage on the later points t >= n, every method and
    seed, against the exchangeable random-n null at the same n."""
    plt.rcParams.update({"font.size": 9, "axes.labelcolor": INK,
                         "text.color": INK})
    axes = list(dict.fromkeys(al.axis))
    budgets = sorted(int(n) for n in nl[nl["eval"] == "later_undrawn"].n.unique())
    rows = []   # (label, method template, column template)
    rows.append(("static source, causal", "static_causalsource{n}_mondrian",
                 "worst_cov"))
    rows.append(("static target-only, first n", "static_target_first{n}_mondrian",
                 "worst_cov"))
    rows.append(("static target-only, random n\n(non-causal; 5 seeds)",
                 "static_target_random{n}_mondrian", "worst_cov"))
    for g in report_gammas:
        rows.append((f"ACI label-cond., n labels at\nrandom times, γ={g:g} "
                     "(5 seeds)", f"aci_classcond_source_g{g:g}_budget{{n}}",
                     "after{n}_worst_cov"))
    for g in report_gammas[:1]:
        rows.append((f"ACI label-cond., full\nfeedback, γ={g:g}",
                     f"aci_classcond_source_g{g:g}", "after{n}_worst_cov"))
    fig, axs = plt.subplots(len(budgets), len(axes),
                            figsize=(3.6 * len(axes), 2.6 * len(budgets) + 0.4),
                            sharex=True, sharey=True, squeeze=False)
    yy = np.arange(len(rows))[::-1]
    for r_, n in enumerate(budgets):
        for c_, axis in enumerate(axes):
            ax = axs[r_][c_]
            w = nl[(nl.axis == axis) & (nl["n"] == n)
                   & (nl["eval"] == "later_undrawn")].worst_cov
            if len(w):
                lo, md, hi = w.quantile([0.05, 0.5, 0.95])
                ax.axvspan(lo, hi, color=NULLC, alpha=0.55, lw=0,
                           label="exchangeable null, 5–95% (50 draws)")
                ax.axvline(md, color=INK2, lw=1.0,
                           label="exchangeable null, median")
            for i, (lab, mt, ct) in enumerate(rows):
                d = al[(al.axis == axis) & (al.method == mt.format(n=n))]
                col = ct.format(n=n)
                if d.empty or col not in d:
                    continue
                v = d[col].dropna().to_numpy()
                seed_dep = ("random" in mt) or ("budget" in mt)
                if not seed_dep:
                    v = np.unique(v)   # identical across seeds: draw once
                jit = np.linspace(-0.18, 0.18, len(v)) if len(v) > 1 else [0]
                ax.scatter(v, yy[i] + np.asarray(jit), s=30,
                           color=PAL[i % len(PAL)], marker=MARK[i % len(MARK)],
                           edgecolor="white", linewidth=0.8, zorder=3)
                # Under (I) a class with no finite threshold is covered
                # trivially and cannot be the worst class: say how many
                # classes with >= min_test points that hides.
                # Seed-dependent rows (sparse ACI, random n) are annotated
                # too, with the range over seeds (verifier fix: the note was
                # skipped for those rows).
                ic = col.replace("worst_cov", "n_classes_mostly_inf")
                if ic in d:
                    kk = d[ic].fillna(0).astype(int)
                    k_inf = int(kk.max())
                    if k_inf:
                        txt = (f"+{k_inf}" if kk.min() == k_inf
                               else f"+{int(kk.min())}–{k_inf}")
                        ax.annotate(f"{txt} w/o threshold",
                                    (v.min(), yy[i]), xytext=(0, -6),
                                    textcoords="offset points", fontsize=6.5,
                                    color=INK2, va="top", ha="center",
                                    annotation_clip=False)
            ax.axvline(0.9, color=INK, lw=0.9, ls="--")
            ax.set_title(f"{AXIS_LABEL[axis]}, n = {n:,}", fontsize=9.5)
            ax.set_yticks(yy)
            ax.set_yticklabels([r[0] for r in rows], fontsize=7.5)
            style(ax)
    fig.supxlabel("worst-class coverage (I) on the later points t ≥ n "
                  f"(classes with ≥{args.min_test} points, excl. "
                  f"{args.exclude}); '+k w/o threshold': classes with "
                  f"≥{args.min_test} points and no finite threshold",
                  fontsize=8.5, y=0.02)
    h, lab = axs[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, fontsize=7.5,
               frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, args, "budget")


def make_plots(sm, pc, bl, traces, axes, gammas, args, alpha, headline, ns,
               bounds, report_gammas):
    target = 1 - alpha
    plt.rcParams.update({"font.size": 9, "axes.labelcolor": INK,
                         "text.color": INK})
    g_show = report_gammas[0] if report_gammas else gammas[0]

    # 1. Local (block) coverage along the stream.
    series = [("static_source_mondrian", "static source (Table 1)", PAL[0])]
    series += [(f"aci_classcond_source_g{g:g}", f"ACI label-cond., γ={g:g}",
                PAL[2 + i]) for i, g in enumerate(report_gammas)]
    series += [(f"aci_marginal_source_g{g_show:g}",
                f"ACI marginal, γ={g_show:g}", PAL[1]),
               ("static_target_first3200_mondrian",
                "static target, first 3,200", PAL[4]),
               ("static_causalsource3200_mondrian",
                "static causal source, n=3,200", PAL[6])]
    fig, axs = plt.subplots(1, len(axes), figsize=(4.2 * len(axes), 3.3),
                            sharey=True, squeeze=False)
    for ax, axis in zip(axs[0], axes):
        full_src = sm[(sm.axis == axis) & (sm.method ==
                      "static_causalsource3200_mondrian")]
        for m, lab, col in series:
            if (m.startswith("static_causalsource") and len(full_src)
                    and bool(full_src.causal_source_is_full.iloc[0])):
                continue   # identical to the static source on this axis
            d = bl[(bl.axis == axis) & (bl.method == m)
                   & (bl.n >= args.block // 2)]
            if d.empty:
                continue
            ax.plot((d.t_start + d.t_end) / 2 / 1000, d.coverage, "-",
                    color=col, lw=1.6, label=lab, solid_capstyle="round")
        for t0, lab in bounds.get(axis, [])[1:]:
            ax.axvline(t0 / 1000, color=INK2, lw=0.7, ls=":")
            ax.text(t0 / 1000, 1.0, f" {lab}", fontsize=7, color=INK2,
                    va="top", ha="left")
        ax.axhline(target, color=INK, lw=1, ls="--")
        ax.set_title(AXIS_LABEL[axis], fontsize=10)
        ax.set_xlabel("target stream position (thousands, event-time order)")
        style(ax)
    axs[0][0].set_ylabel(f"coverage (I) per block of {args.block:,} points")
    handles = {}
    for ax in axs[0]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    fig.legend(list(handles.values()), list(handles.keys()),
               loc="lower center", ncol=3, fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    save(fig, args, "blocks")

    # 2. Worst class (>= min_test) and set size vs gamma, full feedback.
    fig, axs = plt.subplots(2, len(axes), figsize=(4.2 * len(axes), 5.6),
                            sharex=True, squeeze=False)
    combos = [("marginal", "source", PAL[1]), ("classcond", "source", PAL[2]),
              ("classcond", "source+window", PAL[6]),
              ("classcond", "window", PAL[4])]
    refs = [("static_source_mondrian", "static source", PAL[0], "-")]
    for c, axis in enumerate(axes):
        d = sm[(sm.axis == axis)]
        if ns is not None:
            h = ns[(ns.axis == axis) & (ns["eval"] == "undrawn")]
            if len(h):
                axs[0][c].axhspan(h.worst_p05.iloc[0], h.worst_p95.iloc[0],
                                  color=NULLC, alpha=0.55, lw=0,
                                  label="null, n=T/2, 5–95%")
        for var, cal, col in combos:
            e = d[(d.family == "aci") & (d.variant == var)
                  & (d.calib == cal)].sort_values("gamma")
            if e.empty:
                continue
            lab = f"ACI {('label-cond.' if var == 'classcond' else 'marginal')}, {cal}"
            axs[0][c].plot(e.gamma, e.worst_cov, "o-", color=col, lw=1.6,
                           ms=4, label=lab)
            axs[1][c].plot(e.gamma, e.mean_set_size, "o-", color=col, lw=1.6,
                           ms=4, label=lab)
            axs[1][c].plot(e.gamma, e.mean_set_size_certified, "o:",
                           color=col, lw=1.0, ms=3)
        for m, lab, col, ls in refs:
            e = d[d.method == m]
            if e.empty:
                continue
            axs[0][c].axhline(e.worst_cov.iloc[0], color=col, ls=ls, lw=1.2,
                              label=lab)
            axs[1][c].axhline(e.mean_set_size.iloc[0], color=col, ls=ls,
                              lw=1.2, label=lab)
        axs[0][c].axhline(target, color=INK, lw=0.8, ls="--")
        axs[0][c].set_title(AXIS_LABEL[axis], fontsize=10)
        axs[1][c].set_xscale("log")
        axs[1][c].set_xlabel("ACI step size γ")
        for r in range(2):
            style(axs[r][c])
    axs[0][0].set_ylabel(f"worst-class coverage (I)\n(≥{args.min_test} test pts)")
    axs[1][0].set_ylabel("mean set size (I), solid;\ncertified part, dotted")
    h, lab = axs[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    save(fig, args, "gamma")

    # 3. Running coverage of the headline worst class, per arrival of it.
    fig, axs = plt.subplots(1, len(axes), figsize=(4.2 * len(axes), 3.3),
                            sharey=True, squeeze=False)
    for ax, axis in zip(axs[0], axes):
        cname = headline[axis]
        k = CLASSES_22.index(cname)
        look = [(("full", g), f"ACI label-cond., full feedback, γ={g:g}",
                 PAL[2 + i]) for i, g in enumerate(report_gammas)]
        look += [(("sparse", g), f"ACI label-cond., {{b:,}} labels, γ={g:g}",
                  PAL[1 if i == 0 else 4]) for i, g in enumerate(report_gammas)]
        x0 = 10   # the first few arrivals are coin flips; start the axis here
        for (fb, g), lab, col in look:
            tr = traces.get((axis, fb, g))
            if tr is None:
                continue
            m = tr["y"] == k
            cv = tr["covered"][m].astype(float)
            n = np.arange(1, len(cv) + 1)
            run = np.cumsum(cv) / n
            ax.plot(n[x0 - 1:], run[x0 - 1:], "-", color=col, lw=1.6,
                    label=lab.format(b=tr["budget"] or 0))
        st = pc[(pc.axis == axis) & (pc.method == "static_source_mondrian")
                & (pc["class"] == cname)]
        if len(st):
            ax.axhline(st.coverage.iloc[0], color=PAL[0], lw=1.2,
                       label="static source")
        ax.axhline(target, color=INK, lw=1, ls="--")
        ax.set_xscale("log")
        ax.set_ylim(0.55, 1.01)
        ax.set_title(f"{AXIS_LABEL[axis]}: {cname}", fontsize=10)
        ax.set_xlabel(f"{cname} arrivals in the stream")
        style(ax)
    axs[0][0].set_ylabel("cumulative coverage of the class")
    h, lab = axs[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=7.5,
               frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    save(fig, args, "worstclass_running")


if __name__ == "__main__":
    main()
