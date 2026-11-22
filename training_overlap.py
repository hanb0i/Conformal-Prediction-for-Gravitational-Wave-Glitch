"""
Classifier identity and training-set overlap (revision task E6).

Reviewer XpHa asked which model produced the deposited Gravity Spy scores and
whether glitches from its training set are excluded, because uneven overlap
across detectors or runs would contribute to the apparent shift. Training
glitches are scored more confidently than other glitches of the same class
(item 5 below measures this), so they have a small nonconformity
A(x,y) = 1 - f_y(x). If training glitches sit mostly on one side of a split,
the calibration quantiles and the test coverage are both moved by training-set
membership, not by the deployment shift being measured.

What this script does
---------------------
1. Loads the public Gravity Spy training-set metadata (Zenodo 1476551 /
   1486046 = trainingset_v1d1, the set Glanzer et al. 2023 cite for the
   O1-O2 model; Zenodo 1476156 = trainingset_v1d0, the original
   Bahaadini et al. 2018 set). Fetch with fetch_data.py --only.
2. Joins them to data/analysis.pkl by gravityspy_id, and independently by
   ifo + |event_time difference| <= --time-tol (0.01 s), and reports both and
   how far they agree. Unmatched training rows are classified by reason using
   the raw release CSVs (id present in the release but dropped by
   build_dataset.py, or not in the release at all).
3. Rebuilds the agreement subset by exactly the code path of
   `cp_shift.py --truth agree --min-votes 5 --min-frac 0.8` (166,768 rows) and
   reports overlap by detector x run x class, overall and in the agreement
   subset, and on the calibration and test side of each of the four shifts.
4. Re-runs the paper's Table 1 (four axes, alpha = 0.1, A = 1 - f_y, bootstrap
   mode "both", same per-config RNG seeding as cp_shift.py) with the training
   glitches removed from both calibration and test, next to an unmodified
   baseline that must reproduce results/*_agree_ci.csv exactly.
5. Diagnostics that bear on "which model": whether the deposited O3 score
   columns behave like the 23-class O3 model (no None_of_the_Above output) or
   like the 22-class O1-O2 model; and whether training glitches really are
   scored more confidently than non-training glitches of the same class.
6. Because the O3 model's training set (Soni et al. 2021, 9,631 examples) is
   not public, a worst-case bound for the headline classes: drop the k
   lowest-nonconformity O3 calibration points of the class (the direction
   that most weakens an undercoverage claim) and recompute its coverage.

Conventions are those of cp_shift.py: quantiles are never clamped; a class
with ceil((n_k+1)(1-alpha)) > n_k has no threshold and its test points are
unservable; `marginal` excludes unservable points and `marginal_all` counts
them as misses. Nothing is dropped silently; row counts are printed at every
step.

Usage:
    python3 fetch_data.py --record 1476551 --dest data/training/v1d1 \\
        --only trainingset_v1d1_metadata.csv --max-bytes 50000000
    python3 fetch_data.py --record 1476156 --dest data/training/v1d0 \\
        --only trainingset_v1d0_metadata.csv --max-bytes 50000000
    python3 training_overlap.py --bootstrap 500 --seed 0
"""

import argparse
import glob
import os
import re
import sys

# The repo root holds the trusted analysis modules; downloaded files live in
# data/training/ and are never on sys.path, so this works under `python3 -I`.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cp_shift import (CLASSES_22, bootstrap_ci, nonconformity,  # noqa: E402
                      run_split)

# Classes the submitted paper marked with a dagger and left out of its
# worst-class rule; fixed here so that the submitted Table 1 is reproduced.
DROPPED = {"Koi_Fish", "Extremely_Loud", "1080Lines"}

# (key, column, calibration value, test value) -- the four Table 1 shifts, in
# the order and with the keys cp_shift.py uses, so the RNG seeding matches.
AXES = [("detector_h1_to_l1", "ifo", "H1", "L1"),
        ("detector_l1_to_h1", "ifo", "L1", "H1"),
        ("temporal_o3a_to_o3b", "run", "O3a", "O3b"),
        ("temporal_o1_to_o2", "run", "O1", "O2")]
AXIS_LABEL = {"detector_h1_to_l1": "H1->L1", "detector_l1_to_h1": "L1->H1",
              "temporal_o3a_to_o3b": "O3a->O3b", "temporal_o1_to_o2": "O1->O2"}

# Classes the paper quotes by name, per axis.
HEADLINE = [("detector_h1_to_l1", "Blip"),
            ("detector_h1_to_l1", "Power_Line"),
            ("detector_l1_to_h1", "Whistle"),
            ("temporal_o3a_to_o3b", "Low_Frequency_Lines"),
            ("temporal_o1_to_o2", "Low_Frequency_Burst")]

# GPS spans of the observing runs (start, end), used only to say where an
# unmatched training glitch falls in time. O1: 2015-09-12 to 2016-01-19;
# O2: 2016-11-30 to 2017-08-25; O3a: 2019-04-01 to 2019-10-01;
# O3b: 2019-11-01 to 2020-03-27.
RUN_SPANS = {"O1": (1126051217, 1137254417), "O2": (1164556817, 1187733618),
             "O3a": (1238166018, 1253977218), "O3b": (1256655618, 1269363618)}


def rule(title):
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}")


def which_span(t):
    for r, (a, b) in RUN_SPANS.items():
        if a <= t <= b:
            return r
    return "between/outside runs"


# ----------------------------------------------------------------- loading

def load_training(path, name):
    if not os.path.exists(path):
        sys.exit(f"{path} not found. Fetch it with fetch_data.py --only "
                 "(see the docstring). Stopping.")
    tr = pd.read_csv(path)
    need = ["gravityspy_id", "label", "sample_type"]
    miss = [c for c in need if c not in tr.columns]
    if miss:
        sys.exit(f"{path} missing columns {miss}. Stopping.")
    dup = int(tr.gravityspy_id.duplicated().sum())
    print(f"{name}: {len(tr):,} rows, {tr.gravityspy_id.nunique():,} unique "
          f"ids, {dup} duplicated ids")
    print(f"  sample_type: {tr.sample_type.value_counts().to_dict()}")
    if "ifo" in tr.columns:
        print(f"  ifo: {tr.ifo.value_counts().to_dict()}")
    if dup:
        sys.exit(f"{name}: duplicated gravityspy_id; refusing to guess. "
                 "Stopping.")
    return tr


def time_match(df, tr, tol):
    """
    For each training row, the analysis-table rows with the same ifo and
    |event_time difference| <= tol. Returns a list (one entry per training
    row) of arrays of analysis-table positional indices.
    """
    out = [np.empty(0, dtype=int)] * len(tr)
    for ifo, g in df.groupby("ifo"):
        pos = np.flatnonzero((df.ifo == ifo).to_numpy())
        t = df.event_time.to_numpy()[pos]
        order = np.argsort(t, kind="stable")
        ts, ps = t[order], pos[order]
        sel = np.flatnonzero((tr.ifo == ifo).to_numpy())
        tt = tr.event_time.to_numpy()[sel]
        lo = np.searchsorted(ts, tt - tol, side="left")
        hi = np.searchsorted(ts, tt + tol, side="right")
        for i, a, b in zip(sel, lo, hi):
            out[i] = ps[a:b]
    return out


def raw_release_ids(ml_dir):
    """gravityspy_id -> (file, rowsum of the 22 raw scores) for every row of
    the raw Zenodo 5649212 CSVs, to explain unmatched training rows."""
    frames = []
    for p in sorted(glob.glob(os.path.join(ml_dir, "*.csv"))):
        base = os.path.basename(p)
        if not re.match(r"^(H1|L1)_(O1|O2|O3a|O3b)\.csv$", base):
            continue
        d = pd.read_csv(p, usecols=["gravityspy_id"] + CLASSES_22,
                        low_memory=False)
        frames.append(pd.DataFrame({
            "gravityspy_id": d.gravityspy_id,
            "raw_file": base,
            "raw_rowsum": d[CLASSES_22].to_numpy(float).sum(axis=1)}))
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


def build_agreement_subset(df, args):
    """
    Exactly the filter sequence of cp_shift.py main() for
    --truth agree --min-votes M --min-frac F (no --runs, --ds-conf 0, no
    --drop-vote-ties), so row content AND row order match, which the
    bootstrap needs to reproduce the published intervals.
    """
    rule("AGREEMENT SUBSET (cp_shift.py --truth agree code path)")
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
    print(f"dropped {int((~inx).sum()):,} rows whose vol_label has no score "
          "column")
    df = df[inx].copy()
    df["truth"] = df["vol_label"]
    print(f"usable rows: {len(df):,}   classes present: {df.truth.nunique()}")
    return df


def axis_split(df, col, a, b):
    return df[df[col] == a], df[df[col] == b]


# ---------------------------------------------------------------- analysis

def summarize(key, cal, test, args, variant):
    """One Table 1 row plus its per-class table, cp_shift conventions."""
    res = run_split(cal, test, args.alpha, nonconformity)
    lo = hi = np.full(len(CLASSES_22), np.nan)
    m_lo = m_hi = np.nan
    if args.bootstrap:
        # Same seeding as cp_shift.run_and_record, so the baseline variant
        # reproduces results/*_agree_ci.csv to the last digit.
        rng = np.random.default_rng(
            args.seed + int.from_bytes(key.encode(), "little") % 10_000)
        lo, hi, m_lo, m_hi = bootstrap_ci(cal, test, args.alpha,
                                          args.bootstrap, rng, nonconformity,
                                          "both")
    target = 1 - args.alpha
    tab = pd.DataFrame({
        "axis": key, "variant": variant, "class": CLASSES_22,
        "n_cal": res["n_cal_per_class"], "n_test": res["support"],
        "quantile": res["quantiles"], "coverage": res["conditional"],
        "deviation": res["conditional"] - target, "ci_lo": lo, "ci_hi": hi})
    elig = tab[(tab.n_cal >= args.min_cal) & (tab.n_test >= args.min_test)
               & tab.coverage.notna() & ~tab["class"].isin(DROPPED)]
    worst = elig.sort_values("coverage").iloc[0] if len(elig) else None
    sup = tab[(tab.n_test >= args.min_support) & tab.coverage.notna()]
    row = {
        "axis": key, "shift": AXIS_LABEL[key], "variant": variant,
        "n_cal": res["n_cal"], "n_test": res["n_test"],
        "marginal": res["marginal"], "marginal_ci_lo": m_lo,
        "marginal_ci_hi": m_hi, "marginal_all": res["marginal_all"],
        "unservable_n": res["n_test_excluded_nan_q"],
        "unservable_frac": res["n_test_excluded_nan_q"] / res["n_test"],
        "classes_served": int((~np.isnan(res["quantiles"])).sum()),
        "unservable_classes": ";".join(
            f"{c}:{n}" for c, n, q in zip(CLASSES_22, res["support"],
                                          res["quantiles"])
            if n > 0 and np.isnan(q)),
        "avg_set_size": res["set_size"],
        "worst_class": worst["class"] if worst is not None else "",
        "worst_coverage": worst.coverage if worst is not None else np.nan,
        "worst_ci_lo": worst.ci_lo if worst is not None else np.nan,
        "worst_ci_hi": worst.ci_hi if worst is not None else np.nan,
        "worst_n_cal": worst.n_cal if worst is not None else np.nan,
        "worst_n_test": worst.n_test if worst is not None else np.nan,
        "n_classes_below_5pp": int(((sup.coverage - target) < -0.05).sum()),
        "n_classes_below_5pp_rule500": int(
            ((elig.coverage - target) < -0.05).sum()),
        "alpha": args.alpha, "seed": args.seed, "bootstrap": args.bootstrap,
        "bootstrap_mode": "both", "min_cal": args.min_cal,
        "min_test": args.min_test}
    return row, tab


def o3_bound(cal, test, cls, ks, args, train_col):
    """
    Worst case for the unpublished O3-model training set. Suppose up to k of
    the O3 calibration points of class `cls` were O3-model training glitches.
    Removing a calibration point below the class quantile raises it (more
    test coverage); removing one above it lowers it. The largest attainable
    quantile after removing at most k O3 points is therefore reached by
    removing the k' <= k O3 points with the smallest nonconformity, for the
    best k'. That maximum is the most an undercoverage claim for `cls` could
    be weakened. Training glitches on the TEST side would only lower
    coverage when removed (they are well fitted), so they cannot weaken the
    claim and are not modelled.
    """
    idx = CLASSES_22.index(cls)
    c = cal[cal.truth == cls]
    t = test[test.truth == cls]
    a_cal = nonconformity(c[CLASSES_22].to_numpy(float), idx)
    a_test = nonconformity(t[CLASSES_22].to_numpy(float), idx)
    is_o3 = c.run.isin(["O3a", "O3b"]).to_numpy()
    o3_pos = np.flatnonzero(is_o3)
    o3_sorted = o3_pos[np.argsort(a_cal[o3_pos], kind="stable")]

    def cov_after(kk):
        keep = np.ones(len(c), dtype=bool)
        keep[o3_sorted[:kk]] = False
        s_ = np.sort(a_cal[keep])
        n_k = len(s_)
        j = int(np.ceil((n_k + 1) * (1 - args.alpha)))
        q = s_[j - 1] if (n_k and j <= n_k) else np.nan
        cov = float((a_test <= q).mean()) if not np.isnan(q) else np.nan
        return q, cov, n_k

    kmax = min(max(ks), len(o3_pos))
    curve = [cov_after(kk) for kk in range(kmax + 1)]
    rows = []
    for k in ks:
        kk = min(k, len(o3_pos))
        covs = np.array([x[1] for x in curve[:kk + 1]], dtype=float)
        best = int(np.nanargmax(covs)) if np.isfinite(covs).any() else 0
        q_b, cov_b, n_b = curve[best]
        rows.append({"class": cls, "k_requested": k, "k_cap": kk,
                     "k_argmax": best,
                     "n_cal_o3_available": int(is_o3.sum()),
                     "n_cal_after": n_b, "n_test": len(t), "quantile": q_b,
                     "coverage_max": cov_b,
                     "coverage_at_k_cap": curve[kk][1],
                     "n_cal_in_v1d1": int(c[train_col].sum())})
    return rows


# ------------------------------------------------------------------ figure

# Rows shared by both panels: (axis, class or None for the whole split).
FIG_ROWS = [("detector_h1_to_l1", None), ("detector_h1_to_l1", "Power_Line"),
            ("detector_h1_to_l1", "Blip"), ("detector_l1_to_h1", None),
            ("detector_l1_to_h1", "Whistle"), ("temporal_o3a_to_o3b", None),
            ("temporal_o3a_to_o3b", "Low_Frequency_Lines"),
            ("temporal_o1_to_o2", None),
            ("temporal_o1_to_o2", "Low_Frequency_Burst"),
            ("temporal_o1_to_o2", "Blip"), ("temporal_o1_to_o2", "Power_Line")]


def make_figure(args):
    """
    (a) share of each calibration / test set that is a v1d1 training glitch;
    (b) coverage with 95% calibration+test bootstrap interval, as published
    (baseline) and with training glitches removed. Rows are shared.
    Palette: reference categorical slots 1-2 (validated light mode, CVD dE
    24.7), with marker shape as secondary encoding; neutrals for panel (a).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    P = lambda name: os.path.join(args.results, f"{args.tag}_{name}.csv")  # noqa: E731
    sp = pd.read_csv(P("overlap_splits"))
    t1 = pd.read_csv(P("table1"))
    pc = pd.read_csv(P("perclass"))
    ink, ink2, grid = "#0b0b0b", "#52514e", "#e4e3df"
    c_base, c_excl = "#2a78d6", "#eb6834"
    c_cal, c_test = "#52514e", "#b9b7b0"

    labels, fr, cov = [], [], []
    for key, cls in FIG_ROWS:
        # Whole-split rows: panel (a) is the share of the whole split; panel
        # (b) plots the served-only `marginal`, NOT `marginal_all` (verifier
        # fix: the old label "marginal (all classes)" read as marginal_all,
        # which is a different quantity).
        name = cls.replace("_", " ") if cls else "whole split"
        labels.append(f"{AXIS_LABEL[key].replace('->', ' → ')}  {name}")
        g = sp[(sp.axis == key) & (sp["class"] == (cls or "ALL"))]
        fr.append([float(g.loc[g.side == s_, "frac_v1d1"].iloc[0])
                   if (g.side == s_).any() else 0.0 for s_ in ("cal", "test")])
        row = []
        for v in ("baseline", "excl_v1d1"):
            if cls is None:
                r = t1[(t1.axis == key) & (t1.variant == v)].iloc[0]
                row.append((r.marginal, r.marginal_ci_lo, r.marginal_ci_hi))
            else:
                r = pc[(pc.axis == key) & (pc.variant == v)
                       & (pc["class"] == cls)].iloc[0]
                row.append((r.coverage, r.ci_lo, r.ci_hi))
        cov.append(row)
    fr, n = np.array(fr), len(FIG_ROWS)
    y = np.arange(n)[::-1].astype(float)

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": ink2,
                         "axes.labelcolor": ink, "xtick.color": ink2,
                         "ytick.color": ink, "pdf.fonttype": 42})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True,
                                 gridspec_kw={"width_ratios": [1, 1.5],
                                              "wspace": 0.06})
    fig.patch.set_facecolor("#fcfcfb")
    h = 0.34
    a1.barh(y + h / 2 + 0.01, 100 * fr[:, 0], height=h, color=c_cal,
            label="calibration side", edgecolor="#fcfcfb", linewidth=0.8)
    a1.barh(y - h / 2 - 0.01, 100 * fr[:, 1], height=h, color=c_test,
            label="test side", edgecolor="#fcfcfb", linewidth=0.8)
    for yi, (fc, ft) in zip(y, fr):
        for off, v in ((h / 2, fc), (-h / 2, ft)):
            a1.text(100 * v + 0.6, yi + off, f"{100 * v:.1f}%", va="center",
                    fontsize=6.5, color=ink2)
    a1.set_xlim(0, 43)
    a1.set_xlabel("v1d1 training glitches in the set (%)")
    a1.set_title("(a) training-set overlap", loc="left", fontsize=8.5,
                 color=ink)
    a1.legend(loc="center right", frameon=False, fontsize=7)

    a2.axvline(1 - args.alpha, color=ink2, ls=(0, (3, 2)), lw=0.9, zorder=1)
    a2.text(1 - args.alpha + 0.002, n - 0.35, "nominal 0.90", fontsize=6.5,
            color=ink2, va="bottom")
    for yi, row in zip(y, cov):
        for (m, lo, hi), dy, c, mk, lab in (
                (row[0], 0.17, c_base, "o", "as published"),
                (row[1], -0.17, c_excl, "s", "training glitches removed")):
            a2.hlines(yi + dy, lo, hi, color=c, lw=1.6, zorder=2)
            a2.plot(m, yi + dy, mk, ms=4.6, color=c, mec="#fcfcfb", mew=0.8,
                    zorder=3, label=lab if yi == y[0] else None)
    a2.set_xlim(0.64, 0.97)
    a2.set_xlabel("coverage (95% bootstrap interval, cal + test)\n"
                  "whole split = served-only marginal")
    a2.set_title("(b) coverage, agreement subset, \u03b1 = 0.1", loc="left",
                 fontsize=8.5, color=ink)
    a2.legend(loc="lower left", frameon=False, fontsize=7)

    for ax in (a1, a2):
        ax.set_facecolor("#fcfcfb")
        ax.grid(axis="x", color=grid, lw=0.6)
        ax.set_axisbelow(True)
        for sd in ("top", "right"):
            ax.spines[sd].set_visible(False)
        for b in (2.5, 4.5, 6.5):          # separators between shifts
            ax.axhline(n - 1 - b, color=grid, lw=0.6)
    a1.set_yticks(y)
    a1.set_yticklabels(labels)
    a1.tick_params(axis="y", length=0)
    a1.set_ylim(-0.6, n - 0.4)

    os.makedirs(args.figs, exist_ok=True)
    for ext in ("png", "pdf"):
        out = os.path.join(args.figs, f"E6_training_overlap.{ext}")
        fig.savefig(out, dpi=200, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"wrote {out}")
    plt.close(fig)


# --------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(
        description="Classifier identity and Gravity Spy training-set "
                    "overlap; Table 1 with training glitches excluded.")
    ap.add_argument("--data", default="data/analysis.pkl")
    ap.add_argument("--ds-labels", default="data/ds_labels.pkl")
    ap.add_argument("--train-v1d1",
                    default="data/training/v1d1/trainingset_v1d1_metadata.csv",
                    help="Zenodo 1476551/1486046 metadata (O1-O2 model)")
    ap.add_argument("--train-v1d0",
                    default="data/training/v1d0/trainingset_v1d0_metadata.csv",
                    help="Zenodo 1476156 metadata (Bahaadini et al. 2018)")
    ap.add_argument("--raw-ml-dir", default="data/ml",
                    help="raw Zenodo 5649212 CSVs, read only to explain "
                         "unmatched training rows; '' to skip")
    ap.add_argument("--results", default="results",
                    help="where the rev_E6_*.csv outputs are written")
    ap.add_argument("--ref-results", default="results",
                    help="where the published *_agree_ci.csv files live, "
                         "for the baseline reproduction check (read only)")
    ap.add_argument("--figs", default="figs_rev")
    ap.add_argument("--time-tol", type=float, default=0.01,
                    help="seconds; ifo + event_time fallback join tolerance")
    ap.add_argument("--min-votes", type=int, default=5)
    ap.add_argument("--min-frac", type=float, default=0.8)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--bootstrap", type=int, default=500)
    ap.add_argument("--min-cal", type=int, default=500,
                    help="worst-class rule: minimum calibration support")
    ap.add_argument("--min-test", type=int, default=500,
                    help="worst-class rule: minimum test support")
    ap.add_argument("--min-support", type=int, default=30,
                    help="test support for counting classes >5pp below")
    ap.add_argument("--o3-bound-k", default="150,300,600",
                    help="k values for the O3 worst-case bound")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="rev_E6")
    ap.add_argument("--figure-only", action="store_true",
                    help="only redraw figs_rev/E6_training_overlap.{png,pdf} "
                         "from the rev_E6_*.csv outputs of a previous run")
    args = ap.parse_args()

    if args.figure_only:
        make_figure(args)
        return

    print(f"seed = {args.seed}   alpha = {args.alpha}   "
          f"bootstrap = {args.bootstrap} (mode both)")
    os.makedirs(args.results, exist_ok=True)
    P = lambda name: os.path.join(args.results, f"{args.tag}_{name}.csv")  # noqa: E731

    # ------------------------------------------------------------ training
    rule("1. TRAINING-SET METADATA")
    v1 = load_training(args.train_v1d1, "trainingset_v1d1 (Zenodo 1476551)")
    v0 = load_training(args.train_v1d0, "trainingset_v1d0 (Zenodo 1476156)")
    print(f"v1d0 ids also in v1d1: {int(v0.gravityspy_id.isin(v1.gravityspy_id).sum()):,}"
          f" of {len(v0):,}")

    comp = []
    for name, tr in (("v1d1", v1), ("v1d0", v0)):
        ifo = tr["ifo"] if "ifo" in tr.columns else pd.Series("n/a",
                                                               index=tr.index)
        for (lab, i, st_), n in tr.assign(ifo_=ifo).groupby(
                ["label", "ifo_", "sample_type"]).size().items():
            comp.append({"set": name, "label": lab, "ifo": i,
                         "sample_type": st_, "n": int(n)})
    pd.DataFrame(comp).to_csv(P("training_sets"), index=False)
    print(f"wrote {P('training_sets')}")

    if not os.path.exists(args.data):
        sys.exit(f"{args.data} not found. Run build_dataset.py first.")
    df = pd.read_pickle(args.data)
    print(f"\nrows in analysis table: {len(df):,}")
    if df.gravityspy_id.duplicated().any():
        sys.exit("analysis table has duplicated gravityspy_id. Stopping.")

    # ---------------------------------------------------------------- join
    rule("2. JOIN: gravityspy_id, and ifo + event_time fallback")
    v1_id = v1.gravityspy_id.isin(df.gravityspy_id).to_numpy()
    v0_id = v0.gravityspy_id.isin(df.gravityspy_id).to_numpy()
    print(f"v1d1 by id: {int(v1_id.sum()):,} of {len(v1):,} matched")
    print(f"v1d0 by id: {int(v0_id.sum()):,} of {len(v0):,} matched")

    tm = time_match(df, v1, args.time_tol)
    n_tm = np.array([len(x) for x in tm])
    print(f"v1d1 by ifo + |dt| <= {args.time_tol}s: "
          f"{int((n_tm >= 1).sum()):,} rows with >= 1 match "
          f"({int((n_tm == 1).sum()):,} exactly one, "
          f"{int((n_tm > 1).sum()):,} more than one)")
    gid = df.gravityspy_id.to_numpy()
    same_id = np.array([v1.gravityspy_id.iat[i] in set(gid[x]) if len(x) else
                        False for i, x in enumerate(tm)])
    t_only = (n_tm >= 1) & ~v1_id
    id_only = v1_id & (n_tm == 0)
    t_other = (n_tm >= 1) & v1_id & ~same_id
    print(f"  time-matched and the matched row carries the same id: "
          f"{int(same_id.sum()):,}")
    print(f"  time-matched but id not in table: {int(t_only.sum()):,}")
    print(f"  id-matched but no time match:     {int(id_only.sum()):,}")
    print(f"  id-matched, time match is a different glitch: "
          f"{int(t_other.sum()):,}")
    time_rows = np.unique(np.concatenate([x for x in tm if len(x)])) \
        if (n_tm >= 1).any() else np.empty(0, dtype=int)

    df["in_v1d1"] = df.gravityspy_id.isin(v1.gravityspy_id)
    df["in_v1d1_time"] = False
    df.iloc[time_rows, df.columns.get_loc("in_v1d1_time")] = True
    df["in_v1d0"] = df.gravityspy_id.isin(v0.gravityspy_id)
    st = v1.set_index("gravityspy_id")
    df["v1d1_sample_type"] = df.gravityspy_id.map(st.sample_type)
    df["v1d1_label"] = df.gravityspy_id.map(st.label)
    df["in_v1d1_train_only"] = df.v1d1_sample_type.eq("train")
    df["in_any_public"] = df.in_v1d1 | df.in_v1d1_time | df.in_v1d0
    print(f"\nanalysis rows flagged: by v1d1 id {int(df.in_v1d1.sum()):,}; "
          f"by v1d1 time {int(df.in_v1d1_time.sum()):,}; "
          f"by v1d0 id {int(df.in_v1d0.sum()):,}; "
          f"union of all {int(df.in_any_public.sum()):,}")
    print(f"  v1d0 id matches that are not v1d1 id matches: "
          f"{int((df.in_v1d0 & ~df.in_v1d1).sum()):,}")
    print(f"  time matches that are not v1d1 id matches: "
          f"{int((df.in_v1d1_time & ~df.in_v1d1).sum()):,}")

    # Why are training rows unmatched?
    raw = raw_release_ids(args.raw_ml_dir) if args.raw_ml_dir else None
    um = v1[~v1_id].copy()
    um["gps_span"] = um.event_time.map(which_span)
    if raw is not None:
        rr = raw.drop_duplicates("gravityspy_id").set_index("gravityspy_id")
        um["in_raw_release"] = um.gravityspy_id.isin(rr.index)
        um["raw_rowsum"] = um.gravityspy_id.map(rr.raw_rowsum)
        zero_all = int((raw.raw_rowsum <= 0).sum())
        zero_tr = int(raw.loc[raw.raw_rowsum <= 0, "gravityspy_id"]
                      .isin(v1.gravityspy_id).sum())
        print(f"\nraw release rows: {len(raw):,}; rows with all-zero scores: "
              f"{zero_all}; of those, v1d1 training glitches: {zero_tr}")
    else:
        um["in_raw_release"] = np.nan
        um["raw_rowsum"] = np.nan
        zero_all = zero_tr = np.nan

    def reason(r):
        in_raw = (not pd.isna(r.in_raw_release)) and bool(r.in_raw_release)
        if in_raw and r.raw_rowsum <= 0:
            return "in release, all-zero scores, dropped by build_dataset"
        if in_raw:
            return "in release, dropped by build_dataset (other)"
        if r.gps_span == "between/outside runs":
            return "not in release: GPS time outside O1-O3b"
        return "not in release: GPS time inside a run"
    um["reason"] = um.apply(reason, axis=1)
    print("\nunmatched v1d1 rows by reason:")
    rs = um.groupby(["reason", "ifo", "gps_span"]).size().rename("n")
    print(rs.to_string())

    join_rows = [
        {"set": "v1d1", "metric": "rows", "value": len(v1)},
        {"set": "v1d1", "metric": "matched_by_id", "value": int(v1_id.sum())},
        {"set": "v1d1", "metric": f"matched_by_time_{args.time_tol}s",
         "value": int((n_tm >= 1).sum())},
        {"set": "v1d1", "metric": "time_match_same_id",
         "value": int(same_id.sum())},
        {"set": "v1d1", "metric": "time_only", "value": int(t_only.sum())},
        {"set": "v1d1", "metric": "id_only", "value": int(id_only.sum())},
        {"set": "v1d1", "metric": "time_match_multiple",
         "value": int((n_tm > 1).sum())},
        {"set": "v1d0", "metric": "rows", "value": len(v0)},
        {"set": "v1d0", "metric": "matched_by_id", "value": int(v0_id.sum())},
        {"set": "v1d0", "metric": "ids_also_in_v1d1",
         "value": int(v0.gravityspy_id.isin(v1.gravityspy_id).sum())},
        {"set": "analysis", "metric": "rows_flag_v1d1_id",
         "value": int(df.in_v1d1.sum())},
        {"set": "analysis", "metric": "rows_flag_v1d1_time",
         "value": int(df.in_v1d1_time.sum())},
        {"set": "analysis", "metric": "rows_flag_v1d0_id",
         "value": int(df.in_v1d0.sum())},
        {"set": "analysis", "metric": "rows_flag_union",
         "value": int(df.in_any_public.sum())},
        {"set": "raw_release", "metric": "rows_all_zero_scores",
         "value": zero_all},
        {"set": "raw_release", "metric": "all_zero_rows_in_v1d1",
         "value": zero_tr}]
    for (rsn, ifo, span), n in rs.items():
        join_rows.append({"set": "v1d1_unmatched",
                          "metric": f"{rsn} | {ifo} | {span}", "value": n})
    pd.DataFrame(join_rows).to_csv(P("training_join"), index=False)
    print(f"wrote {P('training_join')}")

    # ------------------------------------------------- O3 score provenance
    rule("3. WHICH MODEL PRODUCED THE DEPOSITED SCORES (all 676,560 rows)")
    prov = []
    for run, g in df.groupby("run"):
        prov += [
            {"diagnostic": "frac_ml_label_NOTA", "group": run,
             "value": float((g.ml_label == "None_of_the_Above").mean()),
             "n": len(g)},
            {"diagnostic": "frac_argmax22_NOTA", "group": run,
             "value": float((g.argmax22 == "None_of_the_Above").mean()),
             "n": len(g)},
            {"diagnostic": "mean_NOTA_score", "group": run,
             "value": float(g["None_of_the_Above"].mean()), "n": len(g)},
            {"diagnostic": "frac_ml_conf_eq_max22", "group": run,
             "value": float(g.conf_matches_max22.mean()), "n": len(g)},
            {"diagnostic": "frac_argmax22_eq_ml_label", "group": run,
             "value": float((g.argmax22 == g.ml_label).mean()), "n": len(g)},
            {"diagnostic": "n_ml_label_NOTA", "group": run,
             "value": int((g.ml_label == "None_of_the_Above").sum()),
             "n": len(g)}]
    o3 = df[df.run.isin(["O3a", "O3b"])]
    for lab in ("Fast_Scattering", "Blip_Low_Frequency"):
        s = o3[o3.ml_label == lab]
        vc = s.argmax22.value_counts(normalize=True)
        for c, v in vc.head(6).items():
            prov.append({"diagnostic": f"argmax22_given_ml_label={lab}",
                         "group": c, "value": float(v), "n": len(s)})
    s = o3[o3.ml_label.isin(CLASSES_22)
           & (o3.ml_label != "None_of_the_Above")]
    prov.append({"diagnostic": "O3_argmax22_eq_ml_label_when_ml_label_in_21",
                 "group": "O3", "value": float((s.argmax22 == s.ml_label)
                                               .mean()), "n": len(s)})
    s = o3[(o3.ml_label == "Scattered_Light")
           & (o3.argmax22 == "Extremely_Loud")]
    for ifo, n in s.ifo.value_counts().items():
        prov.append({"diagnostic": "O3_ml_SL_but_argmax22_ExtremelyLoud",
                     "group": ifo, "value": int(n), "n": len(s)})
    prov = pd.DataFrame(prov)
    prov.to_csv(P("o3_score_provenance"), index=False)
    print(prov.to_string(index=False))
    print(f"wrote {P('o3_score_provenance')}")

    # -------------------------------------------------- overlap, all rows
    rule("4. OVERLAP BY DETECTOR x RUN, ALL ROWS")
    runs = ["O1", "O2", "O3a", "O3b"]
    ov = []

    def ifo_run_rows(d, scope):
        for (ifo, run), g in d.groupby(["ifo", "run"]):
            ov.append({
                "scope": scope, "ifo": ifo, "run": run, "n_rows": len(g),
                "n_v1d1": int(g.in_v1d1.sum()),
                "n_v1d1_train": int(g.v1d1_sample_type.eq("train").sum()),
                "n_v1d1_validation": int(
                    g.v1d1_sample_type.eq("validation").sum()),
                "n_v1d1_test": int(g.v1d1_sample_type.eq("test").sum()),
                "n_v1d1_time": int(g.in_v1d1_time.sum()),
                "n_v1d0": int(g.in_v1d0.sum()),
                "n_union": int(g.in_any_public.sum()),
                "frac_v1d1": float(g.in_v1d1.mean())})
        for ifo, g in d.groupby("ifo"):
            ov.append({"scope": scope, "ifo": ifo, "run": "ALL",
                       "n_rows": len(g), "n_v1d1": int(g.in_v1d1.sum()),
                       "n_v1d1_train": int(g.v1d1_sample_type.eq("train").sum()),
                       "n_v1d1_validation": int(
                           g.v1d1_sample_type.eq("validation").sum()),
                       "n_v1d1_test": int(g.v1d1_sample_type.eq("test").sum()),
                       "n_v1d1_time": int(g.in_v1d1_time.sum()),
                       "n_v1d0": int(g.in_v1d0.sum()),
                       "n_union": int(g.in_any_public.sum()),
                       "frac_v1d1": float(g.in_v1d1.mean())})

    ifo_run_rows(df, "all_rows")
    tab = df.groupby(["ifo", "run"]).agg(n=("in_v1d1", "size"),
                                         v1d1=("in_v1d1", "sum"))
    tab["frac"] = tab.v1d1 / tab.n
    print(tab.to_string())

    cls_rows = []
    for (ifo, run, lab), n in (df[df.in_v1d1]
                               .groupby(["ifo", "run", "v1d1_label"]).size()
                               .items()):
        cls_rows.append({"scope": "all_rows", "ifo": ifo, "run": run,
                         "class": lab, "class_source": "v1d1_label",
                         "n_rows": np.nan, "n_v1d1": int(n), "frac": np.nan})

    # ----------------------------------------------- agreement subset
    agree = build_agreement_subset(df, args)
    if len(agree) != 166_768:
        print(f"!!! agreement subset has {len(agree):,} rows, expected "
              "166,768 (paper). Numbers below are NOT comparable. !!!")
    else:
        print("sanity check: 166,768 rows, matches the paper")

    rule("5. OVERLAP IN THE AGREEMENT SUBSET")
    ifo_run_rows(agree, "agreement")
    tab = agree.groupby(["ifo", "run"]).agg(n=("in_v1d1", "size"),
                                            v1d1=("in_v1d1", "sum"))
    tab["frac"] = tab.v1d1 / tab.n
    print(tab.to_string())
    print(f"agreement subset total v1d1: {int(agree.in_v1d1.sum()):,} of "
          f"{len(agree):,} ({100 * agree.in_v1d1.mean():.2f}%)")
    lab_ok = agree.loc[agree.in_v1d1, "v1d1_label"] == \
        agree.loc[agree.in_v1d1, "truth"]
    print(f"v1d1 label == agreement truth on overlapping rows: "
          f"{int(lab_ok.sum()):,} of {len(lab_ok):,}")
    pd.DataFrame(ov).to_csv(P("overlap_ifo_run"), index=False)
    print(f"wrote {P('overlap_ifo_run')}")

    for (ifo, run, lab), g in agree.groupby(["ifo", "run", "truth"]):
        cls_rows.append({"scope": "agreement", "ifo": ifo, "run": run,
                         "class": lab, "class_source": "truth (vol_label)",
                         "n_rows": len(g), "n_v1d1": int(g.in_v1d1.sum()),
                         "frac": float(g.in_v1d1.mean()),
                         "n_v1d1_label_eq_truth": int(
                             (g.in_v1d1 & (g.v1d1_label == g.truth)).sum())})
    cls_df = pd.DataFrame(cls_rows)
    cls_df.to_csv(P("overlap_class"), index=False)
    print(f"wrote {P('overlap_class')}")
    big = cls_df[(cls_df.scope == "agreement") & (cls_df.n_v1d1 > 0)]
    print("\nagreement subset, (ifo, run, class) cells with any v1d1 rows, "
          "largest training fraction first:")
    print(big.sort_values("frac", ascending=False)
          [["ifo", "run", "class", "n_rows", "n_v1d1", "frac"]]
          .head(25).to_string(index=False))

    # ------------------------------------------------ overlap per split
    rule("6. OVERLAP ON CALIBRATION AND TEST SIDES OF EACH SHIFT")
    sp = []
    for key, col, a, b in AXES:
        cal, test = axis_split(agree, col, a, b)
        for side, d in (("cal", cal), ("test", test)):
            sp.append({"axis": key, "shift": AXIS_LABEL[key], "side": side,
                       "class": "ALL", "n": len(d),
                       "n_v1d1": int(d.in_v1d1.sum()),
                       "frac_v1d1": float(d.in_v1d1.mean())})
            for lab, g in d.groupby("truth"):
                sp.append({"axis": key, "shift": AXIS_LABEL[key],
                           "side": side, "class": lab, "n": len(g),
                           "n_v1d1": int(g.in_v1d1.sum()),
                           "frac_v1d1": float(g.in_v1d1.mean())})
        print(f"{AXIS_LABEL[key]:<10} cal {int(cal.in_v1d1.sum()):>6,} of "
              f"{len(cal):>7,} ({100 * cal.in_v1d1.mean():5.2f}%)   test "
              f"{int(test.in_v1d1.sum()):>6,} of {len(test):>7,} "
              f"({100 * test.in_v1d1.mean():5.2f}%)")
    sp = pd.DataFrame(sp)
    sp.to_csv(P("overlap_splits"), index=False)
    print(f"wrote {P('overlap_splits')}")
    for key, cls in HEADLINE:
        r = sp[(sp.axis == key) & (sp["class"] == cls)]
        print(f"  {AXIS_LABEL[key]:<10}{cls:<22}" + "   ".join(
            f"{s.side} {s.n_v1d1:,}/{s.n:,} ({100 * s.frac_v1d1:.1f}%)"
            for s in r.itertuples()))

    # ---------------------------------------- are training glitches easier?
    rule("7. NONCONFORMITY OF TRAINING vs NON-TRAINING GLITCHES "
         "(agreement subset, O1+O2)")
    tv = []
    o12 = agree[agree.run.isin(["O1", "O2"])]
    S = o12[CLASSES_22].to_numpy(float)
    yi = o12.truth.map({c: i for i, c in enumerate(CLASSES_22)}).to_numpy()
    a_true = 1.0 - S[np.arange(len(S)), yi]
    o12 = o12.assign(a_true=a_true, top1=(o12.argmax22 == o12.truth))
    for (ifo, run, lab), g in o12.groupby(["ifo", "run", "truth"]):
        t, n = g[g.in_v1d1], g[~g.in_v1d1]
        if len(t) == 0:
            continue
        tv.append({"ifo": ifo, "run": run, "class": lab,
                   "n_train": len(t), "n_nontrain": len(n),
                   "median_A_train": float(t.a_true.median()),
                   "median_A_nontrain": float(n.a_true.median())
                   if len(n) else np.nan,
                   "q90_A_train": float(t.a_true.quantile(0.9)),
                   "q90_A_nontrain": float(n.a_true.quantile(0.9))
                   if len(n) else np.nan,
                   "top1_acc_train": float(t.top1.mean()),
                   "top1_acc_nontrain": float(n.top1.mean())
                   if len(n) else np.nan})
    for lab_ifo, g in o12.groupby(["ifo"]):
        t, n = g[g.in_v1d1], g[~g.in_v1d1]
        tv.append({"ifo": lab_ifo[0], "run": "O1+O2", "class": "ALL",
                   "n_train": len(t), "n_nontrain": len(n),
                   "median_A_train": float(t.a_true.median()),
                   "median_A_nontrain": float(n.a_true.median()),
                   "q90_A_train": float(t.a_true.quantile(0.9)),
                   "q90_A_nontrain": float(n.a_true.quantile(0.9)),
                   "top1_acc_train": float(t.top1.mean()),
                   "top1_acc_nontrain": float(n.top1.mean())})
    # Training-split membership vs exemplar selection: v1d1 glitches in its
    # 'test' split (assumed not used to fit the CNN) against its 'train' split.
    o12["grp"] = np.where(o12.in_v1d1, "v1d1_" + o12.v1d1_sample_type.astype(str),
                          "not_in_v1d1")
    for (ifo, grp), g in o12.groupby(["ifo", "grp"]):
        tv.append({"ifo": ifo, "run": "O1+O2", "class": f"ALL|{grp}",
                   "n_train": len(g) if grp != "not_in_v1d1" else 0,
                   "n_nontrain": len(g) if grp == "not_in_v1d1" else 0,
                   "median_A_train": float(g.a_true.median()),
                   "q90_A_train": float(g.a_true.quantile(0.9)),
                   "top1_acc_train": float(g.top1.mean())})
    # Same, restricted to class mix held fixed: per class, v1d1 test vs train
    for (lab, grp), g in o12[o12.in_v1d1].groupby(["truth", "grp"]):
        tv.append({"ifo": "H1+L1", "run": "O1+O2", "class": f"{lab}|{grp}",
                   "n_train": len(g), "n_nontrain": 0,
                   "median_A_train": float(g.a_true.median()),
                   "q90_A_train": float(g.a_true.quantile(0.9)),
                   "top1_acc_train": float(g.top1.mean())})
    tv = pd.DataFrame(tv)
    tv.to_csv(P("train_vs_nontrain"), index=False)
    print(tv.round(4).to_string(index=False))
    print(f"wrote {P('train_vs_nontrain')}")

    # --------------------------------------------- Table 1, with exclusion
    rule("8. TABLE 1 WITH TRAINING GLITCHES EXCLUDED FROM CAL AND TEST")
    variants = [("baseline", None),
                ("excl_v1d1", "in_v1d1"),
                ("excl_v1d1_train_split_only", "in_v1d1_train_only")]
    # Fallback/sensitivity exclusion sets are run only if they differ from
    # the primary one; otherwise the identity is reported, not re-run.
    for name, col in (("excl_v1d1_id_or_time", None),
                      ("excl_public_union", "in_any_public")):
        if col is None:
            agree["in_v1d1_id_or_time"] = agree.in_v1d1 | agree.in_v1d1_time
            col = "in_v1d1_id_or_time"
        if (agree[col] != agree.in_v1d1).any():
            variants.append((name, col))
        else:
            print(f"{name}: identical to excl_v1d1 on the agreement subset "
                  f"({int(agree[col].sum()):,} rows); not re-run")

    t1, pcs = [], []
    for key, col, a, b in AXES:
        cal0, test0 = axis_split(agree, col, a, b)
        for vname, flag in variants:
            if flag is None:
                cal, test = cal0, test0
            else:
                cal, test = cal0[~cal0[flag]], test0[~test0[flag]]
            print(f"{AXIS_LABEL[key]:<10}{vname:<28} cal {len(cal):>7,} "
                  f"(removed {len(cal0) - len(cal):,})  test {len(test):>7,} "
                  f"(removed {len(test0) - len(test):,})")
            row, tab = summarize(key, cal, test, args, vname)
            row["n_cal_removed"] = len(cal0) - len(cal)
            row["n_test_removed"] = len(test0) - len(test)
            t1.append(row)
            pcs.append(tab)
    t1 = pd.DataFrame(t1)
    pcs = pd.concat(pcs, ignore_index=True)
    t1.to_csv(P("table1"), index=False)
    pcs.to_csv(P("perclass"), index=False)
    print(f"wrote {P('table1')} and {P('perclass')}")

    # Baseline must reproduce the published CSVs exactly.
    rule("9. BASELINE REPRODUCES results/*_agree_ci.csv ?")
    repro = []
    for key, *_ in AXES:
        ref_p = os.path.join(args.ref_results, f"{key}_agree_ci.csv")
        if not os.path.exists(ref_p):
            print(f"{ref_p} missing; cannot check")
            continue
        ref = pd.read_csv(ref_p)
        mine = pcs[(pcs.axis == key) & (pcs.variant == "baseline")]
        m = ref.merge(mine, on="class", suffixes=("_ref", "_new"))
        d = {c: float(np.nanmax(np.abs(m[f"{c}_ref"] - m[f"{c}_new"])))
             for c in ("n_cal", "n_test", "coverage", "ci_lo", "ci_hi")}
        print(f"{key:<22} max |diff|: " + ", ".join(f"{k} {v:.2e}"
                                                     for k, v in d.items()))
        repro.append({"axis": key, **{f"maxabs_{k}": v for k, v in d.items()}})
    ref_s = os.path.join(args.ref_results, "summary_agree_ci.csv")
    if os.path.exists(ref_s):
        rs_ = pd.read_csv(ref_s).set_index("config")
        for r in t1[t1.variant == "baseline"].itertuples():
            print(f"{r.axis:<22} marginal ref {rs_.loc[r.axis, 'marginal']:.6f}"
                  f" new {r.marginal:.6f}; CI ref "
                  f"[{rs_.loc[r.axis, 'marginal_ci_lo']:.4f}, "
                  f"{rs_.loc[r.axis, 'marginal_ci_hi']:.4f}] new "
                  f"[{r.marginal_ci_lo:.4f}, {r.marginal_ci_hi:.4f}]")
    pd.DataFrame(repro).to_csv(P("baseline_repro"), index=False)

    # ------------------------------------------------------- comparisons
    rule("10. CHANGES: excl_v1d1 minus baseline")
    show = ["shift", "variant", "n_cal", "n_test", "marginal",
            "marginal_ci_lo", "marginal_ci_hi", "marginal_all",
            "unservable_frac", "worst_class", "worst_coverage", "worst_ci_lo",
            "worst_ci_hi", "worst_n_cal", "worst_n_test",
            "n_classes_below_5pp"]
    print(t1[show].round(4).to_string(index=False))

    hl = []
    for key, cls in HEADLINE:
        for vname, _ in variants:
            r = pcs[(pcs.axis == key) & (pcs.variant == vname)
                    & (pcs["class"] == cls)].iloc[0]
            hl.append({"axis": key, "shift": AXIS_LABEL[key], "class": cls,
                       "variant": vname, "n_cal": r.n_cal,
                       "n_test": r.n_test, "quantile": r["quantile"],
                       "coverage": r.coverage, "ci_lo": r.ci_lo,
                       "ci_hi": r.ci_hi})
    hl = pd.DataFrame(hl)
    base = hl[hl.variant == "baseline"].set_index(["axis", "class"])
    hl["delta_vs_baseline"] = [
        r.coverage - base.loc[(r.axis, r["class"]), "coverage"]
        for _, r in hl.iterrows()]
    hl.to_csv(P("headline"), index=False)
    print("\nHeadline classes:")
    print(hl.round(4).to_string(index=False))
    print(f"wrote {P('headline')}")

    # all eligible classes: per-class change
    b = pcs[pcs.variant == "baseline"].set_index(["axis", "class"])
    e = pcs[pcs.variant == "excl_v1d1"].set_index(["axis", "class"])
    dd = b[["n_cal", "n_test", "coverage"]].join(
        e[["n_cal", "n_test", "coverage", "ci_lo", "ci_hi"]],
        lsuffix="_base", rsuffix="_excl")
    dd["delta"] = dd.coverage_excl - dd.coverage_base
    dd = dd.reset_index()
    dd.to_csv(P("perclass_delta"), index=False)
    elig = dd[(dd.n_cal_base >= args.min_cal) & (dd.n_test_base >= args.min_test)
              & dd.coverage_base.notna()]
    print("\nPer-class coverage change for classes with >= "
          f"{args.min_cal} cal and >= {args.min_test} test points:")
    print(elig.round(4).to_string(index=False))
    print(f"max |delta| over these: {elig.delta.abs().max():.4f}")

    # Where does a change in the served-only marginal come from? Per class:
    # change in covered test points and in served test points. Exclusion can
    # move `marginal` for reasons other than better coverage -- a class can
    # become unservable (leaving the denominator) or keep so few calibration
    # points that its threshold is near-trivial -- so the decomposition and a
    # marginal over classes served by BOTH variants are reported.
    rule("10b. DECOMPOSITION OF THE MARGINAL CHANGE (excl_v1d1 vs baseline)")
    dec, common = [], []
    for key, *_ in AXES:
        bb = pcs[(pcs.axis == key) & (pcs.variant == "baseline")] \
            .set_index("class")
        ee = pcs[(pcs.axis == key) & (pcs.variant == "excl_v1d1")] \
            .set_index("class")
        for c in CLASSES_22:
            sb, se = bb.loc[c, "coverage"], ee.loc[c, "coverage"]
            served_b = int(bb.loc[c, "n_test"]) if not np.isnan(sb) else 0
            served_e = int(ee.loc[c, "n_test"]) if not np.isnan(se) else 0
            hits_b = int(round(sb * served_b)) if served_b else 0
            hits_e = int(round(se * served_e)) if served_e else 0
            dec.append({"axis": key, "shift": AXIS_LABEL[key], "class": c,
                        "n_cal_base": int(bb.loc[c, "n_cal"]),
                        "n_cal_excl": int(ee.loc[c, "n_cal"]),
                        "served_base": served_b, "served_excl": served_e,
                        "hits_base": hits_b, "hits_excl": hits_e,
                        "d_hits": hits_e - hits_b,
                        "d_served": served_e - served_b,
                        "cov_base": sb, "cov_excl": se})
        d = pd.DataFrame([r for r in dec if r["axis"] == key])
        both = d[(d.served_base > 0) & (d.served_excl > 0)]
        mb = both.hits_base.sum() / both.served_base.sum()
        me = both.hits_excl.sum() / both.served_excl.sum()
        common.append({"axis": key, "shift": AXIS_LABEL[key],
                       "n_classes_served_both": len(both),
                       "marginal_common_base": mb,
                       "marginal_common_excl": me,
                       "delta_common": me - mb})
        print(f"{AXIS_LABEL[key]:<10} marginal over the {len(both)} classes "
              f"served by both variants: {mb:.4f} -> {me:.4f} "
              f"({me - mb:+.4f})")
        big_ = d[(d.d_hits != 0) | (d.d_served != 0)].copy()
        big_["impact"] = (big_.d_hits.abs() + big_.d_served.abs())
        print(big_.sort_values("impact", ascending=False)
              [["class", "n_cal_base", "n_cal_excl", "served_base",
                "served_excl", "cov_base", "cov_excl", "d_hits",
                "d_served"]].head(8).round(4).to_string(index=False))
    pd.DataFrame(dec).to_csv(P("marginal_decomposition"), index=False)
    pd.DataFrame(common).to_csv(P("marginal_common"), index=False)
    print(f"wrote {P('marginal_decomposition')} and {P('marginal_common')}")

    # --------------------------------------------- O3 worst-case bound
    rule("11. WORST-CASE BOUND FOR THE UNPUBLISHED O3 TRAINING SET")
    ks = [int(k) for k in args.o3_bound_k.split(",") if k.strip()]
    bd = []
    for key, cls in HEADLINE:
        _, col, a, b_ = next(x for x in AXES if x[0] == key)
        cal, test = axis_split(agree, col, a, b_)
        cal, test = cal[~cal.in_v1d1], test[~test.in_v1d1]
        for r in o3_bound(cal, test, cls, [0] + ks, args, "in_v1d1"):
            r.update({"axis": key, "shift": AXIS_LABEL[key],
                      "base": "excl_v1d1"})
            bd.append(r)
    bd = pd.DataFrame(bd)
    bd.to_csv(P("o3_bound"), index=False)
    print(bd[["shift", "class", "k_requested", "k_cap", "k_argmax",
              "n_cal_o3_available", "n_cal_after", "n_test", "quantile",
              "coverage_max", "coverage_at_k_cap"]].round(4)
          .to_string(index=False))
    print(f"wrote {P('o3_bound')}")

    rule("12. FIGURE")
    make_figure(args)


if __name__ == "__main__":
    main()
