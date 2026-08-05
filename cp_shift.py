"""
Mondrian split conformal prediction on Gravity Spy under distribution shift.

Configurations
--------------
  control_natural      pooled, random 50/50 split, natural class prior
  control_1500         pooled, random 50/50 split, 1500/class (Malz et al. protocol)
  detector_h1_to_l1    calibrate on Hanford, test on Livingston
  temporal_o3a_to_o3b  calibrate on O3a, test on O3b

Truth label (--truth)
---------------------
  vol    volunteer plurality vote, Zenodo 13904422.  NON-CIRCULAR.  Default.
  final  final_label from Zenodo 5911227.  Fuses volunteer votes WITH the ML
         posterior, so coverage against it is OPTIMISTICALLY BIASED. Any
         observed coverage collapse is therefore a LOWER BOUND on the true one.
  ml     ml_label.  Fully circular PLUMBING CHECK ONLY, never a result.

Run build_dataset.py first to produce data/analysis.pkl.

Usage:
    python cp_shift.py --truth vol --bootstrap 1000 --seed 0
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLASSES_22 = [
    "1080Lines", "1400Ripples", "Air_Compressor", "Blip", "Chirp",
    "Extremely_Loud", "Helix", "Koi_Fish", "Light_Modulation",
    "Low_Frequency_Burst", "Low_Frequency_Lines", "No_Glitch",
    "None_of_the_Above", "Paired_Doves", "Power_Line", "Repeating_Blips",
    "Scattered_Light", "Scratchy", "Tomte", "Violin_Mode",
    "Wandering_Line", "Whistle",
]

# "agree" uses vol_label, which is by construction identical to ds_label22 on
# the subset it selects -- the point is the subset, not the column.
TRUTH_COL = {"vol": "vol_label", "final": "final_label", "ml": "ml_label",
             "ds": "ds_label22", "agree": "vol_label"}

CIRCULARITY = {
    "vol": "NON-CIRCULAR (volunteer plurality vote, independent of the ML score)",
    "final": "PARTLY CIRCULAR (final_label fuses volunteer votes with the ML "
             "posterior; coverage is optimistically biased and any collapse is "
             "a LOWER BOUND)",
    "ml": "FULLY CIRCULAR (ml_label is the model's own prediction) -- "
          "PLUMBING CHECK ONLY, NOT A RESULT",
    "ds": "NON-CIRCULAR (Dawid-Skene posterior over volunteer votes only; the "
          "model sees no ML score at any point)",
    "agree": "NON-CIRCULAR, and the most conservative label available: only "
             "glitches where naive plurality and the Dawid-Skene posterior "
             "pick the SAME class. Immune to the failure modes of either "
             "aggregation scheme (FINDINGS.md section 16.3)",
}


# ------------------------------------------------------- conformal prediction

def nonconformity(scores, class_idx):
    """Baseline measure A(x,y) = 1 - f_y(x)."""
    return 1.0 - scores[:, class_idx]


def nonconformity_aps(scores, class_idx):
    """
    Adaptive Prediction Sets (Romano, Sesia & Candes 2020), deterministic form:
    A(x,y) = sum of all scores strictly greater than f_y(x), plus f_y(x) --
    the total probability mass accumulated when sweeping labels from most to
    least likely and stopping at y.

    The randomized variant subtracts u * f_y(x) for u ~ U(0,1) to get exact
    marginal coverage. We use the deterministic version: it is slightly
    conservative but reproducible, which matters more here than exactness,
    and any conservatism biases AGAINST finding a coverage collapse.
    """
    f_y = scores[:, class_idx]
    greater = scores > f_y[:, None]
    return (scores * greater).sum(axis=1) + f_y


MEASURES = {"baseline": nonconformity, "aps": nonconformity_aps}


def mondrian_quantiles(cal_scores, cal_labels, n_classes, alpha,
                       measure=nonconformity):
    """
    Label-conditional (Mondrian) calibration: one quantile per class.

    q[k] is the ceil((n_k+1)(1-alpha))-th smallest nonconformity score among
    calibration points whose TRUE label is k. If that index exceeds n_k, the
    guarantee is unattainable at this alpha and q[k] is NaN -- never clamped to
    the maximum score, which would fake a valid threshold.
    """
    q = np.full(n_classes, np.nan)
    n_cal = np.zeros(n_classes, dtype=int)
    for k in range(n_classes):
        mask = cal_labels == k
        n_k = int(mask.sum())
        n_cal[k] = n_k
        if n_k == 0:
            continue
        j = int(np.ceil((n_k + 1) * (1 - alpha)))
        if j > n_k:
            continue
        q[k] = np.sort(measure(cal_scores[mask], k))[j - 1]
    return q, n_cal


def coverage(test_scores, test_labels, q, n_classes, measure=nonconformity):
    """
    Realized label-conditional and marginal coverage.

    Covered means the TRUE label is in the prediction set, i.e. its
    nonconformity is <= that class's quantile. The comparison must be
    non-strict: the split-conformal set is {y : A(x,y) <= q}. Gravity Spy
    scores contain exact ties at 0 and 1, so a strict `<` both breaks the
    finite-sample guarantee and can drive coverage to 0 for a well-separated
    class whose quantile lands exactly on 0.
    """
    cond = np.full(n_classes, np.nan)
    support = np.zeros(n_classes, dtype=int)
    covered = np.zeros(len(test_labels), dtype=bool)

    for k in range(n_classes):
        mask = test_labels == k
        support[k] = int(mask.sum())
        if support[k] == 0 or np.isnan(q[k]):
            continue
        hit = measure(test_scores[mask], k) <= q[k]
        cond[k] = hit.mean()
        covered[mask] = hit

    # TWO CONVENTIONS, both returned, because they are not interchangeable and
    # mixing them silently corrupts cross-method comparisons (FINDINGS 10.3).
    #   `marginal`     EXCLUDES test points whose class has no attainable
    #                  quantile -- coverage among points the method can serve.
    #   `marginal_all` counts those points as misses -- coverage over every
    #                  test point, which is what weighted_cp.py reports.
    # They diverge exactly when the unservable fraction is large: in the L1->H1
    # run the unweighted estimator is 0.9105 under the first and 0.8474 under
    # the second. Comparisons against weighted estimators must use
    # `marginal_all`; the historical numbers in this project use `marginal`.
    valid = ~np.isnan(q[test_labels])
    marginal = covered[valid].mean() if valid.any() else np.nan
    marginal_all = covered.mean() if len(covered) else np.nan
    return cond, marginal, support, int((~valid).sum()), marginal_all


def avg_set_size(test_scores, q, measure=nonconformity):
    """Mean labels per prediction set, over classes with a finite quantile."""
    finite = np.flatnonzero(~np.isnan(q))
    if finite.size == 0:
        return np.nan
    inset = np.column_stack([measure(test_scores, k) <= q[k] for k in finite])
    return inset.sum(axis=1).mean()


def run_split(cal, test, alpha, measure=nonconformity):
    idx = {c: i for i, c in enumerate(CLASSES_22)}
    n_classes = len(CLASSES_22)

    cal_s = cal[CLASSES_22].to_numpy(float)
    cal_y = cal["truth"].map(idx).to_numpy(int)
    test_s = test[CLASSES_22].to_numpy(float)
    test_y = test["truth"].map(idx).to_numpy(int)

    q, n_cal = mondrian_quantiles(cal_s, cal_y, n_classes, alpha, measure)
    cond, marg, support, excluded, marg_all = coverage(test_s, test_y, q,
                                                       n_classes, measure)

    return {"quantiles": q, "conditional": cond, "marginal": marg,
            "marginal_all": marg_all,
            "support": support, "n_cal_per_class": n_cal,
            "set_size": avg_set_size(test_s, q, measure),
            "n_cal": len(cal), "n_test": len(test),
            "n_test_excluded_nan_q": excluded}


def bootstrap_ci(cal, test, alpha, n_boot, rng, measure=nonconformity,
                 mode="both"):
    """
    Percentile CI on per-class and marginal coverage.

    mode="test"  resample the test set only, holding the calibration quantiles
                 fixed. This is uncertainty in realized coverage GIVEN the
                 calibration, and it is too narrow for classes with few
                 calibration points, where the quantile itself is the dominant
                 source of error.
    mode="both"  additionally resample the calibration set within each class
                 (n_k held fixed, the standard nonparametric bootstrap for an
                 order statistic) and recompute the quantile every replicate.
                 This is the honest interval for a small-support class.

    Only the nonconformity of each point's TRUE label is ever needed, so it is
    precomputed once; replicates are then pure index arithmetic.
    """
    if mode not in ("test", "both"):
        sys.exit(f"Unknown bootstrap mode {mode!r}.")

    idx = {c: i for i, c in enumerate(CLASSES_22)}
    n_classes = len(CLASSES_22)

    cal_s = cal[CLASSES_22].to_numpy(float)
    cal_y = cal["truth"].map(idx).to_numpy(int)
    test_s = test[CLASSES_22].to_numpy(float)
    test_y = test["truth"].map(idx).to_numpy(int)

    q0, _ = mondrian_quantiles(cal_s, cal_y, n_classes, alpha, measure)

    # Nonconformity of the true label, per test point.
    test_nc = np.empty(len(test_y))
    for k in range(n_classes):
        m = test_y == k
        if m.any():
            test_nc[m] = measure(test_s[m], k)

    # Sorted calibration nonconformity per class, and the order-statistic index.
    cal_nc, jstar = [], np.zeros(n_classes, dtype=int)
    for k in range(n_classes):
        m = cal_y == k
        s = np.sort(measure(cal_s[m], k)) if m.any() else np.empty(0)
        cal_nc.append(s)
        j = int(np.ceil((len(s) + 1) * (1 - alpha)))
        jstar[k] = j if (len(s) and j <= len(s)) else -1

    draws = np.full((n_boot, n_classes), np.nan)
    marg = np.full(n_boot, np.nan)
    n = len(test_y)
    for b in range(n_boot):
        if mode == "both":
            q = np.full(n_classes, np.nan)
            for k in range(n_classes):
                if jstar[k] < 0:
                    continue
                nk = len(cal_nc[k])
                samp = cal_nc[k][rng.integers(0, nk, nk)]
                q[k] = np.partition(samp, jstar[k] - 1)[jstar[k] - 1]
        else:
            q = q0

        take = rng.integers(0, n, n)
        yy, nc = test_y[take], test_nc[take]
        qy = q[yy]
        hit = nc <= qy
        valid = ~np.isnan(qy)

        sup = np.bincount(yy, minlength=n_classes)
        hits = np.bincount(yy, weights=hit, minlength=n_classes)
        with np.errstate(invalid="ignore", divide="ignore"):
            cond = np.where(sup > 0, hits / np.maximum(sup, 1), np.nan)
        cond[np.isnan(q)] = np.nan
        draws[b] = cond
        marg[b] = hit[valid].mean() if valid.any() else np.nan

    with np.errstate(invalid="ignore"):
        lo = np.nanpercentile(draws, 2.5, axis=0)
        hi = np.nanpercentile(draws, 97.5, axis=0)
        m_lo, m_hi = np.nanpercentile(marg, [2.5, 97.5])
    return lo, hi, m_lo, m_hi


def subsample_per_class(df, n_per_class, seed):
    """Malz et al. protocol: cap every class at n_per_class rows."""
    parts = [g.sample(n=min(len(g), n_per_class), random_state=seed)
             for _, g in df.groupby("truth", sort=True)]
    return pd.concat(parts).sample(frac=1.0, random_state=seed)


# -------------------------------------------------------------------- reporting

def to_frame(res, alpha, lo=None, hi=None):
    target = 1 - alpha
    return pd.DataFrame({
        "class": CLASSES_22,
        "n_cal": res["n_cal_per_class"],
        "n_test": res["support"],
        "quantile": res["quantiles"],
        "coverage": res["conditional"],
        "deviation": res["conditional"] - target,
        "ci_lo": lo if lo is not None else np.nan,
        "ci_hi": hi if hi is not None else np.nan,
    })


def report(name, res, alpha, tab, min_support):
    target = 1 - alpha
    print(f"\n{'='*80}\n{name}\n{'='*80}")
    print(f"calibration n = {res['n_cal']:,}   test n = {res['n_test']:,}")
    print(f"test points whose class quantile is NaN (excluded from marginal): "
          f"{res['n_test_excluded_nan_q']:,}")
    print(f"target coverage    {target:.3f}")
    print(f"MARGINAL coverage  {res['marginal']:.4f}  "
          f"(deviation {res['marginal'] - target:+.4f})")
    print(f"avg set size       {res['set_size']:.3f} labels")
    print(f"\n{'class':<22}{'n_cal':>8}{'n_test':>9}{'cover':>9}{'dev':>9}   95% CI")
    print("-" * 80)
    for _, r in tab.sort_values("n_test", ascending=False).iterrows():
        if r.n_test < min_support or np.isnan(r.coverage):
            continue
        ci = "" if np.isnan(r.ci_lo) else f"   [{r.ci_lo:.3f}, {r.ci_hi:.3f}]"
        flag = "  <<<" if abs(r.coverage - target) > 0.05 else ""
        print(f"{r['class']:<22}{r.n_cal:>8,}{r.n_test:>9,}{r.coverage:>9.4f}"
              f"{r.deviation:>+9.4f}{ci}{flag}")
    sk = tab[(tab.n_test < min_support) | tab.coverage.isna()]
    if len(sk):
        print(f"({len(sk)} classes omitted: n_test < {min_support} or quantile "
              f"unattainable) -> {', '.join(sk['class'])}")


def plot(control_tab, treat_tab, alpha, out, min_support, treat_label, subtitle):
    target = 1 - alpha
    m = control_tab.merge(treat_tab, on="class", suffixes=("_c", "_t"))
    m = m[(m.n_test_c >= min_support) & (m.n_test_t >= min_support)
          & m.coverage_c.notna() & m.coverage_t.notna()]
    m = m.sort_values("coverage_t")
    if m.empty:
        print("Nothing to plot: no class clears the support threshold.")
        return

    y = np.arange(len(m))
    fig, ax = plt.subplots(figsize=(8.5, max(4, 0.36 * len(m))))
    ax.axvline(target, color="k", ls="--", lw=1.2, label=f"nominal {target:.2f}")
    for i, (_, r) in enumerate(m.iterrows()):
        ax.plot([r.coverage_c, r.coverage_t], [i, i],
                color="gray", lw=1.0, alpha=0.55, zorder=1)
    if m.ci_lo_t.notna().any():
        ax.hlines(y, m.ci_lo_t, m.ci_hi_t, color="C1", lw=1.4, alpha=0.8, zorder=2)
    ax.scatter(m.coverage_c, y, s=46, color="C0", label="pooled control", zorder=3)
    ax.scatter(m.coverage_t, y, s=46, marker="s", color="C1",
               label=treat_label, zorder=3)

    ax.set_yticks(y)
    ax.set_yticklabels([f"{c}  ({n:,})" for c, n in
                        zip(m["class"], m.n_test_t)], fontsize=8)
    ax.set_xlabel("realized label-conditional coverage")
    ax.set_title(f"Mondrian CP coverage under detector shift "
                 f"($\\alpha$ = {alpha})\n{subtitle}", fontsize=10)
    # Top rows sit at high coverage, so the upper-left corner is the only
    # region guaranteed clear of markers.
    ax.legend(loc="upper left", fontsize=8, framealpha=0.95)
    ax.set_ylim(-0.8, len(m) - 0.2)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    print(f"\nWrote {out}")


# ------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/analysis.pkl")
    ap.add_argument("--results", default="results")
    ap.add_argument("--truth", default="vol",
                    choices=["vol", "final", "ml", "ds", "agree"],
                    help="'ds' uses the Dawid-Skene argmax from "
                         "data/ds_labels.pkl instead of the naive plurality. "
                         "Within the mv5/mf0.8 filter only ~3.5%% of labels "
                         "differ, so it is a robustness check rather than a "
                         "different experiment.")
    ap.add_argument("--ds-labels", default="data/ds_labels.pkl")
    ap.add_argument("--ds-conf", type=float, default=0.0,
                    help="minimum DS posterior on the argmax, for --truth ds")
    ap.add_argument("--runs", default="",
                    help="comma-separated observing runs to keep, e.g. "
                         "'O1,O2'. The O3 score columns are inconsistent with "
                         "ml_confidence (label_mapping.md sec 2), so O1+O2 is "
                         "the clean-posterior subset.")
    ap.add_argument("--min-votes", type=int, default=2,
                    help="minimum volunteer votes for --truth vol")
    ap.add_argument("--measure", default="baseline",
                    choices=sorted(MEASURES),
                    help="nonconformity measure")
    ap.add_argument("--min-frac", type=float, default=0.0,
                    help="minimum volunteer plurality fraction. Volunteer "
                         "labels are noisier at L1 than H1 (0.734 vs 0.803 "
                         "mean agreement), which is a confound for the "
                         "detector experiment; raising this matches label "
                         "quality across detectors.")
    ap.add_argument("--drop-vote-ties", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--cal-frac", type=float, default=0.5)
    ap.add_argument("--bootstrap", type=int, default=0)
    ap.add_argument("--bootstrap-mode", default="both",
                    choices=["test", "both"],
                    help="'both' resamples calibration as well as test, and is "
                         "the honest interval for small-support classes")
    ap.add_argument("--min-support", type=int, default=30)
    ap.add_argument("--per-class", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="coverage_shift.png")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    print(f"seed = {args.seed}   alpha = {args.alpha}   truth = {args.truth}")
    print(f"CIRCULARITY: {CIRCULARITY[args.truth]}")
    if args.truth == "ml":
        print("\n" + "!" * 80)
        print("  ml_label is the model's own output. PLUMBING CHECK ONLY.")
        print("!" * 80)

    if not os.path.exists(args.data):
        sys.exit(f"{args.data} not found. Run build_dataset.py first.")
    df = pd.read_pickle(args.data)
    print(f"\nrows in analysis table: {len(df):,}")

    if args.runs:
        want = [r.strip() for r in args.runs.split(",") if r.strip()]
        have = sorted(df.run.unique())
        missing = [r for r in want if r not in have]
        if missing:
            sys.exit(f"--runs names runs not in the table: {missing}. "
                     f"Available: {have}. Stopping.")
        n0 = len(df)
        df = df[df.run.isin(want)].copy()
        print(f"--runs {want}: kept {len(df):,} of {n0:,} rows")

    if args.truth in ("ds", "agree"):
        if not os.path.exists(args.ds_labels):
            sys.exit(f"{args.ds_labels} not found. Run label_model.py first.")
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
        print(f"dropped {n1 - len(df):,} rows whose DS argmax is a "
              "volunteer-only class with no score column "
              "(this cut is NOT detector-neutral -- label_mapping.md sec 3.1)")
        if args.ds_conf > 0:
            n2 = len(df)
            df = df[df.ds_conf22 >= args.ds_conf]
            print(f"dropped {n2 - len(df):,} rows with DS confidence "
                  f"< {args.ds_conf}")
        if args.truth == "agree":
            n3 = len(df)
            df = df[df.vol_label == df.ds_label22].copy()
            print(f"dropped {n3 - len(df):,} rows where plurality and DS "
                  f"disagree; {len(df):,} remain "
                  f"({100 * len(df) / n3:.1f}% agreement)")
            q = df.groupby("ifo").size()
            print("  agreement subset by detector: "
                  + ", ".join(f"{k} {v:,}" for k, v in q.items()))

    col = TRUTH_COL[args.truth]
    if col not in df.columns:
        sys.exit(f"Truth column {col!r} absent from {args.data}. Stopping.")

    sel = df[col].notna()
    print(f"rows with {col}: {int(sel.sum()):,}")
    df = df[sel].copy()

    # The vote-count / plurality-fraction filters define the SAMPLE and are
    # applied under --truth ds too: the DS run is a label-robustness check, so
    # it has to hold the sample fixed and vary only the label.
    if args.truth in ("vol", "ds", "agree"):
        n0 = len(df)
        df = df[df.vol_votes >= args.min_votes]
        print(f"dropped {n0 - len(df):,} rows with < {args.min_votes} "
              f"volunteer votes")
        if args.drop_vote_ties:
            n1 = len(df)
            df = df[df.vol_ntop == 1]
            print(f"dropped {n1 - len(df):,} rows with a tied plurality")
        if args.min_frac > 0:
            n2 = len(df)
            df = df[df.vol_frac >= args.min_frac]
            print(f"dropped {n2 - len(df):,} rows with plurality fraction "
                  f"< {args.min_frac}")
            q = df.groupby("ifo").vol_frac.mean()
            print("  post-filter mean plurality fraction by detector: "
                  + ", ".join(f"{k} {v:.3f}" for k, v in q.items()))

    inx = df[col].isin(CLASSES_22)
    if not inx.all():
        drop = df.loc[~inx, col].value_counts()
        print(f"\ndropped {int((~inx).sum()):,} rows whose {col} has no score "
              f"column (see label_mapping.md):")
        print(drop.to_string())
    df = df[inx].copy()
    df["truth"] = df[col]
    print(f"\nusable rows: {len(df):,}   classes present: {df.truth.nunique()}")

    os.makedirs(args.results, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    target = 1 - args.alpha
    configs = {}

    measure = MEASURES[args.measure]
    print(f"nonconformity measure: {args.measure}")

    def run_and_record(key, name, cal, test, treat_label=None):
        if len(cal) == 0 or len(test) == 0:
            sys.exit(f"{key}: empty calibration or test split. Stopping.")
        res = run_split(cal, test, args.alpha, measure)
        lo = hi = None
        res["marginal_ci"] = (np.nan, np.nan)
        if args.bootstrap:
            rng = np.random.default_rng(
                args.seed + int.from_bytes(key.encode(), "little") % 10_000)
            lo, hi, m_lo, m_hi = bootstrap_ci(cal, test, args.alpha,
                                              args.bootstrap, rng, measure,
                                              args.bootstrap_mode)
            res["marginal_ci"] = (m_lo, m_hi)
        tab = to_frame(res, args.alpha, lo, hi)
        report(name, res, args.alpha, tab, args.min_support)
        tab.to_csv(os.path.join(args.results, f"{key}{tag}.csv"), index=False)
        configs[key] = {"name": name, "res": res, "tab": tab,
                        "treat_label": treat_label}

    # ---- CONTROL, natural prior
    sh = df.sample(frac=1.0, random_state=args.seed)
    cut = int(args.cal_frac * len(sh))
    run_and_record("control_natural",
                   "CONTROL: pooled random split, natural prior",
                   sh.iloc[:cut], sh.iloc[cut:])

    # ---- CONTROL, 1500/class (Malz et al.)
    sub = subsample_per_class(df, args.per_class, args.seed)
    cut_s = int(args.cal_frac * len(sub))
    run_and_record("control_1500",
                   f"CONTROL: pooled random split, {args.per_class}/class "
                   "(Malz et al. protocol)",
                   sub.iloc[:cut_s], sub.iloc[cut_s:])

    # ---- TREATMENT 1: detector shift, both directions
    h1, l1 = df[df.ifo == "H1"], df[df.ifo == "L1"]
    if h1.empty or l1.empty:
        sys.exit(f"Detector split empty. ifo values: {df.ifo.unique()}")
    run_and_record("detector_h1_to_l1", "TREATMENT: calibrate H1, test L1",
                   h1, l1, "H1 cal -> L1 test")
    run_and_record("detector_l1_to_h1",
                   "TREATMENT: calibrate L1, test H1 (reverse direction)",
                   l1, h1, "L1 cal -> H1 test")

    # ---- TREATMENT 2: temporal shift
    # O3a->O3b is the headline temporal axis but both sides are the
    # inconsistent with ml_confidence in O3 (label_mapping.md section 2).
    # O1->O2 is the clean control for that caveat: ml_confidence equals
    # max(22 cols) for 100% of rows in both runs, so the deposited scores
    # ARE the model posterior there.
    for key, a, b in (("temporal_o3a_to_o3b", "O3a", "O3b"),
                      ("temporal_o1_to_o2", "O1", "O2")):
        ca, te = df[df.run == a], df[df.run == b]
        if ca.empty or te.empty:
            # If --runs deliberately excluded one side, skip loudly and carry
            # on; the other configs are still valid. Without --runs an empty
            # split means the table is wrong, so still stop.
            msg = (f"Temporal split {key} empty ({a}: {len(ca):,}, "
                   f"{b}: {len(te):,}). runs present: {sorted(df.run.unique())}")
            if args.runs:
                print(f"SKIPPING {msg} -- excluded by --runs {args.runs}")
                continue
            sys.exit(msg)
        run_and_record(key, f"TREATMENT: calibrate {a}, test {b}",
                       ca, te, f"{a} cal -> {b} test")

    # ---- summary
    rows = []
    for key, c in configs.items():
        r = c["res"]
        mlo, mhi = r["marginal_ci"]
        rows.append({"config": key, "name": c["name"], "n_cal": r["n_cal"],
                     "n_test": r["n_test"], "marginal": r["marginal"],
                     "marginal_ci_lo": mlo, "marginal_ci_hi": mhi,
                     "deviation": r["marginal"] - target,
                     "avg_set_size": r["set_size"],
                     # Test points whose class has no attainable quantile: CP
                     # cannot emit a prediction set for them at all. They are
                     # excluded from `marginal`, so this must be read alongside
                     # it -- see FINDINGS.md section 12 (class emergence).
                     "unservable_n": r["n_test_excluded_nan_q"],
                     "unservable_frac": r["n_test_excluded_nan_q"] / r["n_test"],
                     "classes_served": int((~np.isnan(r["quantiles"])).sum()),
                     "truth_source": col, "circularity": CIRCULARITY[args.truth],
                     "min_votes": args.min_votes if args.truth == "vol" else "",
                     "min_frac": args.min_frac, "seed": args.seed,
                     "alpha": args.alpha, "measure": args.measure,
                     "bootstrap": args.bootstrap,
                     "bootstrap_mode": args.bootstrap_mode})
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(args.results, f"summary{tag}.csv"), index=False)

    print(f"\n{'='*80}\nSUMMARY  (truth = {col}; {CIRCULARITY[args.truth]})\n{'='*80}")
    print(summary[["config", "n_cal", "n_test", "marginal", "deviation",
                   "avg_set_size", "unservable_frac",
                   "classes_served"]].round(4).to_string(index=False))

    # ---- label-shift isolation
    dn = configs["control_natural"]["res"]["marginal"]
    ds = configs["control_1500"]["res"]["marginal"]
    print(f"\nNatural prior vs {args.per_class}/class subsample:")
    print(f"  marginal {dn:.4f} vs {ds:.4f}   difference {dn - ds:+.4f}")

    # ---- gate
    ctrl = configs["control_natural"]["tab"]
    gate_rows = []
    for key in ("detector_h1_to_l1", "detector_l1_to_h1",
                "temporal_o3a_to_o3b", "temporal_o1_to_o2"):
        if key not in configs:          # skipped by --runs, reported above
            continue
        tr = configs[key]["tab"]
        m = ctrl.merge(tr, on="class", suffixes=("_c", "_t"))
        m = m[(m.n_test_t >= args.min_support) & m.coverage_t.notna()
              & m.coverage_c.notna()]
        m = m.assign(drop=m.coverage_t - m.coverage_c).sort_values("drop")
        m.to_csv(os.path.join(args.results, f"delta_{key}{tag}.csv"), index=False)
        print(f"\nLargest per-class coverage drops vs control -- {key}:")
        for _, r in m.head(5).iterrows():
            ci = ("" if np.isnan(r.ci_lo_t)
                  else f"  CI [{r.ci_lo_t:.3f}, {r.ci_hi_t:.3f}]")
            print(f"  {r['class']:<22}{r['drop']:>+8.4f}  "
                  f"cov {r.coverage_t:.4f}{ci}  n_test {r.n_test_t:,}")
        marg = configs[key]["res"]["marginal"]
        worst = (m.coverage_t - target).min() if len(m) else 0.0
        gate = bool(abs(marg - target) > 0.03 or worst < -0.05)
        n_below = int(((m.coverage_t - target) < -0.05).sum())
        print(f"  marginal {marg:.4f} ({marg - target:+.4f}); worst class "
              f"deviation {worst:+.4f}; {n_below} classes >5pp below nominal"
              f"  ->  {'PASS' if gate else 'NO SIGNAL'}")
        gate_rows.append({"config": key, "marginal": marg,
                          "marginal_deviation": marg - target,
                          "worst_class_deviation": worst,
                          "n_classes_below_nominal_5pp": n_below,
                          "gate": "PASS" if gate else "NO SIGNAL"})
    pd.DataFrame(gate_rows).to_csv(
        os.path.join(args.results, f"gate{tag}.csv"), index=False)

    plot(ctrl, configs["detector_h1_to_l1"]["tab"], args.alpha, args.out,
         args.min_support, "H1 cal -> L1 test",
         f"truth = {col} ({args.truth}); seed {args.seed}; "
         f"n_test = {configs['detector_h1_to_l1']['res']['n_test']:,}")


if __name__ == "__main__":
    main()
