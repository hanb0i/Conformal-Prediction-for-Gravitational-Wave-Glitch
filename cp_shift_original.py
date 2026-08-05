"""
Mondrian split conformal prediction on Gravity Spy under detector shift.

Day-7 gate experiment:
  CONTROL    calibrate and test on a pooled, randomly split sample  (reproduces Malz et al. 2025)
  TREATMENT  calibrate on Hanford (H1), test on Livingston (L1)     (the new experiment)

If per-class coverage curves separate between CONTROL and TREATMENT,
the project is alive.

Data: Gravity Spy ML classification release (Glanzer et al.), Zenodo, CSV per run.
Requires columns for: detector/ifo, per-class ML confidence scores, and a label.
Column names vary between releases, so inspect first with --inspect.

Usage:
    python cp_shift.py --inspect data/                # see what columns exist
    python cp_shift.py --data data/ --alpha 0.1       # run the experiment
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# The 22-class taxonomy of the O1/O2 ML release. O3 adds classes and drops
# None_of_the_Above; see the label-mapping table before crossing runs.
CLASSES_22 = [
    "1080Lines", "1400Ripples", "Air_Compressor", "Blip", "Chirp",
    "Extremely_Loud", "Helix", "Koi_Fish", "Light_Modulation",
    "Low_Frequency_Burst", "Low_Frequency_Lines", "No_Glitch",
    "None_of_the_Above", "Paired_Doves", "Power_Line", "Repeating_Blips",
    "Scattered_Light", "Scratchy", "Tomte", "Violin_Mode",
    "Wandering_Line", "Whistle",
]

# Candidate names for the truth-label column, most preferred first.
# NOTE ON CIRCULARITY: `final_label` combines volunteer AND ML classifications,
# so the ML score is an input to the label it will be scored against. Coverage
# measured against it is optimistically biased. Prefer a volunteer-only label
# if the newer volunteer release has the per-class volume. See proposal R1.
LABEL_CANDIDATES = ["final_label", "true_label", "gravityspy_label", "ml_label"]
IFO_CANDIDATES = ["ifo", "detector", "IFO", "Detector"]


# ---------------------------------------------------------------- data loading

def load(data_dir):
    """Concatenate every CSV under data_dir, tagging each row with its source file."""
    paths = sorted(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True))
    if not paths:
        sys.exit(f"No CSVs found under {data_dir}")
    frames = []
    for p in paths:
        df = pd.read_csv(p, low_memory=False)
        df["_source"] = os.path.basename(p)
        frames.append(df)
        print(f"  loaded {os.path.basename(p):50s} {len(df):>8,} rows")
    return pd.concat(frames, ignore_index=True)


def inspect(data_dir):
    """Print columns and candidate matches so you can see what you actually have."""
    df = load(data_dir)
    print(f"\nTotal rows: {len(df):,}")
    print(f"\nColumns ({len(df.columns)}):")
    for c in df.columns:
        print(f"  {c}")

    score_cols = [c for c in CLASSES_22 if c in df.columns]
    print(f"\nClass-score columns matched: {len(score_cols)}/22")
    if missing := set(CLASSES_22) - set(score_cols):
        print(f"  missing: {sorted(missing)}")

    for name, cands in [("label", LABEL_CANDIDATES), ("detector", IFO_CANDIDATES)]:
        found = [c for c in cands if c in df.columns]
        print(f"{name} column candidates present: {found or 'NONE'}")

    for c in IFO_CANDIDATES:
        if c in df.columns:
            print(f"\nDetector counts ({c}):")
            print(df[c].value_counts().to_string())
            break

    for c in LABEL_CANDIDATES:
        if c in df.columns:
            print(f"\nClass counts ({c}):")
            print(df[c].value_counts().to_string())
            break


def resolve(df):
    """Pick the label and detector columns, and the score matrix columns."""
    label_col = next((c for c in LABEL_CANDIDATES if c in df.columns), None)
    ifo_col = next((c for c in IFO_CANDIDATES if c in df.columns), None)
    score_cols = [c for c in CLASSES_22 if c in df.columns]

    if label_col is None:
        sys.exit("No label column found. Run --inspect and update LABEL_CANDIDATES.")
    if ifo_col is None:
        sys.exit("No detector column found. Run --inspect and update IFO_CANDIDATES.")
    if len(score_cols) < 10:
        sys.exit(f"Only {len(score_cols)} class-score columns found. Run --inspect.")

    if label_col == "ml_label":
        print("\n  WARNING: falling back to ml_label as truth. This is fully")
        print("  circular (the label IS the model's argmax) and only valid as a")
        print("  plumbing check, never as a reported result.\n")

    df = df.dropna(subset=score_cols + [label_col, ifo_col]).copy()
    df = df[df[label_col].isin(score_cols)]  # drop labels outside the score taxonomy
    return df, label_col, ifo_col, score_cols


# ------------------------------------------------------- conformal prediction

def nonconformity(scores, class_idx):
    """Baseline measure A(x,y) = 1 - f_y(x). Optimal for F1 and set size per Malz et al."""
    return 1.0 - scores[:, class_idx]


def mondrian_quantiles(cal_scores, cal_labels, n_classes, alpha):
    """
    Label-conditional (Mondrian) calibration: one quantile per class.

    Returns q[k] = the ceil((N_k+1)(1-alpha))-th smallest nonconformity score
    among calibration points whose TRUE label is k. Classes with too few
    calibration points to support the requested alpha get NaN.
    """
    q = np.full(n_classes, np.nan)
    for k in range(n_classes):
        mask = cal_labels == k
        n_k = int(mask.sum())
        if n_k == 0:
            continue
        s = np.sort(nonconformity(cal_scores[mask], k))
        j = int(np.ceil((n_k + 1) * (1 - alpha)))
        if j > n_k:
            # Not enough calibration data for this alpha; guarantee unattainable.
            continue
        q[k] = s[j - 1]
    return q


def coverage(test_scores, test_labels, q, n_classes):
    """
    Realized label-conditional and marginal coverage.

    A test point is covered if its TRUE label is in the prediction set, i.e.
    if the nonconformity score of the true label falls under that class's quantile.
    """
    cond = np.full(n_classes, np.nan)
    support = np.zeros(n_classes, dtype=int)
    covered_all = np.zeros(len(test_labels), dtype=bool)

    for k in range(n_classes):
        mask = test_labels == k
        support[k] = int(mask.sum())
        if support[k] == 0 or np.isnan(q[k]):
            continue
        hit = nonconformity(test_scores[mask], k) < q[k]
        cond[k] = hit.mean()
        covered_all[mask] = hit

    valid = ~np.isnan(q[test_labels])
    marginal = covered_all[valid].mean() if valid.any() else np.nan
    return cond, marginal, support


def avg_set_size(test_scores, q):
    """Mean number of labels per prediction set. Rises as coverage is forced up."""
    finite = ~np.isnan(q)
    if not finite.any():
        return np.nan
    sets = (1.0 - test_scores[:, finite]) < q[finite]
    return sets.sum(axis=1).mean()


def run_split(cal, test, score_cols, label_col, alpha):
    """Calibrate on `cal`, evaluate on `test`. Returns a result dict."""
    idx = {c: i for i, c in enumerate(score_cols)}
    n_classes = len(score_cols)

    cal_s = cal[score_cols].to_numpy(dtype=float)
    cal_y = cal[label_col].map(idx).to_numpy(dtype=int)
    test_s = test[score_cols].to_numpy(dtype=float)
    test_y = test[label_col].map(idx).to_numpy(dtype=int)

    q = mondrian_quantiles(cal_s, cal_y, n_classes, alpha)
    cond, marg, support = coverage(test_s, test_y, q, n_classes)

    return {
        "quantiles": q,
        "conditional": cond,
        "marginal": marg,
        "support": support,
        "set_size": avg_set_size(test_s, q),
        "n_cal": len(cal),
        "n_test": len(test),
    }


# ------------------------------------------------------------------ bootstrap

def bootstrap_ci(cal, test, score_cols, label_col, alpha, n_boot, rng):
    """Percentile CI on per-class coverage by resampling the test set."""
    idx = {c: i for i, c in enumerate(score_cols)}
    n_classes = len(score_cols)

    cal_s = cal[score_cols].to_numpy(dtype=float)
    cal_y = cal[label_col].map(idx).to_numpy(dtype=int)
    q = mondrian_quantiles(cal_s, cal_y, n_classes, alpha)

    test_s = test[score_cols].to_numpy(dtype=float)
    test_y = test[label_col].map(idx).to_numpy(dtype=int)

    draws = np.full((n_boot, n_classes), np.nan)
    n = len(test_y)
    for b in range(n_boot):
        take = rng.integers(0, n, n)
        cond, _, _ = coverage(test_s[take], test_y[take], q, n_classes)
        draws[b] = cond

    with np.errstate(invalid="ignore"):
        lo = np.nanpercentile(draws, 2.5, axis=0)
        hi = np.nanpercentile(draws, 97.5, axis=0)
    return lo, hi


# -------------------------------------------------------------------- reporting

def report(name, res, score_cols, alpha, lo=None, hi=None, min_support=30):
    target = 1 - alpha
    print(f"\n{'='*72}\n{name}\n{'='*72}")
    print(f"calibration n = {res['n_cal']:,}   test n = {res['n_test']:,}")
    print(f"target coverage      {target:.3f}")
    print(f"MARGINAL coverage    {res['marginal']:.4f}   "
          f"(deviation {res['marginal'] - target:+.4f})")
    print(f"avg prediction set   {res['set_size']:.3f} labels")

    print(f"\n{'class':<22}{'support':>9}{'coverage':>11}{'dev':>9}   95% CI")
    print("-" * 72)
    order = np.argsort(-res["support"])
    for k in order:
        if res["support"][k] < min_support or np.isnan(res["conditional"][k]):
            continue
        cov = res["conditional"][k]
        ci = ""
        if lo is not None and not np.isnan(lo[k]):
            ci = f"   [{lo[k]:.3f}, {hi[k]:.3f}]"
        flag = "  <<<" if abs(cov - target) > 0.05 else ""
        print(f"{score_cols[k]:<22}{res['support'][k]:>9,}{cov:>11.4f}"
              f"{cov - target:>+9.4f}{ci}{flag}")


def plot(control, treatment, score_cols, alpha, out, min_support=30):
    target = 1 - alpha
    keep = [k for k in range(len(score_cols))
            if control["support"][k] >= min_support
            and treatment["support"][k] >= min_support
            and not np.isnan(control["conditional"][k])
            and not np.isnan(treatment["conditional"][k])]
    keep.sort(key=lambda k: treatment["conditional"][k])

    names = [score_cols[k] for k in keep]
    c_cov = [control["conditional"][k] for k in keep]
    t_cov = [treatment["conditional"][k] for k in keep]
    y = np.arange(len(keep))

    fig, ax = plt.subplots(figsize=(8, max(4, 0.32 * len(keep))))
    ax.axvline(target, color="k", ls="--", lw=1, label=f"nominal {target:.2f}")
    ax.scatter(c_cov, y, s=42, label="pooled control", zorder=3)
    ax.scatter(t_cov, y, s=42, marker="s", label="H1 cal -> L1 test", zorder=3)
    for i, k in enumerate(keep):
        ax.plot([control["conditional"][k], treatment["conditional"][k]],
                [i, i], color="gray", lw=0.8, alpha=0.6, zorder=1)

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("realized label-conditional coverage")
    ax.set_title(f"Mondrian CP coverage under detector shift (alpha = {alpha})")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    print(f"\nWrote {out}")


# ------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/", help="directory of Gravity Spy CSVs")
    ap.add_argument("--inspect", action="store_true", help="print schema and exit")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--cal-frac", type=float, default=0.5)
    ap.add_argument("--bootstrap", type=int, default=0, help="bootstrap reps (0 = off)")
    ap.add_argument("--min-support", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="coverage_shift.png")
    args = ap.parse_args()

    if args.inspect:
        inspect(args.data)
        return

    rng = np.random.default_rng(args.seed)

    print("Loading:")
    df = load(args.data)
    df, label_col, ifo_col, score_cols = resolve(df)
    print(f"\nUsable rows: {len(df):,}")
    print(f"Label column: {label_col}   Detector column: {ifo_col}")
    print(f"Classes in score matrix: {len(score_cols)}")

    # Renormalize scores in case rows do not sum to 1.
    s = df[score_cols].to_numpy(dtype=float)
    row = s.sum(axis=1, keepdims=True)
    row[row == 0] = 1.0
    df[score_cols] = s / row

    # ---- CONTROL: pooled, random split (the Malz et al. protocol)
    shuffled = df.sample(frac=1.0, random_state=args.seed)
    cut = int(args.cal_frac * len(shuffled))
    control = run_split(shuffled.iloc[:cut], shuffled.iloc[cut:],
                        score_cols, label_col, args.alpha)

    c_lo = c_hi = None
    if args.bootstrap:
        c_lo, c_hi = bootstrap_ci(shuffled.iloc[:cut], shuffled.iloc[cut:],
                                  score_cols, label_col, args.alpha,
                                  args.bootstrap, rng)
    report("CONTROL: pooled random split", control, score_cols, args.alpha,
           c_lo, c_hi, args.min_support)

    # ---- TREATMENT: calibrate on Hanford, test on Livingston
    vals = df[ifo_col].astype(str).str.upper()
    h1 = df[vals.str.contains("H1") | vals.str.contains("HANFORD")]
    l1 = df[vals.str.contains("L1") | vals.str.contains("LIVINGSTON")]
    if len(h1) == 0 or len(l1) == 0:
        sys.exit(f"Could not split by detector. Values seen: {vals.unique()[:10]}")

    treatment = run_split(h1, l1, score_cols, label_col, args.alpha)

    t_lo = t_hi = None
    if args.bootstrap:
        t_lo, t_hi = bootstrap_ci(h1, l1, score_cols, label_col, args.alpha,
                                  args.bootstrap, rng)
    report("TREATMENT: calibrate H1, test L1", treatment, score_cols, args.alpha,
           t_lo, t_hi, args.min_support)

    # ---- the gate
    target = 1 - args.alpha
    print(f"\n{'='*72}\nGATE\n{'='*72}")
    print(f"marginal, control    {control['marginal']:.4f}  "
          f"({control['marginal'] - target:+.4f})")
    print(f"marginal, treatment  {treatment['marginal']:.4f}  "
          f"({treatment['marginal'] - target:+.4f})")

    deltas = [(score_cols[k],
               treatment["conditional"][k] - control["conditional"][k],
               treatment["support"][k])
              for k in range(len(score_cols))
              if treatment["support"][k] >= args.min_support
              and not np.isnan(treatment["conditional"][k])
              and not np.isnan(control["conditional"][k])]
    deltas.sort(key=lambda t: t[1])

    print("\nLargest per-class coverage drops (treatment minus control):")
    for nm, d, sup in deltas[:8]:
        print(f"  {nm:<22}{d:>+9.4f}   (n = {sup:,})")

    worst = deltas[0][1] if deltas else 0.0
    print()
    if abs(treatment["marginal"] - target) > 0.03 or worst < -0.05:
        print("  PASS. Coverage degrades under detector shift. Proceed.")
    else:
        print("  NO SIGNAL. Coverage holds. Try the temporal axis (O3a -> O3b)")
        print("  and the natural-prior contrast before pivoting.")

    plot(control, treatment, score_cols, args.alpha, args.out, args.min_support)


if __name__ == "__main__":
    main()
