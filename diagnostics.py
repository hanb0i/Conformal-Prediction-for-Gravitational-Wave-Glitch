"""
Why does label-conditional coverage break between detectors, and can the
breakage be predicted BEFORE any target labels exist?

For each class k we compute three quantities and correlate them with the
realized coverage drop:

  dq_k     q_k(target) - q_k(source): how far the transferred threshold sits
           from the threshold the target would have chosen for itself.
           Requires target labels. This is the mechanism, close to tautological
           by construction, and is reported to confirm the story rather than to
           be used as a tool.

  ks_lab_k Kolmogorov-Smirnov distance between the source and target
           distributions of the nonconformity score A(x,k) restricted to
           points whose TRUE label is k. Requires target labels.

  ks_free_k KS distance between the source and target distributions of the
           raw score f_k(x) over ALL points, labelled or not. Requires NO
           target labels, so it is computable at deployment time on a new
           detector before a single glitch has been classified by a volunteer.
           If this predicts the coverage drop, it is an actionable
           early-warning signal.

Usage:
    python diagnostics.py --min-votes 5 --min-frac 0.8 --tag matched
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cp_shift import CLASSES_22, MEASURES, mondrian_quantiles, coverage


def ks(a, b):
    """Two-sample KS statistic, no scipy dependency."""
    if len(a) == 0 or len(b) == 0:
        return np.nan
    grid = np.union1d(a, b)
    ca = np.searchsorted(np.sort(a), grid, side="right") / len(a)
    cb = np.searchsorted(np.sort(b), grid, side="right") / len(b)
    return float(np.abs(ca - cb).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/analysis.pkl")
    ap.add_argument("--results", default="results")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--measure", default="baseline", choices=sorted(MEASURES))
    ap.add_argument("--min-votes", type=int, default=5)
    ap.add_argument("--min-frac", type=float, default=0.8)
    ap.add_argument("--min-support", type=int, default=30)
    ap.add_argument("--source", default="H1")
    ap.add_argument("--target", default="L1")
    ap.add_argument("--tag", default="matched")
    ap.add_argument("--out", default="shift_diagnostic.png")
    args = ap.parse_args()

    df = pd.read_pickle(args.data)
    df = df[df.vol_label.notna() & df.vol_label.isin(CLASSES_22)]
    labelled = df[(df.vol_votes >= args.min_votes)
                  & (df.vol_frac >= args.min_frac)].copy()
    labelled["truth"] = labelled.vol_label
    print(f"labelled rows {len(labelled):,}; all rows (for label-free "
          f"diagnostic) {len(df):,}")

    idx = {c: i for i, c in enumerate(CLASSES_22)}
    measure = MEASURES[args.measure]
    n_classes = len(CLASSES_22)

    src = labelled[labelled.ifo == args.source]
    tgt = labelled[labelled.ifo == args.target]
    src_s = src[CLASSES_22].to_numpy(float)
    src_y = src.truth.map(idx).to_numpy(int)
    tgt_s = tgt[CLASSES_22].to_numpy(float)
    tgt_y = tgt.truth.map(idx).to_numpy(int)

    q_src, n_src = mondrian_quantiles(src_s, src_y, n_classes, args.alpha,
                                      measure)
    q_tgt, n_tgt = mondrian_quantiles(tgt_s, tgt_y, n_classes, args.alpha,
                                      measure)
    cond, marg, support, _, _ = coverage(tgt_s, tgt_y, q_src, n_classes,
                                        measure)

    # Label-free: every row of the release, no truth label needed.
    all_src = df[df.ifo == args.source][CLASSES_22].to_numpy(float)
    all_tgt = df[df.ifo == args.target][CLASSES_22].to_numpy(float)

    rows = []
    for k, name in enumerate(CLASSES_22):
        a = measure(src_s[src_y == k], k) if (src_y == k).any() else np.array([])
        b = measure(tgt_s[tgt_y == k], k) if (tgt_y == k).any() else np.array([])
        rows.append({
            "class": name,
            "n_cal_source": int(n_src[k]),
            "n_test_target": int(support[k]),
            "q_source": q_src[k],
            "q_target_oracle": q_tgt[k],
            "dq": q_tgt[k] - q_src[k],
            "ks_labelled": ks(a, b),
            "ks_labelfree": ks(all_src[:, k], all_tgt[:, k]),
            "coverage": cond[k],
            "deviation": cond[k] - (1 - args.alpha),
        })
    tab = pd.DataFrame(rows)
    os.makedirs(args.results, exist_ok=True)
    path = os.path.join(args.results, f"shift_diagnostic_{args.tag}.csv")
    tab.to_csv(path, index=False)

    ok = tab[(tab.n_test_target >= args.min_support) & tab.deviation.notna()
             & tab.dq.notna()].copy()
    print(f"\nmarginal coverage, {args.source} -> {args.target}: {marg:.4f}")
    print(f"classes analysed: {len(ok)}\n")
    print(ok[["class", "n_cal_source", "n_test_target", "q_source",
              "q_target_oracle", "dq", "ks_labelled", "ks_labelfree",
              "coverage", "deviation"]]
          .sort_values("deviation").round(4).to_string(index=False))

    # dq is signed and predicts the DIRECTION of the miss. The two KS
    # statistics are unsigned, so they can only predict its MAGNITUDE --
    # correlating them against a signed deviation would understate them.
    # Both are reported for all three.
    ok["abs_deviation"] = ok.deviation.abs()
    print("\nCorrelation with realized label-conditional deviation:")
    print(f"  {'statistic':14s} {'signed dev':>22s}   {'|deviation|':>22s}")
    corr = {}
    for c in ("dq", "ks_labelled", "ks_labelfree"):
        ps, ss = ok[c].corr(ok.deviation), ok[c].corr(ok.deviation,
                                                      method="spearman")
        pa, sa = ok[c].corr(ok.abs_deviation), ok[c].corr(ok.abs_deviation,
                                                          method="spearman")
        corr[c] = {"pearson_signed": ps, "spearman_signed": ss,
                   "pearson_abs": pa, "spearman_abs": sa}
        print(f"  {c:14s} r {ps:+.3f} rho {ss:+.3f}      "
              f"r {pa:+.3f} rho {sa:+.3f}")
    pd.DataFrame(corr).to_csv(
        os.path.join(args.results, f"shift_diagnostic_corr_{args.tag}.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    panels = [
        ("dq", "deviation",
         r"$\Delta q = q_{target} - q_{source}$" "\n(needs target labels)",
         "pearson_signed", "spearman_signed",
         "label-conditional deviation"),
        ("ks_labelled", "abs_deviation",
         "KS of nonconformity | true class\n(needs target labels)",
         "pearson_abs", "spearman_abs", "|deviation|"),
        ("ks_labelfree", "abs_deviation",
         "KS of score $f_k$, all points\n(NO target labels)",
         "pearson_abs", "spearman_abs", "|deviation|"),
    ]
    for ax, (c, ycol, title, pk, sk, ylab) in zip(axes, panels):
        ax.scatter(ok[c], ok[ycol], s=np.sqrt(ok.n_test_target) * 2.2,
                   alpha=0.75, color="C0", edgecolor="k", linewidth=0.4)
        ax.axhline(0, color="k", ls="--", lw=1)
        if ycol == "deviation":
            ax.axhline(-0.05, color="gray", ls=":", lw=1)
        else:
            ax.axhline(0.05, color="gray", ls=":", lw=1)
        for _, r in ok.iterrows():
            if r.abs_deviation > 0.04 or abs(r[c]) > ok[c].abs().quantile(0.85):
                ax.annotate(r["class"], (r[c], r[ycol]), fontsize=6,
                            xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel(c)
        ax.set_ylabel(ylab)
        ax.set_title(f"{title}\nPearson {corr[c][pk]:+.2f}, "
                     f"Spearman {corr[c][sk]:+.2f}", fontsize=9)
        ax.grid(alpha=0.3)
    fig.suptitle(f"What predicts the coverage drop? {args.source} -> "
                 f"{args.target} (marker area = target support)", fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out, dpi=170)
    print(f"\nWrote {args.out}\nWrote {path}")


if __name__ == "__main__":
    main()
