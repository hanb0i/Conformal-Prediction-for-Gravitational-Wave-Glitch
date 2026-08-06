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

Reported per (strategy, n, seed):
  marginal          coverage over test points whose class has a finite quantile
  worst_dev         most negative label-conditional deviation from 1-alpha
  n_below_5pp       classes more than 5pp below nominal
  unservable_frac   fraction of test points whose class has NO finite quantile
                    -- with few target labels, ceil((n_k+1)(1-alpha)) > n_k for
                    rare classes and no threshold exists at all. Operationally
                    this is a refusal to predict, so it must be reported
                    alongside coverage rather than hidden by it.

Usage:
    python transfer_curve.py --min-votes 5 --min-frac 0.8 --tag matched
"""

import argparse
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


def evaluate(cal, test_s, test_y, alpha, measure):
    q, n_cal = mondrian_quantiles(cal[0], cal[1], len(CLASSES_22), alpha,
                                  measure)
    cond, marg, support, excluded, _ = coverage(test_s, test_y, q,
                                             len(CLASSES_22), measure)
    dev = cond - (1 - alpha)
    ok = ~np.isnan(cond) & (support >= 30)
    return {
        "marginal": marg,
        "worst_dev": float(np.nanmin(dev[ok])) if ok.any() else np.nan,
        "n_below_5pp": int((dev[ok] < -0.05).sum()) if ok.any() else 0,
        "unservable_frac": excluded / len(test_y),
        "set_size": avg_set_size(test_s, q, measure),
        "n_classes_served": int((~np.isnan(q)).sum()),
    }


def main():
    ap = argparse.ArgumentParser()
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
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--truth", default="vol", choices=["vol", "agree"],
                    help="'agree' restricts to glitches where the naive "
                         "plurality and the Dawid-Skene argmax pick the same "
                         "class (FINDINGS.md sec 17). The transfer result is a "
                         "comparison between calibration strategies on a fixed "
                         "label set, so it should not be label-sensitive -- "
                         "this is the check of that argument.")
    ap.add_argument("--ds-labels", default="data/ds_labels.pkl")
    ap.add_argument("--tag", default="matched")
    ap.add_argument("--out", default="transfer_curve.png")
    args = ap.parse_args()

    df = pd.read_pickle(args.data)
    df = df[df.vol_label.notna() & df.vol_label.isin(CLASSES_22)]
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
        df = df[df.ds_scoreable & (df.vol_label == df.ds_label22)]
        print(f"agreement subset: {len(df):,} of {n0:,} rows "
              f"({100 * len(df) / n0:.1f}%)")
    df = df[(df.vol_votes >= args.min_votes) & (df.vol_frac >= args.min_frac)]
    df = df.copy()
    df["truth"] = df.vol_label
    print(f"usable rows {len(df):,}   min_votes {args.min_votes}   "
          f"min_frac {args.min_frac}   measure {args.measure}")
    q = df.groupby("ifo").vol_frac.mean()
    print("mean plurality fraction by detector: "
          + ", ".join(f"{k} {v:.3f}" for k, v in q.items()))

    idx = {c: i for i, c in enumerate(CLASSES_22)}
    if args.axis not in df.columns:
        sys.exit(f"--axis {args.axis!r} is not a column. Stopping.")
    src = df[df[args.axis] == args.source]
    tgt = df[df[args.axis] == args.target]
    if src.empty or tgt.empty:
        sys.exit(f"Empty source/target on axis {args.axis!r}. "
                 f"Values present: {sorted(df[args.axis].unique())}")
    src_s = src[CLASSES_22].to_numpy(float)
    src_y = src.truth.map(idx).to_numpy(int)
    measure = MEASURES[args.measure]

    rows = []
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(tgt))
        half = len(tgt) // 2
        pool, test = tgt.iloc[perm[:half]], tgt.iloc[perm[half:]]
        pool_s = pool[CLASSES_22].to_numpy(float)
        pool_y = pool.truth.map(idx).to_numpy(int)
        test_s = test[CLASSES_22].to_numpy(float)
        test_y = test.truth.map(idx).to_numpy(int)

        for n in GRID:
            if n > len(pool):
                continue
            take = rng.choice(len(pool), size=n, replace=False) if n else \
                np.array([], dtype=int)
            for strategy in ("augmented", "target_only"):
                if strategy == "augmented":
                    cs = np.vstack([src_s, pool_s[take]]) if n else src_s
                    cy = np.concatenate([src_y, pool_y[take]]) if n else src_y
                else:
                    if n == 0:
                        continue
                    cs, cy = pool_s[take], pool_y[take]
                r = evaluate((cs, cy), test_s, test_y, args.alpha, measure)
                r.update({"strategy": strategy, "n_target": n, "seed": seed,
                          "n_cal": len(cy)})
                rows.append(r)
        print(f"  seed {seed} done (pool {len(pool):,}, test {len(test):,})")

    res = pd.DataFrame(rows)
    os.makedirs(args.results, exist_ok=True)
    path = os.path.join(args.results, f"transfer_curve_{args.tag}.csv")
    res.to_csv(path, index=False)
    print(f"\nWrote {path}")

    agg = res.groupby(["strategy", "n_target"]).agg(
        marginal=("marginal", "mean"), marginal_sd=("marginal", "std"),
        worst_dev=("worst_dev", "mean"),
        n_below_5pp=("n_below_5pp", "mean"),
        unservable=("unservable_frac", "mean"),
        set_size=("set_size", "mean")).reset_index()
    print()
    print(agg.round(4).to_string(index=False))

    target_cov = 1 - args.alpha
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    colors = {"augmented": "C0", "target_only": "C3"}
    labels = {"augmented": f"{args.source} + n {args.target} labels",
              "target_only": f"n {args.target} labels only"}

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
    axes[0].set_ylabel("marginal coverage")
    axes[0].legend(fontsize=8, loc="lower right")
    axes[1].axhline(0, color="k", ls="--", lw=1)
    axes[1].axhline(-0.05, color="gray", ls=":", lw=1)
    axes[1].set_ylabel("worst label-conditional deviation")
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
