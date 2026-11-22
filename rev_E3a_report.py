"""
Collect the E3a weighted-CP grid into tables and figures.

Weighted CP is evaluated on every axis, not only H1 -> L1, with the per-class
effective sample size, and with every method under the same rule for
unattainable thresholds (an infinite threshold for the weighted method and a
counted miss for the unweighted one would not be a like-for-like comparison).
weighted_cp.py --unattainable both scores all four methods under
ONE rule, on all four axes, and writes three files per run:
results/<prefix>_<tag>.csv, <prefix>_perclass_<tag>.csv and
<prefix>_frontier_<tag>.csv. This script reads those files and writes no new
estimates. It concatenates and reshapes them, and it checks that the
unweighted rows reproduce cp_shift.py, which is what Table 1 used.

Outputs
  results/rev_E3a_summary.csv       every row of every run
  results/rev_E3a_headline.csv      test_set=full, every method, both rules
  results/rev_E3a_matched.csv       source-calibrated methods: the oracle at
                                    matched coverage and the set-size ratio,
                                    under each rule and under the mixed
                                    pairing of the uncleaned-table comparison
  results/rev_E3a_class_ess.csv     per-class calibration Kish ESS for every
                                    method, configuration and axis
  results/rev_E3a_frontier.csv      oracle alpha sweep per axis and rule. It
                                    does not depend on the weight model, and
                                    that is checked across configurations
  results/rev_E3a_separability.csv  domain-classifier accuracy and AUC, Kish
                                    ESS, and the largest weight per axis and
                                    configuration
  results/rev_E3a_seeds.csv         headline columns for every run and seed
  results/rev_E3a_seed_range.csv    min/max over seeds, label-free weights
  figs_rev/E3a_frontier.{png,pdf}   set size vs marginal coverage, by rule
                                    and axis
  figs_rev/E3a_class_ess.{png,pdf}  per-class calibration ESS, by axis

Usage:
    python3 rev_E3a_report.py

Clean-sample run (C5a; additive, defaults unchanged)
---------------------------------------------------
    python3 rev_E3a_report.py --prefix rev_C5a_run --out rev_C5a \\
        --fig-prefix C5a --title-note "clean agreement subset, q_value excluded" \\
        --cp-shift-ref <cp_shift.py --data data/analysis_clean.pkl summary> \\
        --c5a --c5a-markdown <path> \\
        --compare-prefix rev_E3a_run --compare-exact-prefix rev_E3a_verify_run

writes, in addition to the tables above (under the --out prefix, figures
as figs_rev/<fig-prefix>_frontier and _class_ess):
  <out>_table.csv          per axis x config x rule x method (unweighted,
                           weighted_labelfree, oracle_target), full target:
                           (I)/(R) marginal, (S) served marginal for
                           reference, set size certified + uncertified, the
                           fraction of points whose true class has no finite
                           threshold, the exact every-class fraction, worst
                           class on the common support and on the headline
                           set, Kish ESS, max weight, AUC, and the
                           same-rule matched-oracle ratio where defined
  <out>_named_classes.csv  per-class coverage of the headline worst class of
                           each axis and of the always-reported classes
  <out>_headline_class.csv the headline worst class per axis, from the
                           unweighted rows (>= 500 source and target points,
                           Koi_Fish excluded)
  <out>_seed_range_c5a.csv min/max over seeds of the C5a columns
  <out>_full_vs_half.csv   source-calibrated methods on the whole target vs
                           on the oracle's held-out half
  <out>_vs_first_round.csv with --compare-prefix: the same axis, config,
                           rule and method in the earlier run, side by side
The run must pass internal checks (certified + uncertified = set size, and
others; c5a_checks) or the script stops.
weighted_classcond rows are written to the CSVs by weighted_cp.py but are left
out of every C5a table: its set construction uses the test label (E3a
verification V.4).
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

AXES = [("ifo", "H1", "L1", "H1 → L1"), ("ifo", "L1", "H1", "L1 → H1"),
        ("run", "O3a", "O3b", "O3a → O3b"), ("run", "O1", "O2", "O1 → O2")]
CP_SHIFT_KEY = {("H1", "L1"): "detector_h1_to_l1",
                ("L1", "H1"): "detector_l1_to_h1",
                ("O3a", "O3b"): "temporal_o3a_to_o3b",
                ("O1", "O2"): "temporal_o1_to_o2"}
CONFIGS = [("scores", "gbm"), ("both", "gbm"), ("physical", "gbm"),
           ("scores", "logistic"), ("both", "logistic"),
           ("physical", "logistic")]
# Reference palette, categorical slots 1-3 (dataviz skill references/
# palette.md, light mode). Three slots is the all-pairs cap for scatter.
C_ORACLE, C_UNW, C_W = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MARK = {"scores": "o", "both": "s", "physical": "^"}


def seed_table(results, prefix):
    """
    Seed stability of the headline quantities, from every run on disk.

    The seed sets the shuffled cross-fitting folds, the boosted trees and the
    oracle's calibration/test split, so it moves every weighted number.
    Returns one row per (truth, axis, config, rule, method, test_set, seed).
    """
    runs = sorted(g for g in glob.glob(os.path.join(results, f"{prefix}_*.csv"))
                  if "_perclass_" not in g and "_frontier_" not in g)
    d = pd.concat([pd.read_csv(g) for g in runs], ignore_index=True)
    keep = ["truth", "source", "target", "features", "clf", "unattainable",
            "method", "test_set", "seed", "marginal_all", "marginal_served",
            "unservable_frac", "avg_set_size", "worst_class_dev_common_x",
            "worst_class_common_x", "n_below_5pp_common_x", "ess_frac",
            "domain_clf_auc", "oracle_alpha_matched", "match_gap",
            "set_size_ratio_matched", "legacypair_set_size_ratio"]
    # [C5a] runs made by the C5a weighted_cp.py also carry the ratio that is
    # NaN unless the same-rule match is within 0.005; keep it when present.
    keep += [c for c in ("set_size_ratio_matched_valid",) if c in d.columns]
    return d[keep]


def load(results, prefix, seed):
    runs = sorted(g for g in glob.glob(os.path.join(results, f"{prefix}_*.csv"))
                  if "_perclass_" not in g and "_frontier_" not in g)
    if not runs:
        sys.exit(f"no {prefix}_*.csv in {results}. Run the grid first.")
    tags = [os.path.basename(g)[len(prefix) + 1:-4] for g in runs]
    s, pc, fr = [], [], []
    for g, t in zip(runs, tags):
        for name, bucket in ((g, s),
                             (os.path.join(results, f"{prefix}_perclass_{t}.csv"),
                              pc),
                             (os.path.join(results, f"{prefix}_frontier_{t}.csv"),
                              fr)):
            if not os.path.exists(name):
                sys.exit(f"{name} missing for run {t}. Stopping.")
            d = pd.read_csv(name)
            d.insert(0, "run_tag", t)
            bucket.append(d)
    s, pc, fr = (pd.concat(x, ignore_index=True) for x in (s, pc, fr))
    for name, d in (("summary", s), ("perclass", pc), ("frontier", fr)):
        n0 = len(d)
        d.drop(d.index[d.seed != seed], inplace=True)
        print(f"{name}: {n0:,} rows from {len(runs)} runs; kept {len(d):,} "
              f"with seed {seed}")
    return s, pc, fr


def check_against_cp_shift(s, results, path=None):
    """Unweighted rows on the full target must reproduce cp_shift.py.

    `path` [C5a] points at the cp_shift.py summary for the sample the runs
    used; the default is the original Table 1 run on data/analysis.pkl.
    """
    path = path or os.path.join(results, "summary_agree_ci.csv")
    if not os.path.exists(path):
        print(f"({path} absent; cp_shift cross-check skipped)")
        return
    ref = pd.read_csv(path).set_index("config")
    u = s[(s.truth == "agree") & (s.method == "unweighted")
          & (s.test_set == "full") & (s.unattainable == "refuse")]
    print("\nunweighted (refuse, full target) vs cp_shift.py --truth agree "
          f"({path}):")
    worst = 0.0
    for (src, tgt), g in u.groupby(["source", "target"]):
        r = ref.loc[CP_SHIFT_KEY[(src, tgt)]]
        for col_new, col_ref in (("marginal_served", "marginal"),
                                 ("unservable_frac", "unservable_frac"),
                                 ("avg_set_size", "avg_set_size")):
            d = float(np.max(np.abs(g[col_new].to_numpy() - r[col_ref])))
            worst = max(worst, d)
        print(f"  {src}->{tgt}: served marginal {g.marginal_served.iloc[0]:.4f} "
              f"(cp_shift {r.marginal:.4f}), unservable "
              f"{g.unservable_frac.iloc[0]:.4f} ({r.unservable_frac:.4f}), set "
              f"{g.avg_set_size.iloc[0]:.4f} ({r.avg_set_size:.4f}), "
              f"{len(g)} configs")
    if worst > 1e-12:
        sys.exit(f"cp_shift cross-check FAILED: max abs difference {worst}. "
                 "Stopping.")
    print(f"  max abs difference {worst:.1e}: identical")


def frontier_table(fr):
    """One frontier per (truth, axis, rule); stop if configs disagree."""
    key = ["truth", "axis", "source", "target", "unattainable", "alpha"]
    vals = ["marginal_all", "marginal_served", "avg_set_size",
            "unservable_frac", "classes_unattainable"]
    spread = fr.groupby(key)[vals].agg(lambda v: v.max() - v.min())
    if float(spread.to_numpy().max()) > 1e-12:
        sys.exit("oracle frontier differs between weight configurations; it "
                 "should not depend on them. Stopping.")
    out = fr.groupby(key, as_index=False)[vals].first()
    print(f"\nfrontier: identical across configurations; {len(out):,} rows")
    return out


def axis_label(src, tgt):
    return f"{src}→{tgt}"


def plot_frontier(s, fr, path, truth, title_note="agreement subset",
                  rules=("refuse", "include"), row_labels=None):
    # [C5a] `rules` sets the row order and `row_labels` the y-axis names;
    # the defaults draw the E3a figure unchanged.
    rules = list(rules)
    row_labels = row_labels or {r: f"rule = {r}" for r in rules}
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.4), sharex="col")
    for i, rule in enumerate(rules):
        for j, (ax_col, src, tgt, title) in enumerate(AXES):
            ax = axes[i, j]
            g = s[(s.truth == truth) & (s.source == src) & (s.target == tgt)
                  & (s.unattainable == rule) & (s.test_set == "full")]
            f = fr[(fr.truth == truth) & (fr.source == src)
                   & (fr.target == tgt) & (fr.unattainable == rule)
                   & (fr.unservable_frac <= 0.01)].sort_values("alpha",
                                                               ascending=False)
            # Draw the oracle down to the lowest plotted method, so every
            # matched point is visible.
            lo = min(0.78, float(g.marginal_all.min()) - 0.02)
            f = f[(f.marginal_all >= lo)]
            ax.plot(f.marginal_all, f.avg_set_size, color=C_ORACLE, lw=1.2,
                    marker="o", ms=2.2, zorder=2,
                    label="target calibration, α swept (oracle)")
            u = g[g.method == "unweighted"].iloc[0]
            ax.scatter(u.marginal_all, u.avg_set_size, s=64, color=C_UNW,
                       edgecolor="white", lw=1.2, zorder=4,
                       label="unweighted source calibration")
            w = g[g.method == "weighted_labelfree"]
            for _, r in w.iterrows():
                filled = r.clf == "gbm"
                ax.scatter(r.marginal_all, r.avg_set_size, s=56,
                           marker=MARK[r.features],
                           facecolor=C_W if filled else "white",
                           edgecolor=C_W, lw=1.6, zorder=3)
            sg = w[(w.features == "scores") & (w.clf == "gbm")]
            if len(sg):
                r = sg.iloc[0]
                # A ratio is only a matched comparison if the oracle actually
                # reaches the weighted method's coverage on the eligible grid.
                ok = np.isfinite(r.match_gap) and abs(r.match_gap) <= 0.005
                txt = (f"{r.set_size_ratio_matched:.2f}×" if ok else
                       "no matched\noracle point")
                ax.annotate(txt, (r.marginal_all, r.avg_set_size),
                            xytext=(6, 4) if ok else (4, 16),
                            textcoords="offset points",
                            fontsize=8, color=INK2)
            ax.axvline(0.9, color=INK2, ls="--", lw=1)
            ax.grid(color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if i == 0:
                ax.set_title(title, fontsize=10, color=INK)
            if j == 0:
                ax.set_ylabel(f"mean set size, {row_labels[rule]}",
                              fontsize=9, color=INK)
            if i == 1:
                ax.set_xlabel("marginal coverage, all test points",
                              fontsize=9, color=INK)
            ax.tick_params(labelsize=8, colors=INK2)
    # legend: methods by colour, configurations by marker/fill
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=C_ORACLE, lw=2,
                      label="target calibration (oracle), α swept"),
               Line2D([], [], ls="", marker="o", color=C_UNW, ms=7,
                      label="unweighted source calibration"),
               Line2D([], [], ls="", marker="o", color=C_W, ms=7,
                      label="weighted, scores / gbm"),
               Line2D([], [], ls="", marker="s", color=C_W, ms=7,
                      label="weighted, both / gbm"),
               Line2D([], [], ls="", marker="^", color=C_W, ms=7,
                      label="weighted, physical / gbm"),
               Line2D([], [], ls="", marker="o", mfc="white", mec=C_W, ms=7,
                      mew=1.6, label="hollow = logistic domain classifier")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8,
               frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("Weighted CP vs target calibration under one "
                 f"unattainable-threshold rule ({title_note}, α = 0.1)\n"
                 "oracle drawn where it serves ≥ 99% of points; label = "
                 "scores/gbm set-size ratio at matched coverage",
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=200)
    print(f"Wrote {path}.png / .pdf")


def plot_class_ess(ce, path, truth, min_test=30, title_note="agreement subset"):
    fig, axes = plt.subplots(1, 4, figsize=(14, 5.2))
    for j, (ax_col, src, tgt, title) in enumerate(AXES):
        ax = axes[j]
        g = ce[(ce.truth == truth) & (ce.source == src) & (ce.target == tgt)
               & (ce.method == "weighted_labelfree") & (ce.clf == "gbm")
               & (ce.n_test >= min_test)]
        sg = g[g.features == "scores"].set_index("class")
        bg = g[g.features == "both"].set_index("class")
        order = sg.sort_values("n_cal").index
        y = np.arange(len(order))
        ncal = sg.loc[order, "n_cal"].clip(lower=0.5)
        ax.scatter(ncal, y, s=44, facecolor="white", edgecolor=INK2, lw=1.2,
                   label="raw calibration count", zorder=3)
        ax.scatter(sg.loc[order, "cal_ess"].clip(lower=0.5), y, s=40,
                   color=C_ORACLE, label="Kish ESS, scores / gbm", zorder=4)
        ax.scatter(bg.reindex(order)["cal_ess"].clip(lower=0.5), y, s=40,
                   color=C_UNW, label="Kish ESS, both / gbm", zorder=4)
        ax.axvline(100, color=INK2, ls="--", lw=1)
        ax.set_xscale("log")
        ax.set_yticks(y)
        ax.set_yticklabels([f"{c} ({int(n):,})" for c, n in
                            zip(order, sg.loc[order, "n_test"])], fontsize=7)
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xlabel("calibration points (log)", fontsize=9, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=7, colors=INK2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Per-class calibration effective sample size of label-free "
                 f"weighted CP ({title_note}; dashed = ESS floor 100; "
                 "target test count in parentheses; zero plotted at 0.5)",
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=200)
    print(f"Wrote {path}.png / .pdf")


def fmt(v, nd=3):
    if isinstance(v, str):
        return v
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    return f"{v:.{nd}f}"


def md_table(df, cols, heads, nd=None):
    nd = nd or {}
    out = ["| " + " | ".join(heads) + " |",
           "|" + "|".join("---" if i < 1 else "---:"
                          for i in range(len(heads))) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt(r[c], nd.get(c, 3)) for c in cols)
                   + " |")
    return "\n".join(out)


def write_markdown(s, ce, path, truth="agree"):
    """The weighted-CP tables as Markdown, generated, not typed."""
    lines = [f"<!-- generated by rev_E3a_report.py --markdown; truth = "
             f"{truth} unless stated -->"]
    full = s[s.test_set == "full"].copy()
    full["config"] = full.features + "/" + full.clf
    full["worst_x"] = [f"{c} {fmt(d)}" if c else "—" for c, d in
                       zip(full.worst_class_common_x,
                           full.worst_class_dev_common_x)]
    for ax_col, src, tgt, title in AXES:
        g = full[(full.truth == truth) & (full.source == src)
                 & (full.target == tgt)]
        if g.empty:
            continue
        lines.append(f"\n### {title}\n")
        base = g[g.method.isin(["unweighted", "oracle_target"])
                 & (g.features == "scores") & (g.clf == "gbm")]
        lines.append("Baselines (identical in every configuration):\n")
        lines.append(md_table(
            base, ["method", "unattainable", "marginal_all",
                   "marginal_served", "unservable_frac", "avg_set_size",
                   "mean_unattainable_classes", "worst_x",
                   "n_below_5pp_common_x", "n_common_classes_x"],
            ["method", "rule", "marginal (all pts)", "marginal (served)",
             "unservable", "set size", "unattainable classes / pt",
             "worst class, common support (ex Koi_Fish)", ">5pp low",
             "classes"]))
        w = g[g.method == "weighted_labelfree"].copy()
        w["cfg_order"] = [CONFIGS.index((f, c)) for f, c in
                          zip(w.features, w.clf)]
        w = w.sort_values(["cfg_order", "unattainable"],
                          ascending=[True, False])
        lines.append("\nLabel-free weighted CP:\n")
        lines.append(md_table(
            w, ["config", "unattainable", "marginal_all", "marginal_served",
                "unservable_frac", "avg_set_size",
                "mean_unattainable_classes", "worst_x",
                "n_below_5pp_common_x", "oracle_alpha_matched",
                "oracle_set_size_matched", "match_gap",
                "set_size_ratio_matched", "legacypair_set_size_ratio"],
            ["config", "rule", "marginal (all)", "marginal (served)",
             "unservable", "set size", "unattainable classes / pt",
             "worst class, common (ex Koi)", ">5pp low", "oracle α matched",
             "oracle set", "match gap", "ratio", "legacy-pair ratio"],
            nd={"match_gap": 4}))
        cc = g[(g.method == "weighted_classcond")].copy()
        cc["cfg_order"] = [CONFIGS.index((f, c)) for f, c in
                           zip(cc.features, cc.clf)]
        cc = cc[cc.clf == "gbm"].sort_values(["cfg_order", "unattainable"],
                                             ascending=[True, False])
        lines.append("\nClass-conditional weighted CP (not deployable; gbm "
                     "configs):\n")
        lines.append(md_table(
            cc, ["config", "unattainable", "marginal_all", "unservable_frac",
                 "avg_set_size", "worst_x", "n_below_5pp_common_x", "ess",
                 "set_size_ratio_matched"],
            ["config", "rule", "marginal (all)", "unservable", "set size",
             "worst class, common (ex Koi)", ">5pp low", "Kish ESS",
             "ratio"]))

    lines.append("\n### Domain separability and weight degeneracy "
                 "(label-free weights)\n")
    sp = full[(full.method == "weighted_labelfree")
              & (full.unattainable == "refuse")].copy()
    sp["axis_name"] = sp.source + "→" + sp.target
    sp["cfg_order"] = [CONFIGS.index((f, c)) for f, c in
                       zip(sp.features, sp.clf)]
    sp["ax_order"] = [[(a[1], a[2]) for a in AXES].index((x, y))
                      for x, y in zip(sp.source, sp.target)]
    sp = sp.sort_values(["truth", "ax_order", "cfg_order"])
    lines.append(md_table(
        sp, ["truth", "axis_name", "config", "n_source", "domain_clf_acc",
             "domain_clf_auc", "ess", "ess_frac", "max_weight_share",
             "src_weight_mean", "tgt_inv_weight_mean", "tgt_weight_q99",
             "unservable_frac", "frac_points_any_unattainable"],
        ["truth", "axis", "config", "n source", "accuracy", "AUC",
         "Kish ESS", "ESS frac", "max weight share", "E_src[w]",
         "E_tgt[1/w]", "target w q99", "unservable", "pts with ≥1 "
         "unattainable class"],
        nd={"ess": 0, "max_weight_share": 4, "tgt_weight_q99": 1}))

    lines.append("\n### Per-class calibration Kish ESS, label-free weights, "
                 "gbm (classes with ≥ 30 target points)\n")
    for ax_col, src, tgt, title in AXES:
        g = ce[(ce.truth == truth) & (ce.source == src) & (ce.target == tgt)
               & (ce.method == "weighted_labelfree") & (ce.clf == "gbm")
               & (ce.n_test >= 30)]
        if g.empty:
            continue
        a = g[g.features == "scores"].set_index("class")
        b = g[g.features == "both"].set_index("class")
        t = pd.DataFrame({"class": a.index, "n_cal": a.n_cal.values,
                          "n_test": a.n_test.values,
                          "ess_scores": a.cal_ess.values,
                          "ess_both": b.reindex(a.index)["cal_ess"].values,
                          "uns_scores": a.unservable_frac.values,
                          "uns_both": b.reindex(a.index)[
                              "unservable_frac"].values,
                          "common": a.in_common_support.map(
                              {True: "yes", False: "-"}).values})
        t = t.sort_values("n_cal", ascending=False)
        lines.append(f"\n{title}\n")
        lines.append(md_table(
            t, ["class", "n_cal", "n_test", "ess_scores", "ess_both",
                "uns_scores", "uns_both", "common"],
            ["class", "n_cal", "n_test", "ESS scores/gbm", "ESS both/gbm",
             "unservable scores/gbm", "unservable both/gbm",
             "common support (scores/gbm)"],
            nd={"ess_scores": 1, "ess_both": 1}))

    br = full[(full.truth == "vol") & (full.source == "H1")
              & (full.target == "L1")
              & (full.method == "weighted_labelfree")].copy()
    if len(br):
        br["cfg_order"] = [CONFIGS.index((f, c)) for f, c in
                           zip(br.features, br.clf)]
        br = br.sort_values(["cfg_order", "unattainable"],
                            ascending=[True, False])
        lines.append("\n### Bridge: plurality labels (the uncleaned-table "
                     "weighted-CP sample), H1→L1\n")
        lines.append(md_table(
            br, ["config", "unattainable", "legacy_marginal",
                 "legacy_avg_set_size", "legacypair_oracle_alpha",
                 "legacypair_oracle_set_size", "legacypair_set_size_ratio",
                 "marginal_all", "avg_set_size", "unservable_frac",
                 "worst_x", "n_below_5pp_common_x", "oracle_alpha_matched",
                 "oracle_set_size_matched", "set_size_ratio_matched"],
            ["config", "rule", "legacy marginal", "legacy set",
             "legacy-pair oracle α", "legacy-pair oracle set",
             "legacy-pair ratio", "marginal (all)", "set size",
             "unservable", "worst class, common (ex Koi)", ">5pp low",
             "oracle α", "oracle set", "ratio"]))
        bu = full[(full.truth == "vol") & (full.source == "H1")
                  & (full.target == "L1") & (full.features == "scores")
                  & (full.clf == "gbm")
                  & full.method.isin(["unweighted", "oracle_target"])]
        lines.append("\n")
        lines.append(md_table(
            bu, ["method", "unattainable", "marginal_all", "avg_set_size",
                 "worst_x", "n_below_5pp_common_x"],
            ["method", "rule", "marginal (all)", "set size",
             "worst class, common (ex Koi)", ">5pp low"]))

    hs = s[(s.truth == truth) & (s.method == "weighted_labelfree")
           & (s.clf == "gbm") & s.features.isin(["scores", "both"])].copy()
    hs["axis_name"] = hs.source + "→" + hs.target
    hs["config"] = hs.features + "/" + hs.clf
    piv = hs.pivot_table(index=["axis_name", "config", "unattainable"],
                         columns="test_set",
                         values=["marginal_all", "avg_set_size",
                                 "set_size_ratio_matched"]).reset_index()
    piv.columns = ["_".join([c for c in col if c]) for col in piv.columns]
    lines.append("\n### Full target vs the shared held-out half\n")
    lines.append(md_table(
        piv, ["axis_name", "config", "unattainable", "marginal_all_full",
              "marginal_all_half", "avg_set_size_full", "avg_set_size_half",
              "set_size_ratio_matched_full", "set_size_ratio_matched_half"],
        ["axis", "config", "rule", "marginal full", "marginal half",
         "set full", "set half", "ratio full", "ratio half"]))

    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"Wrote {path}")


# ======================================================= C5a: clean-sample run
#
# Additive. Reads the same per-run files; writes no new estimates. Primary
# convention (I) = weighted_cp.py 'include'; (R) = 'refuse' (inclusive
# marginal, refusal counted as a miss); (S) = marginal_served, reference only.

C5A_NAMED = {("H1", "L1"): ["Blip", "Power_Line"],
             ("L1", "H1"): ["Whistle"],
             ("O3a", "O3b"): ["Low_Frequency_Lines"],
             ("O1", "O2"): ["Low_Frequency_Burst"]}
C5A_METHODS = ["unweighted", "weighted_labelfree", "oracle_target"]
C5A_CONFIGS = [("scores", "gbm"), ("both", "gbm"), ("physical", "gbm"),
               ("scores", "logistic")]
CONV = {"include": "I", "refuse": "R"}


def c5a_headline_class(s, pc):
    """Headline worst class per axis, from the unweighted rows.

    The headline set (>= headline_min_n source and target points, artifact
    classes excluded) is fixed by raw counts, and every such class has an
    attainable unweighted threshold, so the unweighted worst class must be
    the same under both rules and in every weight configuration. Checked.
    """
    u = s[(s.method == "unweighted") & (s.test_set == "full")]
    rows = []
    for ax_col, src, tgt, title in AXES:
        g = u[(u.source == src) & (u.target == tgt)]
        if g.empty:
            continue
        k = g[["worst_class_headline", "worst_class_dev_headline",
               "n_below_5pp_headline", "n_headline_classes"]].drop_duplicates()
        if len(k) != 1:
            sys.exit(f"{src}->{tgt}: unweighted headline worst class differs "
                     f"between rules/configurations:\n{k}. Stopping.")
        r = k.iloc[0]
        hs = pc[(pc.source == src) & (pc.target == tgt)
                & (pc.method == "unweighted") & (pc.test_set == "full")
                & (pc.unattainable == "refuse") & pc.in_headline_set]
        members = sorted(hs["class"].unique())
        alpha = float(g.alpha.iloc[0])
        rows.append({"source": src, "target": tgt, "axis_name": title,
                     "headline_min_n": int(g.headline_min_n.iloc[0]),
                     "headline_class": r.worst_class_headline,
                     "unweighted_coverage": 1 - alpha
                     + r.worst_class_dev_headline,
                     "unweighted_deviation": r.worst_class_dev_headline,
                     "n_below_5pp": int(r.n_below_5pp_headline),
                     "n_headline_classes": int(r.n_headline_classes),
                     "headline_set": ",".join(members)})
    return pd.DataFrame(rows)


def c5a_table(s):
    full = s[(s.test_set == "full") & s.method.isin(C5A_METHODS)].copy()
    full["axis_name"] = full.source + "→" + full.target
    full["config"] = full.features + "/" + full.clf
    full["convention"] = full.unattainable.map(CONV)
    cols = ["axis_name", "axis", "source", "target", "config", "features",
            "clf", "seed", "convention", "unattainable", "method",
            "n_source", "n_target", "n_test_eval", "marginal_all",
            "marginal_served", "unservable_frac",
            "frac_target_unattainable_every_class_exact",
            "n_target_unattainable_every_class_exact",
            "frac_target_unattainable_every_class_closed_form",
            "n_every_class_closed_form_disagree",
            "frac_target_unattainable_every_class",
            "every_class_top_class", "every_class_top_share",
            "avg_set_size", "avg_set_size_certified",
            "avg_set_size_uncertified", "mean_unattainable_classes",
            "frac_empty_set", "frac_full_set",
            "worst_class_common_x", "worst_class_dev_common_x",
            "n_below_5pp_common_x", "n_common_classes_x",
            "worst_class_headline", "worst_class_dev_headline",
            "n_below_5pp_headline", "n_headline_classes",
            "ess", "ess_frac", "max_weight", "max_weight_share",
            "tgt_weight_max", "src_weight_mean", "tgt_inv_weight_mean",
            "domain_clf_acc", "domain_clf_auc",
            "oracle_alpha_matched", "oracle_marginal_matched",
            "oracle_set_size_matched", "match_gap", "match_valid",
            "set_size_ratio_matched_valid", "set_size_ratio_matched",
            "data", "exclude_phys", "phys_cols"]
    miss = [c for c in cols if c not in full.columns]
    if miss:
        sys.exit(f"C5a columns missing from the runs: {miss}. Were they made "
                 "with the C5a weighted_cp.py? Stopping.")
    full["ax_order"] = [[(a[1], a[2]) for a in AXES].index((x, y))
                        for x, y in zip(full.source, full.target)]
    full["cfg_order"] = [C5A_CONFIGS.index((f, c)) if (f, c) in C5A_CONFIGS
                         else 99 for f, c in zip(full.features, full.clf)]
    full["m_order"] = full.method.map({m: i for i, m in
                                       enumerate(C5A_METHODS)})
    full = full.sort_values(["ax_order", "cfg_order", "m_order",
                             "unattainable"], ascending=[True, True, True,
                                                         True])
    return full[cols]


def c5a_named(pc, head):
    out = []
    for ax_col, src, tgt, title in AXES:
        h = head[(head.source == src) & (head.target == tgt)]
        want = list(C5A_NAMED.get((src, tgt), []))
        if len(h) and h.headline_class.iloc[0] not in want:
            want = [h.headline_class.iloc[0]] + want
        g = pc[(pc.source == src) & (pc.target == tgt)
               & (pc.test_set == "full") & pc.method.isin(C5A_METHODS)
               & pc["class"].isin(want)].copy()
        g["axis_name"] = title
        g["is_headline_worst"] = (len(h) > 0) & (
            g["class"] == (h.headline_class.iloc[0] if len(h) else ""))
        out.append(g)
    d = pd.concat(out, ignore_index=True)
    d["config"] = d.features + "/" + d.clf
    d["convention"] = d.unattainable.map(CONV)
    return d[["axis_name", "source", "target", "config", "seed",
              "convention", "unattainable", "method", "class",
              "is_headline_worst", "n_cal", "cal_ess", "cal_ess_frac",
              "n_test", "coverage", "deviation", "coverage_served",
              "unservable_frac", "in_common_support", "in_headline_set"]]


def c5a_seed_range(results, prefix):
    runs = sorted(g for g in glob.glob(os.path.join(results, f"{prefix}_*.csv"))
                  if "_perclass_" not in g and "_frontier_" not in g)
    d = pd.concat([pd.read_csv(g) for g in runs], ignore_index=True)
    w = d[(d.method == "weighted_labelfree") & (d.test_set == "full")].copy()
    w["config"] = w.features + "/" + w.clf
    w["convention"] = w.unattainable.map(CONV)
    rows = []
    for key, g in w.groupby(["source", "target", "config", "convention"]):
        if g.seed.nunique() < 2:
            continue
        v = g.set_size_ratio_matched_valid.dropna()
        r = dict(zip(["source", "target", "config", "convention"], key))
        r.update({"seeds": ",".join(str(x) for x in sorted(g.seed)),
                  "n_seeds": g.seed.nunique()})
        for c in ("marginal_all", "marginal_served", "unservable_frac",
                  "frac_target_unattainable_every_class_exact",
                  "avg_set_size", "avg_set_size_certified",
                  "avg_set_size_uncertified", "worst_class_dev_headline",
                  "n_below_5pp_headline", "worst_class_dev_common_x",
                  "n_below_5pp_common_x", "domain_clf_auc", "ess_frac",
                  "max_weight_share"):
            r[f"{c}_min"] = float(g[c].min())
            r[f"{c}_max"] = float(g[c].max())
        r["worst_class_headline_by_seed"] = ",".join(
            g.sort_values("seed").worst_class_headline.astype(str))
        r["n_seeds_ratio_defined"] = int(len(v))
        r["ratio_valid_min"] = float(v.min()) if len(v) else np.nan
        r["ratio_valid_max"] = float(v.max()) if len(v) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def write_markdown_c5a(tab, named, head, ce, sr, path, title_note):
    """The clean-sample (C5a) tables as Markdown, generated, not typed."""
    L = [f"<!-- generated by rev_E3a_report.py --c5a-markdown; {title_note}; "
         "seed 0; full target -->"]
    t = tab[tab.seed == 0].copy()

    def wc(c, d, nb, n):
        return f"{c} {fmt(d)} ({int(nb)}/{int(n)})" if isinstance(c, str) \
            and c else "—"

    t["worst_common"] = [wc(*x) for x in zip(
        t.worst_class_common_x, t.worst_class_dev_common_x,
        t.n_below_5pp_common_x, t.n_common_classes_x)]
    t["worst_head"] = [wc(*x) for x in zip(
        t.worst_class_headline, t.worst_class_dev_headline,
        t.n_below_5pp_headline, t.n_headline_classes)]
    t["size"] = [f"{c:.2f} + {u:.2f}" for c, u in
                 zip(t.avg_set_size_certified, t.avg_set_size_uncertified)]
    t["who"] = [m if m != "weighted_labelfree" else f"weighted {c}"
                for m, c in zip(t.method, t.config)]
    t["ratio"] = [fmt(r) if v else "undefined" if m != "oracle_target"
                  else "" for r, v, m in zip(t.set_size_ratio_matched_valid,
                                             t.match_valid, t.method)]
    t["ess_s"] = [f"{e:,.0f} ({100 * f:.1f}%)" for e, f in
                  zip(t.ess, t.ess_frac)]
    for ax_col, src, tgt, title in AXES:
        g = t[(t.source == src) & (t.target == tgt)]
        if g.empty:
            continue
        h = head[(head.source == src) & (head.target == tgt)].iloc[0]
        L.append(f"\n#### {title}\n")
        L.append(f"Headline set (≥ {h.headline_min_n} source and target "
                 f"points, Koi_Fish excluded): {h.headline_set.replace(',', ', ')}. "
                 f"Headline worst class (unweighted): **{h.headline_class} "
                 f"{h.unweighted_coverage:.3f}** "
                 f"({h.n_below_5pp} of {h.n_headline_classes} classes more "
                 "than 5pp low).\n")
        base = g[g.method != "weighted_labelfree"]
        base = base[(base.features == "scores") & (base.clf == "gbm")]
        rows = pd.concat([base, g[g.method == "weighted_labelfree"]])
        L.append(md_table(
            rows, ["who", "convention", "marginal_all", "marginal_served",
                   "unservable_frac",
                   "frac_target_unattainable_every_class_exact", "size",
                   "worst_common", "worst_head", "ess_s",
                   "max_weight_share", "domain_clf_auc",
                   "oracle_alpha_matched", "match_gap", "ratio"],
            ["method", "conv.", "marginal", "(S) ref", "true class ∞",
             "every class ∞", "set: cert. + uncert.",
             "worst common (ex Koi) (n>5pp low / n)",
             "worst headline set (n>5pp low / n)", "Kish ESS",
             "max w share", "AUC", "oracle α (same conv.)", "gap",
             "ratio"],
            nd={"match_gap": 4, "max_weight_share": 4,
                "oracle_alpha_matched": 3}))
        n = named[(named.source == src) & (named.target == tgt)
                  & (named.seed == 0)].copy()
        n["who"] = [m if m != "weighted_labelfree" else c
                    for m, c in zip(n.method, n.config)]
        n = n[(n.method == "weighted_labelfree") | (n.config == "scores/gbm")]
        order = (["unweighted"] + [f"{f}/{c}" for f, c in C5A_CONFIGS]
                 + ["oracle_target"])
        pv = n.pivot_table(index=["class", "convention"], columns="who",
                           values="coverage", aggfunc="first")
        pv = pv[[c for c in order if c in pv.columns]].reset_index()
        ess_pv = n[(n.convention == "R")].pivot_table(
            index="class", columns="who", values="cal_ess", aggfunc="first")
        L.append("\nNamed classes, per-class coverage (unweighted, weighted "
                 "by configuration, oracle):\n")
        L.append(md_table(pv, list(pv.columns), list(pv.columns)))
        e2 = ess_pv[[c for c in order if c in ess_pv.columns
                     and c not in ("unweighted", "oracle_target")]]
        nc = n[(n.convention == "R") & (n.method == "unweighted")
               ].groupby("class")[["n_cal", "n_test"]].first()
        e2 = nc.join(e2).reset_index()
        L.append("\nTheir calibration counts and label-free calibration "
                 "Kish ESS:\n")
        L.append(md_table(e2, list(e2.columns), list(e2.columns),
                          nd={c: 1 for c in e2.columns}))

    L.append("\n#### Domain separability and weight degeneracy (label-free "
             "weights, seed 0)\n")
    sp = t[(t.method == "weighted_labelfree") & (t.convention == "R")].copy()
    sp["axis_name"] = sp.source + "→" + sp.target
    sp["top"] = [f"{c} {s:.2f}" if isinstance(c, str) and c else "—"
                 for c, s in zip(sp.every_class_top_class,
                                 sp.every_class_top_share)]
    L.append(md_table(
        sp, ["axis_name", "config", "domain_clf_acc", "domain_clf_auc",
             "ess", "ess_frac", "max_weight", "max_weight_share",
             "src_weight_mean", "unservable_frac",
             "frac_target_unattainable_every_class_exact",
             "n_target_unattainable_every_class_exact", "top",
             "n_every_class_closed_form_disagree"],
        ["axis", "config", "accuracy", "AUC", "Kish ESS", "ESS frac",
         "max w", "max w share", "E_src[w]", "true class ∞",
         "every class ∞ (exact)", "n", "top class among every-class ∞",
         "closed-form disagreements"],
        nd={"ess": 0, "max_weight": 1, "max_weight_share": 4}))

    L.append("\n#### Per-class calibration Kish ESS, label-free weights "
             "(classes with ≥ 30 target points)\n")
    for ax_col, src, tgt, title in AXES:
        g = ce[(ce.source == src) & (ce.target == tgt)
               & (ce.method == "weighted_labelfree") & (ce.n_test >= 30)]
        if g.empty:
            continue
        g = g.assign(config=g.features + "/" + g.clf)
        pv = g.pivot_table(index="class", columns="config", values="cal_ess",
                           aggfunc="first")
        pv = pv[[f"{f}/{c}" for f, c in C5A_CONFIGS
                 if f"{f}/{c}" in pv.columns]]
        nc = g.groupby("class")[["n_cal", "n_test"]].first()
        x = nc.join(pv).sort_values("n_cal", ascending=False).reset_index()
        L.append(f"\n{title}\n")
        L.append(md_table(x, list(x.columns), list(x.columns),
                          nd={c: 1 for c in pv.columns}))

    if len(sr):
        L.append("\n#### Seeds 0–2 (label-free weights, min–max)\n")
        sr = sr.copy()
        sr["axis_name"] = sr.source + "→" + sr.target

        def rng(a, b, nd=3):
            return f"{a:.{nd}f}–{b:.{nd}f}"
        sr["marg"] = [rng(a, b) for a, b in zip(sr.marginal_all_min,
                                                sr.marginal_all_max)]
        sr["cert"] = [rng(a, b, 2) for a, b in zip(
            sr.avg_set_size_certified_min, sr.avg_set_size_certified_max)]
        sr["unc"] = [rng(a, b, 2) for a, b in zip(
            sr.avg_set_size_uncertified_min, sr.avg_set_size_uncertified_max)]
        sr["uns"] = [rng(a, b) for a, b in zip(sr.unservable_frac_min,
                                               sr.unservable_frac_max)]
        sr["every"] = [rng(a, b) for a, b in zip(
            sr.frac_target_unattainable_every_class_exact_min,
            sr.frac_target_unattainable_every_class_exact_max)]
        sr["head"] = [rng(a, b) for a, b in zip(
            sr.worst_class_dev_headline_min, sr.worst_class_dev_headline_max)]
        sr["auc"] = [rng(a, b) for a, b in zip(sr.domain_clf_auc_min,
                                               sr.domain_clf_auc_max)]
        sr["ratio"] = [(rng(a, b, 2) if n else "undefined") + f" ({n}/{k})"
                       for a, b, n, k in zip(sr.ratio_valid_min,
                                             sr.ratio_valid_max,
                                             sr.n_seeds_ratio_defined,
                                             sr.n_seeds)]
        L.append(md_table(
            sr, ["axis_name", "config", "convention", "marg", "uns", "every",
                 "cert", "unc", "head", "worst_class_headline_by_seed",
                 "auc", "ratio"],
            ["axis", "config", "conv.", "marginal", "true class ∞",
             "every class ∞", "certified", "uncertified",
             "worst headline dev", "worst headline class by seed", "AUC",
             "ratio (seeds defined)"]))

    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"Wrote {path}")


def c5a_checks(s, pc):
    """Internal consistency of the C5a columns. Stops on any violation.

    certified + uncertified = set size; uncertified is 0 under (R) and equals
    the mean number of unattainable classes under (I); the served marginal
    and the unservable fraction do not depend on the convention; the exact
    every-class fraction can exceed neither the true-class fraction nor,
    under (I), the fraction of all-label sets; per-class calibration ESS does
    not depend on the convention or the test set.
    """
    tol = 1e-9
    bad = []
    d = s.copy()
    x = (d.avg_set_size_certified + d.avg_set_size_uncertified
         - d.avg_set_size).abs().max()
    if x > tol:
        bad.append(f"certified + uncertified != set size (max {x})")
    r = d[d.unattainable == "refuse"]
    if r.avg_set_size_uncertified.abs().max() > tol:
        bad.append("uncertified labels under refuse")
    i = d[d.unattainable == "include"]
    x = (i.avg_set_size_uncertified - i.mean_unattainable_classes).abs().max()
    if x > tol:
        bad.append(f"include: uncertified != mean_unattainable_classes ({x})")
    key = ["run_tag", "test_set", "method"]
    for col in ("marginal_served", "unservable_frac",
                "frac_target_unattainable_every_class_exact"):
        sp = d.groupby(key)[col].agg(lambda v: np.nanmax(v) - np.nanmin(v)
                                     if v.notna().any() else 0.0)
        if sp.max() > tol:
            bad.append(f"{col} differs between conventions ({sp.max()})")
    # The exact every-class fraction is computed over the whole target, so
    # compare it only with rows scored on the whole target (the oracle is
    # always scored on its half, where it has no every-class point).
    f = d[(d.test_set == "full") & (d.method != "oracle_target")]
    x = (f.frac_target_unattainable_every_class_exact
         - f.unservable_frac).max()
    if x > tol:
        bad.append(f"every-class fraction exceeds true-class fraction ({x})")
    fi = f[f.unattainable == "include"]
    x = (fi.frac_target_unattainable_every_class_exact
         - fi.frac_full_set).max()
    if x > tol:
        bad.append(f"every-class fraction exceeds full-set fraction ({x})")
    sp = pc.groupby(["run_tag", "method", "class"]).cal_ess.agg(
        lambda v: v.max() - v.min())
    if sp.max() > tol:
        bad.append(f"per-class cal ESS depends on rule/test set ({sp.max()})")
    if bad:
        sys.exit("C5a consistency check FAILED: " + "; ".join(bad)
                 + ". Stopping.")
    nd = int(d.n_every_class_closed_form_disagree.max())
    print(f"C5a consistency checks passed on {len(d):,} rows (closed-form "
          f"every-class condition: max {nd} disagreeing target points)")


def c5a_full_vs_half(s):
    """Source-calibrated methods on the whole target vs on the oracle's
    held-out half (identical test points for every method)."""
    m = s[s.method.isin(["unweighted", "weighted_labelfree"])]
    cols = ["marginal_all", "avg_set_size", "avg_set_size_certified",
            "unservable_frac", "set_size_ratio_matched_valid"]
    key = ["source", "target", "features", "clf", "seed", "unattainable",
           "method"]
    f = m[m.test_set == "full"].set_index(key)[cols]
    h = m[m.test_set == "half"].set_index(key)[cols]
    out = f.join(h, lsuffix="_full", rsuffix="_half").reset_index()
    for c in cols:
        out[f"{c}_absdiff"] = (out[f"{c}_full"] - out[f"{c}_half"]).abs()
    return out


def c5a_compare(results, prefix, exact_prefix, now):
    """This run against an earlier one, same axis/config/rule/method.

    The earlier run (E3a) used data/analysis.pkl and kept q_value in the
    physical block, so for both/* and physical/* two things change at once;
    for scores/* only the sample changes. The earlier certified/uncertified
    split is reconstructed exactly: under refuse every label is certified,
    under include the uncertified labels are the unattainable classes.
    """
    runs = sorted(g for g in glob.glob(os.path.join(results, f"{prefix}_*.csv"))
                  if "_perclass_" not in g and "_frontier_" not in g)
    if not runs:
        sys.exit(f"no {prefix}_*.csv in {results} to compare with. Stopping.")
    d = pd.concat([pd.read_csv(g) for g in runs], ignore_index=True)
    def sel(x):
        return ((x.seed == 0) & (x.test_set == "full")
                & x.method.isin(C5A_METHODS)
                & np.array([(f, c) in C5A_CONFIGS
                            for f, c in zip(x.features, x.clf)], dtype=bool))
    d = d[(d.truth == "agree") & sel(d)].copy()
    unc = np.where(d.unattainable == "include", d.mean_unattainable_classes,
                   0.0)
    d["avg_set_size_uncertified"] = unc
    d["avg_set_size_certified"] = d.avg_set_size - unc
    d["match_valid"] = d.match_gap.abs() <= 0.005
    d["set_size_ratio_matched_valid"] = np.where(
        d.match_valid & (d.method != "oracle_target"),
        d.set_size_ratio_matched, np.nan)
    key = ["source", "target", "features", "clf", "unattainable", "method"]
    if exact_prefix:
        ex = sorted(g for g in glob.glob(os.path.join(results,
                                                      f"{exact_prefix}_*.csv"))
                    if "_perclass_" not in g and "_frontier_" not in g)
        e = pd.concat([pd.read_csv(g) for g in ex], ignore_index=True)
        e = e[(e.truth == "agree") & (e.seed == 0) & (e.test_set == "full")]
        e = e[key + ["frac_target_unattainable_every_class_exact"]]
        if e.duplicated(key).any():
            sys.exit("duplicate rows in the exact-fraction runs. Stopping.")
        d = d.merge(e, on=key, how="left", validate="1:1")
    else:
        d["frac_target_unattainable_every_class_exact"] = np.nan
    cols = ["marginal_all", "marginal_served", "unservable_frac",
            "frac_target_unattainable_every_class_exact", "avg_set_size",
            "avg_set_size_certified", "avg_set_size_uncertified",
            "worst_class_common_x", "worst_class_dev_common_x",
            "n_below_5pp_common_x", "n_common_classes_x", "ess", "ess_frac",
            "max_weight_share", "domain_clf_auc", "oracle_alpha_matched",
            "match_gap", "set_size_ratio_matched_valid"]
    a = d[key + cols].set_index(key)
    b = now[sel(now)][key + cols].set_index(key)
    for name, z in (("earlier", a), ("this", b)):
        if z.index.duplicated().any():
            sys.exit(f"duplicate keys in the {name} run. Stopping.")
    out = a.join(b, how="outer", lsuffix="_r1", rsuffix="_c5a").reset_index()
    out.insert(4, "q_value_in_r1", out.features.isin(["both", "physical"]))
    print(f"comparison with the earlier run: {len(a):,} earlier rows, {len(b):,} "
          f"now, {len(out):,} joined")
    return out


def c5a_main(args, s, pc, ce, o):
    """Write the C5a tables (see the module docstring)."""
    c5a_checks(s, pc)
    head = c5a_headline_class(s, pc)
    head.to_csv(o("headline_class"), index=False)
    print(f"Wrote {o('headline_class')}")
    with pd.option_context("display.width", 250):
        print(head.drop(columns=["headline_set"]).to_string(index=False))
    tab = c5a_table(s)
    tab.to_csv(o("table"), index=False)
    print(f"Wrote {o('table')} ({len(tab):,} rows)")
    named = c5a_named(pc, head)
    named.to_csv(o("named_classes"), index=False)
    print(f"Wrote {o('named_classes')} ({len(named):,} rows)")
    sr = c5a_seed_range(args.results, args.prefix)
    sr.to_csv(o("seed_range_c5a"), index=False)
    print(f"Wrote {o('seed_range_c5a')} ({len(sr):,} rows)")
    fh = c5a_full_vs_half(s)
    fh.to_csv(o("full_vs_half"), index=False)
    print(f"Wrote {o('full_vs_half')}; max |full - half|: "
          + ", ".join(f"{c} {fh[f'{c}_absdiff'].max():.4f}" for c in
                      ("marginal_all", "avg_set_size",
                       "set_size_ratio_matched_valid")))
    if args.compare_prefix:
        cmpr = c5a_compare(args.results, args.compare_prefix,
                           args.compare_exact_prefix, s)
        cmpr.to_csv(o("vs_first_round"), index=False)
        print(f"Wrote {o('vs_first_round')} ({len(cmpr):,} rows)")
    if args.c5a_markdown:
        write_markdown_c5a(tab, named, head, ce, sr, args.c5a_markdown,
                           args.title_note)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--prefix", default="rev_E3a_run",
                    help="prefix the grid runs were written with "
                         "(weighted_cp.py --out-prefix)")
    ap.add_argument("--out", default="rev_E3a",
                    help="prefix for the collected tables")
    ap.add_argument("--figs", default="figs_rev")
    ap.add_argument("--fig-truth", default="agree", choices=["agree", "vol"])
    ap.add_argument("--seed", type=int, default=0,
                    help="keep only rows from runs with this seed")
    ap.add_argument("--markdown", default="",
                    help="also write the notes tables as Markdown here")
    # ---- clean-sample run (C5a). Defaults reproduce the E3a behaviour.
    ap.add_argument("--fig-prefix", default="E3a",
                    help="figure file prefix in --figs (E3a: E3a_frontier, "
                         "E3a_class_ess)")
    ap.add_argument("--title-note", default="agreement subset",
                    help="sample description printed in the figure titles")
    ap.add_argument("--cp-shift-ref", default="",
                    help="cp_shift.py summary CSV for the sample the runs "
                         "used; default results/summary_agree_ci.csv (the "
                         "original Table 1 run on data/analysis.pkl)")
    ap.add_argument("--c5a", action="store_true",
                    help="also write the C5a tables (<out>_table.csv, "
                         "<out>_named_classes.csv, <out>_headline_class.csv, "
                         "<out>_seed_range_c5a.csv)")
    ap.add_argument("--c5a-markdown", default="",
                    help="with --c5a: write the C5a notes tables here")
    ap.add_argument("--compare-prefix", default="",
                    help="with --c5a: run prefix of an earlier run (e.g. "
                         "rev_E3a_run) to set side by side with this one in "
                         "<out>_vs_first_round.csv")
    ap.add_argument("--compare-exact-prefix", default="",
                    help="with --compare-prefix: run prefix holding the "
                         "earlier run's exact every-class fraction (e.g. "
                         "rev_E3a_verify_run)")
    args = ap.parse_args()

    s, pc, fr = load(args.results, args.prefix, args.seed)
    check_against_cp_shift(s, args.results, args.cp_shift_ref or None)
    o = lambda n: os.path.join(args.results, f"{args.out}_{n}.csv")

    s.to_csv(o("summary"), index=False)
    print(f"Wrote {o('summary')} ({len(s):,} rows)")

    cols = ["truth", "axis", "source", "target", "features", "clf",
            "unattainable", "method", "n_source", "n_target", "n_test_eval",
            "marginal_all", "marginal_served", "unservable_frac",
            "avg_set_size", "mean_unattainable_classes", "frac_empty_set",
            "worst_class_dev_common_x", "worst_class_common_x",
            "n_below_5pp_common_x", "n_common_classes_x",
            "worst_class_dev_common", "worst_class_common",
            "n_below_5pp_common", "worst_class_dev", "worst_class",
            "n_below_5pp", "classes_scored", "ess", "ess_frac", "max_weight",
            "max_weight_share", "domain_clf_acc", "domain_clf_auc",
            "legacy_marginal", "legacy_avg_set_size"]
    head = s[s.test_set == "full"][cols]
    head.to_csv(o("headline"), index=False)
    print(f"Wrote {o('headline')} ({len(head):,} rows)")

    mcols = ["truth", "axis", "source", "target", "features", "clf",
             "test_set", "unattainable", "method", "marginal_all",
             "avg_set_size", "mean_unattainable_classes",
             "oracle_alpha_matched", "oracle_marginal_matched",
             "oracle_set_size_matched", "oracle_unservable_matched",
             "match_gap", "set_size_ratio_matched", "oracle_alpha_atleast",
             "oracle_set_size_atleast", "set_size_ratio_atleast",
             "oracle_alpha_matched_any", "oracle_set_size_matched_any",
             "set_size_ratio_matched_any", "legacy_marginal",
             "legacy_avg_set_size", "legacypair_oracle_alpha",
             "legacypair_oracle_marginal", "legacypair_oracle_set_size",
             "legacypair_set_size_ratio"]
    mt = s[s.method != "oracle_target"][mcols]
    mt.to_csv(o("matched"), index=False)
    print(f"Wrote {o('matched')} ({len(mt):,} rows)")

    # ESS depends on neither the rule nor the test set for the calibration
    # side; keep test_set=full so n_test is the whole target for the
    # source-calibrated methods, and carry coverage under both rules.
    base = pc[(pc.test_set == "full")]
    ref = base[base.unattainable == "refuse"].drop(columns=["unattainable"])
    inc = base[base.unattainable == "include"][
        ["run_tag", "method", "class", "coverage"]].rename(
        columns={"coverage": "coverage_include"})
    ce = ref.rename(columns={"coverage": "coverage_refuse"}).merge(
        inc, on=["run_tag", "method", "class"], how="left", validate="1:1")
    ce = ce[["truth", "axis", "source", "target", "features", "clf",
             "method", "class", "n_cal", "cal_ess", "cal_ess_frac",
             "cal_max_weight_share", "n_test", "test_ess", "coverage_refuse",
             "coverage_include", "coverage_served", "unservable_frac",
             "scored", "in_common_support", "artifact"]]
    ce.to_csv(o("class_ess"), index=False)
    print(f"Wrote {o('class_ess')} ({len(ce):,} rows)")

    ft = frontier_table(fr)
    ft.to_csv(o("frontier"), index=False)
    print(f"Wrote {o('frontier')} ({len(ft):,} rows)")

    sep = s[(s.test_set == "full") & (s.unattainable == "refuse")
            & s.method.isin(["weighted_labelfree", "weighted_classcond"])][
        ["truth", "axis", "source", "target", "features", "clf", "method",
         "n_source", "n_target", "domain_clf_acc", "domain_clf_auc", "ess",
         "ess_frac", "max_weight", "max_weight_share", "src_weight_mean",
         "tgt_inv_weight_mean", "tgt_weight_median", "tgt_weight_q90",
         "tgt_weight_q99", "tgt_weight_max",
         "frac_target_unattainable_every_class", "unservable_frac",
         "mean_unattainable_classes", "frac_points_any_unattainable",
         "n_classcond_fitted"]]
    sep.to_csv(o("separability"), index=False)
    print(f"Wrote {o('separability')} ({len(sep):,} rows)")

    os.makedirs(args.figs, exist_ok=True)
    if args.c5a:  # primary convention (I) on top, named as in the paper
        fkw = {"rules": ("include", "refuse"),
               "row_labels": {"include": "(I) ∞ threshold",
                              "refuse": "(R) refusal = miss"}}
    else:
        fkw = {}
    plot_frontier(s, ft, os.path.join(args.figs, f"{args.fig_prefix}_frontier"),
                  args.fig_truth, title_note=args.title_note, **fkw)
    plot_class_ess(ce, os.path.join(args.figs,
                                    f"{args.fig_prefix}_class_ess"),
                   args.fig_truth, title_note=args.title_note)
    if args.markdown:
        write_markdown(s, ce, args.markdown, args.fig_truth)

    if args.c5a:
        c5a_main(args, s, pc, ce, o)

    st = seed_table(args.results, args.prefix)
    st.to_csv(o("seeds"), index=False)
    print(f"Wrote {o('seeds')} ({len(st):,} rows, seeds "
          f"{sorted(st.seed.unique())})")
    if st.seed.nunique() > 1:
        w = st[(st.method == "weighted_labelfree") & (st.test_set == "full")]
        g = w.groupby(["truth", "source", "target", "features", "clf",
                       "unattainable"])
        spec = dict(n_seeds=("seed", "nunique"),
                    marginal_min=("marginal_all", "min"),
                    marginal_max=("marginal_all", "max"),
                    set_min=("avg_set_size", "min"),
                    set_max=("avg_set_size", "max"),
                    ratio_min=("set_size_ratio_matched", "min"),
                    ratio_max=("set_size_ratio_matched", "max"),
                    legacy_ratio_min=("legacypair_set_size_ratio", "min"),
                    legacy_ratio_max=("legacypair_set_size_ratio", "max"))
        if "set_size_ratio_matched_valid" in w.columns:  # [C5a]
            spec.update(
                ratio_valid_min=("set_size_ratio_matched_valid", "min"),
                ratio_valid_max=("set_size_ratio_matched_valid", "max"),
                n_seeds_ratio_valid=("set_size_ratio_matched_valid", "count"))
        agg = g.agg(**spec)
        agg = agg[agg.n_seeds > 1].reset_index()
        agg.to_csv(o("seed_range"), index=False)
        print(f"Wrote {o('seed_range')}")
        with pd.option_context("display.width", 250):
            print(agg.round(3).to_string(index=False))

    # ---- console digest: label-free weighted CP vs the oracle, per axis
    d = mt[(mt.method == "weighted_labelfree") & (mt.test_set == "full")]
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print("\nweighted_labelfree vs oracle at matched coverage (full "
              "target):")
        print(d[["truth", "source", "target", "features", "clf",
                 "unattainable", "marginal_all", "avg_set_size",
                 "oracle_alpha_matched", "oracle_set_size_matched",
                 "set_size_ratio_matched", "legacypair_set_size_ratio"]]
              .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
