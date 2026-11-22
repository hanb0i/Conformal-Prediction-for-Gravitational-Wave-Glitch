"""
Is the O3a -> O3b `Low_Frequency_Lines` failure an artifact of the O3 scores?

ML4PS review XpHa, weakness 4: the paper's Limitations say the deposited O3
score columns are inconsistent with the classifier-confidence field, yet the
paper's O3a -> O3b `Low_Frequency_Lines` result (Table 1) comes from O3. This
script asks whether that number measures data shift or a change of score
function.

Split conformal validity needs only a FIXED score function applied identically
to calibration and test data. It does not need the scores to be a posterior,
or to agree with `ml_confidence`. The O3 inconsistency therefore matters only
if (a) the deposited score function differs between O3a and O3b, or (b) the
scores are corrupted in a class-specific way. Notation used throughout:

    D   the 22 deposited score columns (what the conformal method uses)
    M   the `ml_label` / `ml_confidence` fields (a classifier we only see
        through its top label and that label's confidence)
    S   = ml_confidence / D[ml_label], defined where ml_label is one of the 22

What it does, in order:

  0  loads the agreement subset by the exact filter sequence of
     `cp_shift.py --truth agree --min-votes 5 --min-frac 0.8` and checks the
     row count expected for --data; the diagnostic columns are computed on
     the full table first, so they are identical in both views
  1  consistency diagnostics by run x detector and by run x detector x true
     class: S, argmax22 == ml_label, ml_confidence == max22, raw row sums
     (from the deposited CSVs), NOTA mass; per-class recall of D and of M
     against the volunteer truth; a direct test of the "22-of-24 slice"
     hypothesis; a formatting fingerprint of the raw CSV numbers
  2  time series (weekly, per detector) of the diagnostics and of the
     `Low_Frequency_Lines` coverage proxy; a single change-point search; the
     same diagnostics stratified by M's confidence, and O3b standardised to
     O3a's composition, to separate a change of function from a change of mix
  3  O3a -> O3b Mondrian restricted to subsets where the score function is
     plausibly the same on both sides, with calibration+test bootstrap CIs
  4  the same, within each detector
  5  `Low_Frequency_Lines` under the clean-posterior shifts (O1 -> O2, and
     H1 <-> L1 within O1+O2), plus within-run detector shifts inside O3a and
     inside O3b, which hold the run (and any per-run processing) fixed
  6  whether the shift is visible in the physical trigger metadata of true
     `Low_Frequency_Lines` glitches, and how much of the coverage drop a
     physics-only reweighting of O3a reproduces

Section 2 also builds a DAY-LEVEL regime of the D-vs-M relationship
(day_regime(): among rows where M is confident and labels something other
than Scattered_Light or the focus class, the fraction with S in band). It is
used in section 3 to hold the score function fixed on both sides, and to test
which of D and M changed (per-class recall against the volunteer truth by
regime).
The day's Scattered_Light share by M's label is used as an environmental
covariate that involves no deposited score.

Conventions follow cp_shift.py: A(x, y) = 1 - f_y(x), quantiles are never
clamped (NaN threshold -> unservable, counted and reported), `marginal`
excludes unservable test points and `marginal_all` counts them as misses.
The Mondrian and bootstrap code is imported from cp_shift.py unchanged; the
bootstrap seed for each configuration follows cp_shift.py's rule, so the full
O3a -> O3b and O1 -> O2 rows reproduce Table 1 exactly.

Outputs: results/<prefix>_*.csv, figs_rev/<fig-prefix>_*.png and .pdf
(defaults rev_E2 / E2, the first round).

Clean-sample rerun (revision round 2):

  * --data data/analysis_clean.pkl (clean_sample.py: Gravity Spy CNN training
    glitches and re-uploads removed). The expected agreement-subset size now
    follows --data (166,768 for analysis.pkl, 150,661 for analysis_clean.pkl)
    unless --expect-rows is given.
  * Unattainable thresholds: every configuration reports the three
    conventions of conventions.py. (I) infinite threshold is primary; (R)
    refusal counted as a miss; (S) served-only is reference only. Set size is
    reported as certified labels (finite thresholds) + uncertified labels
    (classes included only through an infinite threshold). The bootstrap is
    conventions.bootstrap_conventions, which draws the same random sequence as
    cp_shift.bootstrap_ci, so per-class intervals are unchanged.
  * Score version by DATE, from the D-only saturation test: the daily
    fraction of glitches with max22 > 0.999 among
    glitches the volunteers label as stable non-scattering classes. No
    ml_label / ml_confidence field enters it. Its best single change point per
    detector defines the version: O3a and O3b days before the change are the
    older version, O3b days from the change on are the newer one. New subsets
    hold the version fixed this way, split the newer version by calendar
    period (2019 vs 2020) and environment, and split the older-version O3b
    days at the 2019-11-08 scattered-light surge.
  * The physics-only density-ratio models of section 6 exclude q_value (it
    carries a 1e20 missing-value code). --reweight-q-value restores the
    first-round feature sets.
  * Each configuration also names its headline worst class: the lowest
    coverage class with >= 500 calibration and >= 500 test points, excluding
    Koi_Fish.

Usage:
    OMP_NUM_THREADS=2 python3 o3_validity.py --bootstrap 500 --seed 0
    OMP_NUM_THREADS=2 python3 o3_validity.py --data data/analysis_clean.pkl \\
        --prefix rev_C3 --fig-prefix C3 --bootstrap 500 --seed 0
"""

import argparse
import glob
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from cp_shift import CLASSES_22, nonconformity, run_split
from conventions import (arrays, nc_matrix, conv_eval, summarise_conv,
                         per_class, bootstrap_conventions, worst_class)

# cp_shift.bootstrap_ci takes nanpercentile over classes that have no finite
# threshold in any replicate; the resulting NaN is the intended answer.
warnings.filterwarnings("ignore", message="All-NaN slice encountered")

# Expected agreement-subset size per input table (same filter path as
# cp_shift.py --truth agree --min-votes 5 --min-frac 0.8).
EXPECT_ROWS = {"analysis.pkl": 166768, "analysis_clean.pkl": 150661}
# Volunteer classes used by the D-only score-version test: stable,
# non-scattering morphologies.
STABLE = ["Blip", "Koi_Fish", "Extremely_Loud", "No_Glitch", "Whistle",
          "Low_Frequency_Burst", "Tomte"]
SURGE_DAY = pd.Timestamp("2019-11-08")     # scattered-light surge split date
YEAR_SPLIT = pd.Timestamp("2020-01-01")
HEADLINE_EXCLUDE = ["Koi_Fish"]            # headline worst-class rule

PHYS = ["duration", "peak_frequency", "central_freq", "bandwidth",
        "amplitude", "snr", "q_value"]
# Feature sets for the physics-only reweighting of section 6. `amplitude` is a
# calibrated strain amplitude, so a pipeline/calibration change between runs
# could move it without any change in the glitch population; the reduced sets
# check that the conclusion does not hinge on it. q_value is excluded from
# every density-ratio model (revision decision);
# --reweight-q-value restores the first-round sets "all7" / "no_amplitude".
PHYS_NOQ = [c for c in PHYS if c != "q_value"]
PHYS_SETS = {
    "all6_no_q": PHYS_NOQ,
    "no_amplitude_no_q": [c for c in PHYS_NOQ if c != "amplitude"],
    "shape5": ["duration", "peak_frequency", "central_freq", "bandwidth",
               "snr"],
    # Plus the environment: the share of that day's glitches (same detector)
    # that M labels Scattered_Light. A day-level covariate, not a glitch
    # property, and it uses no deposited score.
    "shape5+day_sl_share": ["duration", "peak_frequency", "central_freq",
                            "bandwidth", "snr", "day_sl_share"],
}
# First-round sets (with q_value), used only with --reweight-q-value.
PHYS_SETS_FIRST_ROUND = {
    "all7": PHYS,
    "no_amplitude": [c for c in PHYS if c != "amplitude"],
    "shape5": PHYS_SETS["shape5"],
    "shape5+day_sl_share": PHYS_SETS["shape5+day_sl_share"],
}
NEW_O3_CLASSES = ["Fast_Scattering", "Blip_Low_Frequency"]
# Classes printed in the console tables: the focus class, the other classes
# quoted in Table 1, and the large O3 classes.
SHOW_CLASSES = ["Low_Frequency_Lines", "Scattered_Light", "None_of_the_Above",
                "Low_Frequency_Burst", "Repeating_Blips", "Whistle",
                "Power_Line", "Blip", "Koi_Fish", "Extremely_Loud",
                "No_Glitch", "Tomte"]
CONF_BINS = [0.0, 0.5, 0.9, 0.99, 0.999, 1.0 + 1e-9]
CONF_LABELS = ["<0.5", "0.5-0.9", "0.9-0.99", "0.99-0.999", ">=0.999"]
GPS_EPOCH = pd.Timestamp("1980-01-06")
GPS_MINUS_UTC = 18          # leap seconds, constant from 2017-01-01 onward
COL_H1, COL_L1, COL_3 = "#2a78d6", "#eb6834", "#1baf7a"
IFO_COL = {"H1": COL_H1, "L1": COL_L1}


# ------------------------------------------------------------------ loading

def out_csv(args, name):
    """Output path results/<prefix>_<name>.csv."""
    return os.path.join(args.results, f"{args.prefix}_{name}.csv")


def add_diagnostics(d, tol):
    """Per-row consistency diagnostics, computed once on the full table."""
    S = d[CLASSES_22].to_numpy(float)
    idx = {c: i for i, c in enumerate(CLASSES_22)}
    d["max22"] = S.max(axis=1)
    mi = d["ml_label"].astype(str).map(idx)
    ok = mi.notna().to_numpy()
    at_ml = np.full(len(d), np.nan)
    at_ml[ok] = S[np.flatnonzero(ok), mi[ok].astype(int).to_numpy()]
    d["score_at_ml"] = at_ml
    with np.errstate(divide="ignore", invalid="ignore"):
        d["S_ratio"] = d["ml_confidence"].to_numpy() / at_ml
        d["abs_log_S"] = np.abs(np.log(d["S_ratio"].to_numpy()))
        ent = -(S * np.log(np.where(S > 0, S, 1.0))).sum(axis=1)
    d["entropy22"] = ent
    d["argmax_eq_ml"] = d["argmax22"].astype(str) == d["ml_label"].astype(str)
    # The task's "S in [0.95, 1.05]" band; NaN (ml_label outside the 22) is
    # never in band.
    d["S_band"] = (d["S_ratio"] >= 1 - tol) & (d["S_ratio"] <= 1 + tol)
    d["date"] = GPS_EPOCH + pd.to_timedelta(d["event_time"] - GPS_MINUS_UTC,
                                            unit="s")
    d["day"] = d["date"].dt.floor("D")
    d["week"] = d["date"].dt.to_period("W").dt.start_time
    return d


def day_regime(full, args):
    """
    Day-level regime of the D-vs-M relationship, per detector, O3 only.

    r = fraction of rows with S in band, among rows where M is confident
    (ml_confidence >= args.regime_conf) and ml_label is one of the 22 but is
    neither Scattered_Light nor the focus class. Restricting to confident M
    rows removes the dependence on how many rows are near-ambiguous;
    excluding Scattered_Light removes the dependence on the scattered-light
    share of the day; excluding the focus class keeps the regime label from
    being
    built out of the very rows whose coverage is evaluated. The statistic
    uses no volunteer label and no row's own focus-class score.

    Also returns the day's Scattered_Light share by M's label over all rows,
    an environmental covariate that uses no deposited score.
    """
    o3 = full[full.run.isin(["O3a", "O3b"])]
    ml = o3["ml_label"].astype(str)
    st = o3[ml.isin(CLASSES_22) & ~ml.isin(["Scattered_Light",
                                             args.focus_class])
            & (o3.ml_confidence >= args.regime_conf)]
    a = st.groupby(["ifo", "day"]).agg(n_regime_rows=("S_band", "size"),
                                       regime_r=("S_band", "mean"))
    b = o3.groupby(["ifo", "day"]).agg(
        run=("run", "first"), n_day=("run", "size"),
        day_sl_share=("ml_label",
                      lambda s: float((s.astype(str) == "Scattered_Light")
                                      .mean())))
    d = b.join(a, how="left").reset_index()
    d.loc[d.n_regime_rows.fillna(0) < args.regime_min_rows, "regime_r"] = np.nan
    return d


def regime_label(r, thr):
    return np.where(np.isnan(r), "unknown", np.where(r >= thr, "B", "A"))


def donly_version(df, args):
    """
    D-only score-version test. Daily, per detector,
    over O3: the fraction of agreement-subset glitches whose volunteer label
    is one of STABLE and whose deposited max22 exceeds args.donly_sat. Only
    the deposited scores and the volunteer label enter; no ml_label or
    ml_confidence. The best single change point (change_point(), weighted by
    rows per day, days with >= args.donly_min_rows rows) dates the version
    change. A second search restricted to O3a checks that O3a has no step of
    its own.

    Returns (daily table, change-point table, {ifo: first day of the newer
    version}).
    """
    st = df[df.run.isin(["O3a", "O3b"]) & df.truth.isin(STABLE)]
    st = st.assign(sat=(st.max22 > args.donly_sat))
    daily = st.groupby(["ifo", "day"]).agg(
        n=("sat", "size"), sat=("sat", "mean"),
        run=("run", "first")).reset_index()
    rows, change = [], {}
    for ifo in ["H1", "L1"]:
        d = daily[(daily.ifo == ifo) & (daily.n >= args.donly_min_rows)]
        for scope, dd in (("O3", d), ("O3a_only", d[d.run == "O3a"]),
                          ("O3b_only", d[d.run == "O3b"])):
            cp = change_point(dd[["day", "run", "sat", "n"]], "sat")
            if cp is None:
                continue
            if scope != "O3":
                # the run split is degenerate inside one run
                cp["run_split_frac_var_removed"] = np.nan
            rows.append({"ifo": ifo, "statistic": "donly_saturation",
                         "scope": scope, "sat_threshold": args.donly_sat,
                         "min_rows_per_day": args.donly_min_rows,
                         "n_glitches": int(dd.n.sum()), **cp})
            if scope == "O3":
                change[ifo] = pd.Timestamp(cp["best_split_first_day_after"])
    cpt = pd.DataFrame(rows)
    daily = daily.assign(min_rows_ok=daily.n >= args.donly_min_rows)
    return daily, cpt, change


def version_label(d, change):
    """
    Score version per row from the D-only change dates: 'O1O2' for O1/O2,
    'old' for O3a and for O3b days before the change, 'new' from it on.
    """
    ch = d.ifo.map({k: v for k, v in change.items()})
    new = d.run.eq("O3b") & (d.day >= ch)
    return pd.Series(np.where(d.run.isin(["O1", "O2"]), "O1O2",
                              np.where(new, "new", "old")), index=d.index)


def donly_tables(df, args):
    """
    Per class and detector, D-only saturation (max22 > donly_sat) and D / M
    recall against the volunteer truth by period: O3a, O3b before the D-only
    change date, O3b from it on. M's recall is shown for contrast only; it
    does not enter the version test.
    """
    sub = df[df.run.isin(["O3a", "O3b"])]
    period = np.where(sub.run == "O3a", "O3a",
                      np.where(sub.score_version == "old", "O3b_old",
                               "O3b_new"))
    sub = sub.assign(period=period, sat=sub.max22 > args.donly_sat)
    rows = []
    for det in ["both", "H1", "L1"]:
        g0 = sub if det == "both" else sub[sub.ifo == det]
        for (k, p), g in g0.groupby(["truth", "period"]):
            rows.append({"detector": det, "truth": k, "period": p,
                         "n": len(g), "in_STABLE": k in STABLE,
                         "D_saturated": g.sat.mean(),
                         "recall_D_argmax22": (g.argmax22.astype(str) == k)
                         .mean(),
                         "recall_M_ml_label": (g.ml_label.astype(str) == k)
                         .mean()})
        g = g0[g0.truth.isin(STABLE)]
        for p, gg in g.groupby("period"):
            rows.append({"detector": det, "truth": "STABLE_pooled",
                         "period": p, "n": len(gg), "in_STABLE": True,
                         "D_saturated": gg.sat.mean(),
                         "recall_D_argmax22": np.nan,
                         "recall_M_ml_label": np.nan})
    return pd.DataFrame(rows)


def load(args):
    """
    Full table (with diagnostics) and the agreement subset, the latter built
    by the exact filter sequence of cp_shift.py --truth agree, in the same
    order, so the calibration/test frames have the same rows in the same order
    and the imported bootstrap reproduces Table 1.
    """
    if not os.path.exists(args.data):
        sys.exit(f"{args.data} not found. Run build_dataset.py first.")
    full = pd.read_pickle(args.data)
    print(f"rows in analysis table: {len(full):,}")
    full = add_diagnostics(full, args.s_tol)

    ds = pd.read_pickle(args.ds_labels)
    need = ["gravityspy_id", "ds_label22", "ds_conf22", "ds_scoreable"]
    miss = [c for c in need if c not in ds.columns]
    if miss:
        sys.exit(f"{args.ds_labels} missing columns {miss}. Stopping.")
    df = full.merge(ds[need], on="gravityspy_id", how="inner")
    print(f"joined DS labels: {len(df):,} of {len(full):,} rows matched")
    n1 = len(df)
    df = df[df.ds_scoreable]
    print(f"dropped {n1 - len(df):,} rows whose DS argmax is a volunteer-only "
          "class with no score column")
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
    df["truth"] = df["vol_label"].astype(str)
    print(f"agreement subset: {len(df):,} rows")
    if args.expect_rows and len(df) != args.expect_rows:
        sys.exit(f"Expected {args.expect_rows:,} rows (the agreement subset "
                 f"of {args.data}), got {len(df):,}. Not comparable. "
                 "Stopping.")
    if df.gravityspy_id.duplicated().any():
        sys.exit("duplicated gravityspy_id in the agreement subset. Stopping.")
    print("  by run x ifo: " + ", ".join(
        f"{r}/{i} {n:,}" for (r, i), n in df.groupby(["run", "ifo"]).size()
        .items()))
    return full, df


# ---------------------------------------------------- section 1: diagnostics

def diag_row(g, truth=None):
    """Summary of the consistency diagnostics over one group of rows."""
    in22 = g["ml_label"].astype(str).isin(CLASSES_22).to_numpy()
    s = g["S_ratio"].to_numpy()[in22]
    out = {
        "n": len(g),
        "frac_ml_label_in22": in22.mean() if len(g) else np.nan,
        "n_ml_label_in22": int(in22.sum()),
        "S_median": np.median(s) if len(s) else np.nan,
        "S_p05": np.quantile(s, 0.05) if len(s) else np.nan,
        "S_p95": np.quantile(s, 0.95) if len(s) else np.nan,
        "frac_S_le_1": (s <= 1 + 1e-9).mean() if len(s) else np.nan,
        "frac_S_band": g["S_band"].to_numpy()[in22].mean() if len(s) else np.nan,
        "argmax_eq_ml_all": g["argmax_eq_ml"].mean(),
        "argmax_eq_ml_in22": (g["argmax_eq_ml"].to_numpy()[in22].mean()
                              if len(s) else np.nan),
        "conf_eq_max22": g["conf_matches_max22"].mean(),
        "median_max22": g["max22"].median(),
        "median_ml_conf": g["ml_confidence"].median(),
        "mean_nota": g["None_of_the_Above"].mean(),
        "mean_entropy22": g["entropy22"].mean(),
    }
    if truth is not None:
        f_true = g[truth].to_numpy() if truth in g else np.full(len(g), np.nan)
        out.update({
            "recall_D_argmax22": (g["argmax22"].astype(str) == truth).mean(),
            "recall_M_ml_label": (g["ml_label"].astype(str) == truth).mean(),
            "median_f_truth": np.median(f_true) if len(g) else np.nan,
        })
    return out


def raw_csv_audit(raw_dir, sample):
    """
    Row sums of the deposited 22 columns BEFORE build_dataset.py renormalises
    them, and a formatting fingerprint of how the numbers were written: the
    number of significant digits printed, per field. Two fields written by the
    same code path share a fingerprint; this cannot identify a model, only a
    writer.
    """
    rows = []
    paths = sorted(glob.glob(os.path.join(raw_dir, "*.csv")))
    if not paths:
        print(f"  no raw CSVs under {raw_dir}; raw audit skipped")
        return pd.DataFrame()

    def sigdig(s):
        m = s.str.split("e").str[0].str.replace("-", "", regex=False)
        m = m.str.replace(".", "", regex=False).str.lstrip("0")
        return m.str.len()

    for p in paths:
        base = os.path.basename(p)
        mt = re.match(r"^(H1|L1)_(O1|O2|O3a|O3b)\.csv$", base)
        if not mt:
            continue
        v = pd.read_csv(p, usecols=CLASSES_22, dtype=np.float64)
        rs = v.to_numpy().sum(axis=1)
        dev = np.abs(rs - 1)
        del v
        st = pd.read_csv(p, usecols=["Blip", "Scattered_Light",
                                     "Low_Frequency_Lines", "ml_confidence"],
                         dtype=str, nrows=sample)
        rec = {"file": base, "ifo": mt.group(1), "run": mt.group(2),
               "rows": len(rs), "rowsum_max_abs_dev": dev.max(),
               "rowsum_frac_dev_gt_1e-6": (dev > 1e-6).mean(),
               "rowsum_median_abs_dev": np.median(dev),
               "format_sample_rows": len(st)}
        for c in ["Blip", "Scattered_Light", "Low_Frequency_Lines",
                  "ml_confidence"]:
            sd = sigdig(st[c].dropna())
            x = st[c].dropna().astype(float).to_numpy()
            nz = x != 0
            rel = np.abs(x[nz].astype(np.float32).astype(np.float64) - x[nz]) \
                / np.abs(x[nz])
            rec[f"sigdig_max_{c}"] = int(sd.max())
            rec[f"sigdig_mode_{c}"] = int(sd.mode().iloc[0])
            rec[f"frac_float32_roundtrip_{c}"] = float((rel < 1e-9).mean())
        rows.append(rec)
        print(f"  {base:12s} rows {len(rs):>8,}  max|rowsum-1| {dev.max():.2e}"
              f"  sigdig max score/ml_conf {rec['sigdig_max_Blip']}/"
              f"{rec['sigdig_max_ml_confidence']}")
    return pd.DataFrame(rows)


def section1(full, df, args):
    print(f"\n{'='*80}\n1. Consistency diagnostics\n{'='*80}")
    res = args.results

    # 1a. all rows by run x ifo (no truth needed)
    rows = []
    for (r, i), g in full.groupby(["run", "ifo"]):
        rows.append({"view": "all_rows", "run": r, "ifo": i, **diag_row(g)})
    for (r, i), g in df.groupby(["run", "ifo"]):
        rows.append({"view": "agreement_subset", "run": r, "ifo": i,
                     **diag_row(g)})
    t = pd.DataFrame(rows)
    t.to_csv(out_csv(args, "diag_run_ifo"), index=False)
    print(t[["view", "run", "ifo", "n", "frac_ml_label_in22", "S_median",
             "frac_S_band", "argmax_eq_ml_in22", "conf_eq_max22",
             "median_max22", "median_ml_conf", "mean_nota"]]
          .round(4).to_string(index=False))

    # 1b. agreement subset by run x ifo x true class, and pooled over ifo
    rows = []
    for (r, i, k), g in df.groupby(["run", "ifo", "truth"]):
        rows.append({"run": r, "ifo": i, "truth": k, **diag_row(g, k)})
    for (r, k), g in df.groupby(["run", "truth"]):
        rows.append({"run": r, "ifo": "both", "truth": k, **diag_row(g, k)})
    c = pd.DataFrame(rows)
    c.to_csv(out_csv(args, "diag_class"), index=False)
    show = c[c.truth.isin(SHOW_CLASSES[:6]) & c.run.isin(["O3a", "O3b"])]
    print("\nAgreement subset, O3, selected true classes:")
    print(show[["truth", "run", "ifo", "n", "S_median", "frac_S_band",
                "argmax_eq_ml_in22", "recall_D_argmax22", "recall_M_ml_label",
                "median_f_truth"]].sort_values(["truth", "ifo", "run"])
          .round(3).to_string(index=False))

    # 1c. recall shift D vs M, O3a -> O3b, classes with >= 200 in both runs
    p = c[(c.ifo == "both") & c.run.isin(["O3a", "O3b"])].pivot(
        index="truth", columns="run",
        values=["n", "recall_D_argmax22", "recall_M_ml_label",
                "median_f_truth"])
    keep = (p[("n", "O3a")] >= 200) & (p[("n", "O3b")] >= 200)
    p = p[keep]
    rs = pd.DataFrame({
        "truth": p.index,
        "n_O3a": p[("n", "O3a")].astype(int).values,
        "n_O3b": p[("n", "O3b")].astype(int).values,
        "recall_D_O3a": p[("recall_D_argmax22", "O3a")].values,
        "recall_D_O3b": p[("recall_D_argmax22", "O3b")].values,
        "recall_M_O3a": p[("recall_M_ml_label", "O3a")].values,
        "recall_M_O3b": p[("recall_M_ml_label", "O3b")].values,
    })
    rs["delta_recall_D"] = rs.recall_D_O3b - rs.recall_D_O3a
    rs["delta_recall_M"] = rs.recall_M_O3b - rs.recall_M_O3a
    rs.to_csv(out_csv(args, "recall_shift"), index=False)
    print("\nPer-class recall vs volunteer truth, O3a -> O3b (>=200 per run):")
    print(rs.round(3).to_string(index=False))
    print(f"  mean |delta recall|: D {rs.delta_recall_D.abs().mean():.3f}, "
          f"M {rs.delta_recall_M.abs().mean():.3f}")

    # 1d. the "22-of-24 slice" hypothesis. If D were the 22 columns of M's
    # own posterior (renormalised or not), then whenever ml_label is one of
    # the 22, argmax22 == ml_label and S = sum_22(M) <= 1 -- for EVERY row.
    rows = []
    for r, g in full.groupby("run"):
        in22 = g["ml_label"].astype(str).isin(CLASSES_22)
        gi = g[in22]
        new = g[g["ml_label"].astype(str).isin(NEW_O3_CLASSES)]
        am = new["argmax22"].astype(str).value_counts(normalize=True)
        rows.append({
            "run": r, "n_ml_in22": len(gi),
            "frac_argmax22_ne_ml_label": float((~gi.argmax_eq_ml).mean()),
            "frac_S_gt_1": float((gi.S_ratio > 1 + 1e-6).mean()),
            "n_ml_label_new_class": len(new),
            "new_class_argmax22_None_of_the_Above": float(
                am.get("None_of_the_Above", 0.0)),
            "new_class_argmax22_Scattered_Light": float(
                am.get("Scattered_Light", 0.0)),
            "new_class_argmax22_Blip": float(am.get("Blip", 0.0)),
            "new_class_mean_nota": float(new["None_of_the_Above"].mean())
            if len(new) else np.nan,
            "other_mean_nota": float(gi["None_of_the_Above"].mean()),
        })
    sl = pd.DataFrame(rows)
    sl.to_csv(out_csv(args, "slice_test"), index=False)
    print("\nSlice-hypothesis test (both fractions must be 0 if D is a slice "
          "of M's posterior):")
    print(sl.round(4).to_string(index=False))

    # 1e. consistency stratified by M's confidence -- separates a change in
    # the D-vs-M relationship from a change in how many rows are saturated.
    rows = []
    f22 = full[full["ml_label"].astype(str).isin(CLASSES_22)].copy()
    f22["conf_bin"] = pd.cut(f22.ml_confidence, CONF_BINS, labels=CONF_LABELS,
                             right=False)
    for (r, i, b), g in f22.groupby(["run", "ifo", "conf_bin"], observed=True):
        rows.append({"run": r, "ifo": i, "ml_conf_bin": b, "n": len(g),
                     "frac_of_run_ifo": np.nan,
                     "frac_S_band": g.S_band.mean(),
                     "argmax_eq_ml": g.argmax_eq_ml.mean(),
                     "median_abs_log_S": g.abs_log_S.median(),
                     "corr_D_at_ml_vs_ml_conf": (
                         np.corrcoef(g.score_at_ml, g.ml_confidence)[0, 1]
                         if len(g) > 2 and g.ml_confidence.std() > 0
                         else np.nan)})
    cb = pd.DataFrame(rows)
    cb["frac_of_run_ifo"] = cb.n / cb.groupby(["run", "ifo"]).n.transform("sum")
    cb.to_csv(out_csv(args, "diag_confbin"), index=False)
    print("\nConsistency by M's confidence bin (rows with ml_label in the 22):")
    print(cb.round(4).to_string(index=False))

    # 1f. raw CSV row sums and formatting fingerprint
    print("\nRaw deposited CSVs (row sums before renormalisation; formatting):")
    raw = raw_csv_audit(args.raw_dir, args.raw_sample)
    if len(raw):
        raw.to_csv(out_csv(args, "raw_format"), index=False)
    return f22


# ----------------------------------------- section 2: time and composition

def wquantile(x, w, q):
    o = np.argsort(x)
    x, w = np.asarray(x)[o], np.asarray(w)[o]
    cw = np.cumsum(w)
    return float(x[np.searchsorted(cw, q * cw[-1])])


def change_point(day_stats, col):
    """
    Best single split of a daily series by weighted least squares (weights =
    rows per day). Returns the split, the means either side, the fraction of
    weighted variance it removes, and the same for the O3a | O3b split.
    """
    d = day_stats.dropna(subset=[col]).sort_values("day")
    x, w = d[col].to_numpy(float), d["n"].to_numpy(float)
    if len(d) < 4:
        return None
    mu = np.average(x, weights=w)
    sst = np.sum(w * (x - mu) ** 2)
    best = (np.inf, None)
    for j in range(2, len(d) - 1):
        a, b = slice(0, j), slice(j, None)
        ma, mb = np.average(x[a], weights=w[a]), np.average(x[b], weights=w[b])
        sse = np.sum(w[a] * (x[a] - ma) ** 2) + np.sum(w[b] * (x[b] - mb) ** 2)
        if sse < best[0]:
            best = (sse, j, ma, mb)
    _, j, ma, mb = best
    isb = (d["run"] == "O3b").to_numpy()
    if isb.all() or (~isb).all():
        # one run only (a within-run search): the run split does not exist
        mra = mrb = np.nan
        sse_r = np.nan
    else:
        mra = np.average(x[~isb], weights=w[~isb])
        mrb = np.average(x[isb], weights=w[isb])
        sse_r = np.sum(w[~isb] * (x[~isb] - mra) ** 2) + \
            np.sum(w[isb] * (x[isb] - mrb) ** 2)
    return {"best_split_first_day_after": d["day"].iloc[j].date().isoformat(),
            "best_mean_before": ma, "best_mean_after": mb,
            "best_frac_var_removed": 1 - best[0] / sst,
            "run_split_mean_O3a": mra, "run_split_mean_O3b": mrb,
            "run_split_frac_var_removed": 1 - sse_r / sst,
            "n_days": len(d)}


def section2(full, df, f22, q_lfl, args):
    print(f"\n{'='*80}\n2. Time structure and composition\n{'='*80}")
    res, k = args.results, args.focus_class
    o3 = full[full.run.isin(["O3a", "O3b"])]
    o3_22 = f22[f22.run.isin(["O3a", "O3b"])]
    mod = o3_22[(o3_22.ml_confidence >= args.mod_lo)
                & (o3_22.ml_confidence <= args.mod_hi)]
    o3_22 = o3_22.assign(saturated=(o3_22.ml_confidence > 0.99)
                         & (o3_22.max22 > 0.99))
    lfl = df[(df.truth == k) & df.run.isin(["O3a", "O3b"])].copy()
    lfl["hit"] = nonconformity(lfl[CLASSES_22].to_numpy(float),
                               CLASSES_22.index(k)) <= q_lfl
    bounds = o3.groupby("run").date.agg(["min", "max"])
    print("O3 data span (from event_time): " + "; ".join(
        f"{r} {b['min']:%Y-%m-%d %H:%M} -> {b['max']:%Y-%m-%d %H:%M} UTC"
        for r, b in bounds.iterrows()))
    print(f"coverage proxy uses the pooled O3a {k} threshold q = {q_lfl:.6f} "
          f"(covered iff f_{k} >= {1 - q_lfl:.4f})")

    def per(gcol):
        a = o3_22.groupby(["ifo", gcol]).agg(
            run=("run", "first"), n=("S_ratio", "size"),
            S_median=("S_ratio", "median"),
            argmax_eq_ml=("argmax_eq_ml", "mean"),
            frac_S_band=("S_band", "mean"),
            frac_saturated=("saturated", "mean"))
        b = mod.groupby(["ifo", gcol]).agg(
            n_mod=("S_ratio", "size"),
            mod_frac_S_band=("S_band", "mean"),
            mod_argmax_eq_ml=("argmax_eq_ml", "mean"))
        c = lfl.groupby(["ifo", gcol]).agg(
            n_lfl=("hit", "size"), lfl_cov_proxy=("hit", "mean"),
            lfl_median_f=(k, "median"))
        return a.join(b, how="left").join(c, how="left").reset_index()

    wk = per("week")
    wk.to_csv(out_csv(args, "timeseries_weekly"), index=False)
    dy = per("day")

    # Change points, per detector, on the daily series.
    rows = []
    for ifo in ["H1", "L1"]:
        d = dy[dy.ifo == ifo]
        for col, ncol, mn in [("S_median", "n", 50),
                              ("argmax_eq_ml", "n", 50),
                              ("frac_saturated", "n", 50),
                              ("mod_frac_S_band", "n_mod", 30),
                              ("mod_argmax_eq_ml", "n_mod", 30),
                              ("lfl_cov_proxy", "n_lfl", 5)]:
            dd = d[d[ncol] >= mn][["day", "run", col, ncol]].rename(
                columns={ncol: "n"})
            cp = change_point(dd, col)
            if cp:
                rows.append({"ifo": ifo, "statistic": col,
                             "min_rows_per_day": mn, **cp})
    cpt = pd.DataFrame(rows)
    cpt.to_csv(out_csv(args, "changepoint"), index=False)
    print("\nSingle change-point search on daily series (O3 only):")
    print(cpt.round(4).to_string(index=False))

    # Within-run halves vs across the boundary.
    rows = []
    tmax_a = o3[o3.run == "O3a"].event_time.max()
    tmin_b = o3[o3.run == "O3b"].event_time.min()
    for ifo in ["H1", "L1"]:
        for r in ["O3a", "O3b"]:
            med = o3[(o3.run == r)].event_time.median()
            for half, cond in (("first_half", lambda t: t < med),
                               ("second_half", lambda t: t >= med)):
                rows.append(_period_stats(o3_22, mod, lfl, ifo, r, half, cond))
        for d_ in (30,):
            rows.append(_period_stats(
                o3_22, mod, lfl, ifo, "O3a", f"last_{d_}d",
                lambda t: t >= tmax_a - d_ * 86400))
            rows.append(_period_stats(
                o3_22, mod, lfl, ifo, "O3b", f"first_{d_}d",
                lambda t: t <= tmin_b + d_ * 86400))
    hv = pd.DataFrame(rows)
    hv.to_csv(out_csv(args, "run_periods"), index=False)
    print("\nDiagnostics by period (within-run halves vs the 30 days either "
          "side of the gap):")
    print(hv.round(4).to_string(index=False))

    # Day-level regime of the D-vs-M relationship (see day_regime()).
    reg = args.regime_days
    rows = []
    for (ifo, r), g in reg.groupby(["ifo", "run"]):
        lab = regime_label(g.regime_r.to_numpy(float), args.regime_thr)
        gb = g[lab == "B"].day
        rows.append({"ifo": ifo, "run": r, "days": len(g),
                     "days_A": int((lab == "A").sum()),
                     "days_B": int((lab == "B").sum()),
                     "days_unknown": int((lab == "unknown").sum()),
                     "rows_A": int(g.n_day[lab == "A"].sum()),
                     "rows_B": int(g.n_day[lab == "B"].sum()),
                     "rows_unknown": int(g.n_day[lab == "unknown"].sum()),
                     "first_B_day": gb.min().date().isoformat() if len(gb)
                     else "", "median_regime_r": g.regime_r.median(),
                     "median_day_sl_share": g.day_sl_share.median()})
    rc = pd.DataFrame(rows)
    rc.to_csv(out_csv(args, "regime_counts"), index=False)
    reg.assign(regime=regime_label(reg.regime_r.to_numpy(float),
                                   args.regime_thr)).to_csv(
        out_csv(args, "regime_days"), index=False)
    print(f"\nDay regimes (r = frac S in band, ml_conf >= {args.regime_conf}, "
          f"ml_label not Scattered_Light/{k}; >= {args.regime_min_rows} rows; "
          f"B iff r >= {args.regime_thr}):")
    print(rc.round(3).to_string(index=False))
    rows = []
    for ifo in ["H1", "L1"]:
        dd = reg[(reg.ifo == ifo) & reg.regime_r.notna()].rename(
            columns={"n_regime_rows": "n"})
        cp = change_point(dd[["day", "run", "regime_r", "n"]], "regime_r")
        if cp:
            rows.append({"ifo": ifo, "statistic": "regime_r",
                         "min_rows_per_day": args.regime_min_rows, **cp})
    cpt = pd.concat([cpt, pd.DataFrame(rows)], ignore_index=True)
    cpt.to_csv(out_csv(args, "changepoint"), index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    # Which field changes with the regime? Recall of D and of M against the
    # volunteer truth, per class, in O3a and in O3b's A and B days. If D's
    # recall moves with the regime while M's does not, D is what changed.
    rows = []
    sub = df[df.run.isin(["O3a", "O3b"])].copy()
    sub["regime"] = regime_label(sub.regime_r.to_numpy(float), args.regime_thr)
    sub["period"] = np.where(sub.run == "O3a", "O3a_" + sub.regime,
                             "O3b_" + sub.regime)
    for (kk, per_), g in sub.groupby(["truth", "period"]):
        rows.append({"truth": kk, "period": per_, "n": len(g),
                     "recall_D_argmax22": (g.argmax22.astype(str) == kk).mean(),
                     "recall_M_ml_label": (g.ml_label.astype(str) == kk).mean(),
                     "median_f_truth": g[kk].median()})
    rr = pd.DataFrame(rows)
    rr.to_csv(out_csv(args, "recall_by_regime"), index=False)
    big = rr.pivot(index="truth", columns="period", values="n").fillna(0)
    keep = big.index[(big.get("O3b_A", 0) >= 100) & (big.get("O3b_B", 0) >= 100)
                     & (big.get("O3a_A", 0) >= 100)]
    pv = rr[rr.truth.isin(keep)].pivot(
        index="truth", columns="period",
        values=["n", "recall_D_argmax22", "recall_M_ml_label"])
    print("\nRecall vs volunteer truth by regime (classes with >= 100 in O3a-A, "
          "O3b-A and O3b-B):")
    print(pv.round(3).to_string())

    # The focus class against the day's scattered-light share (M's labels).
    lfl2 = lfl.copy()       # carries regime_r and day_sl_share (see main)
    lfl2["regime"] = regime_label(lfl2.regime_r.to_numpy(float),
                                  args.regime_thr)
    lfl2["sl_bin"] = pd.cut(lfl2.day_sl_share, [-1e-9, .1, .2, .4, .6, .8, 1.0])
    rows = []
    for keys, g in lfl2.groupby(["ifo", "run", "sl_bin"], observed=True):
        rows.append({"ifo": keys[0], "run": keys[1], "regime": "any",
                     "day_sl_share_bin": str(keys[2]), "n": len(g),
                     "coverage_proxy": g.hit.mean()})
    for keys, g in lfl2.groupby(["ifo", "run", "regime", "sl_bin"],
                                observed=True):
        rows.append({"ifo": keys[0], "run": keys[1], "regime": keys[2],
                     "day_sl_share_bin": str(keys[3]), "n": len(g),
                     "coverage_proxy": g.hit.mean()})
    for keys, g in lfl2.groupby(["ifo", "run", "regime"]):
        rows.append({"ifo": keys[0], "run": keys[1], "regime": keys[2],
                     "day_sl_share_bin": "all", "n": len(g),
                     "coverage_proxy": g.hit.mean()})
    sb = pd.DataFrame(rows)
    sb.to_csv(out_csv(args, "lfl_by_slshare"), index=False)

    # The focus class in the 2 x 2 cells of section 3 (score regime x
    # scattered-light environment), seen by D and by M. If M's view of the
    # glitches is the same in two cells while D's coverage differs, the
    # difference is in D, not in the glitches.
    lfl2["env"] = np.where(lfl2.day_sl_share <= args.sl_share_max, "lowSL",
                           "highSL")
    lfl2["cell"] = np.where(lfl2.run == "O3a", "O3a_all",
                            "O3b_" + lfl2.regime + "_" + lfl2.env)
    rows = []
    for det in ["both", "H1", "L1"]:
        g0 = lfl2 if det == "both" else lfl2[lfl2.ifo == det]
        for cell, g in g0.groupby("cell"):
            rows.append({
                "detector": det, "cell": cell, "n": len(g),
                "coverage_proxy_pooled_O3a_thr": g.hit.mean(),
                "D_argmax_is_focus": (g.argmax22.astype(str) == k).mean(),
                "M_label_is_focus": (g.ml_label.astype(str) == k).mean(),
                "D_argmax_is_SL": (g.argmax22.astype(str)
                                   == "Scattered_Light").mean(),
                "M_label_is_SL": (g.ml_label.astype(str)
                                  == "Scattered_Light").mean(),
                "M_label_is_LFB": (g.ml_label.astype(str)
                                   == "Low_Frequency_Burst").mean(),
                "median_peak_frequency": g.peak_frequency.median(),
                "median_log10_amplitude": np.log10(g.amplitude).median(),
                "median_duration": g.duration.median()})
    cells = pd.DataFrame(rows)
    cells.to_csv(out_csv(args, "lfl_cells"), index=False)
    print(f"\n{k} by cell (score regime x scattered-light environment), "
          "as seen by D and M:")
    print(cells.round(3).to_string(index=False))
    print(f"\n{k} coverage proxy by day Scattered_Light share (any regime) and "
          "by regime:")
    print(sb[(sb.regime == "any") | (sb.day_sl_share_bin == "all")]
          .round(3).to_string(index=False))
    print("  median day SL share of the focus-class rows: " + ", ".join(
        f"{r}/{i} {v:.3f}" for (r, i), v in
        lfl2.groupby(["run", "ifo"]).day_sl_share.median().items()))

    # Composition: O3b reweighted to O3a's mix of M outputs (ml_label x
    # ml_confidence bin). M is the reference instrument here: if the D-vs-M
    # relationship is the same in both runs, the standardised O3b statistics
    # should land on O3a's.
    rows = []
    for ifo in ["both", "H1", "L1"]:
        g = o3_22 if ifo == "both" else o3_22[o3_22.ifo == ifo]
        g = g.assign(stratum=g["ml_label"].astype(str) + "|"
                     + g["conf_bin"].astype(str))
        pa = g[g.run == "O3a"].stratum.value_counts(normalize=True)
        pb = g[g.run == "O3b"].stratum.value_counts(normalize=True)
        common = pa.index.intersection(pb.index)
        for src, tgt, lab in ((g[g.run == "O3b"], pa / pb, "O3b_std_to_O3a"),
                              (g[g.run == "O3a"], pb / pa, "O3a_std_to_O3b")):
            w = src.stratum.map(tgt.reindex(common)).fillna(0.0).to_numpy()
            ok = w > 0
            rows.append({
                "ifo": ifo, "estimate": lab,
                "weight_mass_in_common_strata": float(
                    (pa.reindex(common).sum() if lab.startswith("O3b")
                     else pb.reindex(common).sum())),
                "S_median": wquantile(src.S_ratio.to_numpy()[ok], w[ok], 0.5),
                "argmax_eq_ml": float(np.average(src.argmax_eq_ml[ok],
                                                 weights=w[ok])),
                "frac_S_band": float(np.average(src.S_band[ok],
                                                weights=w[ok]))})
        for r in ["O3a", "O3b"]:
            s = g[g.run == r]
            rows.append({"ifo": ifo, "estimate": f"{r}_raw",
                         "weight_mass_in_common_strata": np.nan,
                         "S_median": float(s.S_ratio.median()),
                         "argmax_eq_ml": float(s.argmax_eq_ml.mean()),
                         "frac_S_band": float(s.S_band.mean())})
    st = pd.DataFrame(rows)
    st.to_csv(out_csv(args, "standardized"), index=False)
    print("\nComposition standardisation over (ml_label x ml_confidence bin):")
    print(st.round(4).to_string(index=False))
    plot_timeseries(wk, reg, q_lfl, k, bounds, args)
    return dy


def _period_stats(o3_22, mod, lfl, ifo, run, period, cond):
    a = o3_22[(o3_22.ifo == ifo) & (o3_22.run == run)]
    a = a[cond(a.event_time)]
    b = mod[(mod.ifo == ifo) & (mod.run == run)]
    b = b[cond(b.event_time)]
    c = lfl[(lfl.ifo == ifo) & (lfl.run == run)]
    c = c[cond(c.event_time)]
    return {"ifo": ifo, "run": run, "period": period, "n": len(a),
            "S_median": a.S_ratio.median(),
            "argmax_eq_ml": a.argmax_eq_ml.mean(),
            "frac_saturated": a.saturated.mean(),
            "n_mod": len(b), "mod_frac_S_band": b.S_band.mean(),
            "mod_argmax_eq_ml": b.argmax_eq_ml.mean(),
            "n_lfl": len(c), "lfl_cov_proxy": c.hit.mean() if len(c) else np.nan}


def _shade_gap(ax, bounds):
    ax.axvspan(bounds.loc["O3a", "max"], bounds.loc["O3b", "min"],
               color="0.85", lw=0, zorder=0)


def plot_timeseries(wk, reg, q, k, bounds, args):
    fig, axes = plt.subplots(5, 1, figsize=(8.0, 12.2), sharex=True)
    # (e, drawn first in the list order below) D-only saturation, daily: the
    # evidence for the version change. No ml_label / ml_confidence field.
    dd = args.donly_daily
    axd = axes[4]
    for ifo, mk in (("H1", "o"), ("L1", "s")):
        d = dd[(dd.ifo == ifo) & dd.min_rows_ok]
        axd.plot(d.day, d.sat, mk, color=IFO_COL[ifo], ms=3.5, alpha=0.8,
                 label=f"{ifo} (change {args.version_change[ifo]:%Y-%m-%d})")
    axd.set_ylim(-0.02, 1.02)
    axd.set_ylabel(f"D-only: day share of\nvolunteer-stable glitches\nwith "
                   f"max22 > {args.donly_sat}", fontsize=9)
    for ax in axes:
        for ifo, ls in (("H1", "--"), ("L1", ":")):
            ax.axvline(args.version_change[ifo], color=IFO_COL[ifo], lw=1.2,
                       ls=ls, zorder=1)
    # (a) the S-ratio consistency diagnostic, weekly
    ax = axes[0]
    for ifo in ["H1", "L1"]:
        d = wk[(wk.ifo == ifo) & (wk.n >= 50)]
        # one line per run, so nothing is drawn across the gap
        for j, (r, dr) in enumerate(d.groupby("run")):
            ax.plot(dr.week, dr.S_median, "-o", color=IFO_COL[ifo], lw=2,
                    ms=4, label=ifo if j == 0 else None)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks([1.0, 1.2, 1.5, 2.0, 2.5])
    ax.axhline(1.0, color="0.3", lw=1, ls=":")
    ax.set_ylabel("weekly median S\n= ml_conf / D[ml_label]", fontsize=9)
    # (b) day regime statistic, (c) day scattered-light share: daily points
    for ax, col, ylab in ((axes[1], "regime_r",
                           f"day regime statistic r\n(M conf >= "
                           f"{args.regime_conf}, S in band)"),
                          (axes[2], "day_sl_share",
                           "day share of glitches\nM labels Scattered_Light")):
        for ifo, mk in (("H1", "o"), ("L1", "s")):
            d = reg[(reg.ifo == ifo) & reg[col].notna()]
            ax.plot(d.day, d[col], mk, color=IFO_COL[ifo], ms=3.5, alpha=0.8,
                    label=ifo)
        ax.set_ylabel(ylab, fontsize=9)
        ax.set_ylim(-0.02, 1.02)
    axes[1].axhline(args.regime_thr, color="0.3", lw=1, ls=":",
                    label=f"regime threshold {args.regime_thr}")
    # (d) focus-class coverage proxy, weekly
    ax = axes[3]
    for ifo in ["H1", "L1"]:
        d = wk[(wk.ifo == ifo) & (wk.n_lfl >= 20)]
        for j, (r, dr) in enumerate(d.groupby("run")):
            ax.plot(dr.week, dr.lfl_cov_proxy, "-o", color=IFO_COL[ifo],
                    lw=2, ms=4, label=ifo if j == 0 else None)
    ax.axhline(0.9, color="0.3", lw=1, ls=":", label="nominal 0.90")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel(f"true {k}: fraction\nwith f >= {1-q:.3f} (O3a thr.)",
                  fontsize=9)
    for ax in axes:
        _shade_gap(ax, bounds)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="lower left", framealpha=0.9, ncol=3)
    axes[0].set_title("O3 score diagnostics; grey band = gap between O3a "
                      "and O3b;\nvertical lines = D-only change dates "
                      "(H1 dashed, L1 dotted)", fontsize=9)
    axes[-1].set_xlabel("UTC date")
    fig.tight_layout()
    _save(fig, args, "timeseries")


def _save(fig, args, stem):
    os.makedirs(args.figs, exist_ok=True)
    for ext in ("png", "pdf"):
        p = os.path.join(args.figs, f"{args.fig_prefix}_{stem}.{ext}")
        fig.savefig(p, dpi=170)
        print(f"Wrote {p}")
    plt.close(fig)


# ---------------------------------------- sections 3-5: Mondrian on subsets

def evaluate(cal, test, args, key, meta):
    """
    Mondrian CP via cp_shift.run_split, one row of output, under the three
    conventions for unattainable thresholds (conventions.py):

      (I) infinite threshold, the class enters every set   -> *_I  (primary)
      (R) no threshold, true-class points count as misses  -> *_R
      (S) served-only, unservable points dropped           -> *_S  (reference)

    The bootstrap is conventions.bootstrap_conventions (calibration resampled
    within class, test resampled, same random sequence as
    cp_shift.bootstrap_ci mode 'both'). Per-class coverage of a class WITH a
    finite threshold is identical under the three; a class without one has
    coverage 1 under (I), 0 under (R) and none under (S).
    """
    k = args.focus_class
    ki = CLASSES_22.index(k)
    out = {**meta, "bootstrap_key": key, "n_cal": len(cal),
           "n_test": len(test)}
    if len(cal) == 0 or len(test) == 0:
        print(f"  {meta['config']}: empty side (cal {len(cal)}, test "
              f"{len(test)}); skipped, recorded as empty")
        return out, None
    res = run_split(cal, test, args.alpha)
    q = res["quantiles"]
    cal_s, cal_y = arrays(cal)
    test_s, test_y = arrays(test)
    ev = conv_eval(np.broadcast_to(q, (len(test), len(CLASSES_22))),
                   nc_matrix(test_s), test_y)
    sm = summarise_conv(ev, test_y, len(cal))
    pcv, _ = per_class(ev, test_y)
    nan22 = np.full(len(CLASSES_22), np.nan)
    lo, hi, mci, sci = nan22, nan22, {}, {}
    if args.bootstrap:
        rng = np.random.default_rng(
            args.seed + int.from_bytes(key.encode(), "little") % 10_000)
        lo, hi, mci, sci = bootstrap_conventions(cal_s, cal_y, test_s, test_y,
                                                 args.alpha, args.bootstrap,
                                                 rng)
    target = 1 - args.alpha
    cond, ncal, sup = res["conditional"], res["n_cal_per_class"], res["support"]
    big = (ncal >= 500) & (sup >= 500) & ~np.isnan(cond)
    unserv = np.isnan(q)
    wc = worst_class(cond, ncal, sup, 500, 500, HEADLINE_EXCLUDE)
    for c_ in ("S", "R", "I"):
        if not np.allclose(sm[c_]["marginal"],
                           {"S": res["marginal"], "R": res["marginal_all"],
                            # (I) = (R) plus the unservable points, all covered
                            "I": res["marginal_all"]
                            + res["n_test_excluded_nan_q"] / len(test)}[c_],
                           equal_nan=True):
            sys.exit(f"convention {c_} marginal does not match cp_shift. "
                     "Stopping.")
    ci2 = lambda d, c_, j: d.get(c_, (np.nan, np.nan))[j]
    out.update({
        # (I), primary
        "marginal_I": sm["I"]["marginal"],
        "marginal_I_ci_lo": ci2(mci, "I", 0), "marginal_I_ci_hi": ci2(mci, "I", 1),
        # (R)
        "marginal_R": sm["R"]["marginal"],
        "marginal_R_ci_lo": ci2(mci, "R", 0), "marginal_R_ci_hi": ci2(mci, "R", 1),
        # (S), reference only; `marginal` / `marginal_all` keep the first-round
        # column names (S and R respectively)
        "marginal": res["marginal"], "marginal_ci_lo": ci2(mci, "S", 0),
        "marginal_ci_hi": ci2(mci, "S", 1), "marginal_all": res["marginal_all"],
        "unservable_n": res["n_test_excluded_nan_q"],
        "unservable_frac": res["n_test_excluded_nan_q"] / len(test),
        "classes_served": int((~unserv).sum()),
        "classes_unservable": "|".join(np.array(CLASSES_22)[unserv]),
        "avg_set_size": res["set_size"],
        "set_certified_mean": sm["R"]["set_mean_all"],
        "set_certified_ci_lo": ci2(sci, "R", 0),
        "set_certified_ci_hi": ci2(sci, "R", 1),
        "set_uncertified": int(unserv.sum()),
        "set_I_mean": sm["I"]["set_mean_all"],
        "focus_class": k, "focus_n_cal": int(ncal[ki]),
        "focus_n_test": int(sup[ki]), "focus_quantile": q[ki],
        "focus_served": bool(~unserv[ki]),
        "focus_coverage": cond[ki], "focus_ci_lo": lo[ki],
        "focus_ci_hi": hi[ki],
        "focus_coverage_I": pcv["I"][ki], "focus_coverage_R": pcv["R"][ki],
        "worst_class_500": CLASSES_22[wc[0]] if wc else "",
        "worst_class_500_coverage": cond[wc[0]] if wc else np.nan,
        "worst_class_500_ci_lo": lo[wc[0]] if wc else np.nan,
        "worst_class_500_ci_hi": hi[wc[0]] if wc else np.nan,
        "worst_class_500_n_cal": int(ncal[wc[0]]) if wc else 0,
        "worst_class_500_n_test": int(sup[wc[0]]) if wc else 0,
        "n_classes_500_500": int(big.sum()),
        "n_classes_500_500_below_0.85": int((cond[big] < target - 0.05).sum()),
        "alpha": args.alpha, "seed": args.seed,
        "bootstrap": args.bootstrap, "bootstrap_mode": "both",
    })
    pc = pd.DataFrame({"class": CLASSES_22, "n_cal": ncal, "n_test": sup,
                       "quantile": q, "served": ~unserv, "coverage": cond,
                       "coverage_I": pcv["I"], "coverage_R": pcv["R"],
                       "ci_lo": lo, "ci_hi": hi})
    for c_ in ("config", "axis", "detector", "subset"):
        pc.insert(0, c_, meta[c_])
    ci = ("" if np.isnan(out["focus_ci_lo"]) else
          f" [{out['focus_ci_lo']:.3f}, {out['focus_ci_hi']:.3f}]")
    fc = out["focus_coverage"]
    print(f"  {meta['config']:<44s} cal {len(cal):>6,} test {len(test):>6,} "
          f"marg I/R {out['marginal_I']:.3f}/{out['marginal_R']:.3f} unserv "
          f"{out['unservable_frac']:.3f} | {k} {out['focus_n_cal']:>5,}/"
          f"{out['focus_n_test']:>5,} {'nan' if np.isnan(fc) else f'{fc:.3f}'}"
          f"{ci} | worst {out['worst_class_500'] or '-'}")
    return out, pc


def o3_subsets(df, full, args):
    """Masks for section 3. Each returns a boolean Series over `d`."""
    tmax_a = full[full.run == "O3a"].event_time.max()
    tmin_b = full[full.run == "O3b"].event_time.min()
    # Day-level regime by the S-ratio diagnostic (daily median S over
    # ALL rows with ml_label in the 22, per detector). Selecting days rather
    # than rows avoids selecting on each row's own score.
    f22 = full[full["ml_label"].astype(str).isin(CLASSES_22)
               & full.run.isin(["O3a", "O3b"])]
    dm = f22.groupby(["ifo", "day"]).S_ratio.median()
    cons_days = set(dm[(dm >= 1 - args.s_tol) & (dm <= 1 + args.s_tol)]
                    .index.tolist())

    def day_cons(d):
        return pd.Series([(i, t) in cons_days for i, t in
                          zip(d.ifo, d.day)], index=d.index)

    subs = {
        "all": lambda d: pd.Series(True, index=d.index),
        "ml_label_in22": lambda d: d.ml_label.astype(str).isin(CLASSES_22),
        "argmax22_eq_ml_label": lambda d: d.argmax_eq_ml,
        "S_in_band": lambda d: d.S_band,
        "conf_eq_max22": lambda d: d.conf_matches_max22.astype(bool),
        "days_medS_in_band": day_cons,
        "days_medS_out_of_band": lambda d: ~day_cons(d),
    }
    for w in args.windows:
        subs[f"window_{w}d"] = (
            lambda d, w=w: ((d.run == "O3a") & (d.event_time >= tmax_a - w * 86400))
            | ((d.run == "O3b") & (d.event_time <= tmin_b + w * 86400)))

    # Day-level D-vs-M regime (day_regime()). "both sides A" holds the score
    # function at the O3a version on both sides, if the regime tracks it;
    # "test_regime_*" keeps the full O3a calibration set and splits O3b only.
    def reg(d, thr):
        return pd.Series(regime_label(d.regime_r.to_numpy(float), thr),
                         index=d.index)

    t0 = args.regime_thr
    subs["regime_A_days"] = lambda d: reg(d, t0) == "A"
    subs["regime_B_days"] = lambda d: reg(d, t0) == "B"
    subs["test_regime_A"] = lambda d: (d.run == "O3a") | (reg(d, t0) == "A")
    subs["test_regime_B"] = lambda d: (d.run == "O3a") | (reg(d, t0) == "B")
    for t in args.regime_thr_sens:
        subs[f"regime_A_days_thr{t:g}"] = lambda d, t=t: reg(d, t) == "A"
    # Day-level environment: the share of the day's glitches M calls
    # Scattered_Light. No deposited score enters this selection.
    s0 = args.sl_share_max
    subs[f"days_SL_share_le_{s0:g}"] = lambda d: d.day_sl_share <= s0
    subs[f"regime_A_and_SL_share_le_{s0:g}"] = (
        lambda d: (reg(d, t0) == "A") & (d.day_sl_share <= s0))
    # 2 x 2 split of the O3b test set (score version x scattered-light
    # environment), always against the paper's full O3a calibration set.
    for rg in ("A", "B"):
        for env, op in (("lowSL", np.less_equal), ("highSL", np.greater)):
            subs[f"test_{rg}_{env}"] = (
                lambda d, rg=rg, op=op: (d.run == "O3a")
                | ((reg(d, t0) == rg) & op(d.day_sl_share, s0)))

    # Score version by DATE from the D-only change point (donly_version()).
    # All of O3a is the older version, so "test_vold" holds the version fixed
    # on both sides with the paper's full O3a calibration set.
    env_ops = (("lowSL", np.less_equal), ("highSL", np.greater))
    subs["test_vold"] = lambda d: (d.run == "O3a") | (d.score_version == "old")
    subs["test_vnew"] = lambda d: (d.run == "O3a") | (d.score_version == "new")
    for v in ("old", "new"):
        for env, op in env_ops:
            subs[f"test_v{v}_{env}"] = (
                lambda d, v=v, op=op: (d.run == "O3a")
                | ((d.score_version == v) & op(d.day_sl_share, s0)))
    # Older version, before / after the 2019-11-08 scattered-light surge.
    for per, pm in (("presurge", lambda d: d.day < SURGE_DAY),
                    ("postsurge", lambda d: d.day >= SURGE_DAY)):
        subs[f"test_vold_{per}"] = (
            lambda d, pm=pm: (d.run == "O3a")
            | ((d.score_version == "old") & pm(d)))
        for env, op in env_ops:
            subs[f"test_vold_{per}_{env}"] = (
                lambda d, pm=pm, op=op: (d.run == "O3a")
                | ((d.score_version == "old") & pm(d)
                   & op(d.day_sl_share, s0)))
    # Newer version, 2019 (from the change to 12-31) vs 2020 (Jan-Mar).
    for per, pm in (("2019", lambda d: d.day < YEAR_SPLIT),
                    ("2020", lambda d: d.day >= YEAR_SPLIT)):
        subs[f"test_vnew_{per}"] = (
            lambda d, pm=pm: (d.run == "O3a")
            | ((d.score_version == "new") & pm(d)))
        for env, op in env_ops:
            subs[f"test_vnew_{per}_{env}"] = (
                lambda d, pm=pm, op=op: (d.run == "O3a")
                | ((d.score_version == "new") & pm(d)
                   & op(d.day_sl_share, s0)))
    return subs


def section3to5(df, full, args):
    print(f"\n{'='*80}\n3-4. O3a -> O3b Mondrian on restricted subsets\n"
          f"{'='*80}")
    rows, pcs = [], []
    subs = o3_subsets(df, full, args)
    o3 = df[df.run.isin(["O3a", "O3b"])]
    for det in ["both", "H1", "L1"]:
        base = o3 if det == "both" else o3[o3.ifo == det]
        for name, fn in subs.items():
            m = fn(base).astype(bool)
            cal = base[m & (base.run == "O3a")]
            test = base[m & (base.run == "O3b")]
            key = ("temporal_o3a_to_o3b" if (det == "both" and name == "all")
                   else f"e2_o3a_o3b_{det}_{name}")
            cfg = f"O3a->O3b {det} {name}"
            out, pc = evaluate(cal, test, args, key, {
                "config": cfg, "axis": "O3a->O3b", "detector": det,
                "subset": name})
            k = args.focus_class
            out["frac_cal_kept"] = len(cal) / max(1, (base.run == "O3a").sum())
            out["frac_test_kept"] = len(test) / max(1, (base.run == "O3b").sum())
            out["frac_focus_cal_kept"] = (cal.truth == k).sum() / max(
                1, ((base.run == "O3a") & (base.truth == k)).sum())
            out["frac_focus_test_kept"] = (test.truth == k).sum() / max(
                1, ((base.run == "O3b") & (base.truth == k)).sum())
            rows.append(out)
            if pc is not None:
                pcs.append(pc)

    print(f"\n{'='*80}\n5. {args.focus_class} under the clean-posterior "
          f"shifts and within-run detector shifts\n{'='*80}")
    clean = df[df.run.isin(["O1", "O2"])]
    spec = [
        ("O1->O2 both", "O1->O2", "both", "O1+O2", clean[clean.run == "O1"],
         clean[clean.run == "O2"], "temporal_o1_to_o2"),
    ]
    for det in ["H1", "L1"]:
        c = clean[clean.ifo == det]
        spec.append((f"O1->O2 {det}", "O1->O2", det, "O1+O2",
                     c[c.run == "O1"], c[c.run == "O2"],
                     f"e2_o1_o2_{det}"))
    for runs, lab, keyfmt in ((["O1", "O2"], "O1+O2", "detector_{}"),
                              (None, "all_runs", "detector_{}"),
                              (["O3a"], "O3a", "e2_detector_{}_o3a"),
                              (["O3b"], "O3b", "e2_detector_{}_o3b"),
                              ("O3b_new", "O3b_new_version",
                               "c3_detector_{}_o3b_new")):
        if runs is None:
            d = df
        elif runs == "O3b_new":
            # within O3b AND within the newer score version on both sides
            d = df[(df.run == "O3b") & (df.score_version == "new")]
        else:
            d = df[df.run.isin(runs)]
        for a, b in (("H1", "L1"), ("L1", "H1")):
            spec.append((f"{a}->{b} {lab}", f"{a}->{b}", "n/a", lab,
                         d[d.ifo == a], d[d.ifo == b],
                         keyfmt.format(f"{a.lower()}_to_{b.lower()}")))
    for cfg, axis, det, sub, cal, test, key in spec:
        out, pc = evaluate(cal, test, args, key, {
            "config": cfg, "axis": axis, "detector": det, "subset": sub})
        rows.append(out)
        if pc is not None:
            pcs.append(pc)

    summ = pd.DataFrame(rows)
    summ.to_csv(out_csv(args, "subsets"), index=False)
    pd.concat(pcs).to_csv(out_csv(args, "subsets_perclass"),
                          index=False)
    version_mix(df, full, args)
    plot_subsets(summ, args)
    return summ


def version_mix(df, full, args):
    """
    Which shift axes mix score versions: for each axis, the share of
    calibration and of test rows in each score segment (O1O2 = the O1/O2
    scores, old = O3a and O3b before the D-only change date, new = O3b from
    it on). Shown for the agreement subset and for all rows of the table.
    """
    rows = []
    for view, d in (("agreement_subset", df), ("all_rows", full)):
        o3 = d.run.isin(["O3a", "O3b"])
        axes = [
            ("O3a->O3b", d[d.run == "O3a"], d[d.run == "O3b"]),
            ("O1->O2", d[d.run == "O1"], d[d.run == "O2"]),
        ]
        for a, b in (("H1", "L1"), ("L1", "H1")):
            axes += [
                (f"{a}->{b} all_runs", d[d.ifo == a], d[d.ifo == b]),
                (f"{a}->{b} O1+O2", d[(d.ifo == a) & ~o3],
                 d[(d.ifo == b) & ~o3]),
                (f"{a}->{b} O3a", d[(d.ifo == a) & (d.run == "O3a")],
                 d[(d.ifo == b) & (d.run == "O3a")]),
                (f"{a}->{b} O3b", d[(d.ifo == a) & (d.run == "O3b")],
                 d[(d.ifo == b) & (d.run == "O3b")]),
            ]
        for name, c, t in axes:
            for side, g in (("cal", c), ("test", t)):
                vc = g.score_version.value_counts()
                rows.append({"view": view, "axis": name, "side": side,
                             "n": len(g),
                             **{f"frac_{v}": vc.get(v, 0) / max(1, len(g))
                                for v in ("O1O2", "old", "new")},
                             **{f"n_{v}": int(vc.get(v, 0))
                                for v in ("O1O2", "old", "new")}})
    vm = pd.DataFrame(rows)
    vm.to_csv(out_csv(args, "version_mix"), index=False)
    print("\nScore-version mix by axis (O1O2 / old = O3a version / new):")
    print(vm.round(4).to_string(index=False))
    return vm


def plot_subsets(summ, args):
    k = args.focus_class
    # Every configuration is in rev_E2_subsets.csv; the figure shows the
    # subsets the notes discuss.
    # O3a -> O3b: pooled detectors for the version-fixed subsets, and the
    # full run per detector. Rows are dropped only where the focus class has
    # no finite threshold or no test point (focus_coverage NaN).
    show = ["all", "regime_A_days", "test_vold", "test_vnew",
            "test_vold_presurge", "test_vold_postsurge",
            "test_vold_lowSL", "test_vold_highSL",
            "test_vnew_2019_lowSL", "test_vnew_2020_lowSL",
            "test_vnew_2019_highSL", "test_vnew_2020_highSL"]
    o3 = summ.axis == "O3a->O3b"
    keep = ((~o3) | (summ.subset.isin(show) & (summ.detector == "both"))
            | (o3 & (summ.subset == "all")))
    s = summ[summ.focus_coverage.notna() & keep].copy()
    print(f"  coverage figure: {len(s)} of {len(summ)} configurations shown")
    s = s.iloc[::-1].reset_index(drop=True)
    grp = np.where(s.axis == "O3a->O3b", 0,
                   np.where(s.subset == "O1+O2", 1,
                            np.where(s.subset.isin(["O3a", "O3b",
                                                    "O3b_new_version"]),
                                     2, 3)))
    cols = {0: COL_H1, 1: COL_L1, 2: COL_3, 3: "0.45"}
    mk = {0: "o", 1: "s", 2: "D", 3: "^"}
    names = {0: "O3a -> O3b (subset, detector)",
             1: "clean-posterior shift (O1, O2 only)",
             2: "detector shift within one O3 run",
             3: "detector shift, all runs pooled"}
    fig, ax = plt.subplots(figsize=(9.0, max(5, 0.24 * len(s))))
    y = np.arange(len(s))
    ax.axvline(1 - args.alpha, color="0.3", ls="--", lw=1.2)
    for g in sorted(set(grp)):
        m = grp == g
        ax.hlines(y[m], s.focus_ci_lo[m], s.focus_ci_hi[m], color=cols[g],
                  lw=2)
        ax.scatter(s.focus_coverage[m], y[m], color=cols[g], marker=mk[g],
                   s=40, zorder=3, label=names[g], edgecolor="white",
                   linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{c}  (n_cal {int(a):,}, n_test {int(b):,})"
                        for c, a, b in zip(s.config, s.focus_n_cal,
                                           s.focus_n_test)], fontsize=7)
    ax.set_xlabel(f"{k} coverage, 95% bootstrap CI\n(calibration and test "
                  "resampled)", fontsize=9)
    ax.set_title(f"{k} coverage, alpha = {args.alpha}, agreement labels",
                 fontsize=10)
    ax.set_xlim(0, 1.02)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=7, loc="lower left", framealpha=0.95)
    fig.tight_layout()
    _save(fig, args, "lfl_coverage")


# -------------------------------------------------------- section 6: physics

def physics_design(d, cols):
    """log10 of the physical covariates; non-physical columns used as is."""
    X = np.column_stack([np.log10(d[c].to_numpy(float)) if c in PHYS
                         else d[c].to_numpy(float) for c in cols])
    if not np.isfinite(X).all():
        sys.exit("non-finite covariate in the focus class design matrix "
                 "(the physical ones are expected to have none). "
                 "Stopping.")
    return X


def crossfit_odds(Xa, Xb, seed, cv=5):
    """
    Density ratio p_b(x)/p_a(x) for the O3a rows from a cross-fitted, SHUFFLED
    boosted-tree domain classifier. Minimal copy of weighted_cp.domain_weights
    (same clipping and prior correction), duplicated here because that file is
    being edited concurrently by another agent.
    """
    X = np.vstack([Xa, Xb])
    y = np.r_[np.zeros(len(Xa)), np.ones(len(Xb))]
    clf = HistGradientBoostingClassifier(random_state=seed)
    spl = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
    p = cross_val_predict(clf, X, y, cv=spl, method="predict_proba")[:, 1]
    auc = roc_auc_score(y, p)
    acc = float(((p > 0.5) == (y == 1)).mean())
    p = np.clip(p, 1e-6, 1 - 1e-6)
    odds = p / (1 - p) * len(Xa) / len(Xb)
    return odds[:len(Xa)], auc, acc


def ess(w):
    return float(w.sum() ** 2 / np.sum(w ** 2))


def section6(df, args):
    print(f"\n{'='*80}\n6. Is the shift visible in the physical metadata of "
          f"true {args.focus_class}?\n{'='*80}")
    k, ki = args.focus_class, CLASSES_22.index(args.focus_class)
    res = args.results
    lfl = df[(df.truth == k) & df.run.isin(["O3a", "O3b"])].copy()
    lfl["ml_is_k"] = lfl.ml_label.astype(str) == k
    lfl["ml_is_SL"] = lfl.ml_label.astype(str) == "Scattered_Light"
    lfl["D_is_k"] = lfl.argmax22.astype(str) == k
    lfl["D_is_SL"] = lfl.argmax22.astype(str) == "Scattered_Light"
    rows, conf_rows, rw_rows, bin_rows = [], [], [], []
    rng = np.random.default_rng(args.seed + 6)

    for det in ["both", "H1", "L1"]:
        g = lfl if det == "both" else lfl[lfl.ifo == det]
        a, b = g[g.run == "O3a"], g[g.run == "O3b"]
        # Threshold from the O3a calibration side of THIS configuration --
        # identical to the Mondrian quantile in section 3/4 for subset "all".
        cal_all = df[(df.run == "O3a")
                     & ((df.ifo == det) if det != "both" else True)]
        q = run_split(cal_all, cal_all.iloc[:1], args.alpha)["quantiles"][ki]
        hit_a = (1 - a[k].to_numpy() <= q)
        hit_b = (1 - b[k].to_numpy() <= q)
        print(f"\n{det}: true {k} O3a {len(a):,}, O3b {len(b):,}; O3a "
              f"threshold q = {q:.6f}")

        # 6a. marginal distributions, covariates and scores
        for c in PHYS + [k, "Scattered_Light", "ml_confidence", "max22"]:
            ks = ks_2samp(a[c], b[c])
            bc, bu = b[hit_b], b[~hit_b]
            rows.append({"detector": det, "variable": c,
                         "kind": "physical" if c in PHYS else "score",
                         "median_O3a": a[c].median(),
                         "median_O3b": b[c].median(),
                         "iqr_O3a": a[c].quantile(.75) - a[c].quantile(.25),
                         "iqr_O3b": b[c].quantile(.75) - b[c].quantile(.25),
                         "ks_stat": ks.statistic, "ks_pvalue": ks.pvalue,
                         "median_O3b_covered": bc[c].median(),
                         "median_O3b_uncovered": bu[c].median(),
                         "n_O3a": len(a), "n_O3b": len(b),
                         "n_O3b_covered": len(bc),
                         "n_O3b_uncovered": len(bu)})
        # 6b. what each classifier calls true-k glitches
        for clf_name, col in (("D_argmax22", "argmax22"), ("M_ml_label",
                                                           "ml_label")):
            for r, gg in ((("O3a", a), ("O3b", b))):
                vc = gg[col].astype(str).value_counts(normalize=True)
                for lab, fr in vc.head(6).items():
                    conf_rows.append({"detector": det, "run": r,
                                      "classifier": clf_name,
                                      "predicted": lab, "frac": fr,
                                      "n": len(gg)})
        # 6c. binned coverage proxy by single covariates
        for c, edges in (("amplitude", [-30, -22, -21.5, -21, -20.5, -20,
                                        -19.5, -10]),
                         ("duration", [0, 1, 1.5, 2, 3, 4, 1e3]),
                         ("peak_frequency", [0, 10, 12, 14, 18, 25, 1e4])):
            v = np.log10(g[c]) if c == "amplitude" else g[c]
            bins = pd.cut(v, edges)
            hit = (1 - g[k] <= q)
            t = pd.DataFrame({"bin": bins.astype(str), "run": g.run,
                              "hit": hit}).groupby(["bin", "run"]).hit.agg(
                ["mean", "size"]).reset_index()
            for _, rr in t.iterrows():
                bin_rows.append({"detector": det,
                                 "variable": ("log10_amplitude"
                                              if c == "amplitude" else c),
                                 "bin": rr["bin"], "run": rr["run"],
                                 "n": int(rr["size"]),
                                 "coverage_proxy": rr["mean"]})

        # 6d. physics-only reweighting of O3a to O3b
        for fs, cols in PHYS_SETS.items():
            w, auc, acc = crossfit_odds(physics_design(a, cols),
                                        physics_design(b, cols), args.seed)
            c_a, c_b = hit_a.mean(), hit_b.mean()
            c_rw = float(np.average(hit_a, weights=w))
            bs = []
            for _ in range(args.bootstrap or 200):
                ia = rng.integers(0, len(a), len(a))
                ib = rng.integers(0, len(b), len(b))
                ca_, cb_ = hit_a[ia].mean(), hit_b[ib].mean()
                cr_ = np.average(hit_a[ia], weights=w[ia])
                bs.append((cr_, (ca_ - cr_) / (ca_ - cb_)
                           if ca_ != cb_ else np.nan))
            bs = np.array(bs)
            rec = {"detector": det, "feature_set": fs,
                   "features": "+".join(cols), "n_O3a": len(a),
                   "n_O3b": len(b), "domain_auc": auc, "domain_acc": acc,
                   "ess_O3a": ess(w), "ess_frac": ess(w) / len(a),
                   "w_max_over_mean": w.max() / w.mean(), "q_O3a": q,
                   "coverage_O3a_insample": c_a,
                   "coverage_O3a_reweighted": c_rw,
                   "coverage_O3a_reweighted_ci_lo": np.nanpercentile(bs[:, 0],
                                                                     2.5),
                   "coverage_O3a_reweighted_ci_hi": np.nanpercentile(bs[:, 0],
                                                                     97.5),
                   "coverage_O3b": c_b,
                   "frac_drop_explained": (c_a - c_rw) / (c_a - c_b),
                   "frac_drop_explained_ci_lo": np.nanpercentile(bs[:, 1],
                                                                 2.5),
                   "frac_drop_explained_ci_hi": np.nanpercentile(bs[:, 1],
                                                                 97.5),
                   "bootstrap_reps": len(bs)}
            # The same weights applied to what each classifier calls the
            # glitch: is M's shift (and D's top label) explained by physics?
            for col in ("ml_is_k", "ml_is_SL", "D_is_k", "D_is_SL"):
                rec[f"{col}_O3a"] = a[col].mean()
                rec[f"{col}_O3a_reweighted"] = float(
                    np.average(a[col], weights=w))
                rec[f"{col}_O3b"] = b[col].mean()
            rw_rows.append(rec)
            print(f"  reweight [{fs:12s}] AUC {auc:.3f} ESS {ess(w):7.1f} "
                  f"({ess(w)/len(a):.2f})  coverage O3a {c_a:.3f} -> "
                  f"reweighted {c_rw:.3f} [{rec['coverage_O3a_reweighted_ci_lo']:.3f}, "
                  f"{rec['coverage_O3a_reweighted_ci_hi']:.3f}]  vs O3b "
                  f"{c_b:.3f}; drop explained {rec['frac_drop_explained']:.2f} "
                  f"[{rec['frac_drop_explained_ci_lo']:.2f}, "
                  f"{rec['frac_drop_explained_ci_hi']:.2f}]")

    ph = pd.DataFrame(rows)
    ph.to_csv(out_csv(args, "physics_lfl"), index=False)
    print("\nPhysical covariates and scores, true "
          f"{k}, O3a vs O3b (pooled detectors):")
    print(ph[ph.detector == "both"][["variable", "median_O3a", "median_O3b",
                                     "ks_stat", "ks_pvalue",
                                     "median_O3b_covered",
                                     "median_O3b_uncovered"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    cf = pd.DataFrame(conf_rows)
    cf.to_csv(out_csv(args, "lfl_confusion"), index=False)
    print(f"\nWhat D and M call true {k} (top labels):")
    print(cf[cf.frac >= 0.02].round(3).to_string(index=False))
    pd.DataFrame(bin_rows).to_csv(out_csv(args, "lfl_physics_bins"),
                                  index=False)
    rw = pd.DataFrame(rw_rows)
    rw.to_csv(out_csv(args, "reweight_lfl"), index=False)
    plot_physics(lfl, df, args)


def plot_physics(lfl, df, args):
    k = args.focus_class
    cal = df[df.run == "O3a"]
    q = run_split(cal, cal.iloc[:1], args.alpha)["quantiles"][
        CLASSES_22.index(k)]
    a = lfl[lfl.run == "O3a"]
    b = lfl[lfl.run == "O3b"]
    bu = b[1 - b[k] > q]
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 6.2))
    spec = [("amplitude", True, "log10 amplitude"),
            ("peak_frequency", False, "peak frequency [Hz]"),
            ("duration", False, "duration [s]"),
            (k, False, f"deposited score f_{k}")]
    for ax, (c, lg, lab) in zip(axes.ravel(), spec):
        va, vb, vu = (np.log10(x[c]) if lg else x[c] for x in (a, b, bu))
        lo, hi = np.nanquantile(np.r_[va, vb], [0.005, 0.995])
        if c == "peak_frequency":
            hi = min(hi, 40)
        bins = np.linspace(lo, hi, 40)
        for v, col, ls, name in ((va, COL_H1, "-", f"O3a (n={len(a):,})"),
                                 (vb, COL_L1, "-", f"O3b (n={len(b):,})"),
                                 (vu, COL_3, "--",
                                  f"O3b not covered (n={len(bu):,})")):
            ax.hist(np.clip(v, lo, hi), bins=bins, density=True,
                    histtype="step", lw=2, color=col, ls=ls, label=name)
        if c == k:
            ax.axvline(1 - q, color="0.3", ls=":", lw=1.2)
            ax.set_yscale("log")
        ax.set_xlabel(lab, fontsize=9)
        ax.set_ylabel("density", fontsize=9)
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=7, loc="upper left", framealpha=0.95)
    fig.suptitle(f"True {k} glitches (agreement labels, H1+L1): O3a vs O3b",
                 fontsize=10)
    fig.tight_layout()
    _save(fig, args, "lfl_physics")


# ------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/analysis.pkl")
    ap.add_argument("--ds-labels", default="data/ds_labels.pkl")
    ap.add_argument("--raw-dir", default="data/ml",
                    help="deposited CSVs, for raw row sums and formatting")
    ap.add_argument("--raw-sample", type=int, default=20000,
                    help="rows per CSV read as text for the formatting "
                         "fingerprint")
    ap.add_argument("--results", default="results")
    ap.add_argument("--figs", default="figs_rev")
    ap.add_argument("--min-votes", type=int, default=5)
    ap.add_argument("--min-frac", type=float, default=0.8)
    ap.add_argument("--expect-rows", type=int, default=None,
                    help="stop unless the agreement subset has this many rows "
                         "(0 disables; default follows --data: "
                         + ", ".join(f"{k} {v:,}" for k, v in
                                     EXPECT_ROWS.items()) + ")")
    ap.add_argument("--prefix", default="rev_E2",
                    help="CSV outputs are results/<prefix>_*.csv")
    ap.add_argument("--fig-prefix", default="E2",
                    help="figures are figs/<fig-prefix>_*.png/.pdf")
    ap.add_argument("--donly-sat", type=float, default=0.999,
                    help="D-only version test: a glitch is saturated iff "
                         "max22 > this")
    ap.add_argument("--donly-min-rows", type=int, default=10,
                    help="D-only version test: days with fewer volunteer-"
                         "stable glitches are left out of the change-point "
                         "search")
    ap.add_argument("--reweight-q-value", action="store_true",
                    help="section 6: use the first-round feature sets that "
                         "include q_value")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--bootstrap", type=int, default=500,
                    help="replicates; calibration and test both resampled")
    ap.add_argument("--focus-class", default="Low_Frequency_Lines")
    ap.add_argument("--s-tol", type=float, default=0.05,
                    help="S in [1 - tol, 1 + tol] counts as consistent")
    ap.add_argument("--mod-lo", type=float, default=0.5,
                    help="lower edge of the moderate-confidence band of "
                         "ml_confidence, where agreement cannot come from "
                         "both classifiers saturating at 1")
    ap.add_argument("--mod-hi", type=float, default=0.95)
    ap.add_argument("--windows", default="14,30,60",
                    help="days either side of the O3a/O3b gap")
    ap.add_argument("--regime-conf", type=float, default=0.99,
                    help="ml_confidence floor for the day-regime statistic")
    ap.add_argument("--regime-min-rows", type=int, default=20,
                    help="days with fewer qualifying rows get regime "
                         "'unknown' and are left out of regime subsets")
    ap.add_argument("--regime-thr", type=float, default=0.6,
                    help="a day is regime B (D close to M) iff its regime "
                         "statistic is >= this")
    ap.add_argument("--regime-thr-sens", default="0.5,0.7",
                    help="extra thresholds for the both-sides-A subset")
    ap.add_argument("--sl-share-max", type=float, default=0.2,
                    help="low-scattered-light days: share of the day's "
                         "glitches M labels Scattered_Light <= this")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.windows = [int(w) for w in args.windows.split(",") if w.strip()]
    args.regime_thr_sens = [float(t) for t in args.regime_thr_sens.split(",")
                            if t.strip()]
    if args.expect_rows is None:
        base = os.path.basename(args.data)
        if base not in EXPECT_ROWS:
            sys.exit(f"No expected row count for {base}; pass --expect-rows "
                     "(0 disables the check). Stopping.")
        args.expect_rows = EXPECT_ROWS[base]
    if args.reweight_q_value:
        PHYS_SETS.clear()
        PHYS_SETS.update(PHYS_SETS_FIRST_ROUND)
    if args.focus_class not in CLASSES_22:
        sys.exit(f"--focus-class {args.focus_class!r} is not a score column.")
    os.makedirs(args.results, exist_ok=True)
    os.makedirs(args.figs, exist_ok=True)
    print(f"seed = {args.seed}   alpha = {args.alpha}   bootstrap = "
          f"{args.bootstrap} (mode both)   focus = {args.focus_class}")

    full, df = load(args)
    # Day regime and scattered-light share, attached by index lookup so the
    # agreement subset keeps its exact row order (bootstrap reproducibility).
    reg = day_regime(full, args)
    args.regime_days = reg
    ri = reg.set_index(["ifo", "day"])
    key = pd.MultiIndex.from_arrays([df.ifo, df.day])
    for c in ("regime_r", "day_sl_share"):
        df[c] = ri[c].reindex(key).to_numpy()
    # Score version by date from the D-only saturation test.
    daily, vcp, change = donly_version(df, args)
    if set(change) != {"H1", "L1"}:
        sys.exit(f"D-only change point found for {sorted(change)} only. "
                 "Stopping.")
    args.donly_daily, args.version_change = daily, change
    daily.to_csv(out_csv(args, "donly_daily"), index=False)
    vcp.to_csv(out_csv(args, "donly_changepoint"), index=False)
    print(f"\nD-only score-version test (max22 > {args.donly_sat}, volunteer "
          f"labels {', '.join(STABLE)}; days with >= {args.donly_min_rows}):")
    print(vcp.round(4).to_string(index=False))
    df["score_version"] = version_label(df, change)
    full["score_version"] = version_label(full, change)
    for nm, d in (("agreement subset", df), ("all rows", full)):
        print(f"  {nm}: rows by run x ifo x score version")
        print(d.groupby(["run", "ifo", "score_version"]).size()
              .unstack(fill_value=0).to_string())
    dt = donly_tables(df, args)
    dt.to_csv(out_csv(args, "donly_perclass"), index=False)
    show = dt[(dt.detector != "both") & dt.truth.isin(
        ["STABLE_pooled", "Extremely_Loud", "No_Glitch", "Koi_Fish",
         "Low_Frequency_Burst", "Blip", args.focus_class])]
    print("  D-only saturation and D / M recall by period:")
    print(show.pivot_table(index=["detector", "truth"], columns="period",
                           values=["n", "D_saturated", "recall_D_argmax22",
                                   "recall_M_ml_label"])
          .round(3).to_string())
    f22 = section1(full, df, args)
    cal = df[df.run == "O3a"]
    q_lfl = run_split(cal, cal.iloc[:1], args.alpha)["quantiles"][
        CLASSES_22.index(args.focus_class)]
    section2(full, df, f22, q_lfl, args)
    section3to5(df, full, args)
    section6(df, args)
    print("\nDone.")


if __name__ == "__main__":
    main()
