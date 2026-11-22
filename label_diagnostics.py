"""
Label-provenance diagnostics: where do the truth labels come from, and can the
cross-domain under-coverage be blamed on them?

The submitted paper attributed the label-conditional under-coverage of Mondrian
CP under detector/run shift to "within-class covariate shift, not a change in
the label prior". Reviewer XpHa (ML4PS 2026) pointed out that the class-prior
control rules out label-prior shift only, and does not separate covariate shift
from (i) detector-dependent label noise, (ii) volunteer behaviour drift,
(iii) selection by the agreement filter, or (iv) score-column problems. The
reviewer also asked for a source for "1080Lines first appears in O2" and for an
acknowledgement that volunteer labels are shaped by ML-based routing
(Zevin et al. 2017). This script produces the evidence for those statements.
It introduces no new conformal method: every coverage number is the Table 1
computation (cp_shift.py --truth agree, alpha 0.1, A(x,y) = 1 - f_y(x)) re-run
on restricted calibration / test sets, using cp_shift's own functions.

Parts (--parts, comma-separated, default all four):

  timeline  1080Lines by detector x run under four labelers (volunteer
            plurality, Dawid-Skene argmax, argmax of the 22 deposited scores,
            ml_label), plus a label- and classifier-free proxy (Omicron peak
            frequency in 1050-1110 Hz), and from the vote timestamps: when
            1080Lines first appeared on each workflow's menu and whether O1
            Hanford glitches were voted on while it was available.
  routing   how the analysis sample depends on the classifier's own
            confidence: ml_confidence vs vote count, vs which workflow tiers
            voted, vs inclusion in the agreement subset; and how often the
            agreement label equals the ML label.
  noise     label-noise sensitivity of the headline classes: TEST restricted
            to unanimous labels (vol_frac == 1) or >= 10 votes with
            calibration held fixed; both sides restricted; an in-source
            reference showing how much the restriction alone inflates coverage
            when there is no shift; and (supplementary) the detector axes on
            O1+O2 only, where the deposited scores are the model posterior.
  drift     from vote timestamps and user hashes: when source and target
            labels were produced, in which workflows, and by how many of the
            same volunteers.

The agreement subset is built exactly as cp_shift.py --truth agree builds it
(same merge, same filters, same order), and the four splits are cp_shift's:
calibrate on ALL source-domain rows, test on ALL target-domain rows. The row
count is asserted against the value expected for --data (166,768 for
data/analysis.pkl, 150,661 for data/analysis_clean.pkl; --expect-rows
overrides).

Classes reported per axis ("headline"): the always-reported classes (Blip and
Power_Line on H1->L1, Whistle on L1->H1, Low_Frequency_Lines on O3a->O3b,
Low_Frequency_Burst on O1->O2) plus that axis's worst class, determined afresh
from the data: the lowest-coverage class with >= 500 calibration and >= 500
test points, Koi_Fish excluded.

Unattainable thresholds. Quantiles are never clamped: a class whose
ceil((n_k+1)(1-alpha)) > n_k has no finite threshold. Three conventions are
reported side by side (conventions.py):
  (I) PRIMARY. Infinite threshold: the class enters every prediction set, so
      its test points are covered and every set carries one extra,
      uncertified label per such class.
  (R) Refusal counted as a miss (inclusive marginal).
  (S) Served-only marginal, for reference only; never used for comparisons.
Per-class coverage of a class with a finite threshold is identical under all
three, and every per-class comparison in this script is between classes with
finite thresholds on both sides. Set size is reported as certified labels
(classes with a finite threshold) + uncertified labels (classes included only
through an infinite threshold).

Volunteer votes (Zenodo 13904422, 10.4M rows) are needed for timeline, routing
and drift. Only six columns are read, in chunks, and timestamps are converted
to integer seconds on the fly. --votes-cache saves that compact form (a pickle
of numpy arrays, ~0.3 GB on disk) so re-runs skip the ~30 s CSV parse; the cache holds
no derived result and is rebuilt from the CSV when absent. Votes on subjects
that are not in --data (outside the ML release, or removed by clean_sample.py:
training glitches and surplus re-upload copies) are kept for menu dates only.

Outputs are results/rev_<prefix>_*.csv and <figs>/<prefix>_*.{png,pdf}. The
script stops rather than overwrite an existing output unless --overwrite.

Usage:
    python3 label_diagnostics.py --data data/analysis_clean.pkl --prefix C9 \
        --seed 0 --bootstrap 500
    python3 label_diagnostics.py --parts noise          # no votes needed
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

from cp_shift import (CLASSES_22, mondrian_quantiles, nonconformity,
                      run_split)
from conventions import (bootstrap_conventions, conv_eval, nc_matrix,
                         summarise_conv, worst_class)

VOL_ONLY = ["CROWN", "HIGHFREQUENCYBURST", "LOWFREQUENCYBLIP", "PIZZICATO",
            "70HZLINE"]
CLASSES_27 = list(CLASSES_22) + VOL_ONLY

# Workflow tier order, recovered by label_model.workflow_ladder from user
# promotion order (results/ds_workflow_fit.csv). Menu sizes
# are re-measured from the votes below, not taken from that table.
LADDER = {1610: 1, 1934: 2, 1935: 3, 2360: 4, 7765: 5, 2117: 6, 7766: 7,
          7767: 8}
BEGINNER = (1610, 1934)

# The four shifts of paper Table 1, keyed as in cp_shift.py so the bootstrap
# RNG stream for the unrestricted row is identical to the one behind Table 1.
AXES = [("detector_h1_to_l1", "ifo", "H1", "L1"),
        ("detector_l1_to_h1", "ifo", "L1", "H1"),
        ("temporal_o3a_to_o3b", "run", "O3a", "O3b"),
        ("temporal_o1_to_o2", "run", "O1", "O2")]
ALWAYS = {"detector_h1_to_l1": ["Blip", "Power_Line"],
          "detector_l1_to_h1": ["Whistle"],
          "temporal_o3a_to_o3b": ["Low_Frequency_Lines"],
          "temporal_o1_to_o2": ["Low_Frequency_Burst"]}
# Filled in main(): ALWAYS plus each axis's worst class (set_headline()).
HEADLINE = {k: list(v) for k, v in ALWAYS.items()}
WORST = {}
WORST_MIN_CAL, WORST_MIN_TEST, WORST_EXCLUDE = 500, 500, ["Koi_Fish"]

# Expected agreement-subset size (total, H1, L1) at --min-votes 5
# --min-frac 0.8, by --data basename.
EXPECTED_ROWS = {"analysis.pkl": (166_768, 93_122, 73_646),
                 "analysis_clean.pkl": (150_661, 81_152, 69_509)}

CONF_BINS = [0.0, 0.5, 0.9, 0.99, 0.999, 1.0 + 1e-9]
CONF_LABELS = ["<0.5", "0.5-0.9", "0.9-0.99", "0.99-0.999", ">=0.999"]

PF_BAND = (1050.0, 1110.0)      # Hz; label-free 1080Lines proxy band (the
                                # H1 O2 1080Lines peak frequencies are printed
                                # and saved, to check it)

C_SRC, C_TGT, C_REF = "#2a78d6", "#eb6834", "#8a8984"   # palette slots 1, 2


def rng_for(seed, key):
    """cp_shift.py's per-configuration bootstrap stream."""
    return np.random.default_rng(
        seed + int.from_bytes(key.encode(), "little") % 10_000)


def ts_to_date(sec):
    """Integer epoch seconds -> datetime; keeps a Series' index."""
    if isinstance(sec, pd.Series):
        return pd.to_datetime(sec, unit="s")
    if np.ndim(sec) == 0:
        return pd.to_datetime(int(sec), unit="s")
    return pd.to_datetime(np.asarray(sec), unit="s")


def out_csv(args, name):
    return os.path.join(args.results, f"rev_{args.prefix}_{name}.csv")


def out_fig(args, name, ext):
    return os.path.join(args.figs, f"{args.prefix}_{name}.{ext}")


OUTPUTS = {
    "timeline": ["1080lines_by_ifo_run", "1080lines_peakfreq",
                 "peakfreq_bands", "1080lines_by_run", "1080lines_menu_entry"],
    "routing": ["routing_by_conf", "routing_summary", "routing_fair_comparator",
                "routing_by_workflow", "routing_beginner_per_glitch"],
    "noise": ["noise_sensitivity", "noise_marginals", "noise_strata",
              "noise_standardised", "noise_by_score_consistency",
              "noise_by_run", "noise_misses_vs_classifier"],
    "drift": ["drift_by_axis", "drift_vote_years",
              "drift_coverage_by_label_year",
              "drift_label_year_standardised", "drift_coverage_by_menu_era",
              "drift_overlap_baseline"],
}
FIGS = {"routing": ["routing"], "noise": ["noise_sensitivity"],
        "drift": ["vote_dates"]}


def check_outputs(args, parts):
    """Stop before any work if an output of this prefix already exists."""
    paths = [out_csv(args, "headline_classes")]
    if {"timeline", "routing", "drift"} & set(parts):
        paths.append(out_csv(args, "menu_first_vote"))
    for p in parts:
        paths += [out_csv(args, n) for n in OUTPUTS[p]]
        paths += [out_fig(args, n, e) for n in FIGS.get(p, [])
                  for e in ("png", "pdf")]
    exist = [p for p in paths if os.path.exists(p)]
    if exist and not args.overwrite:
        sys.exit("refusing to overwrite existing outputs (pass --overwrite or "
                 "another --prefix):\n  " + "\n  ".join(exist))


# --------------------------------------------------------------- the sample

def load_tables(args):
    """
    Full release table (with DS columns, left join) and the agreement subset,
    the latter built by the same sequence of operations as
    cp_shift.py --truth agree --min-votes M --min-frac F.
    """
    df_all = pd.read_pickle(args.data)
    n_full = len(df_all)
    print(f"rows in analysis table: {n_full:,}")
    ds = pd.read_pickle(args.ds_labels)

    # ---- cp_shift.py --truth agree, verbatim in effect
    need = ["gravityspy_id", "ds_label22", "ds_conf22", "ds_scoreable"]
    n0 = len(df_all)
    df = df_all.merge(ds[need], on="gravityspy_id", how="inner")
    print(f"joined DS labels: {len(df):,} of {n0:,} rows matched")
    n1 = len(df)
    df = df[df.ds_scoreable]
    print(f"dropped {n1 - len(df):,} rows whose DS argmax is a volunteer-only "
          "class with no score column (this cut can differ by detector)")
    n3 = len(df)
    df = df[df.vol_label == df.ds_label22].copy()
    print(f"dropped {n3 - len(df):,} rows where plurality and DS disagree; "
          f"{len(df):,} remain ({100 * len(df) / n3:.1f}% agreement)")
    sel = df.vol_label.notna()
    print(f"rows with vol_label: {int(sel.sum()):,}")
    df = df[sel].copy()
    n0 = len(df)
    df = df[df.vol_votes >= args.min_votes]
    print(f"dropped {n0 - len(df):,} rows with < {args.min_votes} volunteer "
          "votes")
    n2 = len(df)
    df = df[df.vol_frac >= args.min_frac]
    print(f"dropped {n2 - len(df):,} rows with plurality fraction "
          f"< {args.min_frac}")
    inx = df.vol_label.isin(CLASSES_22)
    print(f"dropped {int((~inx).sum()):,} rows whose vol_label has no score "
          "column")
    df = df[inx].copy()
    df["truth"] = df.vol_label
    print(f"agreement subset: {len(df):,} rows   by detector: "
          + ", ".join(f"{k} {v:,}" for k, v in df.groupby("ifo").size().items()))
    by_ifo = df.groupby("ifo").size()
    if args.expect_rows is not None:
        exp = (args.expect_rows, None, None)
    elif (args.min_votes, args.min_frac) == (5, 0.8):
        exp = EXPECTED_ROWS.get(os.path.basename(args.data))
        if exp is None:
            print(f"WARNING: no expected agreement-subset size known for "
                  f"{args.data}; row count NOT checked (use --expect-rows)")
    else:
        exp = None
    if exp is not None:
        got = (len(df), int(by_ifo.get("H1", 0)), int(by_ifo.get("L1", 0)))
        bad = [i for i in range(3) if exp[i] is not None and got[i] != exp[i]]
        if bad:
            sys.exit(f"agreement subset (total, H1, L1) = {got}, expected "
                     f"{exp} for {args.data}. Stopping.")
        print(f"row-count check passed: {got[0]:,} rows as expected for "
              f"{args.data}")

    # Extra DS columns for the full table only (left join: keeps every row).
    extra = ["gravityspy_id", "ds_label", "ds_label22", "ds_conf",
             "ds_scoreable"]
    df_all = df_all.merge(ds[extra], on="gravityspy_id", how="left")
    if len(df_all) != n_full:
        sys.exit("left join changed the row count. Stopping.")
    df_all["in_agree"] = df_all.gravityspy_id.isin(set(df.gravityspy_id))
    print(f"full table rows: {len(df_all):,}; flagged in agreement subset: "
          f"{int(df_all.in_agree.sum()):,}")
    del ds
    return df_all, df


# -------------------------------------------------------------------- votes

VOTE_COLS = ["Classification_id", "Subject_id", "User_hash", "Workflow",
             "Timestamp", "Classification"]


def read_votes_compact(path, chunksize=1_000_000):
    """Chunked read of six columns; strings become categorical codes."""
    t0 = time.time()
    parts = {"cid": [], "wf": [], "t": []}
    cats = {"sid": [], "user": [], "cls": []}
    n_rows = 0
    reader = pd.read_csv(path, usecols=VOTE_COLS, chunksize=chunksize,
                         dtype={"Subject_id": str, "User_hash": str,
                                "Classification": str, "Timestamp": str})
    for ch in reader:
        n_rows += len(ch)
        nulls = ch.isna().sum()
        if nulls.any():
            sys.exit(f"null values in vote columns:\n{nulls[nulls > 0]}\n"
                     "Stopping.")
        t = pd.to_datetime(ch.Timestamp, format="%Y-%m-%d %H:%M:%S UTC")
        parts["t"].append(t.to_numpy().astype("datetime64[s]")
                          .astype(np.int64))
        parts["cid"].append(ch.Classification_id.to_numpy(np.int64))
        parts["wf"].append(ch.Workflow.to_numpy(np.int32))
        cats["sid"].append(pd.Categorical(ch.Subject_id))
        cats["user"].append(pd.Categorical(ch.User_hash))
        cats["cls"].append(pd.Categorical(ch.Classification))
        print(f"  read {n_rows:,} vote rows  ({time.time() - t0:.0f}s)",
              flush=True)
    from pandas.api.types import union_categoricals
    out = {k: np.concatenate(v) for k, v in parts.items()}
    for k, v in cats.items():
        u = union_categoricals(v, ignore_order=True)
        out[k + "_codes"] = u.codes.astype(np.int32)
        out[k + "_cats"] = np.asarray(u.categories, dtype=object)
    print(f"parsed {n_rows:,} vote rows in {time.time() - t0:.0f}s")
    return out


def load_votes(args, df_all):
    if args.votes_cache and os.path.exists(args.votes_cache):
        v = pd.read_pickle(args.votes_cache)
        print(f"loaded compact vote cache {args.votes_cache}: "
              f"{len(v['cid']):,} rows")
    else:
        print(f"reading {args.votes} (six columns, chunked)")
        v = read_votes_compact(args.votes)
        if args.votes_cache:
            os.makedirs(os.path.dirname(os.path.abspath(args.votes_cache)),
                        exist_ok=True)
            pd.to_pickle(v, args.votes_cache)
            print(f"wrote compact vote cache {args.votes_cache}")

    n = len(v["cid"])
    print(f"\nvote rows: {n:,}   distinct users: {len(v['user_cats']):,}   "
          f"distinct Subject_id: {len(v['sid_cats']):,}")
    sid_len = pd.Series(v["sid_cats"]).str.len().to_numpy()
    bad = sid_len[v["sid_codes"]] != 10
    print(f"vote rows with malformed (non-10-char) Subject_id: "
          f"{int(bad.sum()):,} (kept for menu dates, never joined)")
    row_of_cat = pd.Index(df_all.gravityspy_id).get_indexer(v["sid_cats"])
    row = row_of_cat[v["sid_codes"]].astype(np.int32)
    row[bad] = -1
    print(f"vote rows on glitches in the analysis table: "
          f"{int((row >= 0).sum()):,}; on subjects outside it: "
          f"{int((row < 0).sum()):,}")
    unknown = sorted(set(v["cls_cats"]) - set(CLASSES_27))
    if unknown:
        sys.exit(f"vote classes outside the 27-label taxonomy: {unknown}. "
                 "Stopping.")
    remap = pd.Index(CLASSES_27).get_indexer(v["cls_cats"])
    cls = pd.Categorical.from_codes(remap[v["cls_codes"]],
                                    categories=CLASSES_27)
    votes = pd.DataFrame({
        "row": row, "wf": v["wf"], "t": v["t"], "user": v["user_codes"],
        "cid": v["cid"],
        "cls": cls})
    unknown_wf = sorted(set(np.unique(votes.wf)) - set(LADDER))
    if unknown_wf:
        sys.exit(f"workflows outside the known ladder: {unknown_wf}. Stopping.")
    votes["tier"] = votes.wf.map(LADDER).astype(np.int8)
    del v
    return votes


def menu_table(votes, args):
    """Per workflow x class: vote count, first and last vote, all rows."""
    g = votes.groupby(["wf", "cls"], observed=True).t
    tab = g.agg(n_votes="size", first_vote="min", last_vote="max").reset_index()
    tab["first_vote"] = ts_to_date(tab.first_vote)
    tab["last_vote"] = ts_to_date(tab.last_vote)
    tab["tier"] = tab.wf.map(LADDER)
    wtot = votes.groupby("wf").size()
    tab["share_of_workflow_votes"] = tab.n_votes / tab.wf.map(wtot)
    tab = tab.sort_values(["tier", "first_vote"])
    tab.to_csv(out_csv(args, "menu_first_vote"), index=False)
    span = votes.groupby("wf").t.agg(["min", "max", "size"])
    print("\nWorkflow menus measured from the votes "
          "(classes with >= 100 votes / any vote; active span):")
    for wf in sorted(LADDER, key=LADDER.get):
        s = tab[tab.wf == wf]
        print(f"  wf {wf} tier {LADDER[wf]}: {int((s.n_votes >= 100).sum()):>2} /"
              f" {len(s):>2} classes   {ts_to_date(span.loc[wf, 'min']):%Y-%m-%d}"
              f" .. {ts_to_date(span.loc[wf, 'max']):%Y-%m-%d}   "
              f"{int(span.loc[wf, 'size']):,} votes")
    return tab


# ----------------------------------------------------------------- timeline

def part_timeline(df_all, sub, votes, menu, args):
    print(f"\n{'=' * 80}\nPART 1 -- 1080Lines timeline\n{'=' * 80}")
    lab = "1080Lines"
    g = df_all.assign(
        voted=df_all.vol_label.notna(),
        vol=df_all.vol_label == lab,
        ds27=df_all.ds_label == lab,
        ds22=df_all.ds_label22 == lab,
        arg=df_all.argmax22 == lab,
        ml=df_all.ml_label == lab,
        s09=df_all[lab] > 0.9,
        pf=df_all.peak_frequency.between(*PF_BAND),
        agree=df_all.in_agree & (df_all.vol_label == lab),
        agree_any=df_all.in_agree,
    ).groupby(["ifo", "run"])
    tab = pd.DataFrame({
        "n_glitches": g.size(),
        "n_with_votes": g.voted.sum(),
        "n_vol_plurality_1080": g.vol.sum(),
        "n_ds_argmax27_1080": g.ds27.sum(),
        "n_ds_argmax22_1080": g.ds22.sum(),
        "n_argmax22_1080": g.arg.sum(),
        "n_ml_label_1080": g.ml.sum(),
        "n_score1080_gt_0.9": g.s09.sum(),
        "n_peakfreq_1050_1110Hz": g.pf.sum(),
        "n_agreement_subset": g.agree_any.sum(),
        "n_agreement_subset_1080": g.agree.sum(),
    })
    tab["frac_argmax22_1080"] = tab.n_argmax22_1080 / tab.n_glitches
    tab["frac_ml_label_1080"] = tab.n_ml_label_1080 / tab.n_glitches
    tab["frac_peakfreq_1050_1110Hz"] = tab.n_peakfreq_1050_1110Hz / tab.n_glitches
    tab["frac_vol_plurality_1080_of_voted"] = (tab.n_vol_plurality_1080
                                               / tab.n_with_votes)

    # ---- votes: how many 1080Lines votes, and while it was on the menu
    first_1080 = (votes[votes.cls == lab].groupby("wf").t.min())
    print("\nfirst 1080Lines vote by workflow (all vote rows):")
    for wf in sorted(LADDER, key=LADDER.get):
        if wf in first_1080.index:
            n_wf = int(((votes.wf == wf) & (votes.cls == lab)).sum())
            print(f"  wf {wf} (tier {LADDER[wf]}): "
                  f"{ts_to_date(first_1080[wf]):%Y-%m-%d %H:%M}   "
                  f"{n_wf:,} 1080Lines votes")
        else:
            print(f"  wf {wf} (tier {LADDER[wf]}): never")
    t_first = int(votes.loc[votes.cls == lab, "t"].min())
    print(f"first 1080Lines vote anywhere: {ts_to_date(t_first)}")

    jv = votes[votes.row >= 0]
    ifo = df_all.ifo.to_numpy()[jv.row.to_numpy()]
    run = df_all.run.to_numpy()[jv.row.to_numpy()]
    avail_t = jv.wf.map(first_1080).to_numpy(float)      # NaN: never on menu
    on_menu = np.isfinite(avail_t) & (jv.t.to_numpy() >= avail_t)
    is1080 = (jv.cls == lab).to_numpy()
    vv = pd.DataFrame({"ifo": ifo, "run": run, "t": jv.t.to_numpy(),
                       "on_menu": on_menu, "is1080": is1080})
    gv = vv.groupby(["ifo", "run"])
    vt = pd.DataFrame({
        "n_vote_rows": gv.size(),
        "n_1080_votes": gv.is1080.sum(),
        "n_vote_rows_on_menu": gv.on_menu.sum(),
        "first_vote": ts_to_date(gv.t.min()),
        "median_vote": ts_to_date(gv.t.median().astype("int64")),
        "frac_votes_before_first_1080_vote_anywhere":
            gv.t.apply(lambda s: float((s < t_first).mean())),
    })
    vt["frac_vote_rows_on_menu"] = vt.n_vote_rows_on_menu / vt.n_vote_rows
    vt["share_1080_among_on_menu_votes"] = (
        gv.apply(lambda d: d.is1080[d.on_menu].sum() / max(d.on_menu.sum(), 1),
                 include_groups=False))
    f1080 = vv[vv.is1080].groupby(["ifo", "run"]).t.min()
    vt["first_1080_vote"] = ts_to_date(f1080.reindex(vt.index))
    tab = tab.join(vt)
    tab.reset_index().to_csv(out_csv(args, "1080lines_by_ifo_run"), index=False)

    pd.set_option("display.width", 250)
    show = ["n_glitches", "n_with_votes", "n_vol_plurality_1080",
            "n_ds_argmax27_1080", "n_argmax22_1080", "frac_argmax22_1080",
            "n_ml_label_1080", "frac_peakfreq_1050_1110Hz",
            "n_agreement_subset_1080"]
    print("\n1080Lines by detector x run:")
    print(tab[show].to_string(float_format=lambda x: f"{x:.4f}"))
    print("\nvotes on those glitches:")
    print(tab[["n_vote_rows", "n_1080_votes", "first_vote", "median_vote",
               "first_1080_vote", "frac_votes_before_first_1080_vote_anywhere",
               "frac_vote_rows_on_menu", "share_1080_among_on_menu_votes"]]
          .to_string(float_format=lambda x: f"{x:.4f}"))

    # ---- the frequency band used as the label-free proxy
    pf = sub.loc[(sub.ifo == "H1") & (sub.run == "O2") & (sub.truth == lab),
                 "peak_frequency"]
    qs = [0.01, 0.05, 0.5, 0.95, 0.99]
    pq = pd.DataFrame({"quantile": qs, "peak_frequency_hz": pf.quantile(qs).values,
                       "n": len(pf),
                       "frac_in_band": float(pf.between(*PF_BAND).mean())})
    pq.to_csv(out_csv(args, "1080lines_peakfreq"), index=False)
    print(f"\npeak frequency of the {len(pf):,} agreement-subset H1 O2 1080Lines "
          "glitches (quantiles 1/5/50/95/99%): "
          + ", ".join(f"{v:.1f}" for v in pq.peak_frequency_hz)
          + f" Hz; {100 * pq.frac_in_band[0]:.1f}% inside {PF_BAND[0]:.0f}-"
          f"{PF_BAND[1]:.0f} Hz")

    # ---- is O1 Hanford short of high-frequency triggers in general?
    bands = [0, 64, 256, 512, 900, 1050, 1110, 1300, 2048, 1e5]
    bt = pd.crosstab([df_all.ifo, df_all.run],
                     pd.cut(df_all.peak_frequency, bands), normalize="index")
    bt.columns = [f"{int(c.left)}-{int(c.right)}Hz" for c in bt.columns]
    bt.reset_index().to_csv(out_csv(args, "peakfreq_bands"), index=False)
    print("\nshare of glitches by peak-frequency band:")
    print(bt.to_string(float_format=lambda x: f"{x:.4f}"))

    # ---- per run, pooled over detectors
    pr = df_all.assign(arg=df_all.argmax22 == lab).groupby("run").arg.agg(
        n_glitches="size", n_argmax22_1080="sum", frac_argmax22_1080="mean")
    pr.reset_index().to_csv(out_csv(args, "1080lines_by_run"), index=False)
    print("\nper run, pooled detectors:")
    print(pr.to_string(float_format=lambda x: f"{x:.5f}"))

    # ---- the earliest 1080Lines votes: on which runs' glitches?
    e = vv[vv.is1080].sort_values("t")
    first_n = e.head(1000)
    print("\nthe first 1,000 1080Lines votes (time-ordered) fell on:")
    print(first_n.groupby(["ifo", "run"]).size().to_string())
    print(f"  cast between {ts_to_date(first_n.t.min())} and "
          f"{ts_to_date(first_n.t.max())}")

    # ---- O1 H1 glitches with argmax22 = 1080Lines: what did volunteers say?
    m = (df_all.ifo == "H1") & (df_all.run == "O1") & (df_all.argmax22 == lab)
    print(f"\nO1 H1 glitches whose score argmax is 1080Lines: {int(m.sum())}; "
          "their volunteer plurality labels:")
    print(df_all.loc[m, "vol_label"].value_counts(dropna=False).to_string())

    # ---- when did the class enter the volunteer menu, and when did O2 data
    # arrive? Menu dates use ALL vote rows (independent of --data); the
    # first vote on each detector-run uses the glitches in --data only.
    mrows = []
    for c_ in ("1080Lines", "1400Ripples"):
        vc = votes[votes.cls == c_]
        i0 = int(vc.t.to_numpy().argmin())
        mrows.append({"event": f"first {c_} vote, any workflow, all vote rows",
                      "time_utc": str(ts_to_date(int(vc.t.iloc[i0]))),
                      "workflow": int(vc.wf.iloc[i0]),
                      "classification_id": int(vc.cid.iloc[i0]),
                      "n": len(vc)})
        for wf in sorted(LADDER, key=LADDER.get):
            w_ = vc[vc.wf == wf]
            mrows.append({"event": f"first {c_} vote in workflow {wf} "
                                   f"(tier {LADDER[wf]})",
                          "time_utc": (str(ts_to_date(int(w_.t.min())))
                                       if len(w_) else "never"),
                          "workflow": wf, "classification_id":
                              (int(w_.cid.iloc[int(w_.t.to_numpy().argmin())])
                               if len(w_) else -1),
                          "n": len(w_)})
    for (i_, r_), g_ in vv.assign(cid=jv.cid.to_numpy(),
                                  wf=jv.wf.to_numpy()).groupby(["ifo", "run"]):
        k0 = int(g_.t.to_numpy().argmin())
        mrows.append({"event": f"first vote on any {i_} {r_} glitch in --data",
                      "time_utc": str(ts_to_date(int(g_.t.iloc[k0]))),
                      "workflow": int(g_.wf.iloc[k0]),
                      "classification_id": int(g_.cid.iloc[k0]),
                      "n": len(g_)})
    me = pd.DataFrame(mrows)
    me.to_csv(out_csv(args, "1080lines_menu_entry"), index=False)
    print("\nmenu entry of 1080Lines / 1400Ripples and first vote per "
          "detector-run:")
    print(me.to_string(index=False))
    return tab


# ------------------------------------------------------------------ routing

def per_glitch_vote_stats(votes, n_rows):
    j = votes[votes.row >= 0]
    r = j.row.to_numpy()
    n = np.bincount(r, minlength=n_rows)
    beg = np.bincount(r, weights=j.wf.isin(BEGINNER).to_numpy(),
                      minlength=n_rows)
    maxtier = np.zeros(n_rows, dtype=np.int8)
    np.maximum.at(maxtier, r, j.tier.to_numpy())
    return n, beg, maxtier


def part_routing(df_all, sub, votes, args):
    print(f"\n{'=' * 80}\nPART 2 -- ML-based routing and the analysis sample\n"
          f"{'=' * 80}")
    n, beg, maxtier = per_glitch_vote_stats(votes, len(df_all))
    d = df_all[["ifo", "run", "ml_confidence", "ml_label", "argmax22",
                "vol_label", "vol_votes", "in_agree"]].copy()
    d["n_vote_rows"] = n
    d["frac_beginner_rows"] = np.where(n > 0, beg / np.maximum(n, 1), np.nan)
    d["max_tier"] = np.where(n > 0, maxtier, np.nan)
    d["voted"] = d.vol_label.notna()
    chk = d.voted.to_numpy() == (n > 0)
    print(f"glitches with >= 1 joined vote: {int((n > 0).sum()):,}; with a "
          f"vol_label: {int(d.voted.sum()):,}; mismatches: {int((~chk).sum())}")
    d["conf_bin"] = pd.cut(d.ml_confidence, CONF_BINS, labels=CONF_LABELS,
                           right=False)
    d["era"] = np.where(d.run.isin(["O1", "O2"]), "O1+O2", "O3")

    def summarise(g):
        v = g[g.voted]
        return pd.Series({
            "n_glitches": len(g),
            "frac_voted": g.voted.mean(),
            "frac_in_agreement_subset": g.in_agree.mean(),
            "frac_in_agreement_given_voted": v.in_agree.mean() if len(v) else np.nan,
            "median_votes_given_voted": v.vol_votes.median() if len(v) else np.nan,
            "mean_votes_given_voted": v.vol_votes.mean() if len(v) else np.nan,
            "frac_ge5_votes_given_voted": (v.vol_votes >= 5).mean() if len(v) else np.nan,
            "frac_only_beginner_tiers_given_voted": (v.max_tier <= 2).mean() if len(v) else np.nan,
            "mean_frac_beginner_rows_given_voted": v.frac_beginner_rows.mean() if len(v) else np.nan,
            "mean_max_tier_given_voted": v.max_tier.mean() if len(v) else np.nan,
        })

    rows = []
    for (scope, key), g in [(("all", "all"), d)] + \
            [(("ifo", k), g) for k, g in d.groupby("ifo")] + \
            [(("ifo_era", f"{a}|{b}"), g) for (a, b), g in d.groupby(["ifo", "era"])]:
        for cb, gb in g.groupby("conf_bin", observed=False):
            s = summarise(gb)
            s["scope"], s["group"], s["conf_bin"] = scope, key, cb
            rows.append(s)
    bc = pd.DataFrame(rows)[["scope", "group", "conf_bin"] +
                            [c for c in rows[0].index if c not in
                             ("scope", "group", "conf_bin")]]
    bc.to_csv(out_csv(args, "routing_by_conf"), index=False)
    print("\nby detector x ml_confidence bin:")
    print(bc[bc.scope == "ifo"].to_string(index=False,
                                          float_format=lambda x: f"{x:.3f}"))

    # ---- one-line summaries per detector
    from scipy.stats import spearmanr
    srows = []
    for key, g in [("all", d)] + list(d.groupby("ifo")) + \
            [(f"{a}|{b}", g) for (a, b), g in d.groupby(["ifo", "era"])]:
        v = g[g.voted]
        a = g[g.in_agree]
        rho = spearmanr(v.ml_confidence, v.vol_votes).statistic
        hi = g.ml_confidence >= 0.99
        lo = g.ml_confidence < 0.9
        hv, lv = v.ml_confidence >= 0.99, v.ml_confidence < 0.9
        m_eq = v.vol_label == v.ml_label
        srows.append({
            "group": key, "n_glitches": len(g), "n_voted": len(v),
            "n_agreement_subset": len(a),
            "spearman_conf_vs_votes_given_voted": rho,
            "median_votes_conf_ge_0.99": v.loc[hv, "vol_votes"].median(),
            "median_votes_conf_lt_0.9": v.loc[lv, "vol_votes"].median(),
            "p_agree_conf_ge_0.99": g.loc[hi, "in_agree"].mean(),
            "p_agree_conf_lt_0.9": g.loc[lo, "in_agree"].mean(),
            "ratio_p_agree_hi_vs_lo": (g.loc[hi, "in_agree"].mean()
                                       / g.loc[lo, "in_agree"].mean()),
            "p_agree_given_voted_conf_ge_0.99": v.loc[hv, "in_agree"].mean(),
            "p_agree_given_voted_conf_lt_0.9": v.loc[lv, "in_agree"].mean(),
            "mean_conf_all": g.ml_confidence.mean(),
            "mean_conf_voted": v.ml_confidence.mean(),
            "mean_conf_agreement_subset": a.ml_confidence.mean(),
            "frac_agreement_conf_ge_0.9": (a.ml_confidence >= 0.9).mean(),
            "frac_all_conf_ge_0.9": (g.ml_confidence >= 0.9).mean(),
            "frac_agreement_label_eq_ml_label": (a.vol_label == a.ml_label).mean(),
            "frac_agreement_label_eq_argmax22": (a.vol_label == a.argmax22).mean(),
            "frac_voted_label_eq_ml_label": m_eq.mean(),
            "p_agree_given_voted_and_label_eq_ml": v.loc[m_eq, "in_agree"].mean(),
            "p_agree_given_voted_and_label_ne_ml": v.loc[~m_eq, "in_agree"].mean(),
            "frac_agreement_only_beginner_tiers": (a.max_tier <= 2).mean(),
        })
    sm = pd.DataFrame(srows)
    sm.to_csv(out_csv(args, "routing_summary"), index=False)
    print("\nrouting summary:")
    print(sm.set_index("group").T.to_string(float_format=lambda x: f"{x:.4f}"))

    # ---- the FAIR comparator (E7 verification V4/V5). A glitch can enter the
    # agreement subset only if it has >= min_votes votes and a plurality label
    # with a score column, so the concordance of the sample is compared with
    # that population, not with every voted glitch. ml_label can disagree
    # with the score columns in O3, so argmax22 (the scores the CP uses) is
    # reported alongside, and the ifo x era rows isolate the clean O1+O2 runs.
    frows = []
    for key, g in [("all", d)] + list(d.groupby("ifo")) + \
            [(f"{a}|{b}", g) for (a, b), g in d.groupby(["ifo", "era"])]:
        v = g[g.voted]
        fair = v[(v.vol_votes >= args.min_votes) & v.vol_label.isin(CLASSES_22)]
        a = g[g.in_agree]
        row = {"group": key, "n_voted": len(v), "n_fair": len(fair),
               "n_agreement_subset": len(a)}
        for ref in ("ml_label", "argmax22"):
            eqa = (a.vol_label.astype(object) == a[ref].astype(object))
            eqv = (v.vol_label.astype(object) == v[ref].astype(object))
            eqf = (fair.vol_label.astype(object) == fair[ref].astype(object))
            p_eq, p_ne = fair.in_agree[eqf].mean(), fair.in_agree[~eqf].mean()
            row.update({
                f"frac_agreement_label_eq_{ref}": eqa.mean(),
                f"frac_fair_label_eq_{ref}": eqf.mean(),
                f"frac_all_voted_label_eq_{ref}": eqv.mean(),
                f"p_agree_given_fair_and_label_eq_{ref}": p_eq,
                f"p_agree_given_fair_and_label_ne_{ref}": p_ne,
                f"ratio_p_agree_eq_vs_ne_{ref}_fair": p_eq / p_ne,
                f"ratio_p_agree_eq_vs_ne_{ref}_all_voted":
                    v.in_agree[eqv].mean() / v.in_agree[~eqv].mean(),
            })
        ne = v[v.vol_label.astype(object) != v.ml_label.astype(object)]
        row["share_of_voted_ne_ml_with_vol_only_plurality"] = float(
            (~ne.vol_label.isin(CLASSES_22)).mean())
        for nm, gg in (("all", g), ("voted", v), ("fair", fair)):
            hi = gg.ml_confidence >= 0.99
            lo = gg.ml_confidence < 0.9
            row[f"p_agree_conf_ge_0.99_{nm}"] = gg.in_agree[hi].mean()
            row[f"p_agree_conf_lt_0.9_{nm}"] = gg.in_agree[lo].mean()
            row[f"ratio_p_agree_conf_hi_vs_lo_{nm}"] = (
                gg.in_agree[hi].mean() / gg.in_agree[lo].mean())
        frows.append(row)
    fc = pd.DataFrame(frows)
    fc.to_csv(out_csv(args, "routing_fair_comparator"), index=False)
    print("\nconcordance with the classifier, fair comparator (>= "
          f"{args.min_votes} votes, plurality label with a score column):")
    print(fc.set_index("group").T.to_string(float_format=lambda x: f"{x:.4f}"))

    # ---- per-glitch beginner-workflow share (E7 verification V6). The
    # vote-row share is dominated by heavily voted glitches; the per-glitch
    # view says how many sample glitches the restricted menus touched at all.
    a = d[d.in_agree].assign(beg_rows=beg[d.in_agree.to_numpy()])
    a["cls"] = a.vol_label.astype(str)
    brows = []
    groups = ([("all", "all", a)] + [("ifo", k, g) for k, g in a.groupby("ifo")]
              + [("class", k, g) for k, g in a.groupby("cls")]
              + [("class|ifo", f"{k}|{i}", g)
                 for (k, i), g in a.groupby(["cls", "ifo"])])
    for scope, key, g in groups:
        f = g.frac_beginner_rows
        brows.append({
            "scope": scope, "group": key, "n_glitches": len(g),
            "median_vote_rows": float(g.n_vote_rows.median()),
            "pooled_vote_row_share_beginner":
                float(g.beg_rows.sum() / g.n_vote_rows.sum()),
            "per_glitch_mean_share_beginner": float(f.mean()),
            "per_glitch_median_share_beginner": float(f.median()),
            "frac_glitches_no_beginner_vote": float((g.beg_rows == 0).mean()),
            "frac_glitches_majority_beginner_votes": float((f > 0.5).mean()),
            "frac_glitches_only_beginner_votes": float((f == 1.0).mean()),
        })
    bt = pd.DataFrame(brows)
    bt.to_csv(out_csv(args, "routing_beginner_per_glitch"), index=False)
    print("\nbeginner workflows (1610, 1934) per agreement-subset glitch:")
    print(bt[bt.scope.isin(["all", "ifo", "class"])]
          .sort_values(["scope", "frac_glitches_majority_beginner_votes"],
                       ascending=[True, False])
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # ---- per workflow: what the classifier thought of the glitches each tier saw
    j = votes[votes.row >= 0]
    menu = (j.groupby(["wf", "cls"], observed=True).size()
              .rename("n").reset_index())
    menu = menu[menu.n >= 100]
    wrows = []
    for wf in sorted(LADDER, key=LADDER.get):
        rows_w = np.unique(j.row.to_numpy()[j.wf.to_numpy() == wf])
        g = d.iloc[rows_w]
        mset = set(menu.loc[menu.wf == wf, "cls"].astype(str))
        wrows.append({
            "workflow": wf, "tier": LADDER[wf],
            "menu_classes_ge100_votes": len(mset),
            "menu": ";".join(sorted(mset)),
            "n_glitches_voted": len(g),
            "median_ml_conf": g.ml_confidence.median(),
            "frac_ml_conf_ge_0.9": (g.ml_confidence >= 0.9).mean(),
            "frac_ml_label_on_menu": g.ml_label.isin(mset).mean(),
            "frac_ml_label_on_menu_O1O2": g.loc[g.era == "O1+O2", "ml_label"]
                                           .isin(mset).mean(),
            "frac_argmax22_on_menu": g.argmax22.isin(mset).mean(),
        })
    wt = pd.DataFrame(wrows)
    wt.to_csv(out_csv(args, "routing_by_workflow"), index=False)
    print("\nper workflow tier (glitches with >= 1 vote in that tier):")
    print(wt.drop(columns="menu").to_string(index=False,
                                            float_format=lambda x: f"{x:.3f}"))
    for _, r in wt.iterrows():
        print(f"  wf {r.workflow} menu: {r['menu']}")
    plot_routing(bc, args)
    return sm


def plot_routing(bc, args):
    t = bc[bc.scope == "ifo"]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
    x = np.arange(len(CONF_LABELS))
    for ifo, col in (("H1", C_SRC), ("L1", C_TGT)):
        s = t[t.group == ifo].set_index("conf_bin").reindex(CONF_LABELS)
        axes[0].plot(x, s.frac_in_agreement_subset, "-o", color=col, lw=2,
                     ms=6, label=ifo)
        axes[1].plot(x, s.median_votes_given_voted, "-o", color=col, lw=2,
                     ms=6, label=ifo)
    axes[0].set_ylabel("fraction in agreement subset")
    axes[1].set_ylabel("median volunteer votes\n(glitches with any vote)")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(CONF_LABELS, fontsize=8)
        ax.set_xlabel("classifier ml_confidence")
        ax.grid(axis="y", alpha=0.3)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(frameon=False)
    axes[0].set_ylim(0, None)
    axes[1].set_ylim(0, None)
    fig.suptitle("Inclusion and vote count depend on the classifier's own "
                 "confidence", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_fig(args, "routing", ext), dpi=170)
    print(f"wrote {out_fig(args, 'routing', 'png')} (+ .pdf)")
    plt.close(fig)


# -------------------------------------------------------------------- noise

def axis_split(df, col, a, b):
    return df[df[col] == a], df[df[col] == b]


def restrict(d, how):
    if how == "unan":
        return d[d.vol_frac == 1.0]
    if how == "v10":
        return d[d.vol_votes >= 10]
    if how == "unan_v10":
        return d[(d.vol_frac == 1.0) & (d.vol_votes >= 10)]
    if how == "O1O2":
        return d[d.run.isin(["O1", "O2"])]
    raise ValueError(how)


def evaluate(cal, test, key, variant, args, axis):
    """
    Per-class and marginal coverage of one (calibration, test) pair under the
    three threshold conventions. Per-class rows: `coverage` is the coverage of
    a class with a FINITE threshold (identical under I, R and S; NaN for a
    class without one), `coverage_I` / `coverage_R` give the class's value
    under each convention (1 / 0 for a class without a finite threshold).
    The bootstrap is cp_shift.bootstrap_ci(mode="both") extended to the
    conventions, with the identical random-number sequence, so the per-class
    intervals equal cp_shift's. Marginal rows: one per variant.
    """
    res = run_split(cal, test, args.alpha)
    idx = {c: i for i, c in enumerate(CLASSES_22)}
    cal_s = cal[CLASSES_22].to_numpy(float)
    cal_y = cal.truth.map(idx).to_numpy(int)
    test_s = test[CLASSES_22].to_numpy(float)
    test_y = test.truth.map(idx).to_numpy(int)
    q = res["quantiles"]
    nc = nc_matrix(test_s)
    ev = conv_eval(np.broadcast_to(q, nc.shape), nc, test_y)
    sm = summarise_conv(ev, test_y, len(cal))
    n_unc = int(np.isnan(q).sum())
    # Uncertified classes that actually occur in calibration or test.
    unc_names = [CLASSES_22[k] for k in np.flatnonzero(np.isnan(q))
                 if res["n_cal_per_class"][k] or res["support"][k]]

    lo = hi = np.full(len(CLASSES_22), np.nan)
    mci = {c: (np.nan, np.nan) for c in ("S", "R", "I")}
    sci = dict(mci)
    if args.bootstrap:
        rk = key if variant == "base" else f"{key}|{variant}"
        with warnings.catch_warnings():
            # nanpercentile over classes absent from a split: NaN, as intended
            warnings.simplefilter("ignore", RuntimeWarning)
            lo, hi, mci, sci = bootstrap_conventions(
                cal_s, cal_y, test_s, test_y, args.alpha, args.bootstrap,
                rng_for(args.seed, rk), nonconformity)

    # Consistency with cp_shift: (S) and (R) marginals must equal its
    # `marginal` and `marginal_all`.
    for c_, ref in (("S", res["marginal"]), ("R", res["marginal_all"])):
        if not (np.isclose(sm[c_]["marginal"], ref)
                or (np.isnan(ref) and np.isnan(sm[c_]["marginal"]))):
            sys.exit(f"{axis}/{variant}: convention {c_} marginal "
                     f"{sm[c_]['marginal']} != cp_shift {ref}. Stopping.")

    marg = {
        "axis": axis, "variant": variant,
        "n_cal_total": res["n_cal"], "n_test_total": res["n_test"],
        "marginal_I": sm["I"]["marginal"],
        "marginal_I_ci_lo": mci["I"][0], "marginal_I_ci_hi": mci["I"][1],
        "marginal_R": sm["R"]["marginal"],
        "marginal_R_ci_lo": mci["R"][0], "marginal_R_ci_hi": mci["R"][1],
        "marginal_S_reference_only": sm["S"]["marginal"],
        "frac_test_true_class_no_finite_threshold":
            res["n_test_excluded_nan_q"] / res["n_test"],
        "n_classes_no_finite_threshold": n_unc,
        "classes_no_finite_threshold_present": ";".join(unc_names),
        "set_size_certified_mean": sm["R"]["set_mean_all"],
        "set_size_uncertified": n_unc,
        "set_size_total_I_mean": sm["I"]["set_mean_all"],
        "set_size_total_I_ci_lo": sci["I"][0],
        "set_size_total_I_ci_hi": sci["I"][1],
        "empty_set_frac_I": sm["I"]["empty_frac_all"],
        "seed": args.seed, "alpha": args.alpha, "bootstrap": args.bootstrap,
    }
    rows = []
    sup = res["support"]
    for k, c in enumerate(CLASSES_22):
        fin = not np.isnan(q[k])
        cov = res["conditional"][k]
        rows.append({
            "axis": axis, "variant": variant, "class": c,
            "headline": c in HEADLINE[axis],
            "role": role(axis, c),
            "n_cal": int(res["n_cal_per_class"][k]),
            "n_test": int(sup[k]),
            "finite_threshold": fin,
            "quantile": q[k],
            "threshold_score_f_ge": 1.0 - q[k] if fin else np.nan,
            "coverage": cov,
            "coverage_I": (cov if fin else 1.0) if sup[k] else np.nan,
            "coverage_R": (cov if fin else 0.0) if sup[k] else np.nan,
            "deviation": cov - (1 - args.alpha),
            "ci_lo": lo[k], "ci_hi": hi[k],
            "ci_excludes_nominal": bool(fin and sup[k] and
                                        (hi[k] < 1 - args.alpha
                                         or lo[k] > 1 - args.alpha)),
            "marginal_I": marg["marginal_I"], "marginal_R": marg["marginal_R"],
            "marginal_S_reference_only": marg["marginal_S_reference_only"],
            "frac_test_true_class_no_finite_threshold":
                marg["frac_test_true_class_no_finite_threshold"],
            "n_cal_total": res["n_cal"], "n_test_total": res["n_test"],
            "seed": args.seed, "alpha": args.alpha,
            "bootstrap": args.bootstrap,
        })
    return rows, marg


def role(axis, c):
    a = c in ALWAYS[axis]
    w = WORST.get(axis) == c
    return "always+worst" if a and w else "always" if a else \
        "worst" if w else ""


def part_noise(sub, args, votes_rows=None):
    print(f"\n{'=' * 80}\nPART 3 -- label-noise sensitivity of the headline "
          f"classes\n{'=' * 80}")
    all_rows, marg_rows = [], []
    for key, col, a, b in AXES:
        cal, test = axis_split(sub, col, a, b)
        print(f"\n{key}: calibration {a} n={len(cal):,}, test {b} "
              f"n={len(test):,}")
        variants = [("base", cal, test)]
        for how in ("unan", "v10", "unan_v10"):
            variants.append((f"test_{how}", cal, restrict(test, how)))
        for how in ("unan", "v10", "unan_v10"):
            variants.append((f"both_{how}", restrict(cal, how),
                             restrict(test, how)))
        # In-source reference: a random half of the SOURCE calibrates, the
        # other half (restricted the same way) tests. No shift, so any rise
        # above 0.90 is what the restriction does on its own.
        sh = cal.sample(frac=1.0, random_state=args.seed)
        cut = len(sh) // 2
        ca, cb = sh.iloc[:cut], sh.iloc[cut:]
        variants.append(("ref_insource_base", ca, cb))
        for how in ("unan", "v10", "unan_v10"):
            variants.append((f"ref_insource_test_{how}", ca, restrict(cb, how)))
        # No-shift reference for the BOTH restriction (E7 verification): the
        # source restricted the same way, split into random halves (same
        # seed), one half calibrating the other.
        for how in ("unan", "v10", "unan_v10"):
            shr = restrict(cal, how).sample(frac=1.0, random_state=args.seed)
            cr = len(shr) // 2
            variants.append((f"ref_insource_both_{how}", shr.iloc[:cr],
                             shr.iloc[cr:]))
        if col == "ifo":
            variants.append(("supp_both_O1O2", restrict(cal, "O1O2"),
                             restrict(test, "O1O2")))
        for name, c, t in variants:
            print(f"  {name:<26} n_cal {len(c):>7,}  n_test {len(t):>7,}")
            r_, m_ = evaluate(c, t, key, name, args, key)
            all_rows += r_
            marg_rows.append(m_)

    tab = pd.DataFrame(all_rows)
    tab.to_csv(out_csv(args, "noise_sensitivity"), index=False)
    mt = pd.DataFrame(marg_rows)
    mt.to_csv(out_csv(args, "noise_marginals"), index=False)
    h = tab[tab.headline]
    print("\nheadline classes (coverage [95% CI], n_cal / n_test; coverage "
          "of a class with a finite threshold, identical under I/R/S):")
    for (axis, cls), g in h.groupby(["axis", "class"], sort=False):
        print(f"\n  {axis}  {cls}  ({role(axis, cls)})")
        for _, r in g.iterrows():
            ci = ("" if np.isnan(r.ci_lo) else
                  f"[{r.ci_lo:.3f}, {r.ci_hi:.3f}]")
            cov = ("  no finite threshold (I: 1, R: 0)"
                   if np.isnan(r.coverage) else f"{r.coverage:.3f}")
            print(f"    {r.variant:<26}{cov:>10} {ci:<16} "
                  f"{r.n_cal:>6,} / {r.n_test:>6,}")
    print("\nmarginal coverage per variant: (I) primary, (R) refusal = miss, "
          "(S) served-only for reference; set size = certified + uncertified:")
    print(mt[["axis", "variant", "n_cal_total", "n_test_total", "marginal_I",
              "marginal_R", "marginal_S_reference_only",
              "frac_test_true_class_no_finite_threshold",
              "set_size_certified_mean", "set_size_uncertified",
              "classes_no_finite_threshold_present"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    plot_noise(h, args)
    noise_strata(sub, args)
    return tab


VOTE_STRATA = [(5, 9, "5-9"), (10, 19, "10-19"), (20, 10**9, ">=20")]


def stratum(d):
    vb = pd.Series("", index=d.index)
    for lo, hi, name in VOTE_STRATA:
        vb[(d.vol_votes >= lo) & (d.vol_votes <= hi)] = name
    if (vb == "").any():
        sys.exit("vote count outside the strata. Stopping.")
    return vb + np.where(d.vol_frac == 1.0, "|unanimous", "|split")


def noise_strata(sub, args):
    """
    Headline-class coverage under the SOURCE quantile, within label-quality
    strata (vote count x unanimity), on both sides of each axis. The source
    side is in-sample (it is the calibration set, ~0.90 by construction); what
    matters is whether the target falls short WITHIN strata. `standardised`
    re-weights the target strata to the source's stratum mix (direct
    standardisation): the target coverage the axis would show if the target
    labels had the source's label-quality composition.
    """
    idx = {c: i for i, c in enumerate(CLASSES_22)}
    rows, std_rows = [], []
    for key, col, a, b in AXES:
        cal, test = axis_split(sub, col, a, b)
        q, _ = mondrian_quantiles(cal[CLASSES_22].to_numpy(float),
                                  cal.truth.map(idx).to_numpy(int),
                                  len(CLASSES_22), args.alpha)
        for cls in HEADLINE[key]:
            k = idx[cls]
            per = {}
            for side, dom, d in (("source", a, cal), ("target", b, test)):
                d = d[d.truth == cls]
                st = stratum(d)
                hit = (1.0 - d[cls].to_numpy(float)) <= q[k]
                g = pd.DataFrame({"st": st.to_numpy(), "hit": hit,
                                  "score": d[cls].to_numpy(float),
                                  "arg_eq": (d.argmax22 == cls).to_numpy(),
                                  "o3": d.run.isin(["O3a", "O3b"]).to_numpy(),
                                  "cm": d.conf_matches_max22.to_numpy(bool),
                                  "conf": d.ml_confidence.to_numpy(float)}
                                 ).groupby("st")
                t = pd.DataFrame({"n": g.size(), "coverage": g.hit.mean(),
                                  "median_score": g.score.median(),
                                  "median_ml_confidence": g.conf.median(),
                                  "frac_argmax22_eq_label": g.arg_eq.mean(),
                                  "frac_conf_matches_max22": g.cm.mean(),
                                  "frac_O3": g.o3.mean()})
                t["share"] = t.n / t.n.sum()
                per[side] = t
                for st_name, r in t.iterrows():
                    rows.append({"axis": key, "class": cls, "side": side,
                                 "domain": dom, "stratum": st_name,
                                 "source_quantile": q[k], **r.to_dict()})
            s, t = per["source"], per["target"]
            common = s.index.intersection(t.index)
            w = s.loc[common, "share"] / s.loc[common, "share"].sum()
            std = float((w * t.loc[common, "coverage"]).sum())
            raw = float((t.share * t.coverage).sum())
            # Bootstrap (E7 verification V7): resample the class's calibration
            # scores (n_k fixed, quantile recomputed) and the class's target
            # points, recompute the standardised coverage with the source
            # stratum weights held at their point values.
            ci = (np.nan, np.nan)
            if args.bootstrap:
                dc, dt = cal[cal.truth == cls], test[test.truth == cls]
                s_nc = np.sort(1.0 - dc[cls].to_numpy(float))
                t_nc = 1.0 - dt[cls].to_numpy(float)
                t_st = stratum(dt).to_numpy()
                n_s, n_t = len(s_nc), len(t_nc)
                jq = int(np.ceil((n_s + 1) * (1 - args.alpha)))
                if jq <= n_s:
                    rng = rng_for(args.seed, f"{key}|{cls}|standardised")
                    bs = np.full(args.bootstrap, np.nan)
                    for b_ in range(args.bootstrap):
                        qb = np.partition(s_nc[rng.integers(0, n_s, n_s)],
                                          jq - 1)[jq - 1]
                        kk = rng.integers(0, n_t, n_t)
                        cv = (pd.Series(t_nc[kk] <= qb).groupby(t_st[kk])
                              .mean().reindex(common))
                        bs[b_] = float((w * cv).sum()) if cv.notna().all() \
                            else np.nan
                    ci = tuple(np.nanpercentile(bs, [2.5, 97.5]))
            std_rows.append({"axis": key, "class": cls, "role": role(key, cls),
                             "target_coverage_raw": raw,
                             "target_coverage_standardised_to_source_mix": std,
                             "standardised_ci_lo": ci[0],
                             "standardised_ci_hi": ci[1],
                             "source_share_missing_in_target":
                                 float(1 - s.loc[common, "share"].sum()),
                             "n_strata_target_below_source": int(
                                 (t.loc[common, "coverage"]
                                  < s.loc[common, "coverage"]).sum()),
                             "n_strata": len(common)})
    st = pd.DataFrame(rows)
    st.to_csv(out_csv(args, "noise_strata"), index=False)
    sd = pd.DataFrame(std_rows)
    sd.to_csv(out_csv(args, "noise_standardised"), index=False)
    print("\nheadline-class coverage under the source quantile, by "
          "label-quality stratum:")
    print(st.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\ntarget coverage directly standardised to the source's "
          "label-quality mix:")
    print(sd.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # In O3 the deposited score columns can disagree with ml_confidence.
    # Split coverage by that flag.
    crow = []
    for key, col, a, b in AXES:
        cal, test = axis_split(sub, col, a, b)
        q, _ = mondrian_quantiles(cal[CLASSES_22].to_numpy(float),
                                  cal.truth.map(idx).to_numpy(int),
                                  len(CLASSES_22), args.alpha)
        for cls in HEADLINE[key]:
            for side, dom, d in (("source", a, cal), ("target", b, test)):
                d = d[d.truth == cls]
                hit = (1.0 - d[cls].to_numpy(float)) <= q[idx[cls]]
                for flag in (True, False):
                    m = d.conf_matches_max22.to_numpy(bool) == flag
                    crow.append({"axis": key, "class": cls, "side": side,
                                 "domain": dom, "conf_matches_max22": flag,
                                 "n": int(m.sum()),
                                 "coverage": float(hit[m].mean()) if m.any()
                                 else np.nan})
    ct = pd.DataFrame(crow)
    ct.to_csv(out_csv(args, "noise_by_score_consistency"), index=False)

    # Are the misses glitches whose volunteer label the classifier disputes?
    # (Diagnostic only: the classifier is the model under test, so it cannot
    # adjudicate labels.)
    mrow = []
    for key, col, a, b in AXES:
        cal, test = axis_split(sub, col, a, b)
        q, _ = mondrian_quantiles(cal[CLASSES_22].to_numpy(float),
                                  cal.truth.map(idx).to_numpy(int),
                                  len(CLASSES_22), args.alpha)
        for cls in HEADLINE[key]:
            for side, dom, d in (("source", a, cal), ("target", b, test)):
                d = d[d.truth == cls]
                miss = (1.0 - d[cls].to_numpy(float)) > q[idx[cls]]
                agree_arg = (d.argmax22 == cls).to_numpy()
                agree_ml = (d.ml_label == cls).to_numpy()
                mrow.append({
                    "axis": key, "class": cls, "side": side, "domain": dom,
                    "n": len(d), "n_miss": int(miss.sum()),
                    "miss_rate": float(miss.mean()),
                    "frac_label_eq_argmax22": float(agree_arg.mean()),
                    "frac_label_eq_ml_label": float(agree_ml.mean()),
                    "frac_misses_with_argmax22_eq_label":
                        float(agree_arg[miss].mean()) if miss.any() else np.nan,
                    "miss_rate_where_argmax22_eq_label":
                        float(miss[agree_arg].mean()) if agree_arg.any() else np.nan,
                    "miss_rate_where_argmax22_ne_label":
                        float(miss[~agree_arg].mean()) if (~agree_arg).any()
                        else np.nan,
                    "disputed_top_argmax22": "; ".join(
                        f"{c_} {v_:.2f}" for c_, v_ in
                        d.argmax22[~agree_arg].value_counts(normalize=True)
                         .head(3).items()),
                    # E7 verification V3: what the classifier calls the
                    # MISSES (all of them, not only the disputed glitches)
                    "misses_top_argmax22": "; ".join(
                        f"{c_} {v_:.3f}" for c_, v_ in
                        d.argmax22[miss].value_counts(normalize=True)
                         .head(4).items()),
                    "frac_misses_argmax22_top_other_class": (
                        float(d.argmax22[miss & ~agree_arg]
                              .value_counts(normalize=True).iloc[0]
                              * (miss & ~agree_arg).sum() / miss.sum())
                        if (miss & ~agree_arg).any() else np.nan),
                    "misses_top_other_class": (
                        d.argmax22[miss & ~agree_arg].value_counts().index[0]
                        if (miss & ~agree_arg).any() else "")})
    # Headline-class coverage under the source quantile, by observing run
    # (source rows in-sample).
    rrow = []
    for key, col, a, b in AXES:
        cal, test = axis_split(sub, col, a, b)
        q, _ = mondrian_quantiles(cal[CLASSES_22].to_numpy(float),
                                  cal.truth.map(idx).to_numpy(int),
                                  len(CLASSES_22), args.alpha)
        for cls in HEADLINE[key]:
            for side, dom, d in (("source_in_sample", a, cal), ("target", b, test)):
                d = d[d.truth == cls]
                hit = (1.0 - d[cls].to_numpy(float)) <= q[idx[cls]]
                for run_, m in d.groupby("run").groups.items():
                    mm = d.index.get_indexer(m)
                    rrow.append({"axis": key, "class": cls, "side": side,
                                 "domain": dom, "run": run_, "n": len(mm),
                                 "coverage": float(hit[mm].mean())})
    rt = pd.DataFrame(rrow)
    rt.to_csv(out_csv(args, "noise_by_run"), index=False)
    print("\nheadline-class coverage (source quantile) by observing run:")
    print(rt.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    mt = pd.DataFrame(mrow)
    mt.to_csv(out_csv(args, "noise_misses_vs_classifier"), index=False)
    print("\nheadline-class misses (source quantile) vs whether the classifier "
          "argmax agrees with the volunteer label:")
    print(mt.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nheadline-class coverage (source quantile) split by whether the "
          "deposited scores are consistent with ml_confidence:")
    print(ct.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


def plot_noise(h, args):
    order = ["base", "test_unan", "test_v10", "test_unan_v10", "both_unan",
             "both_v10", "both_unan_v10", "ref_insource_test_unan",
             "ref_insource_test_v10", "ref_insource_both_unan",
             "ref_insource_both_v10"]
    nice = {"base": "all agreement labels",
            "test_unan": "test unanimous",
            "test_v10": "test >=10 votes",
            "test_unan_v10": "test unanimous & >=10",
            "both_unan": "both unanimous",
            "both_v10": "both >=10 votes",
            "both_unan_v10": "both unanimous & >=10",
            "ref_insource_test_unan": "no shift: test unanimous",
            "ref_insource_test_v10": "no shift: test >=10",
            "ref_insource_both_unan": "no shift: both unanimous",
            "ref_insource_both_v10": "no shift: both >=10"}
    panels = list(h.groupby(["axis", "class"], sort=False))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 3.9),
                             sharey=True)
    y = np.arange(len(order))[::-1]
    for ax, ((axis, cls), g) in zip(axes, panels):
        g = g.set_index("variant").reindex(order)
        ref = np.array([v.startswith("ref") for v in order])
        both = np.array([v.startswith("both") for v in order])
        col = np.where(ref, C_REF, np.where(both, C_TGT, C_SRC))
        ok = g.coverage.notna().to_numpy()
        ax.hlines(y[ok], g.ci_lo[ok], g.ci_hi[ok], color=col[ok], lw=2)
        ax.scatter(g.coverage[ok], y[ok], c=col[ok], s=40, zorder=3,
                   edgecolors="white", linewidths=1.5)
        ax.axvline(1 - args.alpha, color="#52514e", ls="--", lw=1)
        short = axis.replace("detector_", "").replace("temporal_", "") \
                    .replace("_to_", "->").upper()
        tag = " (worst)" if WORST.get(axis) == cls else ""
        ax.set_title(f"{cls}{tag}\n{short}", fontsize=9)
        ax.set_xlabel("coverage", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.grid(axis="x", alpha=0.3)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([nice[v] for v in order], fontsize=8)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, marker="o", lw=2, label=t) for c, t in
               ((C_SRC, "calibration = all source labels"),
                (C_TGT, "calibration restricted the same way"),
                (C_REF, "no shift: source half -> source half"))]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               fontsize=8)
    fig.suptitle("Per-class coverage under label-quality restrictions "
                 "(95% calibration+test bootstrap; dashed = nominal)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out_fig(args, "noise_sensitivity", ext), dpi=170)
    print(f"wrote {out_fig(args, 'noise_sensitivity', 'png')} (+ .pdf)")
    plt.close(fig)


# -------------------------------------------------------------------- drift

def part_drift(df_all, sub, votes, args):
    print(f"\n{'=' * 80}\nPART 4 -- volunteer drift: when, where and by whom "
          f"source and target labels were produced\n{'=' * 80}")
    pos = pd.Index(df_all.gravityspy_id).get_indexer(sub.gravityspy_id)
    if (pos < 0).any():
        sys.exit("agreement-subset rows missing from the full table. Stopping.")
    sub = sub.assign(_row=pos)
    j = votes[votes.row >= 0]
    jr = j.row.to_numpy()
    jt = j.t.to_numpy()
    ju = j.user.to_numpy()
    jw = j.wf.to_numpy()
    n_users = int(votes.user.max()) + 1
    years = np.arange(2016, 2025)
    # Menu eras, from the votes themselves: A ends with the first 1080Lines
    # vote (1080Lines and 1400Ripples join tiers 4 and 6); B ends with the
    # first vote in workflow 7765 (tiers 4 and 6 retired, 27-class tiers 7-8
    # open).
    t_ab = int(votes.loc[votes.cls == "1080Lines", "t"].min())
    t_bc = int(votes.loc[votes.wf == 7765, "t"].min())
    print(f"menu era boundaries: A|B {ts_to_date(t_ab)}   B|C {ts_to_date(t_bc)}")

    def era_shares(tt):
        return {"A": float((tt < t_ab).mean()),
                "B": float(((tt >= t_ab) & (tt < t_bc)).mean()),
                "C": float((tt >= t_bc).mean())}

    # per-glitch median vote time (for the coverage-by-era table)
    med_t = (pd.Series(jt.astype(float)).groupby(jr).median()
               .reindex(np.arange(len(df_all))).to_numpy())
    if np.isnan(med_t[sub._row.to_numpy()]).any():
        sys.exit("agreement-subset glitch with no joined vote. Stopping.")

    def vote_mask(rows):
        m = np.zeros(len(df_all), dtype=bool)
        m[rows] = True
        return m[jr]

    drows, yrows = [], []
    for key, col, a, b in AXES:
        cal, test = axis_split(sub, col, a, b)
        groups = [("all", cal, test)] + [
            (c, cal[cal.truth == c], test[test.truth == c])
            for c in HEADLINE[key]]
        for cls, s, t in groups:
            ms, mt = vote_mask(s._row.to_numpy()), vote_mask(t._row.to_numpy())
            us = np.zeros(n_users, bool); us[ju[ms]] = True
            ut = np.zeros(n_users, bool); ut[ju[mt]] = True
            for side, m, other, rows in (("source", ms, ut, s), ("target", mt, us, t)):
                tt = jt[m]
                q = np.percentile(tt, [10, 25, 50, 75, 90])
                yr = ts_to_date(tt).year
                drows.append({
                    "axis": key, "class": cls, "side": side,
                    "domain": a if side == "source" else b,
                    "n_glitches": len(rows), "n_vote_rows": int(m.sum()),
                    **{f"vote_date_p{p}": ts_to_date(int(v)).strftime("%Y-%m-%d")
                       for p, v in zip((10, 25, 50, 75, 90), q)},
                    "median_glitch_median_vote_date": ts_to_date(
                        int(np.nanmedian(med_t[rows._row.to_numpy()])))
                        .strftime("%Y-%m-%d"),
                    **{f"frac_votes_era_{k}": v_ for k, v_ in era_shares(tt).items()},
                    **{f"frac_glitches_median_vote_era_{k}": v_ for k, v_ in
                       era_shares(med_t[rows._row.to_numpy()]).items()},
                    "frac_votes_beginner_tiers": float(np.isin(jw[m], BEGINNER).mean()),
                    "frac_votes_27class_tiers": float(np.isin(jw[m], (7766, 7767)).mean()),
                    "n_distinct_users": int(np.unique(ju[m]).size),
                    "frac_vote_rows_by_users_also_on_other_side":
                        float(other[ju[m]].mean()),
                })
                cnt = pd.Series(yr).value_counts().reindex(years, fill_value=0)
                for y_, c_ in cnt.items():
                    yrows.append({"axis": key, "class": cls, "side": side,
                                  "year": int(y_), "n_vote_rows": int(c_),
                                  "share": c_ / max(len(tt), 1)})
    dt = pd.DataFrame(drows)
    dt.to_csv(out_csv(args, "drift_by_axis"), index=False)
    yt = pd.DataFrame(yrows)
    yt.to_csv(out_csv(args, "drift_vote_years"), index=False)
    print("\nvote timing / tiers / volunteer overlap, source vs target:")
    print(dt.drop(columns=["vote_date_p25", "vote_date_p75"]
                  + [c for c in dt.columns if c.startswith("frac_glitches")])
            .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nshare of glitches whose median vote falls in each menu era:")
    print(dt[["axis", "class", "side", "domain"]
             + [c for c in dt.columns if c.startswith("frac_glitches")]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    piv = yt[yt["class"] == "all"].pivot_table(index=["axis", "side"],
                                               columns="year", values="share")
    print("\nshare of vote rows by calendar year (all classes):")
    print(piv.to_string(float_format=lambda x: f"{x:.3f}"))

    # ---- headline-class coverage in the target, by labelling year
    crows = []
    for key, col, a, b in AXES:
        cal, test = axis_split(sub, col, a, b)
        idx = {c: i for i, c in enumerate(CLASSES_22)}
        q, _ = mondrian_quantiles(cal[CLASSES_22].to_numpy(float),
                                  cal.truth.map(idx).to_numpy(int),
                                  len(CLASSES_22), args.alpha)
        for cls in HEADLINE[key]:
            k = idx[cls]
            # source rows are IN-SAMPLE (the calibration set itself): a
            # same-year reference, not an independent coverage estimate
            for side, dd in (("target", test), ("source_in_sample", cal)):
                t = dd[dd.truth == cls]
                yr = ts_to_date(med_t[t._row.to_numpy()].astype("int64")).year
                hit = (1.0 - t[cls].to_numpy(float)) <= q[k]
                for y_ in sorted(np.unique(yr)):
                    m = yr == y_
                    crows.append({"axis": key, "class": cls, "side": side,
                                  "label_year_median_vote": int(y_),
                                  "n": int(m.sum()),
                                  "coverage": float(hit[m].mean()),
                                  "runs": ";".join(sorted(t.run[m].unique())),
                                  "quantile": q[k]})
    ct = pd.DataFrame(crows)
    ct.to_csv(out_csv(args, "drift_coverage_by_label_year"), index=False)
    print("\nheadline-class coverage by year of the glitch's median vote "
          "(source quantile; source rows in-sample):")
    piv = ct.pivot_table(index=["axis", "class", "label_year_median_vote"],
                         columns="side", values=["n", "coverage"])
    print(piv.to_string(float_format=lambda x: f"{x:.3f}"))

    # Same-year comparison and direct standardisation of the target to the
    # source's labelling-year mix (years present on both sides).
    yrows = []
    for (axis, cls), g in ct.groupby(["axis", "class"], sort=False):
        w = g.pivot(index="label_year_median_vote", columns="side",
                    values=["n", "coverage"])
        both = w.dropna()
        big = both[(both[("n", "target")] >= 100)
                   & (both[("n", "source_in_sample")] >= 100)]
        ws = both[("n", "source_in_sample")] / both[("n", "source_in_sample")].sum()
        yrows.append({
            "axis": axis, "class": cls, "role": role(axis, cls),
            "years_with_n_ge_100_both_sides": len(big),
            "years_target_below_source_in_sample": int(
                (big[("coverage", "target")]
                 < big[("coverage", "source_in_sample")]).sum()),
            # E7 verification V1: "below same-year source" is not "below
            # nominal"; say in which years the target itself reaches 0.90.
            "years_target_at_or_above_nominal": int(
                (big[("coverage", "target")] >= 1 - args.alpha).sum()),
            "years_target_at_or_above_nominal_list": ";".join(
                f"{int(y_)}:{c_:.3f}" for y_, c_ in
                big[("coverage", "target")].items() if c_ >= 1 - args.alpha),
            "max_target_minus_source_in_those_years": float(
                (big[("coverage", "target")]
                 - big[("coverage", "source_in_sample")]).max())
                if len(big) else np.nan,
            "target_coverage_standardised_to_source_year_mix": float(
                (ws * both[("coverage", "target")]).sum()),
            "target_share_in_years_absent_from_source": float(
                1 - both[("n", "target")].sum()
                / w[("n", "target")].sum())})
    ys = pd.DataFrame(yrows)
    ys.to_csv(out_csv(args, "drift_label_year_standardised"), index=False)
    print("\nsame-labelling-year comparison and year-standardised target "
          "coverage:")
    print(ys.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # ---- the same by MENU ERA of the glitch's median vote (A: before the
    # 2017-02-20 menu change, B: until tiers 4/6 retired, C: after). The era,
    # not the calendar year, is what changes the label menu. Source rows are
    # in-sample. `standardised` re-weights the target eras to the source's
    # era mix over the eras present on both sides.
    erows = []
    for key, col, a, b in AXES:
        cal, test = axis_split(sub, col, a, b)
        idx = {c: i for i, c in enumerate(CLASSES_22)}
        q, _ = mondrian_quantiles(cal[CLASSES_22].to_numpy(float),
                                  cal.truth.map(idx).to_numpy(int),
                                  len(CLASSES_22), args.alpha)
        for cls in HEADLINE[key]:
            per = {}
            for side, dd in (("target", test), ("source_in_sample", cal)):
                t = dd[dd.truth == cls]
                mt_ = med_t[t._row.to_numpy()]
                era = np.where(mt_ < t_ab, "A", np.where(mt_ < t_bc, "B", "C"))
                hit = (1.0 - t[cls].to_numpy(float)) <= q[idx[cls]]
                per[side] = {}
                for e in ("A", "B", "C"):
                    m = era == e
                    per[side][e] = (int(m.sum()),
                                    float(hit[m].mean()) if m.any() else np.nan)
                    erows.append({"axis": key, "class": cls,
                                  "role": role(key, cls), "side": side,
                                  "menu_era_median_vote": e,
                                  "n": int(m.sum()),
                                  "share_of_side": float(m.mean()),
                                  "coverage": per[side][e][1],
                                  "quantile": q[idx[cls]]})
            common = [e for e in "ABC" if per["target"][e][0]
                      and per["source_in_sample"][e][0]]
            ws = np.array([per["source_in_sample"][e][0] for e in common], float)
            ws = ws / ws.sum() if len(common) else ws
            std = float((ws * np.array([per["target"][e][1]
                                        for e in common])).sum()) \
                if len(common) else np.nan
            erows.append({"axis": key, "class": cls, "role": role(key, cls),
                          "side": "target_standardised_to_source_era_mix",
                          "menu_era_median_vote": "+".join(common),
                          "n": int(sum(per["target"][e][0] for e in common)),
                          "share_of_side": np.nan, "coverage": std,
                          "quantile": q[idx[cls]]})
    et = pd.DataFrame(erows)
    et.to_csv(out_csv(args, "drift_coverage_by_menu_era"), index=False)
    print("\nheadline-class coverage by menu era of the glitch's median vote "
          "(source quantile; source rows in-sample):")
    print(et.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    overlap_baselines(sub, jr, ju, n_users, len(df_all), args)
    plot_drift(sub, j, df_all, args)
    return dt


def vote_overlap(src_rows, tgt_rows, jr, ju, n_users, n_rows):
    """
    (share of TARGET vote rows cast by volunteers who voted on >= 1 source
    glitch, share of SOURCE vote rows cast by volunteers who voted on >= 1
    target glitch). Rows index the full table; jr/ju are the joined votes.
    """
    ms = np.zeros(n_rows, bool); ms[src_rows] = True
    mt = np.zeros(n_rows, bool); mt[tgt_rows] = True
    vs, vt = ms[jr], mt[jr]
    us = np.zeros(n_users, bool); us[ju[vs]] = True
    ut = np.zeros(n_users, bool); ut[ju[vt]] = True
    return float(us[ju[vt]].mean()), float(ut[ju[vs]].mean())


def overlap_baselines(sub, jr, ju, n_users, n_rows, args, n_seeds=5):
    """
    Volunteer overlap against random-split baselines (E7 verification V8).
    The overlap statistic grows with the size of the other group, so each
    baseline keeps the group sizes:
      pooled     pool the class's source and target glitches and split them
                 at random into groups of the observed sizes (no difference
                 in who labelled source and target, by construction);
      in_source  draw a pseudo-target of the target's size from the source
                 glitches, the rest of the source is the pseudo-source (the
                 verifier's baseline; only when n_source > n_target).
    Seeds 0..n_seeds-1 offset by --seed; mean, min and max reported.
    """
    rows = []
    for key, col, a, b in AXES:
        cal, test = axis_split(sub, col, a, b)
        groups = [("all", cal, test)] + [
            (c, cal[cal.truth == c], test[test.truth == c])
            for c in HEADLINE[key]]
        for cls, s, t in groups:
            sr, tr = s._row.to_numpy(), t._row.to_numpy()
            obs = vote_overlap(sr, tr, jr, ju, n_users, n_rows)
            row = {"axis": key, "class": cls,
                   "role": "" if cls == "all" else role(key, cls),
                   "source": a, "target": b,
                   "n_source_glitches": len(sr), "n_target_glitches": len(tr),
                   "obs_target_rows_by_source_volunteers": obs[0],
                   "obs_source_rows_by_target_volunteers": obs[1]}
            for base in ("pooled", "in_source"):
                vals = []
                for s_ in range(n_seeds):
                    rng = np.random.default_rng(args.seed + s_)
                    if base == "pooled":
                        p = rng.permutation(np.concatenate([sr, tr]))
                        ps, pt = p[:len(sr)], p[len(sr):]
                    else:
                        if len(sr) <= len(tr):
                            break
                        p = rng.permutation(sr)
                        pt, ps = p[:len(tr)], p[len(tr):]
                    vals.append(vote_overlap(ps, pt, jr, ju, n_users, n_rows))
                v = np.array(vals) if vals else np.full((1, 2), np.nan)
                for i_, nm in enumerate(("target_rows_by_source_volunteers",
                                         "source_rows_by_target_volunteers")):
                    row[f"{base}_{nm}_mean"] = float(v[:, i_].mean())
                    row[f"{base}_{nm}_min"] = float(v[:, i_].min())
                    row[f"{base}_{nm}_max"] = float(v[:, i_].max())
                row[f"{base}_n_seeds"] = len(vals)
            rows.append(row)
    ot = pd.DataFrame(rows)
    ot.to_csv(out_csv(args, "drift_overlap_baseline"), index=False)
    print("\nvolunteer overlap vs size-matched random-split baselines "
          f"({n_seeds} seeds):")
    show = ["axis", "class", "n_source_glitches", "n_target_glitches",
            "obs_target_rows_by_source_volunteers",
            "pooled_target_rows_by_source_volunteers_mean",
            "in_source_target_rows_by_source_volunteers_mean",
            "obs_source_rows_by_target_volunteers",
            "pooled_source_rows_by_target_volunteers_mean",
            "in_source_source_rows_by_target_volunteers_mean"]
    print(ot[show].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return ot


def plot_drift(sub, j, df_all, args):
    jr, jt = j.row.to_numpy(), j.t.to_numpy()
    pos = sub._row.to_numpy()
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.2), sharex=True)
    edges = pd.date_range("2016-01-01", "2024-09-01", freq="MS")
    e_sec = (edges - pd.Timestamp(0)).total_seconds().to_numpy()
    for ax, (key, col, a, b) in zip(axes.ravel(), AXES):
        for dom, c in ((a, C_SRC), (b, C_TGT)):
            rows = pos[(sub[col] == dom).to_numpy()]
            m = np.zeros(len(df_all), bool); m[rows] = True
            tt = jt[m[jr]]
            h, _ = np.histogram(tt, bins=e_sec)
            ax.step(edges[:-1], h / h.sum(), where="post", color=c, lw=1.6,
                    label=f"{dom} ({'source' if dom == a else 'target'})")
        short = key.replace("detector_", "").replace("temporal_", "") \
                   .replace("_to_", " -> ").upper()
        ax.set_title(short, fontsize=9)
        ax.legend(frameon=False, fontsize=8)
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", alpha=0.3)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("share of vote rows / month", fontsize=8)
    fig.suptitle("When the agreement-subset labels were cast (vote "
                 "timestamps, Zenodo 13904422)", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_fig(args, "vote_dates", ext), dpi=170)
    print(f"wrote {out_fig(args, 'vote_dates', 'png')} (+ .pdf)")
    plt.close(fig)


# --------------------------------------------------------------------- main

def set_headline(sub, args):
    """
    Each axis's worst class, determined from the data: the lowest-coverage
    class with >= WORST_MIN_CAL calibration and >= WORST_MIN_TEST test points,
    WORST_EXCLUDE excluded. HEADLINE = ALWAYS + worst.
    """
    rows = []
    for key, col, a, b in AXES:
        cal, test = axis_split(sub, col, a, b)
        res = run_split(cal, test, args.alpha)
        cond, n_cal, n_test = (res["conditional"], res["n_cal_per_class"],
                               res["support"])
        w = worst_class(cond, n_cal, n_test, WORST_MIN_CAL, WORST_MIN_TEST,
                        WORST_EXCLUDE)
        if w is None:
            sys.exit(f"{key}: no class eligible for the worst-class headline. "
                     "Stopping.")
        k, n_elig = w
        WORST[key] = CLASSES_22[k]
        HEADLINE[key] = list(ALWAYS[key]) + (
            [CLASSES_22[k]] if CLASSES_22[k] not in ALWAYS[key] else [])
        ok = (~np.isnan(cond) & (n_cal >= WORST_MIN_CAL)
              & (n_test >= WORST_MIN_TEST)
              & ~np.isin(np.array(CLASSES_22), WORST_EXCLUDE))
        rank = np.argsort(np.where(ok, cond, np.inf))
        print(f"{key}: worst class {CLASSES_22[k]} {cond[k]:.4f} "
              f"(n_cal {n_cal[k]:,}, n_test {n_test[k]:,}; {n_elig} eligible). "
              "Next: " + ", ".join(f"{CLASSES_22[i]} {cond[i]:.3f}"
                                   for i in rank[1:3] if ok[i]))
        for c in HEADLINE[key]:
            i = CLASSES_22.index(c)
            if np.isnan(res["quantiles"][i]):
                sys.exit(f"{key}: headline class {c} has no finite threshold "
                         "on the unrestricted split. Stopping.")
            rows.append({"axis": key, "class": c, "role": role(key, c),
                         "coverage_base": cond[i], "n_cal": int(n_cal[i]),
                         "n_test": int(n_test[i]),
                         "threshold_score_f_ge": 1 - res["quantiles"][i],
                         "worst_rule": f"min coverage, n_cal>={WORST_MIN_CAL},"
                                       f" n_test>={WORST_MIN_TEST}, excl "
                                       + ";".join(WORST_EXCLUDE),
                         "n_eligible_classes": n_elig})
    hd = pd.DataFrame(rows)
    hd.to_csv(out_csv(args, "headline_classes"), index=False)
    print(hd.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return hd


def main():
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/analysis.pkl")
    ap.add_argument("--ds-labels", default="data/ds_labels.pkl")
    ap.add_argument("--votes", default="data/volunteer/classifications.csv.bz2")
    ap.add_argument("--votes-cache", default="",
                    help="optional path for a compact pickle of the six vote "
                         "columns; created on first use, read thereafter")
    ap.add_argument("--parts", default="timeline,routing,noise,drift")
    ap.add_argument("--min-votes", type=int, default=5)
    ap.add_argument("--min-frac", type=float, default=0.8)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--bootstrap", type=int, default=500,
                    help="calibration+test bootstrap replicates (cp_shift "
                         "--bootstrap-mode both); 0 disables")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results", default="results")
    ap.add_argument("--figs", default="figs_rev")
    ap.add_argument("--prefix", default="E7",
                    help="output names: results/rev_<prefix>_*.csv, "
                         "<figs>/<prefix>_*.png/.pdf")
    ap.add_argument("--expect-rows", type=int, default=None,
                    help="expected agreement-subset size; default: known "
                         "value for --data at --min-votes 5 --min-frac 0.8")
    ap.add_argument("--overwrite", action="store_true",
                    help="allow replacing existing outputs of this prefix")
    args = ap.parse_args()

    parts = [p.strip() for p in args.parts.split(",") if p.strip()]
    bad = set(parts) - {"timeline", "routing", "noise", "drift"}
    if bad:
        sys.exit(f"unknown --parts {sorted(bad)}")
    print(f"data = {args.data}   seed = {args.seed}   alpha = {args.alpha}   "
          f"min_votes = {args.min_votes}   min_frac = {args.min_frac}   "
          f"bootstrap = {args.bootstrap}   parts = {parts}   "
          f"prefix = {args.prefix}")
    os.makedirs(args.results, exist_ok=True)
    os.makedirs(args.figs, exist_ok=True)
    check_outputs(args, parts)

    df_all, sub = load_tables(args)
    print("\nheadline classes per axis (always-reported + worst):")
    set_headline(sub, args)

    votes = None
    if {"timeline", "routing", "drift"} & set(parts):
        votes = load_votes(args, df_all)
        menu = menu_table(votes, args)
    if "timeline" in parts:
        part_timeline(df_all, sub, votes, menu, args)
    if "routing" in parts:
        part_routing(df_all, sub, votes, args)
    if "noise" in parts:
        part_noise(sub, args)
    if "drift" in parts:
        part_drift(df_all, sub, votes, args)
    print("\ndone.")


if __name__ == "__main__":
    main()
