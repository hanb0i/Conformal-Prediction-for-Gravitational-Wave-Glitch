"""
Assemble the analysis table for the conformal-prediction shift experiment.

Sources
-------
data/ml/*.csv        Zenodo 5649212 (Glanzer et al. 2023). 22 ML confidence
                     scores, ml_label, ml_confidence, ifo. Run comes from the
                     filename. NO volunteer label in this release.
data/retired/*.hdf5  Zenodo 5911227 (Zevin et al. 2022). final_label /
                     final_score / Nclassifications keyed by gravityspy_id.
                     final_label fuses volunteer votes WITH the ML posterior,
                     so it is PARTLY CIRCULAR as a truth label.
data/volunteer/*.bz2 Zenodo 13904422 (Crowston 2024). 10.4M individual
                     volunteer classifications. Its `Subject_id` column holds
                     the 10-character gravityspy_id, so it joins directly.
                     A plurality vote over these is NON-CIRCULAR.

Output
------
data/analysis.pkl with, per glitch: 22 renormalized scores, ifo, run,
ml_label, final_label (circular), vol_label (non-circular), plus vote counts,
plus the physical trigger metadata (PHYS) and channel/event_time.

Every row that is dropped is counted and printed. Nothing is dropped silently.
"""

import glob
import os
import re
import sys

import numpy as np
import pandas as pd

CLASSES_22 = [
    "1080Lines", "1400Ripples", "Air_Compressor", "Blip", "Chirp",
    "Extremely_Loud", "Helix", "Koi_Fish", "Light_Modulation",
    "Low_Frequency_Burst", "Low_Frequency_Lines", "No_Glitch",
    "None_of_the_Above", "Paired_Doves", "Power_Line", "Repeating_Blips",
    "Scattered_Light", "Scratchy", "Tomte", "Violin_Mode",
    "Wandering_Line", "Whistle",
]

# Physical trigger metadata deposited alongside the ML scores. These are
# properties of the glitch itself (Omicron/Q-scan quantities), not of the
# classifier, so they are the natural covariates for a density-ratio estimate
# between detectors. Loaded but never cleaned here: NaN / non-positive values
# are counted into the audit and handled visibly in the modelling code.
PHYS = ["snr", "peak_frequency", "duration", "bandwidth", "central_freq",
        "q_value", "amplitude"]

# Carried through as metadata only. `channel` names the readout channel and
# begins with the interferometer prefix, so it trivially identifies the ifo;
# `event_time` is a GPS timestamp and trivially identifies the observing run.
# Neither may enter a domain classifier -- see weighted_cp.py.
META = ["channel", "event_time"]

# Volunteer-only classes that exist in the vote stream but have NO column in
# the 22-class score matrix, so no nonconformity score can be formed for them.
# These are the O3/O4-era proposed morphologies. See label_mapping.md.
VOL_ONLY_CLASSES = ["CROWN", "HIGHFREQUENCYBURST", "LOWFREQUENCYBLIP",
                    "PIZZICATO", "70HZLINE"]

audit = {}


def note(k, v):
    audit[k] = v
    print(f"  {k:44s} {v:>12,}" if isinstance(v, (int, np.integer))
          else f"  {k:44s} {v:>12}")


def load_ml(data_dir="data/ml"):
    frames, manifest = [], []
    for p in sorted(glob.glob(os.path.join(data_dir, "*.csv"))):
        base = os.path.basename(p)
        m = re.match(r"^(H1|L1)_(O1|O2|O3a|O3b)\.csv$", base)
        if not m:
            sys.exit(f"Unexpected filename {base}. Refusing to guess ifo/run.")
        need = (CLASSES_22 + ["ifo", "gravityspy_id", "ml_label",
                              "ml_confidence"] + PHYS + META)
        head = pd.read_csv(p, nrows=0)
        missing = [c for c in need if c not in head.columns]
        if missing:
            sys.exit(f"{base} missing columns {missing}. Stopping.")
        d = pd.read_csv(p, usecols=need, low_memory=False)
        d["run"] = m.group(2)
        bad = (d["ifo"].astype(str).str.upper() != m.group(1)).sum()
        if bad:
            sys.exit(f"{base}: {bad} rows whose ifo disagrees with filename.")
        frames.append(d)
        manifest.append({"file": base, "ifo": m.group(1), "run": m.group(2),
                         "rows": len(d)})
        print(f"  {base:12s} {len(d):>9,}")
    return pd.concat(frames, ignore_index=True), pd.DataFrame(manifest)


def main():
    os.makedirs("results", exist_ok=True)
    print("Loading ML release:")
    ml, manifest = load_ml()
    note("ml_rows_loaded", len(ml))

    dup = ml.gravityspy_id.duplicated(keep=False)
    note("ml_rows_with_duplicated_gravityspy_id", int(dup.sum()))
    if dup.any():
        print("    duplicated ids:",
              ml.loc[dup, "gravityspy_id"].unique().tolist()[:5])
        # Keep the first occurrence; the duplicate is reported above, not hidden.
        ml = ml[~ml.gravityspy_id.duplicated(keep="first")].copy()
    note("ml_rows_after_dedup", len(ml))

    # ---- score matrix hygiene
    nan = ml[CLASSES_22].isna().any(axis=1)
    note("dropped_nan_scores", int(nan.sum()))
    ml = ml[~nan].copy()

    S = ml[CLASSES_22].to_numpy(float)
    neg = (S < 0).any(axis=1)
    note("dropped_negative_scores", int(neg.sum()))
    ml, S = ml[~neg].copy(), S[~neg]

    rs = S.sum(axis=1)
    zero = rs <= 0
    note("dropped_zero_rowsum", int(zero.sum()))
    ml, S, rs = ml[~zero].copy(), S[~zero], rs[~zero]

    # ---- physical metadata audit. NOTHING is dropped for these columns: the
    # modelling code decides how to handle NaN / non-positive values, visibly.
    print("\nPhysical metadata audit (no rows dropped here):")
    for c in PHYS:
        v = pd.to_numeric(ml[c], errors="coerce")
        ml[c] = v
        note(f"phys_nan_{c}", int(v.isna().sum()))
        note(f"phys_nonpositive_{c}", int((v <= 0).sum()))
    note("phys_rows_with_any_nan", int(ml[PHYS].isna().any(axis=1).sum()))
    note("phys_rows_with_any_nonpositive",
         int((ml[PHYS] <= 0).any(axis=1).sum()))

    summ = []
    for ifo_v, g in ml.groupby("ifo"):
        for c in PHYS:
            v = g[c]
            summ.append({"ifo": ifo_v, "column": c, "n_rows": len(v),
                         "n_finite": int(v.notna().sum()),
                         "n_nan": int(v.isna().sum()),
                         "n_nonpositive": int((v <= 0).sum()),
                         "min": float(v.min()), "median": float(v.median()),
                         "max": float(v.max())})
    summ = pd.DataFrame(summ)
    summ.to_csv("results/physical_feature_summary.csv", index=False)
    print(summ.to_string(index=False))

    print("\n  distinct `channel` values by ifo:")
    print(ml.groupby("ifo")["channel"].agg(
        lambda s: sorted(s.dropna().unique().tolist())).to_string())

    note("rows_renormalized_tol_1e-6", int((np.abs(rs - 1) > 1e-6).sum()))
    note("rows_renormalized_tol_1e-3", int((np.abs(rs - 1) > 1e-3).sum()))
    note("max_abs_rowsum_deviation", float(np.abs(rs - 1).max()))
    ml[CLASSES_22] = S / rs[:, None]

    # ---- O3 taxonomy extension.
    # ml_label takes 24 values in O3 (adding Blip_Low_Frequency and
    # Fast_Scattering) but the release deposits only 22 score columns.
    # Separately, in O3 the deposited score columns and the ml_label /
    # ml_confidence fields are mutually inconsistent: ml_confidence matches
    # max(22 cols) for only ~1.4% of O3 rows versus 100% of O1/O2 rows, and the
    # implied scale factor ml_confidence / score[ml_label] -- which would be a
    # constant per row if the columns were a renormalized projection of a wider
    # posterior -- is exactly 1.0000 in O1/O2 but has median 1.397 and 95th
    # percentile 224.3 in O3a. No rescaling of a single posterior can produce
    # that, so the two fields plausibly come from different model versions or
    # processing passes. The release does not say, and it cannot be resolved
    # from the deposited files. ml_label is metadata here, never the truth
    # label, so these rows are kept and flagged via ml_label_in_22 rather than
    # dropped. See label_mapping.md.
    off = ~ml.ml_label.isin(CLASSES_22)
    note("ml_label_outside_22_taxonomy", int(off.sum()))
    print("    by value:", ml.loc[off, "ml_label"].value_counts().to_dict())
    ml["ml_label_in_22"] = ~off

    S = ml[CLASSES_22].to_numpy(float)
    ml["argmax22"] = np.array(CLASSES_22)[S.argmax(axis=1)]
    ml["conf_matches_max22"] = np.abs(ml.ml_confidence.to_numpy()
                                      - S.max(axis=1)) < 1e-6
    diag = ml.groupby("run").agg(
        rows=("run", "size"),
        ml_label_outside_22=("ml_label_in_22", lambda s: int((~s).sum())),
        frac_conf_matches_max22=("conf_matches_max22", "mean"),
        frac_argmax22_eq_ml_label=("ml_label", lambda s: float(
            (ml.loc[s.index, "argmax22"] == s).mean())),
    )
    print("\n  Posterior-consistency diagnostic by run:")
    print(diag.to_string())
    diag.to_csv("results/score_consistency_by_run.csv")

    # ---- final_label (combined volunteer + ML; PARTLY CIRCULAR)
    print("\nJoining final_label (Zenodo 5911227):")
    hp = glob.glob("data/retired/*.hdf5")
    if len(hp) != 1:
        sys.exit(f"Expected one retired HDF5, found {hp}")
    ret = pd.read_hdf(hp[0], "image_db")
    ret = ret[["gravityspy_id", "final_label", "final_score",
               "Nclassifications", "retired"]].copy()
    note("retired_rows", len(ret))
    rdup = ret.gravityspy_id.duplicated().sum()
    note("retired_duplicate_ids", int(rdup))
    ret = ret[~ret.gravityspy_id.duplicated(keep="first")]
    ml = ml.merge(ret, on="gravityspy_id", how="left")
    note("ml_rows_with_final_label", int(ml.final_label.notna().sum()))
    fo = ml.final_label.notna() & ~ml.final_label.isin(CLASSES_22)
    note("final_label_outside_taxonomy", int(fo.sum()))

    # ---- volunteer-only plurality label (NON-CIRCULAR)
    print("\nBuilding volunteer-only label (Zenodo 13904422):")
    vp = glob.glob("data/volunteer/*.csv.bz2")
    if len(vp) != 1:
        sys.exit(f"Expected one volunteer csv.bz2, found {vp}")
    vol = pd.read_csv(vp[0], usecols=["Subject_id", "Classification"],
                      low_memory=False)
    note("volunteer_classifications", len(vol))
    vol["Subject_id"] = vol.Subject_id.astype(str)

    # `Subject_id` holds the 10-character gravityspy_id. Anything else is
    # malformed and is dropped, but counted.
    okid = vol.Subject_id.str.len() == 10
    note("volunteer_rows_malformed_subject_id", int((~okid).sum()))
    vol = vol[okid]

    per_class_votes = vol.Classification.value_counts()

    counts = (vol.groupby(["Subject_id", "Classification"], sort=False)
                 .size().rename("n").reset_index())
    totals = counts.groupby("Subject_id")["n"].sum().rename("vol_votes")
    counts = counts.join(totals, on="Subject_id")
    # Deterministic plurality: sort by (n, class name) and take the last, so
    # ties break alphabetically-last rather than by row order.
    counts = counts.sort_values(["n", "Classification"])
    best = counts.groupby("Subject_id", sort=False).tail(1)
    best["vol_frac"] = best.n / best.vol_votes

    # Flag ties so they can be excluded downstream if desired.
    topn = counts.groupby("Subject_id")["n"].max().rename("topn")
    nties = (counts.join(topn, on="Subject_id")
                   .query("n == topn").groupby("Subject_id").size()
                   .rename("vol_ntop"))
    best = best.join(nties, on="Subject_id")

    vsub = best.rename(columns={"Subject_id": "gravityspy_id",
                                "Classification": "vol_label"})[
        ["gravityspy_id", "vol_label", "vol_votes", "vol_frac", "vol_ntop"]]
    note("volunteer_subjects_labeled", len(vsub))

    ml = ml.merge(vsub, on="gravityspy_id", how="left")
    note("ml_rows_with_vol_label", int(ml.vol_label.notna().sum()))

    voff = ml.vol_label.notna() & ~ml.vol_label.isin(CLASSES_22)
    note("ml_rows_vol_label_outside_score_taxonomy", int(voff.sum()))
    print("    breakdown:",
          ml.loc[voff, "vol_label"].value_counts().to_dict())

    os.makedirs("results", exist_ok=True)
    manifest.to_csv("results/manifest.csv", index=False)
    per_class_votes.rename("volunteer_classifications").to_csv(
        "results/volunteer_per_class_votes.csv", header=True)
    (ml.loc[ml.vol_label.notna(), "vol_label"].value_counts()
       .rename("glitches_with_this_plurality_label")
       .to_csv("results/volunteer_per_class_subjects.csv", header=True))
    pd.Series(audit).rename("value").to_csv("results/build_audit.csv")

    ml.to_pickle("data/analysis.pkl")
    print(f"\nWrote data/analysis.pkl  {len(ml):,} rows")
    print("\nCoverage of label sources:")
    print(f"  final_label only : {int(ml.final_label.notna().sum()):>9,}")
    print(f"  vol_label only   : {int(ml.vol_label.notna().sum()):>9,}")
    print(f"  both             : "
          f"{int((ml.final_label.notna() & ml.vol_label.notna()).sum()):>9,}")
    print("\nBy ifo/run (rows with vol_label in taxonomy):")
    ok = ml.vol_label.isin(CLASSES_22)
    print(pd.crosstab(ml.loc[ok, "ifo"], ml.loc[ok, "run"]).to_string())


if __name__ == "__main__":
    main()
