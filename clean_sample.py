"""
Build the cleaned analysis table used for every number in the paper.

data/analysis.pkl (build_dataset.py) has two properties that bias a
calibration/test comparison. This script removes both and writes
data/analysis_clean.pkl. Every analysis script reads it through --data.

1. Classifier training glitches. The O1/O2 class scores come from the
   22-class Gravity Spy CNN, which was trained on the public training set
   (Zenodo 1476551, metadata file trainingset_v1d1_metadata.csv; the earlier
   v1d0 list is also checked). Training glitches are scored more confidently
   than other glitches of the same class, and their share can differ between
   the calibration and the test side of a shift (training_overlap.py measures
   both). Every physical glitch that appears in either list is removed,
   including all of its re-uploads.

2. Re-uploads. Some glitches were uploaded to Gravity Spy more than once. The
   copies share ifo and event_time and have identical covariates and scores,
   but they have different gravityspy_ids and separate volunteer votes. (Scores
   are identical in all but a few groups, where the score range exceeds 1e-6;
   the audit writes the group counts.) Left in, they double-count test points, can put the same glitch on both sides of
   a within-domain split, and make bootstrap intervals too narrow. One row is
   kept per (ifo, event_time): the copy with the most volunteer votes, ties
   broken by the smallest gravityspy_id. That rule depends on label quantity
   only, never on scores or coverage.

Training IDs are matched by gravityspy_id; training_overlap.py cross-checks
that match against an ifo + event_time join within 0.01 s.

Usage:
    python3 clean_sample.py
    python3 clean_sample.py --data data/analysis.pkl --out data/analysis_clean.pkl
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

TRAINING_FILES = [
    "data/training/v1d1/trainingset_v1d1_metadata.csv",
    "data/training/v1d0/trainingset_v1d0_metadata.csv",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/analysis.pkl")
    ap.add_argument("--out", default="data/analysis_clean.pkl")
    ap.add_argument("--results", default="results")
    ap.add_argument("--keep-training", action="store_true",
                    help="skip step 1 (for sensitivity checks only)")
    ap.add_argument("--keep-reuploads", action="store_true",
                    help="skip step 2 (for sensitivity checks only)")
    args = ap.parse_args()

    df = pd.read_pickle(args.data)
    n0 = len(df)
    print(f"input rows {n0:,}  ({args.data})")
    if df.gravityspy_id.duplicated().any():
        sys.exit("gravityspy_id is not unique in the input. Stopping.")

    audit = [("input", n0, 0)]

    # Physical-glitch key. event_time is the trigger GPS time, stored as float.
    key = df.ifo.astype(str) + "|" + df.event_time.map(repr)
    df = df.assign(_glitch=key)

    # ---- 1. classifier training set ------------------------------------
    train_ids = set()
    for f in TRAINING_FILES:
        if not os.path.exists(f):
            sys.exit(f"{f} missing. Fetch it with fetch_data.py (record "
                     "1476551 / 1476156, metadata only). Stopping.")
        t = pd.read_csv(f, usecols=["gravityspy_id"])
        print(f"  {f}: {len(t):,} training ids")
        train_ids |= set(t.gravityspy_id.astype(str))
    in_train = df.gravityspy_id.isin(train_ids)
    print(f"training ids found in the table: {int(in_train.sum()):,} "
          f"of {len(train_ids):,}")
    train_glitches = set(df.loc[in_train, "_glitch"])
    drop_train = df._glitch.isin(train_glitches)
    print(f"rows belonging to a training glitch (incl. its re-uploads): "
          f"{int(drop_train.sum()):,}")
    if not args.keep_training:
        df = df[~drop_train]
        audit.append(("drop classifier training glitches", len(df),
                      int(drop_train.sum())))

    # ---- 2. re-uploads ---------------------------------------------------
    n_before = len(df)
    votes = df.vol_votes.fillna(-1)
    order = (df.assign(_votes=votes)
               .sort_values(["_glitch", "_votes", "gravityspy_id"],
                            ascending=[True, False, True]))
    dup = order._glitch.duplicated(keep="first")
    n_groups = int(order._glitch[order._glitch.duplicated(keep=False)].nunique())
    print(f"re-upload groups: {n_groups:,}; surplus copies: {int(dup.sum()):,}")
    if not args.keep_reuploads:
        df = order[~dup].drop(columns=["_votes"])
        audit.append(("collapse re-uploads (keep most-voted copy)", len(df),
                      n_before - len(df)))

    df = df.drop(columns=["_glitch"]).sort_index()

    # ---- report ------------------------------------------------------------
    print("\nrows by detector and run after cleaning:")
    print(df.groupby(["ifo", "run"]).size().unstack().to_string())
    for step, n, dropped in audit:
        print(f"  {step:<45s} {n:>9,}  (-{dropped:,})")

    os.makedirs(args.results, exist_ok=True)
    pd.DataFrame(audit, columns=["step", "rows", "dropped"]).to_csv(
        os.path.join(args.results, "rev_clean_audit.csv"), index=False)
    df.to_pickle(args.out)
    print(f"\nWrote {args.out} ({len(df):,} rows) and "
          f"{args.results}/rev_clean_audit.csv")


if __name__ == "__main__":
    main()
