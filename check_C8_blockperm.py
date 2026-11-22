"""
Is a per-class Mondrian coverage deficit larger than week-to-week variation?
A block-permutation null (check on baselines.py, C8).

For one class k on one shift axis of the cleaned agreement subset, the
observed statistic is the class-k Mondrian coverage on the target minus 0.90:
the class-k quantile (index ceil((n_k + 1) * 0.9)) of the source points'
true-class nonconformity A = 1 - f_k(x), applied to the target points of
class k. Two nulls reassign class-k points to "source" and "target":

  iid    a plain permutation of the pooled class-k points, keeping n_source
  block  a permutation of whole (domain, GPS week) blocks, keeping the number
         of source blocks; points that are close in time stay together

Each null recomputes the statistic on the permuted split. Reported per class:
the observed coverage and deviation, each null's 2.5-97.5% range, and the
one-sided p-value (1 + #{null <= observed}) / (n_perm + 1).

One RNG stream runs through every (axis, class) cell in the order of CELLS,
and within each permutation the block draw precedes the iid draw, so the
list and its order are part of the computation.

Usage (from the repo root):
    python3 check_C8_blockperm.py --data data/analysis_clean.pkl
Output: <results>/rev_C8V_blockperm.csv, one row per (axis, class).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

from cp_shift import CLASSES_22

IDX = {c: i for i, c in enumerate(CLASSES_22)}
LEVEL = 0.9                      # 1 - alpha, alpha = 0.1
EXPECTED_AGREE_ROWS = {"analysis.pkl": 166768, "analysis_clean.pkl": 150661}
OUT_NAME = "rev_C8V_blockperm.csv"
# (axis column, source, target, classes tested), in RNG order.
CELLS = (("ifo", "H1", "L1", ["Blip", "Power_Line", "Scattered_Light"]),
         ("ifo", "L1", "H1", ["Whistle", "Low_Frequency_Lines"]),
         ("run", "O3a", "O3b", ["Low_Frequency_Lines"]),
         ("run", "O1", "O2", ["Low_Frequency_Burst", "Blip"]))


def cov(src, tgt):
    s = np.sort(src)
    n = len(s)
    j = int(np.ceil((n + 1) * LEVEL))
    return (tgt <= s[j - 1]).mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/analysis_clean.pkl")
    ap.add_argument("--ds-labels", default="data/ds_labels.pkl")
    ap.add_argument("--results", default="results",
                    help="output directory")
    ap.add_argument("--perms", type=int, default=1000,
                    help="permutations per null and cell")
    ap.add_argument("--seed", type=int, default=11,
                    help="seed of the single permutation stream")
    ap.add_argument("--block-seconds", type=int, default=7 * 86400,
                    help="block length in GPS seconds (default one week)")
    ap.add_argument("--expect-rows", type=int, default=-1,
                    help="required agreement-subset size; -1 (default) picks "
                         "it from the --data file name, 0 disables the check")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace an existing output file")
    args = ap.parse_args()

    out_path = os.path.join(args.results, OUT_NAME)
    if os.path.exists(out_path) and not args.overwrite:
        sys.exit(f"{out_path} exists; pass --overwrite to replace it. "
                 "Stopping.")
    df = pd.read_pickle(args.data)
    ds = pd.read_pickle(args.ds_labels)[["gravityspy_id", "ds_label22",
                                         "ds_scoreable"]]
    df = df.merge(ds, on="gravityspy_id")
    df = df[df.vol_label.isin(CLASSES_22) & df.ds_scoreable
            & (df.vol_label == df.ds_label22)
            & (df.vol_votes >= 5) & (df.vol_frac >= 0.8)].copy()
    expect = args.expect_rows
    if expect < 0:
        expect = EXPECTED_AGREE_ROWS.get(os.path.basename(args.data), 0)
    if expect and len(df) != expect:
        sys.exit(f"agreement subset has {len(df):,} rows, expected {expect:,} "
                 f"for {args.data} (--expect-rows). Stopping.")
    print(f"agreement subset: {len(df):,} rows")
    S = df[CLASSES_22].to_numpy(float)
    df["A"] = 1 - S[np.arange(len(df)), df.vol_label.map(IDX).to_numpy()]
    df["blk"] = (df.event_time // args.block_seconds).astype(int)
    rng = np.random.default_rng(args.seed)
    B = args.perms

    rows = []
    for col, a, b, cls in CELLS:
        for c in cls:
            s = df[(df[col] == a) & (df.vol_label == c)]
            t = df[(df[col] == b) & (df.vol_label == c)]
            obs = cov(s.A.to_numpy(), t.A.to_numpy())
            x = pd.concat([s.assign(d=0), t.assign(d=1)])
            g = [grp.A.to_numpy() for _, grp in x.groupby(["d", "blk"])]
            bd = np.array([d for (d, _), _ in x.groupby(["d", "blk"])])
            nb0 = int((bd == 0).sum())
            nul = np.empty(B)
            nul_iid = np.empty(B)
            allA = x.A.to_numpy()
            ns = len(s)
            for i in range(B):
                p = rng.permutation(len(g))
                nul[i] = cov(np.concatenate([g[j] for j in p[:nb0]]),
                             np.concatenate([g[j] for j in p[nb0:]])) - LEVEL
                q = rng.permutation(len(allA))
                nul_iid[i] = cov(allA[q[:ns]], allA[q[ns:]]) - LEVEL
            d = obs - LEVEL
            r = {"axis": col, "source": a, "target": b, "class": c,
                 "n_source": len(s), "n_target": len(t),
                 "n_blocks_source": nb0, "n_blocks_target": len(g) - nb0,
                 "coverage": obs, "deviation": d,
                 "iid_null_lo": np.percentile(nul_iid, 2.5),
                 "iid_null_hi": np.percentile(nul_iid, 97.5),
                 "p_iid": (1 + (nul_iid <= d).sum()) / (B + 1),
                 "block_null_lo": np.percentile(nul, 2.5),
                 "block_null_hi": np.percentile(nul, 97.5),
                 "p_block": (1 + (nul <= d).sum()) / (B + 1),
                 "n_perm": B, "seed": args.seed,
                 "block_seconds": args.block_seconds}
            rows.append(r)
            print(f"{a}->{b} {c:20s} n {len(s)}/{len(t)} blocks "
                  f"{nb0}/{len(g) - nb0} cov {obs:.4f} dev {d:+.4f} | "
                  f"iid null 2.5-97.5% [{r['iid_null_lo']:+.4f},"
                  f"{r['iid_null_hi']:+.4f}] p(<=dev) {r['p_iid']:.4f} | "
                  f"block null [{r['block_null_lo']:+.4f},"
                  f"{r['block_null_hi']:+.4f}] p(<=dev) {r['p_block']:.4f}")
    out = pd.DataFrame(rows)
    os.makedirs(args.results, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"wrote {out_path} ({len(out)} rows)")


if __name__ == "__main__":
    main()
