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

Two further block nulls use a separate random generator (--seed-new), so
the two nulls above and their stream are unchanged and their columns are
reproduced exactly:

  matched  per-class week-block permutation in which the permuted source
           size is held at the observed n: blocks are put in a random
           order and the source is the shortest prefix of blocks holding at
           least n_source glitches (the overshoot is below one block); the
           target is the remaining blocks. Column p_block_matched.
  min      selection-corrected test. Whole (domain, week) blocks of ALL
           classes are permuted jointly between the shift's two domains;
           for each permuted split the eligible family is recomputed
           (finite threshold, at least MIN_CAL source and MIN_TEST target
           glitches of the class, excluded classes dropped) and the minimum
           class coverage is taken. The p-value is
           (1 + #{null min <= observed min}) / (n_perm + 1), once with the
           source taken as the shortest block prefix of at least the
           observed source size (matched) and once with the number of
           source blocks kept (unmatched).

The extra cells in EXTRA_CELLS are appended after CELLS, so they do not
change the stream of the cells before them.

Usage (from the repo root):
    python3 check_C8_blockperm.py --data data/analysis_clean.pkl
Output: <results>/rev_C8M_blockperm.csv, one row per (axis, class), and
<results>/rev_C8M_blockmin.csv, one row per shift.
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
OUT_NAME = "rev_C8M_blockperm.csv"
OUT_MIN = "rev_C8M_blockmin.csv"
MIN_CAL = 500                    # eligibility: source glitches of the class
MIN_TEST = 500                   # eligibility: target glitches of the class
EXCLUDED = ("Koi_Fish",)         # classes outside the eligible family
# (axis column, source, target, classes tested), in RNG order.
CELLS = (("ifo", "H1", "L1", ["Blip", "Power_Line", "Scattered_Light"]),
         ("ifo", "L1", "H1", ["Whistle", "Low_Frequency_Lines"]),
         ("run", "O3a", "O3b", ["Low_Frequency_Lines"]),
         ("run", "O1", "O2", ["Low_Frequency_Burst", "Blip"]))
EXTRA_CELLS = (("ifo", "H1", "L1", ["Extremely_Loud", "Low_Frequency_Burst"]),)
SHIFTS = (("ifo", "H1", "L1"), ("ifo", "L1", "H1"),
          ("run", "O3a", "O3b"), ("run", "O1", "O2"))


def cov(src, tgt):
    s = np.sort(src)
    n = len(s)
    j = int(np.ceil((n + 1) * LEVEL))
    return (tgt <= s[j - 1]).mean()


def prefix_split(sizes, n_source, rng):
    """Random block order; source = shortest prefix holding >= n_source."""
    p = rng.permutation(len(sizes))
    m = int(np.searchsorted(np.cumsum(sizes[p]), n_source)) + 1
    return p[:m], p[m:]


def load_subset(data, ds_labels, expect_rows):
    """The cleaned agreement subset, as used by every function here."""
    df = pd.read_pickle(data)
    ds = pd.read_pickle(ds_labels)[["gravityspy_id", "ds_label22",
                                    "ds_scoreable"]]
    df = df.merge(ds, on="gravityspy_id")
    df = df[df.vol_label.isin(CLASSES_22) & df.ds_scoreable
            & (df.vol_label == df.ds_label22)
            & (df.vol_votes >= 5) & (df.vol_frac >= 0.8)].copy()
    expect = expect_rows
    if expect < 0:
        expect = EXPECTED_AGREE_ROWS.get(os.path.basename(data), 0)
    if expect and len(df) != expect:
        sys.exit(f"agreement subset has {len(df):,} rows, expected {expect:,} "
                 f"for {data} (--expect-rows). Stopping.")
    S = df[CLASSES_22].to_numpy(float)
    df["A"] = 1 - S[np.arange(len(df)), df.vol_label.map(IDX).to_numpy()]
    return df


class Family:
    """Rows of one shift, with (domain, week) block ids and per-class views."""

    def __init__(self, df, col, a, b, block_seconds):
        x = df[df[col].isin([a, b])]
        key = x[col].astype(str) + "|" + (x.event_time // block_seconds
                                          ).astype(int).astype(str)
        self.bid, uniq = pd.factorize(key)
        self.nb = len(uniq)
        self.is_src_blk = np.array([u.split("|")[0] == a for u in uniq])
        self.sizes = np.bincount(self.bid, minlength=self.nb)
        self.n_source = int((x[col] == a).sum())
        lab = x.vol_label.to_numpy()
        A = x.A.to_numpy()
        self.cls = {}
        for c in CLASSES_22:
            if c in EXCLUDED:
                continue
            m = lab == c
            self.cls[c] = (A[m], self.bid[m])

    def coverage(self, src_blk):
        """Per eligible class: coverage of the target (NaN if ineligible)."""
        out = {}
        for c, (A, bid) in self.cls.items():
            sm = src_blk[bid]
            ns = int(sm.sum())
            nt = len(A) - ns
            if ns < MIN_CAL or nt < MIN_TEST:
                continue
            j = int(np.ceil((ns + 1) * LEVEL))
            thr = np.partition(A[sm], j - 1)[j - 1]
            out[c] = float((A[~sm] <= thr).mean())
        return out

    def min_cov(self, src_blk):
        cv = self.coverage(src_blk)
        return (min(cv.values()), len(cv)) if cv else (np.nan, 0)


def block_min_test(df, B, rng, block_seconds):
    rows = []
    for col, a, b in SHIFTS:
        f = Family(df, col, a, b, block_seconds)
        cv = f.coverage(f.is_src_blk)
        worst = min(cv, key=cv.get)
        obs = cv[worst]
        nb0 = int(f.is_src_blk.sum())
        nul_u = np.empty(B)
        nul_m = np.empty(B)
        n_u = np.empty(B)
        n_m = np.empty(B)
        src_size = np.empty(B)
        src_size_u = np.empty(B)
        for i in range(B):
            p = rng.permutation(f.nb)
            sb = np.zeros(f.nb, bool)
            sb[p[:nb0]] = True
            src_size_u[i] = f.sizes[sb].sum()
            nul_u[i], n_u[i] = f.min_cov(sb)
            sel, _ = prefix_split(f.sizes, f.n_source, rng)
            sb = np.zeros(f.nb, bool)
            sb[sel] = True
            src_size[i] = f.sizes[sb].sum()
            nul_m[i], n_m[i] = f.min_cov(sb)
        # a permutation with no eligible class has no minimum: it is counted
        # as a draw above the observed value (never below it)
        def pval(nul):
            return (1 + np.nansum(nul <= obs)) / (B + 1)
        r = {"axis": col, "source": a, "target": b,
             "n_eligible": len(cv), "worst_class": worst,
             "observed_min": obs, "n_blocks": f.nb,
             "n_blocks_source": nb0, "n_source": f.n_source,
             "p_min_block": pval(nul_u), "p_min_block_matched": pval(nul_m),
             "min_null_mean": np.nanmean(nul_u),
             "min_null_lo": np.nanpercentile(nul_u, 2.5),
             "min_null_hi": np.nanpercentile(nul_u, 97.5),
             "min_null_matched_mean": np.nanmean(nul_m),
             "min_null_matched_lo": np.nanpercentile(nul_m, 2.5),
             "min_null_matched_hi": np.nanpercentile(nul_m, 97.5),
             "n_elig_null_mean": n_u.mean(),
             "n_elig_null_matched_mean": n_m.mean(),
             "n_no_eligible": int(np.isnan(nul_u).sum()
                                  + np.isnan(nul_m).sum()),
             "src_size_mean": src_size_u.mean(),
             "src_size_matched_mean": src_size.mean(),
             "src_size_matched_min": src_size.min(),
             "src_size_matched_max": src_size.max(),
             "n_perm": B, "block_seconds": block_seconds}
        rows.append(r)
        print(f"MIN {a}->{b}: m {len(cv)} worst {worst} {obs:.4f} | "
              f"unmatched null mean {r['min_null_mean']:.4f} p "
              f"{r['p_min_block']:.4f} | matched null mean "
              f"{r['min_null_matched_mean']:.4f} p "
              f"{r['p_min_block_matched']:.4f}")
    return pd.DataFrame(rows)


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
    ap.add_argument("--seed-new", type=int, default=2024,
                    help="seed of the separate stream for the matched and "
                         "minimum block tests")
    ap.add_argument("--min-perms", type=int, default=-1,
                    help="permutations of the minimum test (default: --perms)")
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
    df = load_subset(args.data, args.ds_labels, args.expect_rows)
    print(f"agreement subset: {len(df):,} rows")
    df["blk"] = (df.event_time // args.block_seconds).astype(int)
    rng = np.random.default_rng(args.seed)
    rng_new = np.random.default_rng(args.seed_new)
    B = args.perms

    rows = []
    for col, a, b, cls in CELLS + EXTRA_CELLS:
        extra = (col, a, b, cls) in EXTRA_CELLS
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
            sizes = np.array([len(v) for v in g])
            nul_m = np.empty(B)
            msz = np.empty(B)
            for i in range(B):
                p = rng.permutation(len(g))
                nul[i] = cov(np.concatenate([g[j] for j in p[:nb0]]),
                             np.concatenate([g[j] for j in p[nb0:]])) - LEVEL
                q = rng.permutation(len(allA))
                nul_iid[i] = cov(allA[q[:ns]], allA[q[ns:]]) - LEVEL
                sel, rest = prefix_split(sizes, ns, rng_new)
                ms = np.concatenate([g[j] for j in sel])
                msz[i] = len(ms)
                nul_m[i] = cov(ms, np.concatenate([g[j] for j in rest])) \
                    - LEVEL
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
                 "p_block_matched": (1 + (nul_m <= d).sum()) / (B + 1),
                 "block_matched_null_mean": nul_m.mean(),
                 "block_matched_null_lo": np.percentile(nul_m, 2.5),
                 "block_matched_null_hi": np.percentile(nul_m, 97.5),
                 "block_null_mean": nul.mean(),
                 "iid_null_mean": nul_iid.mean(),
                 "matched_source_size_mean": msz.mean(),
                 "matched_source_size_max": msz.max(),
                 "extra_cell": extra,
                 "n_perm": B, "seed": args.seed, "seed_new": args.seed_new,
                 "block_seconds": args.block_seconds}
            rows.append(r)
            print(f"{a}->{b} {c:20s} n {len(s)}/{len(t)} blocks "
                  f"{nb0}/{len(g) - nb0} cov {obs:.4f} dev {d:+.4f} | "
                  f"iid null 2.5-97.5% [{r['iid_null_lo']:+.4f},"
                  f"{r['iid_null_hi']:+.4f}] p(<=dev) {r['p_iid']:.4f} | "
                  f"block null [{r['block_null_lo']:+.4f},"
                  f"{r['block_null_hi']:+.4f}] p(<=dev) {r['p_block']:.4f} | "
                  f"matched p {r['p_block_matched']:.4f} (mean source n "
                  f"{msz.mean():.0f})")
    out = pd.DataFrame(rows)
    os.makedirs(args.results, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"wrote {out_path} ({len(out)} rows)")
    Bm = args.perms if args.min_perms < 0 else args.min_perms
    mn = block_min_test(df, Bm, rng_new, args.block_seconds)
    mn["seed_new"] = args.seed_new
    mn.to_csv(os.path.join(args.results, OUT_MIN), index=False)
    print(f"wrote {os.path.join(args.results, OUT_MIN)} ({len(mn)} rows)")


if __name__ == "__main__":
    main()
