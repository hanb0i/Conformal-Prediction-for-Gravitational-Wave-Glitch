"""
Week-block simultaneous band for per-class Mondrian coverage (check C9B).

multiplicity.py resamples calibration glitches within class and the test set
glitch by glitch. Glitches cluster in time, so this script resamples whole
(domain, GPS week) blocks instead: the source (calibration) blocks of a shift
are drawn with replacement among themselves, and so are its target (test)
blocks. In each replicate the class-k threshold is the order statistic
ceil((n_k + 1) * 0.9) of the resampled source points of class k (n_k varies
with the draw) and the replicate coverage is the resampled target's class-k
coverage. The eligible family of a shift is fixed from the observed split:
a finite threshold, at least MIN_CAL source and MIN_TEST target glitches of
the class, and the classes in EXCLUDED removed.

Per shift and class the output holds the observed coverage, the bootstrap
standard deviation, the standardised max-type band theta +- c * se with c the
(1 - FWER) quantile of max_k |theta*_k - theta_k| / se_k over the family, the
one-sided variant used for upper bounds, two-sided Bonferroni limits, and
one-sided percentile-bootstrap p-values with Holm adjustment for the null
coverage >= 0.9. The per-shift file holds the critical values and the
smallest band upper end.

--block-seconds 1 makes (almost) every glitch its own block, which gives a
glitch-level bootstrap that can be compared with multiplicity.py.

Usage (from the repo root):
    python3 check_C9_blockband.py --data data/analysis_clean.pkl
Output: <results>/rev_C9B_blockband_perclass.csv and
        <results>/rev_C9B_blockband_axes.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

from cp_shift import CLASSES_22
from check_C8_blockperm import (EXCLUDED, LEVEL, MIN_CAL, MIN_TEST, SHIFTS,
                                load_subset)
from multiplicity import holm

PREFIX = "rev_C9B_blockband"


class Shift:
    def __init__(self, df, col, a, b, block_seconds):
        self.parts = []
        for dom in (a, b):
            x = df[df[col] == dom]
            bid, uniq = pd.factorize((x.event_time // block_seconds
                                      ).astype(int))
            self.parts.append((x.vol_label.to_numpy(), x.A.to_numpy(), bid,
                               len(uniq)))
        self.nbs, self.nbt = self.parts[0][3], self.parts[1][3]
        self.cls = []
        for c in CLASSES_22:
            if c in EXCLUDED:
                continue
            (ls, As, bs, _), (lt, At, bt, _) = self.parts
            ms, mt = ls == c, lt == c
            if ms.sum() < MIN_CAL or mt.sum() < MIN_TEST:
                continue
            o = np.argsort(As[ms], kind="stable")
            p = np.argsort(At[mt], kind="stable")
            self.cls.append((c, As[ms][o], bs[ms][o], At[mt][p], bt[mt][p]))
        self.names = [c[0] for c in self.cls]

    def coverage(self, cs, ct):
        """Coverage per class for block multiplicities cs (source), ct."""
        out = np.empty(len(self.cls))
        for i, (_, As, bs, At, bt) in enumerate(self.cls):
            cw = np.cumsum(cs[bs])
            n = cw[-1]
            j = int(np.ceil((n + 1) * LEVEL))
            if n == 0 or j > n:
                out[i] = np.nan
                continue
            thr = As[np.searchsorted(cw, j)]
            tw = np.cumsum(ct[bt])
            if tw[-1] == 0:
                out[i] = np.nan
                continue
            k = np.searchsorted(At, thr, side="right")
            out[i] = (tw[k - 1] if k > 0 else 0) / tw[-1]
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/analysis_clean.pkl")
    ap.add_argument("--ds-labels", default="data/ds_labels.pkl")
    ap.add_argument("--results", default="results")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fwer", type=float, default=0.05)
    ap.add_argument("--block-seconds", type=int, default=7 * 86400)
    ap.add_argument("--prefix", default=PREFIX)
    ap.add_argument("--expect-rows", type=int, default=-1)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    pc_path = os.path.join(args.results, f"{args.prefix}_perclass.csv")
    ax_path = os.path.join(args.results, f"{args.prefix}_axes.csv")
    for pth in (pc_path, ax_path):
        if os.path.exists(pth) and not args.overwrite:
            sys.exit(f"{pth} exists; pass --overwrite to replace it. Stopping.")
    df = load_subset(args.data, args.ds_labels, args.expect_rows)
    print(f"agreement subset: {len(df):,} rows")
    rng = np.random.default_rng(args.seed)
    null = LEVEL
    prow, arow = [], []
    for col, a, b in SHIFTS:
        sh = Shift(df, col, a, b, args.block_seconds)
        m = len(sh.cls)
        th = sh.coverage(np.ones(sh.nbs, int), np.ones(sh.nbt, int))
        D = np.empty((args.boot, m))
        for i in range(args.boot):
            cs = np.bincount(rng.integers(0, sh.nbs, sh.nbs), minlength=sh.nbs)
            ct = np.bincount(rng.integers(0, sh.nbt, sh.nbt), minlength=sh.nbt)
            D[i] = sh.coverage(cs, ct)
        se = np.nanstd(D, axis=0, ddof=1)
        dev = D - th
        c_t = float(np.nanquantile(np.nanmax(np.abs(dev) / se, axis=1),
                                   1 - args.fwer))
        c_t1 = float(np.nanquantile(np.nanmax(-dev / se, axis=1),
                                    1 - args.fwer))
        a_b = args.fwer / m
        p = (1 + np.sum(D >= null, axis=0)) / (args.boot + 1)
        ph = holm(p)
        lo, hi = th - c_t * se, th + c_t * se
        hi1 = th + c_t1 * se
        bl = np.nanpercentile(D, 100 * a_b / 2, axis=0)
        bh = np.nanpercentile(D, 100 * (1 - a_b / 2), axis=0)
        pl = np.nanpercentile(D, 2.5, axis=0)
        ph95 = np.nanpercentile(D, 97.5, axis=0)
        w = int(np.argmin(th))
        for i, c in enumerate(sh.names):
            prow.append({"axis": f"{a}->{b}", "source": a, "target": b,
                         "class": c, "n_source": len(sh.cls[i][1]),
                         "n_target": len(sh.cls[i][3]), "coverage": th[i],
                         "se_block_boot": se[i], "pct_lo": pl[i],
                         "pct_hi": ph95[i], "simt_lo": lo[i],
                         "simt_hi": hi[i], "simt1_hi": hi1[i],
                         "bonf_lo": bl[i], "bonf_hi": bh[i],
                         "p_perc": p[i], "p_perc_holm": ph[i],
                         "is_worst": i == w, "m": m})
        j = int(np.argmin(hi))
        arow.append({"axis": f"{a}->{b}", "m": m, "n_blocks_source": sh.nbs,
                     "n_blocks_target": sh.nbt, "crit_t": c_t,
                     "crit_t1": c_t1, "min_simt_hi": hi[j],
                     "min_simt_hi_class": sh.names[j],
                     "min_simt1_hi": hi1.min(),
                     "min_simt_lo": lo.min(),
                     "min_simt_lo_class": sh.names[int(np.argmin(lo))],
                     "n_simt_excl_090": int((hi < null).sum()),
                     "n_pct_excl_090": int((ph95 < null).sum()),
                     "n_holm_reject": int((ph < args.fwer).sum()),
                     "boot": args.boot, "seed": args.seed,
                     "block_seconds": args.block_seconds})
        print(f"{a}->{b} m {m} blocks {sh.nbs}/{sh.nbt} c_t {c_t:.3f} "
              f"min simt hi {hi[j]:.4f} ({sh.names[j]}) one-sided "
              f"{hi1.min():.4f} holm rejects {arow[-1]['n_holm_reject']}")
    os.makedirs(args.results, exist_ok=True)
    pd.DataFrame(prow).to_csv(pc_path, index=False)
    pd.DataFrame(arow).to_csv(ax_path, index=False)
    print(f"wrote {pc_path} and {ax_path}")


if __name__ == "__main__":
    main()
