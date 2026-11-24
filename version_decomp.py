"""
Score-version decomposition of per-class Mondrian coverage, with week-block
intervals, under two rules for assigning the O3b score version.

Version rules (--rule):
  day      a glitch is on the newer version when its UTC day is on or after the
           first newer-version day of the daily change point
           (results/rev_C3_donly_changepoint.csv, scope O3), as
           o3_validity.version_label().
  glitch   a glitch is on the newer version when its time is on or after the
           glitch-level change time, found per detector by the best single
           split of the binary indicator (top deposited score > 0.999) over the
           time-sorted volunteer-stable glitches from three days before to two
           days after the first newer-version day (the search of
           rev_C3V_check.py).
O1 and O2 rows are version 'O1O2'; O3a rows and O3b rows before the switch are
'old'. Both rules are always run; --rule only picks which one the console
summary prints first.

Cells. For each class, calibration set and test set, the output gives the
class-conditional Mondrian coverage (alpha = 0.1, threshold = the
ceil((n + 1)(1 - alpha))-th smallest calibration nonconformity 1 - f_k, infinite
when n is too small), with three 95% intervals: Clopper-Pearson on the test
count (calibration treated as fixed), a glitch-level bootstrap of calibration
and test glitches, and a week-block bootstrap that resamples whole (detector,
GPS-week) blocks of the calibration set and of the test set. A "matched" cell
pools the hits of several (calibration, test) pairs, one per score version,
each calibrated and tested within its own version; its bootstrap resamples
every pair independently. A single-pair cell is the special case of one pair.

Outputs (results/, new files; refuses to overwrite without --overwrite):
  rev_Wh_version_cells.csv       coverage cells and intervals, both rules
  rev_Wh_version_assign.csv      rows whose version differs between the rules
  rev_Wh_version_thresholds.csv  L1 Whistle calibration thresholds by version
                                 and the Beta reference ranges

Usage (from the repo root; needs stage 19 first for the daily change point):
    OMP_NUM_THREADS=2 python3 -u version_decomp.py --data data/analysis_clean.pkl
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

import conventions as cv
from cp_shift import CLASSES_22

ALPHA = 0.1
BLOCK_SECONDS = 7 * 86400
GPS_EPOCH = pd.Timestamp("1980-01-06")
GPS_MINUS_UTC = 18
STABLE = ["Blip", "Koi_Fish", "Extremely_Loud", "No_Glitch", "Whistle",
          "Low_Frequency_Burst", "Tomte"]
IDX = {c: i for i, c in enumerate(CLASSES_22)}
OUT = {"cells": "rev_Wh_version_cells.csv",
       "assign": "rev_Wh_version_assign.csv",
       "thr": "rev_Wh_version_thresholds.csv"}


def threshold(a):
    """Mondrian quantile of the calibration nonconformities (inf if too few)."""
    s = np.sort(a)
    j = int(np.ceil((len(s) + 1) * (1 - ALPHA)))
    return s[j - 1] if j <= len(s) else np.inf


def cp_interval(x, n):
    if n == 0:
        return np.nan, np.nan
    lo = stats.beta.ppf(0.025, x, n - x + 1) if x > 0 else 0.0
    hi = stats.beta.ppf(0.975, x + 1, n - x) if x < n else 1.0
    return float(lo), float(hi)


class Pair:
    """Calibration and test nonconformities of one class with block labels."""

    def __init__(self, cal, test):
        self.ca = cal.A.to_numpy()
        self.ta = test.A.to_numpy()
        self.cb = self._blocks(cal)
        self.tb = self._blocks(test)

    @staticmethod
    def _blocks(d):
        key = d.ifo.astype(str) + "|" + d.blk.astype(str)
        return [g.A.to_numpy() for _, g in d.groupby(key.to_numpy())]


def hits_total(pairs):
    h = t = 0
    for p in pairs:
        q = threshold(p.ca)
        h += int((p.ta <= q).sum())
        t += len(p.ta)
    return h, t


def boot_ci(pairs, mode, B, rng):
    vals = np.empty(B)
    for b in range(B):
        h = t = 0
        for p in pairs:
            if mode == "glitch":
                ca = p.ca[rng.integers(0, len(p.ca), len(p.ca))]
                ta = p.ta[rng.integers(0, len(p.ta), len(p.ta))]
            else:
                ci = rng.integers(0, len(p.cb), len(p.cb))
                ti = rng.integers(0, len(p.tb), len(p.tb))
                ca = np.concatenate([p.cb[i] for i in ci])
                ta = np.concatenate([p.tb[i] for i in ti])
            q = threshold(ca)
            h += int((ta <= q).sum())
            t += len(ta)
        vals[b] = h / t
    return np.percentile(vals, [2.5, 97.5])


def load(args):
    df = cv.load_agree(args.data, args.ds_labels, 5, 0.8)
    if len(df) != args.expect_rows:
        sys.exit(f"agreement subset has {len(df):,} rows, expected "
                 f"{args.expect_rows:,}. Stopping.")
    full = pd.read_pickle(args.data)
    S = df[CLASSES_22].to_numpy(float)
    df["A"] = 1 - S[np.arange(len(df)), df.vol_label.map(IDX).to_numpy()]
    df["ts"] = GPS_EPOCH + pd.to_timedelta(df.event_time - GPS_MINUS_UTC,
                                           unit="s")
    df["day"] = df.ts.dt.floor("D")
    df["blk"] = (df.event_time // BLOCK_SECONDS).astype(int)
    df["max22"] = S.max(axis=1)
    # day-level Scattered_Light share of the release label, all rows of the
    # clean table, O3 only (as rev_C3V_check.py)
    o3 = full[full.run.isin(["O3a", "O3b"])].copy()
    o3["day"] = (GPS_EPOCH + pd.to_timedelta(o3.event_time - GPS_MINUS_UTC,
                                             unit="s")).dt.floor("D")
    sl = (o3.assign(isSL=o3.ml_label.astype(str) == "Scattered_Light")
          .groupby(["ifo", "day"]).isSL.mean().rename("sl"))
    df = df.join(sl, on=["ifo", "day"])
    return df, full


def day_changes(path):
    cp = pd.read_csv(path)
    cp = cp[cp.scope == "O3"]
    return {r.ifo: pd.Timestamp(r.best_split_first_day_after)
            for r in cp.itertuples()}


def glitch_changes(df, day_change):
    out = {}
    st = df[df.run.isin(["O3a", "O3b"]) & df.vol_label.isin(STABLE)]
    for ifo in ["H1", "L1"]:
        ch = day_change[ifo]
        g = st[(st.ifo == ifo) & (st.day >= ch - pd.Timedelta(days=3))
               & (st.day <= ch + pd.Timedelta(days=2))].sort_values("ts")
        v = (g.max22 > 0.999).to_numpy(float)
        best = None
        for j in range(5, len(v) - 5):
            sse = (((v[:j] - v[:j].mean()) ** 2).sum()
                   + ((v[j:] - v[j:].mean()) ** 2).sum())
            if best is None or sse < best[0]:
                best = (sse, j)
        out[ifo] = (g.ts.iloc[best[1]], float(v[:best[1]].mean()),
                    float(v[best[1]:].mean()), len(v))
    return out


def label_version(df, rule, day_change, glitch_change):
    if rule == "day":
        new = df.day >= df.ifo.map(day_change)
    else:
        new = df.ts >= df.ifo.map({k: v[0] for k, v in glitch_change.items()})
    return pd.Series(np.where(df.run.isin(["O1", "O2"]), "O1O2",
                              np.where(df.run.eq("O3b") & new, "new", "old")),
                     index=df.index)


def marginal_I(cal, test):
    """Marginal (I) over the 22 classes: infinite thresholds count as covered."""
    q = np.full(22, np.inf)
    for k, g in cal.groupby("vol_label"):
        q[IDX[k]] = threshold(g.A.to_numpy())
    qt = q[test.vol_label.map(IDX).to_numpy()]
    return float((test.A.to_numpy() <= qt).mean())


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/analysis_clean.pkl")
    ap.add_argument("--ds-labels", default="data/ds_labels.pkl")
    ap.add_argument("--changepoint",
                    default="results/rev_C3_donly_changepoint.csv")
    ap.add_argument("--results", default="results")
    ap.add_argument("--expect-rows", type=int, default=150661)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rule", choices=["day", "glitch"], default="glitch")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    paths = {k: os.path.join(args.results, v) for k, v in OUT.items()}
    if not args.overwrite:
        for p in paths.values():
            if os.path.exists(p):
                sys.exit(f"{p} exists; pass --overwrite to replace it.")

    df, full = load(args)
    dch = day_changes(args.changepoint)
    gch = glitch_changes(df, dch)
    for ifo in ["H1", "L1"]:
        t, a, b, n = gch[ifo]
        print(f"{ifo}: first newer day {dch[ifo].date()}; glitch-level change "
              f"time {t} (UTC; {n} glitches searched; indicator mean before "
              f"{a:.4f}, after {b:.4f})")
    df["ver_day"] = label_version(df, "day", dch, gch)
    df["ver_glitch"] = label_version(df, "glitch", dch, gch)

    # ---- rows whose version differs between the rules
    arows = []
    full_o3b = full[full.run == "O3b"].copy()
    full_o3b["ts"] = GPS_EPOCH + pd.to_timedelta(
        full_o3b.event_time - GPS_MINUS_UTC, unit="s")
    full_o3b["day"] = full_o3b.ts.dt.floor("D")
    fd = full_o3b.day >= full_o3b.ifo.map(dch)
    fg = full_o3b.ts >= full_o3b.ifo.map({k: v[0] for k, v in gch.items()})
    for ifo in ["H1", "L1"]:
        m = full_o3b.ifo == ifo
        arows.append(dict(scope="clean_table_all_rows", ifo=ifo, cls="all",
                          n_rows=int(m.sum()),
                          n_differ=int((m & (fd != fg)).sum()),
                          n_day_old_glitch_new=int((m & ~fd & fg).sum()),
                          n_day_new_glitch_old=int((m & fd & ~fg).sum())))
    diff = df.ver_day != df.ver_glitch
    for scope, mask in (("agreement_subset", np.ones(len(df), bool)),):
        for ifo in ["H1", "L1", "both"]:
            for c in ["all", "Whistle", "Low_Frequency_Lines"]:
                m = mask & ((df.ifo == ifo) if ifo != "both" else True) & (
                    (df.vol_label == c) if c != "all" else True)
                m = np.asarray(m)
                arows.append(dict(
                    scope=scope, ifo=ifo, cls=c, n_rows=int(m.sum()),
                    n_differ=int((m & diff).sum()),
                    n_day_old_glitch_new=int((m & (df.ver_day == "old")
                                              & (df.ver_glitch == "new")).sum()),
                    n_day_new_glitch_old=int((m & (df.ver_day == "new")
                                              & (df.ver_glitch == "old")).sum())))
    pd.DataFrame(arows).to_csv(paths["assign"], index=False)
    print(pd.DataFrame(arows).to_string())

    rng = np.random.default_rng(args.seed)
    cells = []
    B = args.boot

    def add(rule, shift, cls, cell, pairs, boot=True, extra=None):
        h, t = hits_total(pairs)
        cov = h / t if t else np.nan
        lo, hi = cp_interval(h, t)
        r = dict(rule=rule, shift=shift, cls=cls, cell=cell,
                 n_cal=int(sum(len(p.ca) for p in pairs)), n_test=int(t),
                 n_hit=int(h), coverage=cov, cp_lo=lo, cp_hi=hi,
                 finite_q=int(sum(np.isfinite(threshold(p.ca)) for p in pairs)),
                 n_pairs=len(pairs),
                 n_cal_weeks=int(sum(len(p.cb) for p in pairs)),
                 n_test_weeks=int(sum(len(p.tb) for p in pairs)),
                 boot_lo=np.nan, boot_hi=np.nan, wk_lo=np.nan, wk_hi=np.nan,
                 q=threshold(pairs[0].ca) if len(pairs) == 1 else np.nan)
        if boot and t and all(len(p.ca) for p in pairs):
            r["boot_lo"], r["boot_hi"] = boot_ci(pairs, "glitch", B, rng)
            r["wk_lo"], r["wk_hi"] = boot_ci(pairs, "week", B, rng)
        if extra:
            r.update(extra)
        cells.append(r)
        print(f"  [{rule}] {shift} {cls} {cell}: cal {r['n_cal']} test "
              f"{r['n_test']} cov {cov:.4f} CP [{lo:.3f},{hi:.3f}] "
              f"boot [{r['boot_lo']:.3f},{r['boot_hi']:.3f}] "
              f"week [{r['wk_lo']:.3f},{r['wk_hi']:.3f}] "
              f"(weeks {r['n_cal_weeks']}/{r['n_test_weeks']})")

    def P(cal, test, k):
        return Pair(cal[cal.vol_label == k], test[test.vol_label == k])

    thr_rows = []
    order = ["day", "glitch"] if args.rule == "day" else ["glitch", "day"]
    for rule in order:
        d = df.assign(ver=df["ver_" + rule])
        L1, H1 = d[d.ifo == "L1"], d[d.ifo == "H1"]
        print(f"\n=== version rule: {rule}")
        # ---- L1 -> H1 Whistle
        k = "Whistle"
        sh = "L1->H1"
        add(rule, sh, k, "pooled", [P(L1, H1, k)])
        for v in ["old", "new"]:
            add(rule, sh, k, f"within_{v}",
                [P(L1[L1.ver == v], H1[H1.ver == v], k)])
            add(rule, sh, k, f"pooled_thr_on_{v}_test",
                [P(L1, H1[H1.ver == v], k)])
        add(rule, sh, k, "within_O3a",
            [P(L1[L1.run == "O3a"], H1[H1.run == "O3a"], k)])
        add(rule, sh, k, "within_O3b",
            [P(L1[L1.run == "O3b"], H1[H1.run == "O3b"], k)])
        add(rule, sh, k, "matched_O3",
            [P(L1[L1.ver == v], H1[H1.ver == v], k) for v in ["old", "new"]])
        add(rule, sh, k, "matched_all_versions",
            [P(L1[L1.ver == v], H1[H1.ver == v], k)
             for v in ["O1O2", "old", "new"] if (H1.ver == v).any()
             and ((H1.ver == v) & (H1.vol_label == k)).any()])
        # thresholds by version
        calk = L1[L1.vol_label == k]
        for nm, m in (("pooled", calk.ver.notna()),
                      ("old", calk.ver == "old"),
                      ("O3a", calk.run == "O3a"),
                      ("O3b_old", (calk.run == "O3b") & (calk.ver == "old")),
                      ("new", calk.ver == "new")):
            a = calk[m].A.to_numpy()
            n = len(a)
            j = int(np.ceil((n + 1) * (1 - ALPHA)))
            r = dict(rule=rule, cell=nm, n_cal=n, rank_j=j,
                     q=threshold(a) if n else np.nan)
            if 0 < j <= n:
                r["beta_mean"] = j / (n + 1)
                r["beta_q05"], r["beta_q95"] = stats.beta.ppf(
                    [0.05, 0.95], j, n + 1 - j)
            thr_rows.append(r)
        # ---- L1 -> H1 LFL
        k = "Low_Frequency_Lines"
        add(rule, sh, k, "pooled", [P(L1, H1, k)])
        for v in ["old", "new"]:
            add(rule, sh, k, f"within_{v}",
                [P(L1[L1.ver == v], H1[H1.ver == v], k)])
        add(rule, sh, k, "matched_O3",
            [P(L1[L1.ver == v], H1[H1.ver == v], k) for v in ["old", "new"]])
        add(rule, sh, k, "within_O1O2",
            [P(L1[L1.ver == "O1O2"], H1[H1.ver == "O1O2"], k)])
        # ---- O3a -> O3b LFL
        A_, B_ = d[d.run == "O3a"], d[d.run == "O3b"]
        sh = "O3a->O3b"
        add(rule, sh, k, "all", [P(A_, B_, k)])
        add(rule, sh, k, "test_old", [P(A_, B_[B_.ver == "old"], k)])
        add(rule, sh, k, "test_new", [P(A_, B_[B_.ver == "new"], k)])
        for nm, m in (("marginal_I_all", B_.ver.notna()),
                      ("marginal_I_test_old", B_.ver == "old"),
                      ("marginal_I_test_new", B_.ver == "new")):
            mi = marginal_I(A_, B_[m])
            cells.append(dict(rule=rule, shift=sh, cls="all_classes", cell=nm,
                              n_cal=len(A_), n_test=int(m.sum()), coverage=mi))
            print(f"  [{rule}] {sh} {nm}: {mi:.4f} (n_test {int(m.sum())})")
        # post-hoc subsets of the older / newer test set (point values only)
        SURGE, YEAR = pd.Timestamp("2019-11-08"), pd.Timestamp("2020-01-01")
        old, new = B_[B_.ver == "old"], B_[B_.ver == "new"]
        for nm, t in (("test_old_presurge", old[old.day < SURGE]),
                      ("test_old_postsurge", old[old.day >= SURGE]),
                      ("test_old_lowSL", old[old.sl <= 0.2]),
                      ("test_old_highSL", old[old.sl > 0.2]),
                      ("test_new_2019_lowSL",
                       new[(new.day < YEAR) & (new.sl <= 0.2)]),
                      ("test_new_2020_lowSL",
                       new[(new.day >= YEAR) & (new.sl <= 0.2)]),
                      ("test_new_2019_highSL",
                       new[(new.day < YEAR) & (new.sl > 0.2)]),
                      ("test_new_2020_highSL",
                       new[(new.day >= YEAR) & (new.sl > 0.2)])):
            add(rule, sh, k, nm, [P(A_, t, k)], boot=False)
        # ---- Table A3 "O3b, newer version" column (point values)
        Bn = d[(d.run == "O3b") & (d.ver == "new")]
        Hn, Ln = Bn[Bn.ifo == "H1"], Bn[Bn.ifo == "L1"]
        for kk in ["Blip", "Power_Line", "Scattered_Light",
                   "Low_Frequency_Burst"]:
            add(rule, "H1->L1", kk, "O3b_new_within", [P(Hn, Ln, kk)],
                boot=False)
        add(rule, "L1->H1", "Whistle", "O3b_new_within",
            [P(Ln, Hn, "Whistle")], boot=False)
        add(rule, "L1->H1", "Low_Frequency_Lines", "O3b_new_within",
            [P(Ln, Hn, "Low_Frequency_Lines")], boot=False)

    pd.DataFrame(cells).to_csv(paths["cells"], index=False)
    pd.DataFrame(thr_rows).to_csv(paths["thr"], index=False)
    print("wrote", ", ".join(paths.values()))


if __name__ == "__main__":
    main()
