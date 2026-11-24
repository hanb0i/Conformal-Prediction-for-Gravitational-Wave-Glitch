"""
Disclosure checks on the eligibility rule and on the agreement subset (C11).

Three parts, all at alpha = 0.1, all on the cleaned agreement subset, none of
which changes the primary rule or the primary subset:

  tgrid    The worst eligible class (Mondrian coverage on the target) when a
           class must have at least T calibration AND at least T test
           glitches, for a grid of T, on each shift and on the two reverse
           shifts (O2 -> O1, O3b -> O3a). Each shift is compared with the
           axis-matched exchangeable null of conventions.axis_matched_null:
           the shift's own calibration and test rows pooled and re-split at
           random into the same sizes, with default_rng(s).permutation for
           s = 0..N-1. The same re-splits are scored at every T.
  reverse  Marginal coverage under conventions (S), (R), (I), the worst
           eligible class under the primary rule and every eligible class,
           for the two reverse shifts.
  dsvar    Marginal coverage under (S), (R), (I) and the worst eligible class
           on variants of the agreement subset: the primary subset, the
           subset restricted to rows whose Dawid-Skene posterior for the
           argmax class (ds_conf22) is at least each value of --conf, and the
           primary rule on the Dawid-Skene labels fitted with a per-detector
           class prior (--ds-labels-ifo).

Sanity checks run first and stop the script on a mismatch: the primary subset
must reproduce the Table-1 rows in --check-table1 (marginals and worst class),
and the T = 500 axis-matched null must reproduce the null summary in
--check-null.

Usage (from the repo root):
    python3 check_C11_eligibility.py --data data/analysis_clean.pkl
Output: <results>/rev_C11_tgrid.csv, rev_C11_tgrid_null.csv,
        rev_C11_reverse.csv, rev_C11_reverse_perclass.csv, rev_C11_dsvar.csv.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

from cp_shift import CLASSES_22, mondrian_quantiles, coverage
from conventions import (load_agree, arrays, nc_matrix, conv_eval,
                         summarise_conv, per_class)

N_CLASSES = len(CLASSES_22)
ALPHA = 0.1
EXCLUDE = np.isin(np.array(CLASSES_22), ["Koi_Fish"])
# (key, label, source column, source value, target value)
SHIFTS = [("detector_h1_to_l1", "H1 -> L1", "ifo", "H1", "L1"),
          ("detector_l1_to_h1", "L1 -> H1", "ifo", "L1", "H1"),
          ("temporal_o3a_to_o3b", "O3a -> O3b", "run", "O3a", "O3b"),
          ("temporal_o1_to_o2", "O1 -> O2", "run", "O1", "O2"),
          ("reverse_o2_to_o1", "O2 -> O1", "run", "O2", "O1"),
          ("reverse_o3b_to_o3a", "O3b -> O3a", "run", "O3b", "O3a")]
REVERSE = ("reverse_o2_to_o1", "reverse_o3b_to_o3a")
TABLE1_KEY = {"detector_h1_to_l1": "detector_h1_to_l1",
              "detector_l1_to_h1": "detector_l1_to_h1",
              "temporal_o3a_to_o3b": "temporal_o3a_to_o3b",
              "temporal_o1_to_o2": "temporal_o1_to_o2"}


def shift_split(df, col, a, b):
    return df[df[col] == a], df[df[col] == b]


def split_stats(cal_s, cal_y, test_s, test_y):
    """Per-class coverage, calibration counts and test counts."""
    q, n_cal = mondrian_quantiles(cal_s, cal_y, N_CLASSES, ALPHA)
    cond, _, sup, _, _ = coverage(test_s, test_y, q, N_CLASSES)
    return q, cond, n_cal, sup


def worst_at(cond, n_cal, sup, T):
    ok = (~np.isnan(cond) & (n_cal >= T) & (sup >= T) & ~EXCLUDE)
    if not ok.any():
        return None, 0
    idx = np.flatnonzero(ok)
    return int(idx[np.argmin(cond[idx])]), int(ok.sum())


def table_row(cal, test):
    """Marginals under (S), (R), (I) and per-class coverage of one split."""
    cal_s, cal_y = arrays(cal)
    test_s, test_y = arrays(test)
    q, cond, n_cal, sup = split_stats(cal_s, cal_y, test_s, test_y)
    nc = nc_matrix(test_s)
    Q = np.broadcast_to(q, nc.shape)
    ev = conv_eval(Q, nc, test_y)
    sm = summarise_conv(ev, test_y, n_cal)
    pcov, _ = per_class(ev, test_y)
    return sm, cond, n_cal, sup, np.isnan(q), pcov


def worst_fields(cond, n_cal, sup, T=500):
    k, m = worst_at(cond, n_cal, sup, T)
    if k is None:
        return {"worst_class": "", "worst_cov": np.nan, "worst_n_cal": 0,
                "worst_n_test": 0, "n_eligible": 0}
    return {"worst_class": CLASSES_22[k], "worst_cov": float(cond[k]),
            "worst_n_cal": int(n_cal[k]), "worst_n_test": int(sup[k]),
            "n_eligible": m}


def run_tgrid(df, grids, n_null, results):
    obs_rows, null_rows = [], []
    for key, label, col, a, b in SHIFTS:
        t0 = time.time()
        cal, test = shift_split(df, col, a, b)
        cal_s, cal_y = arrays(cal)
        test_s, test_y = arrays(test)
        _, cond, n_cal, sup = split_stats(cal_s, cal_y, test_s, test_y)
        pool = pd.concat([cal, test])
        ps, py = arrays(pool)
        nc_ = len(cal)
        draws = []
        for s in range(n_null):
            perm = np.random.default_rng(s).permutation(len(pool))
            ci, ti = perm[:nc_], perm[nc_:]
            _, c2, n2, s2 = split_stats(ps[ci], py[ci], ps[ti], py[ti])
            draws.append((c2, n2, s2))
        for T in grids:
            k, m = worst_at(cond, n_cal, sup, T)
            nw, nm, ncls = [], [], []
            for s, (c2, n2, s2) in enumerate(draws):
                k2, m2 = worst_at(c2, n2, s2, T)
                nm.append(m2)
                if k2 is None:
                    nw.append(np.nan)
                    ncls.append("")
                else:
                    nw.append(float(c2[k2]))
                    ncls.append(CLASSES_22[k2])
                null_rows.append({"shift": key, "T": T, "seed": s,
                                  "m_eligible": m2,
                                  "worst_class": ncls[-1], "worst_cov": nw[-1]})
            nw = np.array(nw)
            nwv = nw[~np.isnan(nw)]
            r = {"shift": key, "label": label, "T": T, "n_cal": len(cal),
                 "n_test": len(test), "n_null": n_null, "m_eligible": m}
            if k is None:
                r.update({"worst_class": "", "worst_cov": np.nan})
            else:
                obs = float(cond[k])
                n_le = int((nwv <= obs).sum())
                r.update({
                    "worst_class": CLASSES_22[k], "worst_cov": obs,
                    "worst_n_cal": int(n_cal[k]), "worst_n_test": int(sup[k]),
                    "null_n_valid": len(nwv), "null_mean": float(nwv.mean()),
                    "null_sd": float(nwv.std(ddof=1)),
                    "null_min": float(nwv.min()),
                    "null_p025": float(np.quantile(nwv, 0.025)),
                    "n_null_le_obs": n_le,
                    "perm_p": (1 + n_le) / (len(nwv) + 1),
                    "obs_below_every_null": bool(n_le == 0),
                    "null_m_min": int(min(nm)), "null_m_max": int(max(nm)),
                    "null_worst_class_mode":
                        pd.Series(ncls).replace("", np.nan).dropna()
                        .mode().iloc[0] if len(nwv) else ""})
            obs_rows.append(r)
        print(f"  tgrid {key}: {n_null} re-splits x {len(grids)} T "
              f"({time.time() - t0:.0f}s)")
    return pd.DataFrame(obs_rows), pd.DataFrame(null_rows)


def run_reverse(df):
    rows, pcr = [], []
    for key in REVERSE:
        _, label, col, a, b = [s for s in SHIFTS if s[0] == key][0]
        cal, test = shift_split(df, col, a, b)
        sm, cond, n_cal, sup, U, pcov = table_row(cal, test)
        r = {"shift": key, "label": label, "n_cal": len(cal),
             "n_test": len(test), "marg_S": sm["S"]["marginal"],
             "marg_R": sm["R"]["marginal"], "marg_I": sm["I"]["marginal"],
             "n_uncertified_classes": int(U.sum())}
        r.update(worst_fields(cond, n_cal, sup))
        rows.append(r)
        for k in range(N_CLASSES):
            if n_cal[k] >= 500 and sup[k] >= 500 and not EXCLUDE[k]:
                pcr.append({"shift": key, "class": CLASSES_22[k],
                            "n_cal": int(n_cal[k]), "n_test": int(sup[k]),
                            "cov": float(cond[k])})
    return pd.DataFrame(rows), pd.DataFrame(pcr)


def variant_frames(args):
    """(name, frame) for the primary subset and each variant."""
    out = []
    base = load_agree(args.data, args.ds_labels, 5, 0.8)
    out.append(("primary", base))
    for c in [float(x) for x in args.conf.split(",") if x.strip()]:
        keep = base[base.ds_conf22 >= c]
        out.append((f"ds_conf22>={c:g}", keep))
    if args.ds_labels_ifo and os.path.exists(args.ds_labels_ifo):
        out.append(("ds_prior_per_detector",
                    load_agree(args.data, args.ds_labels_ifo, 5, 0.8)))
    return out


def run_dsvar(args):
    rows = []
    for name, d in variant_frames(args):
        for key, label, col, a, b in SHIFTS[:4]:
            cal, test = shift_split(d, col, a, b)
            sm, cond, n_cal, sup, U, _ = table_row(cal, test)
            r = {"variant": name, "shift": key, "label": label,
                 "n_subset": len(d), "n_cal": len(cal), "n_test": len(test),
                 "marg_S": sm["S"]["marginal"], "marg_R": sm["R"]["marginal"],
                 "marg_I": sm["I"]["marginal"],
                 "n_uncertified_classes": int(U.sum())}
            r.update(worst_fields(cond, n_cal, sup))
            rows.append(r)
            print(f"  dsvar {name:<22} {label:<11} S {r['marg_S']:.4f} "
                  f"R {r['marg_R']:.4f} I {r['marg_I']:.4f} worst "
                  f"{r['worst_class']} {r['worst_cov']:.4f}")
    return pd.DataFrame(rows)


def sanity(args, tg, dv):
    bad = []
    if os.path.exists(args.check_table1):
        t1 = pd.read_csv(args.check_table1)
        for key in TABLE1_KEY:
            ref = t1[t1.config == key].iloc[0]
            got = dv[(dv.variant == "primary") & (dv["shift"] == key)].iloc[0]
            for a, b in (("marg_S", "marg_served"), ("marg_R", "marg_refuse"),
                         ("marg_I", "marg_inf"), ("worst_cov", "worst_cov")):
                if not np.isclose(got[a], ref[b], rtol=0, atol=1e-12):
                    bad.append(f"{key} {a}: {got[a]} vs {ref[b]}")
            if got.worst_class != ref.worst_class:
                bad.append(f"{key} worst class {got.worst_class} vs "
                           f"{ref.worst_class}")
    else:
        print(f"WARNING: {args.check_table1} not found; Table-1 check skipped")
    if os.path.exists(args.check_null) and 500 in set(tg["T"]):
        nv = pd.read_csv(args.check_null)
        nv = nv[np.isclose(nv.alpha, ALPHA)]
        for key in TABLE1_KEY:
            ref = nv[nv.config == key].iloc[0]
            got = tg[(tg["shift"] == key) & (tg["T"] == 500)].iloc[0]
            if got.n_null != ref.matched_null_n_seeds:
                print(f"note: {key} null draws {got.n_null} vs "
                      f"{ref.matched_null_n_seeds}; null check skipped")
                continue
            for a, b in (("null_mean", "matched_null_worst_mean"),
                         ("null_min", "matched_null_worst_min"),
                         ("n_null_le_obs", "matched_n_null_le_axis")):
                if not np.isclose(got[a], ref[b], rtol=0, atol=1e-12):
                    bad.append(f"{key} {a}: {got[a]} vs {ref[b]}")
    else:
        print("WARNING: null check skipped")
    if bad:
        sys.exit("sanity check failed:\n  " + "\n  ".join(bad) + "\nStopping.")
    print("sanity checks passed: primary subset and T=500 null reproduce the "
          "existing tables")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/analysis_clean.pkl")
    ap.add_argument("--ds-labels", default="data/ds_labels.pkl")
    ap.add_argument("--ds-labels-ifo", default="data/ds_labels_ifo.pkl",
                    help="Dawid-Skene labels with a per-detector class prior")
    ap.add_argument("--results", default="results")
    ap.add_argument("--grid", default="100,200,300,500,750,1000",
                    help="eligibility thresholds T (calibration and test)")
    ap.add_argument("--conf", default="0.5,0.7,0.9",
                    help="ds_conf22 cut-offs of the subset variants")
    ap.add_argument("--null-seeds", type=int, default=200,
                    help="axis-matched re-splits (seeds 0..N-1)")
    ap.add_argument("--tag", default="rev_C11")
    ap.add_argument("--check-table1", default="results/rev_C1_table1.csv")
    ap.add_argument("--check-null", default="results/rev_C1_null_vs_axes.csv")
    ap.add_argument("--skip-tgrid", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.results, exist_ok=True)
    pre = os.path.join(args.results, args.tag + "_")

    print("== dsvar ==")
    dv = run_dsvar(args)
    df = load_agree(args.data, args.ds_labels, 5, 0.8)
    grids = [int(x) for x in args.grid.split(",")]
    if 500 not in grids:
        grids.append(500)
    print("== reverse ==")
    rv, rvp = run_reverse(df)
    print(rv.to_string())
    if not args.skip_tgrid:
        print("== tgrid ==")
        tg, tn = run_tgrid(df, grids, args.null_seeds, args.results)
        sanity(args, tg, dv)
        tg.to_csv(pre + "tgrid.csv", index=False)
        tn.to_csv(pre + "tgrid_null.csv", index=False)
        print(tg[["shift", "T", "m_eligible", "worst_class", "worst_cov",
                  "null_mean", "null_min", "n_null_le_obs", "perm_p"]]
              .to_string())
    dv.to_csv(pre + "dsvar.csv", index=False)
    rv.to_csv(pre + "reverse.csv", index=False)
    rvp.to_csv(pre + "reverse_perclass.csv", index=False)
    print(f"wrote {pre}*.csv")


if __name__ == "__main__":
    main()
