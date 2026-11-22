"""
Independent verification of o3_validity.py.

Written by the E2 verifier. It does NOT import o3_validity.py: the agreement
subset, the day regime, the Mondrian quantile and the calibration+test
bootstrap are re-implemented here from their definitions, so that agreement
with E2's numbers is evidence and not a re-run of the same code.

Checks, in order:
  1  agreement subset rebuilt from the filter definitions (expect 166,768)
  2  day regime statistic recomputed from its definition; first B day per
     detector; agreement with results/rev_E2_regime_days.csv
  3  O3a -> O3b Mondrian (A = 1 - f_y, ceil((n+1)(1-alpha)), <=, NaN when
     unattainable): full, per detector, both-sides-regime-A, the test-regime
     split and the 2 x 2 (regime x day scattered-light share)
  4  a score-version test that uses NO ml_label / ml_confidence field: the
     daily rate at which the deposited scores saturate (max22 > 0.999) on
     glitches the volunteers label as stable non-scattering classes, with a
     single change-point search per detector
  5  are E2's O3a "regime B" days the newer version? (D recall by period)
  6  regime B split by calendar month x environment: is the quiet-day
     shortfall a version effect or later-O3b drift under the same version?
  7  regime A split before / after the 2019-11-08 scattered-light surge
  8  share of the Table 1 shortfall associated with the regime-B period under
     three counterfactuals (E2's, environment-standardised, post-surge A)

Only the focus class gets bootstrap CIs (calibration resampled within the
class and the test set resampled each replicate, 500 by default).

Clean-sample additions (tag C3), still without importing
o3_validity.py:
  * the expected agreement-subset size follows --data (166,768 for
    analysis.pkl, 150,661 for analysis_clean.pkl) unless --expect-rows is
    given (0 disables the check);
  * every Mondrian cell records the marginal under the three conventions for
    unattainable thresholds: (I) infinite threshold (primary), (R) refusal
    counted as a miss, (S) served-only (reference), and the focus class's
    coverage under (I) and (R) when its threshold is unattainable;
  9  score version by DATE from the D-only change point of check 4 (O3a and
     O3b days before it = older version; O3b from it on = newer): share of
     O3b test rows on the newer version, and O3a -> O3b with the version held
     fixed on both sides, per detector, by surge period x environment (older
     version) and by year x environment (newer version);
  10 check 8's counterfactual shares with the D-only version in place of the
     D-vs-M day regime.

Usage:
    OMP_NUM_THREADS=2 python3 rev_E2V_verify.py --seed 0
    OMP_NUM_THREADS=2 python3 rev_E2V_verify.py --data data/analysis_clean.pkl \\
        --e2-regime-days results/rev_C3_regime_days.csv \\
        --prefix rev_C3_verify --seed 0
Outputs: results/<prefix>_checks.csv, results/<prefix>_donly_daily.csv
(default prefix rev_E2V, the uncleaned-table run).
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

from cp_shift import CLASSES_22      # the class list only

GPS_EPOCH = pd.Timestamp("1980-01-06")
GPS_MINUS_UTC = 18
STABLE = ["Blip", "Koi_Fish", "Extremely_Loud", "No_Glitch", "Whistle",
          "Low_Frequency_Burst", "Tomte"]
# Agreement-subset size per input table (cp_shift.py --truth agree filters).
EXPECT_ROWS = {"analysis.pkl": 166768, "analysis_clean.pkl": 150661}
SURGE = pd.Timestamp("2019-11-08")
YEAR = pd.Timestamp("2020-01-01")


def qhat(nc, alpha):
    """ceil((n+1)(1-alpha))-th smallest; NaN if unattainable (never clamped)."""
    nc = np.sort(nc)
    n = len(nc)
    j = int(np.ceil((n + 1) * (1 - alpha)))
    return np.nan if (n == 0 or j > n) else nc[j - 1]


def true_nc(d, idx):
    y = d.vol_label.map(idx).to_numpy()
    s = d[CLASSES_22].to_numpy(float)
    return 1.0 - s[np.arange(len(d)), y], y


def mondrian(cal, test, alpha, idx):
    cnc, cy = true_nc(cal, idx)
    tnc, ty = true_nc(test, idx)
    q = np.array([qhat(cnc[cy == k], alpha) for k in range(22)])
    qy = q[ty]
    ok = ~np.isnan(qy)
    hit = np.zeros(len(ty), bool)
    hit[ok] = tnc[ok] <= qy[ok]
    return q, cnc, cy, tnc, ty, hit, ok


def focus_ci(cnc_k, tnc_k, alpha, B, rng):
    out = np.empty(B)
    for b in range(B):
        qq = qhat(cnc_k[rng.integers(0, len(cnc_k), len(cnc_k))], alpha)
        tt = tnc_k[rng.integers(0, len(tnc_k), len(tnc_k))]
        out[b] = (tt <= qq).mean() if not np.isnan(qq) else np.nan
    return np.nanpercentile(out, [2.5, 97.5])


def agreement_mask(m, verbose=False):
    """The agreement-subset filters of cp_shift.py --truth agree, in order."""
    steps = [("ds_scoreable", m.ds_scoreable.astype(bool)),
             ("vol_label == ds_label22", m.vol_label == m.ds_label22),
             ("vol_votes >= 5", m.vol_votes >= 5),
             ("vol_frac >= 0.8", m.vol_frac >= 0.8),
             ("vol_label in 22", m.vol_label.isin(CLASSES_22))]
    keep = pd.Series(True, index=m.index)
    for name, cond in steps:
        n0 = int(keep.sum())
        keep &= cond
        if verbose:
            print(f"  {name:26s} dropped {n0 - int(keep.sum()):>8,}  "
                  f"remain {int(keep.sum()):,}")
    return keep


def add_day_key(d):
    t = GPS_EPOCH + pd.to_timedelta(d.event_time - GPS_MINUS_UTC, unit="s")
    d["day"] = t.dt.floor("D")
    d["key"] = d.ifo.astype(str) + "|" + d.event_time.map(repr)
    return d


def change_point(x, w):
    best = (np.inf, None)
    for j in range(2, len(x) - 1):
        a, b = slice(0, j), slice(j, None)
        sse = (w[a] * (x[a] - np.average(x[a], weights=w[a])) ** 2).sum() + \
            (w[b] * (x[b] - np.average(x[b], weights=w[b])) ** 2).sum()
        best = min(best, (sse, j))
    return best[1]


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/analysis.pkl")
    ap.add_argument("--ds-labels", default="data/ds_labels.pkl")
    ap.add_argument("--e2-regime-days", default="results/rev_E2_regime_days.csv")
    ap.add_argument("--compare-data", "--first-round-data",
                    dest="first_round_data", metavar="PKL", default=None,
                    help="check 11: the uncleaned table (data/analysis.pkl) "
                         "to compare the older-version focus cell against")
    ap.add_argument("--results", default="results")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--bootstrap", type=int, default=500)
    ap.add_argument("--focus-class", default="Low_Frequency_Lines")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--expect-rows", type=int, default=None,
                    help="agreement-subset size to insist on (0 disables; "
                         "default follows --data)")
    ap.add_argument("--prefix", default="rev_E2V",
                    help="outputs are results/<prefix>_checks.csv and "
                         "results/<prefix>_donly_daily.csv")
    args = ap.parse_args()
    if args.expect_rows is None:
        base = os.path.basename(args.data)
        if base not in EXPECT_ROWS:
            sys.exit(f"No expected row count for {base}; pass --expect-rows "
                     "(0 disables). Stopping.")
        args.expect_rows = EXPECT_ROWS[base]
    os.makedirs(args.results, exist_ok=True)
    K, a = args.focus_class, args.alpha
    idx = {c: i for i, c in enumerate(CLASSES_22)}
    KI = idx[K]
    rng = np.random.default_rng(args.seed)
    rows = []

    def rec(check, det, cell, n, value, lo=np.nan, hi=np.nan, note=""):
        rows.append({"check": check, "detector": det, "cell": cell, "n": n,
                     "value": value, "ci_lo": lo, "ci_hi": hi, "note": note,
                     "seed": args.seed, "alpha": a})

    # ---- 1. agreement subset
    full = pd.read_pickle(args.data)
    print(f"rows in analysis table: {len(full):,}")
    ds = pd.read_pickle(args.ds_labels)
    m = full.merge(ds[["gravityspy_id", "ds_label22", "ds_scoreable"]],
                   on="gravityspy_id", how="inner")
    print(f"joined DS labels: {len(m):,}")
    keep = agreement_mask(m, verbose=True)
    ag = m[keep].copy()
    rec("1_agreement_subset_rows", "both", "all", len(ag), len(ag),
        note=f"data={args.data}")
    for ifo, nn in ag.groupby("ifo").size().items():
        rec("1_agreement_subset_rows", ifo, "all", int(nn), int(nn))
    print("  by ifo: " + ", ".join(f"{i} {n:,}" for i, n in
                                   ag.groupby("ifo").size().items()))
    if args.expect_rows and len(ag) != args.expect_rows:
        sys.exit(f"agreement subset {len(ag):,} != {args.expect_rows:,} "
                 f"expected for {args.data}. Stopping.")
    if ag.gravityspy_id.duplicated().any():
        sys.exit("duplicated gravityspy_id in agreement subset. Stopping.")

    for d in (full, ag):
        t = GPS_EPOCH + pd.to_timedelta(d.event_time - GPS_MINUS_UTC, unit="s")
        d["day"] = t.dt.floor("D")

    # ---- 2. day regime from its definition
    o3 = full[full.run.isin(["O3a", "O3b"])].copy()
    ml = o3.ml_label.astype(str)
    in22 = ml.isin(CLASSES_22).to_numpy()
    sc = o3[CLASSES_22].to_numpy(float)
    at = np.full(len(o3), np.nan)
    ii = np.flatnonzero(in22)
    at[ii] = sc[ii, ml[in22].map(idx).to_numpy().astype(int)]
    with np.errstate(divide="ignore", invalid="ignore"):
        S = o3.ml_confidence.to_numpy() / at
    o3["band"] = (S >= 0.95) & (S <= 1.05)
    o3["sat"] = sc.max(axis=1) > 0.999
    q = o3[in22 & ~ml.isin(["Scattered_Light", K]).to_numpy()
           & (o3.ml_confidence >= 0.99).to_numpy()]
    r = q.groupby(["ifo", "day"]).agg(nr=("band", "size"), r=("band", "mean"))
    env = o3.groupby(["ifo", "day"]).agg(
        sl=("ml_label", lambda s: float((s.astype(str) == "Scattered_Light")
                                        .mean())),
        run=("run", "first"))
    reg = env.join(r, how="left")
    reg.loc[reg.nr.fillna(0) < 20, "r"] = np.nan
    reg["regime"] = np.where(reg.r.isna(), "unknown",
                             np.where(reg.r >= 0.6, "B", "A"))
    e2 = pd.read_csv(args.e2_regime_days, parse_dates=["day"]).set_index(
        ["ifo", "day"])
    agree = (e2.regime.reindex(reg.index) == reg.regime).mean()
    print(f"day-regime labels identical to E2's file: {agree:.4f} of "
          f"{len(reg)} detector-days")
    rec("2_regime_label_agreement_with_E2", "both", "all", len(reg), agree)
    for ifo in ["H1", "L1"]:
        g = reg.loc[ifo]
        fb = g[(g.run == "O3b") & (g.regime == "B")].index.min()
        rec("2_first_B_day_O3b", ifo, fb.date().isoformat(),
            int(((g.run == "O3b") & (g.regime == "B")).sum()), np.nan)
        print(f"  {ifo}: first O3b regime-B day {fb.date()}")

    ag = ag.join(reg[["sl", "regime"]], on=["ifo", "day"])
    A_, B_ = ag[ag.run == "O3a"], ag[ag.run == "O3b"]
    print(f"O3a rows {len(A_):,}; O3b rows {len(B_):,}; O3b by regime: "
          + ", ".join(f"{k} {v:,}" for k, v in B_.regime.value_counts().items()))

    # ---- 3. Mondrian on E2's subsets
    def mond(name, cal, test, det="both", cell="", check="3_"):
        if len(cal) == 0 or len(test) == 0:
            print(f"  {name:28s} {det:4s} {cell:22s} empty side (cal "
                  f"{len(cal):,}, test {len(test):,}); recorded as NaN")
            rec(check + name, det, cell, 0, np.nan, note="empty side")
            return np.nan, 0
        qv, cnc, cy, tnc, ty, hit, ok = mondrian(cal, test, a, idx)
        ck, tk = cnc[cy == KI], tnc[ty == KI]
        served_k = not np.isnan(qv[KI])
        # (R): no threshold -> miss; (I): no threshold -> covered
        cov = (tk <= qv[KI]).mean() if len(tk) else np.nan
        cov_I = cov if served_k else (1.0 if len(tk) else np.nan)
        lo, hi = (focus_ci(ck, tk, a, args.bootstrap, rng)
                  if (len(tk) and served_k) else (np.nan, np.nan))
        mS = hit[ok].mean() if ok.any() else np.nan
        mR = hit.mean()
        mI = (hit | ~ok).mean()
        print(f"  {name:28s} {det:4s} {cell:22s} cal {len(cal):6,} test "
              f"{len(test):6,} marg I/R/S {mI:.4f}/{mR:.4f}/{mS:.4f} | {K} "
              f"{len(ck):,}/{len(tk):,} {cov:.4f} [{lo:.3f}, {hi:.3f}]"
              + ("" if served_k else " (no finite threshold)"))
        rec(check + name, det, cell, len(tk), cov, lo, hi,
            f"n_cal_focus={len(ck)}; marginal={mS:.4f}; marginal_I={mI:.4f}; "
            f"marginal_R={mR:.4f}; unservable_frac={(~ok).mean():.4f}; "
            f"focus_served={served_k}; focus_cov_I={cov_I:.4f}; "
            f"n_cal={len(cal)}; n_test={len(test)}")
        return cov, len(tk)

    print("\n3. O3a -> O3b Mondrian")
    mond("all", A_, B_)
    for det in ["H1", "L1"]:
        mond("all", A_[A_.ifo == det], B_[B_.ifo == det], det)
    mond("regime_A_both_sides", A_[A_.regime == "A"], B_[B_.regime == "A"])
    mond("test_regime_A", A_, B_[B_.regime == "A"])
    mond("test_regime_B", A_, B_[B_.regime == "B"])
    cells = {}
    for rg in "AB":
        for envn, cond in (("quiet", B_.sl <= 0.2), ("SL", B_.sl > 0.2)):
            cells[(rg, envn)] = mond("2x2", A_, B_[(B_.regime == rg) & cond],
                                     "both", f"{rg}_{envn}")

    # ---- 4. D-only version test
    print("\n4. D-only saturation step (volunteer-stable classes)")
    st = ag[ag.run.isin(["O3a", "O3b"]) & ag.vol_label.isin(STABLE)].copy()
    st["sat"] = st[CLASSES_22].to_numpy(float).max(axis=1) > 0.999
    daily = st.groupby(["ifo", "day"]).agg(n=("sat", "size"),
                                           sat=("sat", "mean"),
                                           regime=("regime", "first"),
                                           run=("run", "first")).reset_index()
    daily.to_csv(os.path.join(args.results, f"{args.prefix}_donly_daily.csv"),
                 index=False)
    change = {}
    for ifo in ["H1", "L1"]:
        x = daily[(daily.ifo == ifo) & (daily.n >= 10)].sort_values("day")
        j = change_point(x.sat.to_numpy(float), x.n.to_numpy(float))
        mb = np.average(x.sat[:j], weights=x.n[:j])
        ma = np.average(x.sat[j:], weights=x.n[j:])
        change[ifo] = x.day.iloc[j]
        print(f"  {ifo}: change point (first day after) "
              f"{x.day.iloc[j].date()}  before {mb:.3f}  after {ma:.3f}  "
              f"({len(x)} days with >= 10 volunteer-stable glitches; last "
              f"day before {x.day.iloc[j - 1].date()})")
        rec("4_Donly_saturation_changepoint", ifo,
            x.day.iloc[j].date().isoformat(), len(x), ma - mb, mb, ma,
            "value = after - before; ci_lo/ci_hi hold before/after means; "
            f"last_day_before={x.day.iloc[j - 1].date().isoformat()}")
        # 4b. Is there a step of comparable size inside O3a? Best split of the
        # O3a days alone, and the same split with the class mix held at the
        # earlier side's mix (per-class saturation, reweighted), so a change
        # of class composition is not read as a change of score function.
        xa = x[x.run == "O3a"]
        ja = change_point(xa.sat.to_numpy(float), xa.n.to_numpy(float))
        da = xa.day.iloc[ja]
        g = st[(st.ifo == ifo) & (st.run == "O3a")]
        e, l_ = g[g.day < da], g[g.day >= da]
        pe = e.vol_label.value_counts(normalize=True)
        sl_ = l_.groupby("vol_label").sat.mean().reindex(pe.index)
        std_late = float((pe * sl_).sum() / pe[sl_.notna()].sum())
        print(f"     O3a only: best split {da.date()}  before "
              f"{e.sat.mean():.3f}  after {l_.sat.mean():.3f}  after at the "
              f"earlier class mix {std_late:.3f}; max single O3a day "
              f"{xa.sat.max():.3f}")
        rec("4b_Donly_O3a_only_split", ifo, da.date().isoformat(), len(xa),
            l_.sat.mean() - e.sat.mean(), e.sat.mean(), l_.sat.mean(),
            f"after_at_earlier_class_mix={std_late:.4f}; "
            f"max_single_O3a_day={xa.sat.max():.4f}; "
            "ci_lo/ci_hi hold before/after (unweighted by day)")

    # ---- 5. are O3a 'B' days the newer version?
    print("\n5. D / M recall by period")
    sub = ag[ag.run.isin(["O3a", "O3b"])].copy()
    sub["period"] = sub.run + "_" + sub.regime
    for k in ["Extremely_Loud", "No_Glitch", "Koi_Fish"]:
        for p, g in sub[sub.vol_label == k].groupby("period"):
            if len(g) < 30:
                continue
            dr = (g.argmax22.astype(str) == k).mean()
            mr = (g.ml_label.astype(str) == k).mean()
            print(f"  {k:16s} {p:12s} n {len(g):5,}  D {dr:.3f}  M {mr:.3f}")
            rec("5_recall_D", "both", f"{k}|{p}", len(g), dr)
            rec("5_recall_M", "both", f"{k}|{p}", len(g), mr)

    # ---- 6. regime B by period x environment
    print("\n6. Regime B: early (to 2019-12-31) vs late (2020) x environment")
    late = B_.day >= pd.Timestamp("2020-01-01")
    for det in ["both", "H1", "L1"]:
        ca = A_ if det == "both" else A_[A_.ifo == det]
        tb = B_ if det == "both" else B_[B_.ifo == det]
        lt = late if det == "both" else late[B_.ifo == det]
        for per, pm in (("early", ~lt), ("late", lt)):
            for envn, em in (("quiet", tb.sl <= 0.2), ("SL", tb.sl > 0.2)):
                mond("B_by_period_env", ca, tb[(tb.regime == "B") & pm & em],
                     det, f"B_{per}_{envn}")
        mond("A_SL_vs_B_SL_Nov", ca, tb[(tb.regime == "B") & (tb.sl > 0.2)
                                        & (tb.day < pd.Timestamp("2019-12-01"))],
             det, "B_SL_Nov2019")
    tk = B_[(B_.vol_label == K)]
    for per, pm in (("early", tk.day < pd.Timestamp("2020-01-01")),
                    ("late", tk.day >= pd.Timestamp("2020-01-01"))):
        g = tk[pm & (tk.regime == "B") & (tk.sl <= 0.2)]
        for f, col, lab in (("D_calls_SL", "argmax22", "Scattered_Light"),
                            ("M_calls_SL", "ml_label", "Scattered_Light"),
                            ("M_calls_focus", "ml_label", K)):
            v = (g[col].astype(str) == lab).mean()
            rec("6_quiet_B_" + f, "both", per, len(g), v)
            print(f"  quiet B {per:5s} {f:14s} {v:.3f} (n {len(g):,})")

    # ---- 7. regime A before / after the surge
    print("\n7. Regime A, before / after 2019-11-08")
    post = B_.day >= pd.Timestamp("2019-11-08")
    for per, pm in (("pre_surge", ~post), ("post_surge", post)):
        for envn, em in (("quiet", B_.sl <= 0.2), ("SL", B_.sl > 0.2)):
            g = B_[(B_.regime == "A") & pm & em]
            if (g.vol_label == K).sum() >= 20:
                cells[("A", envn, per)] = mond("A_by_surge", A_, g, "both",
                                               f"A_{per}_{envn}")

    # ---- 8. counterfactual shares
    print("\n8. Share of the Table 1 shortfall associated with regime-B days")
    n = {c: cells[c][1] for c in cells}
    cv = {c: cells[c][0] for c in cells}
    nA = n[("A", "quiet")] + n[("A", "SL")]
    nB = n[("B", "quiet")] + n[("B", "SL")]
    covA = (cv[("A", "quiet")] * n[("A", "quiet")]
            + cv[("A", "SL")] * n[("A", "SL")]) / nA
    covB = (cv[("B", "quiet")] * n[("B", "quiet")]
            + cv[("B", "SL")] * n[("B", "SL")]) / nB
    obs = (covA * nA + covB * nB) / (nA + nB)
    cf = {
        "E2_B_days_at_A_days_rate": covA,
        "env_standardised_A_rates": (cv[("A", "quiet")] * n[("B", "quiet")]
                                     + cv[("A", "SL")] * n[("B", "SL")]) / nB,
        "env_standardised_post_surge_A_rates": (
            cv[("A", "quiet", "post_surge")] * n[("B", "quiet")]
            + cv[("A", "SL", "post_surge")] * n[("B", "SL")]) / nB,
    }
    rec("8_observed_full_run", "both", "all", nA + nB, obs)
    for name, cB in cf.items():
        full_cf = (covA * nA + cB * nB) / (nA + nB)
        part = full_cf - obs
        print(f"  {name:38s} counterfactual {full_cf:.4f}  B-associated part "
              f"{part:.4f} = {part / (1 - a - obs):.2f} of {1 - a - obs:.4f}")
        rec("8_B_associated_part", "both", name, nA + nB, part,
            note=f"share_of_shortfall={part / (1 - a - obs):.3f}; "
                 f"counterfactual_full_run={full_cf:.4f}")

    # ---- 9. score version by date, from check 4's D-only change points
    print("\n9. Score version by date (D-only change point of check 4)")
    ch = ag.ifo.map(change)
    ag["version"] = np.where(ag.run.isin(["O1", "O2"]), "O1O2",
                             np.where((ag.run == "O3b") & (ag.day >= ch),
                                      "new", "old"))
    A_, B_ = ag[ag.run == "O3a"], ag[ag.run == "O3b"]
    if (A_.version != "old").any():
        sys.exit("O3a row labelled newer version. Stopping.")
    for det in ["both", "H1", "L1"]:
        tb = B_ if det == "both" else B_[B_.ifo == det]
        nn = int((tb.version == "new").sum())
        print(f"  {det}: O3b test rows on the newer version {nn:,} of "
              f"{len(tb):,} ({nn / len(tb):.4f}); {K} "
              f"{int(((tb.version == 'new') & (tb.vol_label == K)).sum()):,} "
              f"of {int((tb.vol_label == K).sum()):,}")
        rec("9_frac_O3b_test_rows_new_version", det, "all", len(tb),
            nn / len(tb), note=f"n_new={nn}")
        rec("9_frac_O3b_focus_rows_new_version", det, "all",
            int((tb.vol_label == K).sum()),
            ((tb.version == "new") & (tb.vol_label == K)).sum()
            / max(1, (tb.vol_label == K).sum()))
    vcells = {}
    for det in ["both", "H1", "L1"]:
        ca = A_ if det == "both" else A_[A_.ifo == det]
        tb = B_ if det == "both" else B_[B_.ifo == det]
        mond("v_all", ca, tb, det, "all", "9_")
        vcells[(det, "old")] = mond("v_old_both_sides", ca,
                                    tb[tb.version == "old"], det, "old", "9_")
        vcells[(det, "new")] = mond("v_new_test", ca, tb[tb.version == "new"],
                                    det, "new", "9_")
    for envn, em in (("quiet", B_.sl <= 0.2), ("SL", B_.sl > 0.2)):
        vcells[("old", envn)] = mond("v_old_env", A_,
                                     B_[(B_.version == "old") & em], "both",
                                     f"old_{envn}", "9_")
        vcells[("new", envn)] = mond("v_new_env", A_,
                                     B_[(B_.version == "new") & em], "both",
                                     f"new_{envn}", "9_")
        for per, pm in (("pre_surge", B_.day < SURGE),
                        ("post_surge", B_.day >= SURGE)):
            vcells[("old", envn, per)] = mond(
                "v_old_surge_env", A_, B_[(B_.version == "old") & pm & em],
                "both", f"old_{per}_{envn}", "9_")
        for per, pm in (("2019", B_.day < YEAR), ("2020", B_.day >= YEAR)):
            vcells[("new", envn, per)] = mond(
                "v_new_year_env", A_, B_[(B_.version == "new") & pm & em],
                "both", f"new_{per}_{envn}", "9_")
    for per, pm in (("pre_surge", B_.day < SURGE),
                    ("post_surge", B_.day >= SURGE)):
        mond("v_old_surge", A_, B_[(B_.version == "old") & pm], "both",
             f"old_{per}", "9_")
    for per, pm in (("2019", B_.day < YEAR), ("2020", B_.day >= YEAR)):
        mond("v_new_year", A_, B_[(B_.version == "new") & pm], "both",
             f"new_{per}", "9_")
    for det in ["H1", "L1"]:
        ca, tb = A_[A_.ifo == det], B_[B_.ifo == det]
        mond("v_new_year_env", ca, tb[(tb.version == "new")
                                      & (tb.day >= YEAR) & (tb.sl <= 0.2)],
             det, "new_2020_quiet", "9_")
    # Agreement of the D-only version with the D-vs-M day regime on O3b days
    dd = B_.drop_duplicates(["ifo", "day"])
    known = dd.regime != "unknown"
    agree_v = ((dd.version == "new") == (dd.regime == "B"))[known].mean()
    print(f"  O3b detector-days where D-only version and D-vs-M regime agree: "
          f"{agree_v:.4f} of {int(known.sum())} with a known regime")
    rec("9_version_vs_regime_day_agreement_O3b", "both", "all",
        int(known.sum()), agree_v)

    # ---- 10. check 8's counterfactuals with the D-only version
    print("\n10. Share of the Table 1 shortfall in the newer-version period")
    nv = {c: vcells[c][1] for c in vcells}
    cvv = {c: vcells[c][0] for c in vcells}
    nO = nv[("old", "quiet")] + nv[("old", "SL")]
    nN = nv[("new", "quiet")] + nv[("new", "SL")]
    covO = (cvv[("old", "quiet")] * nv[("old", "quiet")]
            + cvv[("old", "SL")] * nv[("old", "SL")]) / nO
    covN = (cvv[("new", "quiet")] * nv[("new", "quiet")]
            + cvv[("new", "SL")] * nv[("new", "SL")]) / nN
    obs = (covO * nO + covN * nN) / (nO + nN)
    cf = {"new_days_at_old_days_rate": covO,
          "env_standardised_old_rates": (
              cvv[("old", "quiet")] * nv[("new", "quiet")]
              + cvv[("old", "SL")] * nv[("new", "SL")]) / nN,
          "env_standardised_post_surge_old_rates": (
              cvv[("old", "quiet", "post_surge")] * nv[("new", "quiet")]
              + cvv[("old", "SL", "post_surge")] * nv[("new", "SL")]) / nN}
    rec("10_observed_full_run", "both", "all", nO + nN, obs)
    print(f"  observed full run {obs:.4f} (old-version test {covO:.4f} on "
          f"{nO:,}, newer-version test {covN:.4f} on {nN:,})")
    for name, cN in cf.items():
        full_cf = (covO * nO + cN * nN) / (nO + nN)
        part = full_cf - obs
        print(f"  {name:38s} counterfactual {full_cf:.4f}  newer-version part "
              f"{part:.4f} = {part / (1 - a - obs):.2f} of {1 - a - obs:.4f}")
        rec("10_new_version_period_part", "both", name, nO + nN, part,
            note=f"share_of_shortfall={part / (1 - a - obs):.3f}; "
                 f"counterfactual_full_run={full_cf:.4f}")

    # ---- 11. what the cleaning changed in the older-version focus cell
    if args.first_round_data:
        print(f"\n11. {args.first_round_data} vs {args.data}: O3b {K} by "
              "score version")
        m0 = pd.read_pickle(args.first_round_data).merge(
            ds[["gravityspy_id", "ds_label22", "ds_scoreable"]],
            on="gravityspy_id", how="inner")
        a0 = add_day_key(m0[agreement_mask(m0)].copy())
        print(f"  comparison-table agreement subset {len(a0):,} rows")
        mo3 = add_day_key(m[m.run.isin(["O3a", "O3b"])].copy())
        B_ = add_day_key(B_.copy())

        def vers(d):
            return np.where((d.run == "O3b") & (d.day >= d.ifo.map(change)),
                            "new", "old")
        a0["version"] = vers(a0)
        mo3["version"] = vers(mo3)
        A0, B0 = a0[a0.run == "O3a"], a0[a0.run == "O3b"]
        # O3b test rows: surplus re-upload copies inside the comparison-table
        # agreement subset, and glitches that leave it altogether because
        # their most-voted copy fails the filters.
        kb0, kb1 = set(B0.key), set(B_.key)
        surplus = len(B0) - len(kb0)
        gone = len(kb0 - kb1)
        print(f"  O3b agreement rows: comparison table {len(B0):,}, this data "
              f"{len(B_):,}; surplus re-upload copies {surplus:,} "
              f"({surplus / len(B0):.4f} of comparison-table rows); glitches whose "
              f"kept copy fails the filters {gone:,}; glitches new to the "
              f"subset {len(kb1 - kb0):,}")
        rec("11_O3b_rows", "both", "first_round", len(B0), len(B0))
        rec("11_O3b_rows", "both", "this_data", len(B_), len(B_))
        rec("11_O3b_surplus_reupload_copies", "both", "first_round", len(B0),
            surplus / len(B0), note=f"n={surplus}")
        rec("11_O3b_glitches_leaving_subset", "both", "first_round",
            len(kb0), gone / len(kb0), note=f"n={gone}")
        rec("11_O3b_glitches_new_to_subset", "both", "this_data", len(kb1),
            len(kb1 - kb0))
        q0 = qhat(1 - A0.loc[A0.vol_label == K, K].to_numpy(float), a)
        q1 = qhat(1 - A_.loc[A_.vol_label == K, K].to_numpy(float), a)
        rec("11_focus_threshold_O3a", "both", "first_round", int(
            (A0.vol_label == K).sum()), q0)
        rec("11_focus_threshold_O3a", "both", "this_data", int(
            (A_.vol_label == K).sum()), q1)
        print(f"  O3a {K} threshold: comparison table {q0:.4f}, this data {q1:.4f}")
        for v in ("old", "new"):
            t0 = B0[(B0.version == v) & (B0.vol_label == K)]
            t1 = B_[(B_.version == v) & (B_.vol_label == K)]
            k0, k1 = set(t0.key), set(t1.key)
            lost = k0 - k1
            fr = t0[t0.key.isin(lost)].drop_duplicates("key")
            kept = mo3[mo3.key.isin(lost)]
            hit = lambda t, qq: float((1 - t[K].to_numpy(float) <= qq).mean())
            u0 = t0.drop_duplicates("key")
            vals = {
                "first_round_rows": (len(t0), np.nan),
                "first_round_unique_glitches": (len(k0), hit(u0, q0)),
                "first_round_rows_cov_thr_first": (len(t0), hit(t0, q0)),
                "this_rows_cov_thr_this": (len(t1), hit(t1, q1)),
                "this_rows_cov_thr_first": (len(t1), hit(t1, q0)),
                "first_round_rows_cov_thr_this": (len(t0), hit(t0, q1)),
                "glitches_kept": (len(k0 & k1), np.nan),
                "glitches_lost_cov_thr_first": (len(lost), hit(fr, q0)
                                                if len(fr) else np.nan),
                "lost_kept_copy_vol_frac_lt_0.8": (
                    len(kept), float((kept.vol_frac < 0.8).mean())
                    if len(kept) else np.nan),
                "lost_kept_copy_vol_frac_median": (
                    len(kept), float(kept.vol_frac.median())
                    if len(kept) else np.nan),
                "lost_kept_copy_vol_label_is_SL": (
                    len(kept), float((kept.vol_label.astype(str)
                                      == "Scattered_Light").mean())
                    if len(kept) else np.nan),
                "lost_M_label_is_SL": (
                    len(fr), float((fr.ml_label.astype(str)
                                    == "Scattered_Light").mean())
                    if len(fr) else np.nan),
                "lost_H1_share": (len(fr), float((fr.ifo == "H1").mean())
                                  if len(fr) else np.nan),
            }
            for nm, (nn, vv) in vals.items():
                rec("11_" + nm, "both", v, nn, vv)
            print(f"  {v}: comparison table {len(t0):,} rows = {len(k0):,} "
                  f"glitches (cov {hit(t0, q0):.4f} by row, {hit(u0, q0):.4f} "
                  f"by glitch); this data {len(t1):,} (cov {hit(t1, q1):.4f}; "
                  f"{hit(t1, q0):.4f} at the comparison-table threshold). "
                  f"{len(lost):,} glitches drop out: they cover "
                  f"{vals['glitches_lost_cov_thr_first'][1]:.3f}; their "
                  f"kept copy has vol_frac < 0.8 for "
                  f"{vals['lost_kept_copy_vol_frac_lt_0.8'][1]:.3f} (median "
                  f"{vals['lost_kept_copy_vol_frac_median'][1]:.3f}), "
                  f"plurality Scattered_Light for "
                  f"{vals['lost_kept_copy_vol_label_is_SL'][1]:.3f}; M calls "
                  f"{vals['lost_M_label_is_SL'][1]:.3f} Scattered_Light")
        # Sensitivity: de-duplicate AFTER the agreement filter (one row per
        # glitch among copies that pass, most votes then smallest id), instead
        # of clean_sample.py's rule (most-voted copy first, then filter). O3
        # only: the O3 scores have no classifier-training overlap.
        alt = (a0[a0.run.isin(["O3a", "O3b"])]
               .sort_values(["key", "vol_votes", "gravityspy_id"],
                            ascending=[True, False, True])
               .drop_duplicates("key"))
        print(f"  dedup-after-filter O3 sample: {len(alt):,} rows (this data "
              f"O3: {int(ag.run.isin(['O3a', 'O3b']).sum()):,})")
        Aa, Ba = alt[alt.run == "O3a"], alt[alt.run == "O3b"]
        mond("dedup_after_filter_all", Aa, Ba, "both", "all", "11_")
        for v in ("old", "new"):
            mond("dedup_after_filter_v", Aa, Ba[Ba.version == v], "both", v,
                 "11_")

    out = pd.DataFrame(rows)
    p = os.path.join(args.results, f"{args.prefix}_checks.csv")
    out.to_csv(p, index=False)
    print(f"\nWrote {p} ({len(out)} rows) and "
          f"{os.path.join(args.results, args.prefix + '_donly_daily.csv')}")


if __name__ == "__main__":
    main()
