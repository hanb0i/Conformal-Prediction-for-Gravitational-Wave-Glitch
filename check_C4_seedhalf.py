"""
Target-label budgets per half of the seeds (check on transfer_curve.py, C4).

transfer_curve.py's --collect step summarises each label-budget setting by the
smallest number of target labels n at which the ten-seed mean marginal
coverage is within TOL = 0.005 of 1 - alpha (two-sided) and fewer than 1% of
test points lack a finite threshold. It reports that "first" n for all ten
seeds and for seeds 0-4 and 5-9, the "stable" n (smallest n from which every
larger grid n also meets the criterion) for all ten seeds only, and each
seed's own first n.

This script recomputes all of those from stage 20's cells
(results/rev_C4_tc_<setting>.csv: marginal_all under (R), marginal_inf under
(I), unservable_frac), adds the stable n for each half of the seeds, and stops
unless the shared columns equal results/rev_C4_budget_summary.csv
(nstar2_mean, nstar2_stable, nstar2_half1, nstar2_half2, nstar2_seed_values).
Strategies: target_only and target_first.

Columns: first_/stable_ for all seeds ('all'), seeds 0-4 ('h1') and seeds 5-9
('h2'); empty where no grid n meets the criterion. per_seed_first lists each
seed's first n, ';'-separated, 'never' where none does.

Usage (from the repo root; needs stage 20's outputs):
    python3 check_C4_seedhalf.py
Output: <out-dir>/rev_C4V_seedhalf_budgets.csv, one row per setting x
convention x strategy.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

# setting tag -> (alpha, setting name used in rev_C4_budget_summary.csv)
SETTINGS = {"h1l1_a0.1": (0.1, "H1->L1 a0.1"),
            "h1l1_a0.05": (0.05, "H1->L1 a0.05"),
            "h1l1_a0.2": (0.2, "H1->L1 a0.2"),
            "l1h1_a0.1": (0.1, "L1->H1 a0.1"),
            "o3a_o3b_a0.1": (0.1, "O3a->O3b a0.1"),
            "o1_o2_a0.1": (0.1, "O1->O2 a0.1")}
TOL = 0.005
MAX_NOFIN = 0.01
N_SEEDS = 10
HALVES = (("all", range(10)), ("h1", range(5)), ("h2", range(5, 10)))
# rev_C4_tc_*.csv column -> name used below
CELL_COLS = {"marginal_all": "mR", "marginal_inf": "mI",
             "unservable_frac": "nofin"}
OUT_NAME = "rev_C4V_seedhalf_budgets.csv"


def first(ns, ok):
    ns = np.asarray(ns)
    ok = np.asarray(ok, bool)
    return int(ns[ok].min()) if ok.any() else None


def stable(ns, ok):
    ns = np.asarray(ns)
    ok = np.asarray(ok, bool)
    for i in range(len(ns)):
        if ok[i:].all():
            return int(ns[i])
    return None


def load_cells(path):
    v = pd.read_csv(path, keep_default_na=False, na_values=["", "NaN", "nan"])
    need = ["strategy", "n_target", "seed"] + list(CELL_COLS)
    miss = [c for c in need if c not in v.columns]
    if miss:
        sys.exit(f"{path} lacks columns {miss}. Stopping.")
    v = v[need].rename(columns=CELL_COLS)
    if v.duplicated(["strategy", "n_target", "seed"]).any():
        sys.exit(f"{path} has duplicate (strategy, n_target, seed) cells. "
                 "Stopping.")
    return v


def summarise(cells):
    rows = []
    for s, (a, _) in SETTINGS.items():
        v = cells[s]
        tgt = 1 - a
        for conv, col in (("R", "mR"), ("I", "mI")):
            for st in ("target_only", "target_first"):
                d = v[v.strategy == st]
                out = {"setting": s, "conv": conv, "strategy": st}
                for lab, seeds in HALVES:
                    g = d[d.seed.isin(seeds)].groupby("n_target")[
                        [col, "nofin"]].mean().sort_index()
                    ok2 = (np.abs(g[col] - tgt) <= TOL) & (g.nofin < MAX_NOFIN)
                    out[f"first_{lab}"] = first(g.index, ok2)
                    out[f"stable_{lab}"] = stable(g.index, ok2)
                per = []
                for sd in range(N_SEEDS):
                    r = d[d.seed == sd].sort_values("n_target")
                    ok = (np.abs(r[col] - tgt) <= TOL) & (r.nofin < MAX_NOFIN)
                    per.append(first(r.n_target, ok))
                out["per_seed_first"] = per
                rows.append(out)
    return pd.DataFrame(rows)


def compare(b, summary_csv):
    """Mismatches against transfer_curve.py's own budget summary."""
    c4 = pd.read_csv(summary_csv)
    name = {v[1]: k for k, v in SETTINGS.items()}
    c4["s"] = c4.setting.map(name)
    m = b.merge(c4, left_on=["setting", "conv", "strategy"],
                right_on=["s", "convention", "strategy"])
    if len(m) != len(b):
        sys.exit(f"{summary_csv}: matched {len(m)} of {len(b)} rows. "
                 "Stopping.")
    bad = 0
    for _, r in m.iterrows():
        for mine, theirs in (("first_all", "nstar2_mean"),
                             ("stable_all", "nstar2_stable"),
                             ("first_h1", "nstar2_half1"),
                             ("first_h2", "nstar2_half2")):
            x, y = r[mine], r[theirs]
            # "never" is None in one table and NaN in the other
            same = ((pd.isna(x) and pd.isna(y))
                    or (not pd.isna(x) and not pd.isna(y) and x == y))
            if not same:
                bad += 1
                print("MISMATCH", r.setting_x, r.conv, r.strategy, mine, x, y)
        ps = ";".join("never" if p is None else str(p)
                      for p in r.per_seed_first)
        if ps != r.nstar2_seed_values:
            bad += 1
            print("MISMATCH per-seed", r.setting_x, r.conv, r.strategy, ps,
                  r.nstar2_seed_values)
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results",
                    help="directory holding stage 20's rev_C4_tc_<setting>.csv "
                         "and rev_C4_budget_summary.csv")
    ap.add_argument("--tc-prefix", default="rev_C4_tc_",
                    help="stem of the per-setting cell files in --results")
    ap.add_argument("--summary", default="rev_C4_budget_summary.csv",
                    help="transfer_curve.py --collect-budget-out file in "
                         "--results, checked against")
    ap.add_argument("--out-dir", default=None,
                    help="output directory (default: --results)")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace an existing output file")
    args = ap.parse_args()

    out_dir = args.results if args.out_dir is None else args.out_dir
    out_path = os.path.join(out_dir, OUT_NAME)
    if os.path.exists(out_path) and not args.overwrite:
        sys.exit(f"{out_path} exists; pass --overwrite to replace it. "
                 "Stopping.")
    paths = {s: os.path.join(args.results, f"{args.tc_prefix}{s}.csv")
             for s in SETTINGS}
    summary_csv = os.path.join(args.results, args.summary)
    missing = [p for p in list(paths.values()) + [summary_csv]
               if not os.path.exists(p)]
    if missing:
        sys.exit(f"missing inputs (run stage 20 first): {missing}. Stopping.")

    b = summarise({s: load_cells(p) for s, p in paths.items()})
    with pd.option_context("display.width", 250, "display.max_colwidth", 80):
        print(b.to_string(index=False))
    bad = compare(b, summary_csv)
    print("budget-summary mismatches:", bad)
    if bad:
        sys.exit(f"does not reproduce {summary_csv}. Stopping.")

    out = b.copy()
    for c in out.columns:
        if c.startswith(("first_", "stable_")):
            out[c] = pd.array(out[c].tolist(), dtype="Int64")
    out["per_seed_first"] = [";".join("never" if p is None else str(p)
                                      for p in ps)
                             for ps in b.per_seed_first]
    out.insert(1, "alpha", [SETTINGS[s][0] for s in out.setting])
    out["tol"] = TOL
    out["max_unservable_frac"] = MAX_NOFIN
    out["cells"] = [os.path.basename(paths[s]) for s in out.setting]
    os.makedirs(out_dir, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"wrote {out_path} ({len(out)} rows)")


if __name__ == "__main__":
    main()
