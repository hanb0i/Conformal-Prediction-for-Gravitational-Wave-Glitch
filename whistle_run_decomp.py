"""Pooled-threshold coverage of detector-shift test glitches, split by the
test glitch's run and O3 score version.

The pooled detector shifts (Table 1) calibrate one Mondrian threshold per
class on ALL source glitches. This script applies that pooled threshold and
reports its coverage on the test glitches of each run / score version, and,
for reference, the coverage under a threshold calibrated within the same run /
version on the source side.

Score version as in o3_validity.version_label(): O1/O2 rows 'O1O2'; O3a and
O3b days before the D-only change date 'old'; O3b days from it on 'new'.
Change dates are read from results/rev_C3_donly_changepoint.csv (scope O3).

Read-only on data/; writes results/rev_C3_whistle_run_decomp.csv (replaced on re-run).
"""
import os, sys
from pathlib import Path
REPO = str(Path(__file__).resolve().parents[0])  # repository root
sys.path.insert(0, REPO)
import numpy as np
import pandas as pd
import conventions as cv

ALPHA = 0.1
GPS_EPOCH = pd.Timestamp("1980-01-06")
GPS_MINUS_UTC = 18

df = cv.load_agree(os.path.join(REPO, "data/analysis_clean.pkl"),
                   os.path.join(REPO, "data/ds_labels.pkl"), 5, 0.8)
cp = pd.read_csv(os.path.join(REPO, "results/rev_C3_donly_changepoint.csv"))
cp = cp[cp.scope == "O3"]
change = {r.ifo: pd.Timestamp(r.best_split_first_day_after)
          for r in cp.itertuples()}
day = (GPS_EPOCH + pd.to_timedelta(df.event_time - GPS_MINUS_UTC, unit="s")
       ).dt.floor("D")
new = df.run.eq("O3b") & (day >= df.ifo.map(change))
df["seg"] = np.where(df.run.isin(["O1", "O2"]), df.run,
                     np.where(df.run == "O3a", "O3a",
                              np.where(new, "O3b_new", "O3b_old")))


def thr(cal, k):
    s = np.sort(1 - cal.loc[cal.truth == k, k].to_numpy(float))
    j = int(np.ceil((len(s) + 1) * (1 - ALPHA)))
    return s[j - 1] if j <= len(s) else np.inf


def seg_mask(d, seg):
    if seg == "O1+O2":
        return d.seg.isin(["O1", "O2"])
    if seg == "O3b":
        return d.seg.isin(["O3b_old", "O3b_new"])
    return d.seg == seg


rows = []
for src, tgt, k in [("L1", "H1", "Whistle"), ("H1", "L1", "Whistle"),
                    ("H1", "L1", "Blip"), ("H1", "L1", "Power_Line"),
                    ("H1", "L1", "Scattered_Light"),
                    ("H1", "L1", "Low_Frequency_Burst"),
                    ("L1", "H1", "Low_Frequency_Lines")]:
    cal, te = df[df.ifo == src], df[df.ifo == tgt]
    q = thr(cal, k)
    calk = cal[cal.truth == k]
    tk = te[te.truth == k]
    sc = 1 - tk[k].to_numpy(float)
    rows.append(dict(shift=f"{src}->{tgt}", cls=k, test_segment="all",
                     n_cal_pooled=len(calk), q_pooled=q, n_test=len(tk),
                     cov_pooled_thr=float((sc <= q).mean()),
                     n_cal_same_segment=len(calk), q_same_segment=q,
                     cov_same_segment_thr=float((sc <= q).mean()),
                     cal_share_O3b_new=float((calk.seg == "O3b_new").mean())))
    for seg in ["O1", "O2", "O1+O2", "O3a", "O3b", "O3b_old", "O3b_new"]:
        m = seg_mask(tk, seg)
        if not m.any():
            continue
        s = 1 - tk.loc[m, k].to_numpy(float)
        cs = cal[seg_mask(cal, seg)]
        qs = thr(cs, k)
        rows.append(dict(shift=f"{src}->{tgt}", cls=k, test_segment=seg,
                         n_cal_pooled=len(calk), q_pooled=q, n_test=int(m.sum()),
                         cov_pooled_thr=float((s <= q).mean()),
                         n_cal_same_segment=int((cs.truth == k).sum()),
                         q_same_segment=qs,
                         cov_same_segment_thr=(float((s <= qs).mean())
                                               if np.isfinite(qs) else np.nan),
                         cal_share_O3b_new=float((calk.seg == "O3b_new").mean())))
out = pd.DataFrame(rows)
dst = os.path.join(REPO, "results/rev_C3_whistle_run_decomp.csv")
if os.path.exists(dst):
    os.remove(dst)  # outputs of this script only
out.to_csv(dst, index=False)
pd.set_option("display.width", 220)
print(f"rows in subset: {len(df):,}")
print(out.round(4).to_string())
