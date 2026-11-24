"""Per-class run mix of the clean agreement subset, by detector.

Read-only on data/; writes results/rev_C3_class_run_mix.csv (replaced on re-run).
Uses conventions.load_agree so the subset is built exactly as in Table 1.
"""
import os, sys
from pathlib import Path
REPO = str(Path(__file__).resolve().parents[0])  # repository root
sys.path.insert(0, REPO)
import pandas as pd
import conventions as cv

df = cv.load_agree(os.path.join(REPO, "data/analysis_clean.pkl"),
                   os.path.join(REPO, "data/ds_labels.pkl"), 5, 0.8)
rows = []
for (ifo, cls), g in df.groupby(["ifo", "truth"]):
    n = len(g)
    r = dict(ifo=ifo, cls=cls, n=n)
    for run in ["O1", "O2", "O3a", "O3b"]:
        k = int((g.run == run).sum())
        r[f"n_{run}"] = k
        r[f"frac_{run}"] = k / n
    rows.append(r)
out = pd.DataFrame(rows)
for ifo in ["H1", "L1"]:
    r = dict(ifo=ifo, cls="ALL", n=int((df.ifo == ifo).sum()))
    for run in ["O1", "O2", "O3a", "O3b"]:
        r[f"n_{run}"] = int(((df.ifo == ifo) & (df.run == run)).sum())
        r[f"frac_{run}"] = r[f"n_{run}"] / r["n"]
    rows.append(r)
out = pd.DataFrame(rows)
dst = os.path.join(REPO, "results/rev_C3_class_run_mix.csv")
if os.path.exists(dst):
    os.remove(dst)  # outputs of this script only
out.to_csv(dst, index=False)
pd.set_option("display.width", 200)
sel = out[out.cls.isin(["Whistle", "Blip", "Low_Frequency_Burst", "Power_Line",
                        "Scattered_Light", "Low_Frequency_Lines", "ALL"])]
print(sel.round(3).to_string())
