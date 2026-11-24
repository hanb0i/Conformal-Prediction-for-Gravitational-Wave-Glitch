"""O3 triggers whose top deposited 22-class score exceeds 0.9, per detector,
compared with Soni et al. (2021) p. 7 / Table 1 (old 22-class model, O3,
confidence above 90%: L1 195,445, H1 125,256). Read-only on data/ml; writes
results/rev_C3_o3_soni_table1.csv (replaced on re-run).
"""
import os
import pandas as pd
from pathlib import Path
REPO = str(Path(__file__).resolve().parents[0])  # repository root
C22 = ["1400Ripples", "1080Lines", "Air_Compressor", "Blip", "Chirp",
       "Extremely_Loud", "Helix", "Koi_Fish", "Light_Modulation",
       "Low_Frequency_Burst", "Low_Frequency_Lines", "No_Glitch",
       "None_of_the_Above", "Paired_Doves", "Power_Line", "Repeating_Blips",
       "Scattered_Light", "Scratchy", "Tomte", "Violin_Mode",
       "Wandering_Line", "Whistle"]
SONI = {"L1": 195_445, "H1": 125_256}
rows = []
for ifo in ["H1", "L1"]:
    parts = []
    for run in ["O3a", "O3b"]:
        d = pd.read_csv(os.path.join(REPO, f"data/ml/{ifo}_{run}.csv"),
                        usecols=["ifo", "event_time", "ml_confidence"] + C22)
        d["run"] = run
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    n_rows = len(d)
    d["top22"] = d[C22].max(axis=1)
    d["arg22"] = d[C22].idxmax(axis=1)
    # one row per trigger (ifo, event_time): keep the first copy
    u = d.drop_duplicates(["ifo", "event_time"])
    hi = u[u.top22 > 0.9]
    mlhi = u[u.ml_confidence > 0.9]
    top = hi.arg22.value_counts(normalize=True)
    rows.append(dict(ifo=ifo, n_rows=n_rows, n_triggers=len(u),
                     n_top22_gt_0p9=len(hi),
                     n_ml_confidence_gt_0p9=len(mlhi),
                     soni_old_model_gt_0p9=SONI[ifo],
                     top1_class=top.index[0], top1_share=top.iloc[0],
                     top2_class=top.index[1], top2_share=top.iloc[1],
                     extremely_loud_share=top.get("Extremely_Loud", 0.0),
                     none_of_the_above_share=top.get("None_of_the_Above", 0.0)))
out = pd.DataFrame(rows)
dst = os.path.join(REPO, "results/rev_C3_o3_soni_table1.csv")
if os.path.exists(dst):
    os.remove(dst)  # outputs of this script only
out.to_csv(dst, index=False)
pd.set_option("display.width", 250)
print(out.T)
