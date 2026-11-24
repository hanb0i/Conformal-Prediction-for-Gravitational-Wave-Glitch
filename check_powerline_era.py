"""Power_Line H1->L1 (and Blip, LF_Burst for context): coverage under the H1
(source) Mondrian quantile, cross-tabulated by run x menu era of the glitch's
median vote. Independent of label_diagnostics; parses the raw vote CSV.
Run from the repository root; read-only, prints to stdout."""
import numpy as np
import pandas as pd

ALPHA = 0.1
d = pd.read_pickle("data/analysis_clean.pkl")
ds = pd.read_pickle("data/ds_labels.pkl").set_index("gravityspy_id")
SC = ['1400Ripples', '1080Lines', 'Air_Compressor', 'Blip', 'Chirp',
      'Extremely_Loud', 'Helix', 'Koi_Fish', 'Light_Modulation',
      'Low_Frequency_Burst', 'Low_Frequency_Lines', 'No_Glitch',
      'None_of_the_Above', 'Paired_Doves', 'Power_Line', 'Repeating_Blips',
      'Scattered_Light', 'Scratchy', 'Tomte', 'Violin_Mode', 'Wandering_Line',
      'Whistle']
sc = d.gravityspy_id.map(ds.ds_scoreable).astype("boolean").fillna(False).astype(bool)
m = (sc & d.vol_label.notna() & (d.vol_label == d.gravityspy_id.map(ds.ds_label22))
     & (d.vol_votes >= 5) & (d.vol_frac >= 0.8) & d.vol_label.isin(SC)).to_numpy()
idx = pd.Index(d.gravityspy_id)
R, T, W = [], [], []
for ch in pd.read_csv("data/volunteer/classifications.csv.bz2",
                      usecols=["Subject_id", "Workflow", "Timestamp", "Classification"],
                      dtype=str, chunksize=2_000_000):
    R.append(idx.get_indexer(ch.Subject_id.to_numpy()).astype(np.int32))
    T.append(ch.Timestamp.str.slice(0, 19).to_numpy().astype("datetime64[s]").astype(np.int64))
    W.append(np.where(ch.Classification.to_numpy() == "1080Lines", 1, 0)
             + np.where(ch.Workflow.to_numpy() == "7765", 2, 0))
r = np.concatenate(R); t = np.concatenate(T); f = np.concatenate(W)
t_ab = t[(f & 1) == 1].min(); t_bc = t[(f & 2) == 2].min()
j = r >= 0
med = pd.Series(t[j].astype(float)).groupby(r[j]).median().reindex(np.arange(len(d))).to_numpy()
d["med_t"] = med
d["era"] = np.where(med < t_ab, "A", np.where(med < t_bc, "B", "C"))
sub = d[m].copy()
print("agreement", len(sub), "eras", np.datetime64(int(t_ab), "s"), np.datetime64(int(t_bc), "s"))


def q_of(cal, k):
    s = np.sort(1.0 - cal.loc[cal.vol_label == k, k].to_numpy(float))
    n = len(s); jq = int(np.ceil((n + 1) * (1 - ALPHA)))
    return s[jq - 1]


for col, a, b, k in (("ifo", "H1", "L1", "Power_Line"), ("ifo", "H1", "L1", "Blip"),
                     ("ifo", "L1", "H1", "Whistle")):
    q = q_of(sub[sub[col] == a], k)
    x = sub[sub.vol_label == k].copy()
    x["hit"] = (1.0 - x[k]) <= q
    tab = x.groupby([col, "run", "era"]).hit.agg(["size", "mean"]).unstack(col)
    print(f"\n{k} ({a}->{b}), threshold f>={1-q:.5f}; coverage by run x era "
          f"(source side in-sample)")
    print(tab.round(3).to_string())
    tab2 = x.groupby([col, "run"]).hit.agg(["size", "mean"]).unstack(col)
    print(tab2.round(3).to_string())
    # target standardised to the source run x era mix (cells present both sides)
    s = x[x[col] == a].groupby(["run", "era"]).size()
    tc = x[x[col] == b].groupby(["run", "era"]).hit.agg(["size", "mean"])
    common = s.index.intersection(tc.index)
    w = s.loc[common] / s.loc[common].sum()
    print("target standardised to source run x era mix:",
          round(float((w * tc.loc[common, "mean"]).sum()), 4),
          "source mass covered", round(float(s.loc[common].sum() / s.sum()), 3))
    sr = x[x[col] == a].groupby("run").size(); tr = x[x[col] == b].groupby("run").hit.mean()
    cr = sr.index.intersection(tr.index)
    print("target standardised to source run mix:",
          round(float((sr.loc[cr] / sr.loc[cr].sum() * tr.loc[cr]).sum()), 4))

# ---- bootstrap (500): resample H1 Power_Line calibration (quantile
# recomputed) and the L1 Power_Line target; report CIs for the run x era
# standardised target coverage and the within-O1, fixed-era differences.
rng = np.random.default_rng(2024)
k = "Power_Line"
cal = sub[(sub.ifo == "H1") & (sub.vol_label == k)]
tgt = sub[(sub.ifo == "L1") & (sub.vol_label == k)]
s_nc = 1.0 - cal[k].to_numpy(float); t_nc = 1.0 - tgt[k].to_numpy(float)
s_cell = (cal.run + "|" + cal.era).to_numpy(); t_cell = (tgt.run + "|" + tgt.era).to_numpy()
ws = pd.Series(s_cell).value_counts(); ws = ws / ws.sum()
n_s, n_t = len(s_nc), len(t_nc); jq = int(np.ceil((n_s + 1) * (1 - ALPHA)))
out = {"std": [], "O1A_diff": [], "O1B_diff": [], "O1_diff": [], "O2_diff": []}
for b in range(500):
    i = rng.integers(0, n_s, n_s); qb = np.partition(s_nc[i], jq - 1)[jq - 1]
    kk = rng.integers(0, n_t, n_t)
    ct = pd.Series(t_nc[kk] <= qb).groupby(t_cell[kk]).mean()
    cs = pd.Series(s_nc[i] <= qb).groupby(s_cell[i]).mean()
    out["std"].append(float((ws * ct.reindex(ws.index)).sum()) if ct.reindex(ws.index).notna().all() else np.nan)
    for cell, nm in (("O1|A", "O1A_diff"), ("O1|B", "O1B_diff")):
        out[nm].append(ct.get(cell, np.nan) - cs.get(cell, np.nan))
    for r_ in ("O1", "O2"):
        mt = np.char.startswith(t_cell[kk].astype(str), r_ + "|"); ms = np.char.startswith(s_cell[i].astype(str), r_ + "|")
        out[f"{r_}_diff"].append((t_nc[kk][mt] <= qb).mean() - (s_nc[i][ms] <= qb).mean())
for nm, v in out.items():
    v = np.array(v, float)
    print(f"bootstrap {nm}: 95% CI [{np.nanpercentile(v, 2.5):.3f}, {np.nanpercentile(v, 97.5):.3f}]  (nan {int(np.isnan(v).sum())})")
