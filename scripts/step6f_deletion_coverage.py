# STEP 6f: crop eligibility, explanation coverage and clips without crops. CPU, seconds.
# Inputs: Step 4a output (<tag>_parts.npz) and Step 4b output (<tag>_attr.npz, <tag>_deletion.csv).
import os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
RUN_ROOT = os.environ.get("RUN_ROOT", "./runs")
A4, B4 = f"{RUN_ROOT}/step4a", f"{RUN_ROOT}/step4b"
OUT = f"{RUN_ROOT}/step6f"; os.makedirs(OUT, exist_ok=True)
FRACS = [0.1, 0.2, 0.3, 0.5]

def load(tag):
    P = np.load(f"{A4}/{tag}_parts.npz", allow_pickle=True); A = np.load(f"{B4}/{tag}_attr.npz", allow_pickle=True)
    assert (P["names"] == A["names"]).all()
    M = np.diff(P["crop_ptr"]); F = np.diff(P["scene_ptr"]); s = A["score"].astype(float)
    return P, M, F, s

rows_all = []
for tag in ["shanghaitech", "ucf_crime"]:
    P, M, F, s = load(tag); names = [str(n) for n in P["names"]]; lab = [str(l) for l in P["labels"]]
    if tag == "shanghaitech": y = np.array([l == "abnormal" for l in lab]).astype(int); grp = np.array([n.split("_")[0] for n in names])
    else: y = np.array([0 if l.lower().startswith("normal") else 1 for l in lab]); grp = np.array([n.split("/")[0] for n in names])
    alert = s > 0; elig = alert & (M >= 2)
    print(f"\n=========== {tag} ===========")
    print(f"clips {len(y)} | anomalous {y.sum()} | alerts (score>0) {alert.sum()}  of which true alerts {int((alert & (y == 1)).sum())}, false alerts {int((alert & (y == 0)).sum())}")
    print(f"alerts by number of confirmed crops: 0 crops {int((alert & (M == 0)).sum())} | 1 crop {int((alert & (M == 1)).sum())} | >=2 crops (eligible for the deletion test) {int(elig.sum())}")
    print(f"clips (all) by crops: 0 crops {int((M == 0).sum())} | 1 crop {int((M == 1).sum())} | >=2 {int((M >= 2).sum())}")
    print(f"crops per eligible alert: median {np.median(M[elig]):.0f}, mean {M[elig].mean():.1f}, min {M[elig].min()}, max {M[elig].max()}")
    print("number of crops removed per fraction (k = max(1, ceil(f*M))), mean over eligible alerts, and mean removed share of the crops:")
    for f in FRACS:
        k = np.maximum(1, np.ceil(f * M[elig])); print(f"   f={f:.1f}: k mean {k.mean():.2f}, removed share {np.mean(k / M[elig]):.3f}, clips where k=1: {int((k == 1).sum())}")
    # coverage
    print(f"explanation coverage among alerts: score split (scene/object/bias) 100% | crop-level and track-level evidence (>=1 crop) {100 * (alert & (M >= 1)).sum() / alert.sum():.1f}% | deletion test (>=2 crops) {100 * elig.sum() / alert.sum():.1f}%")
    # clips without crops
    z = M == 0
    if z.sum():
        pred = (s > 0).astype(int)
        print(f"CLIPS WITHOUT ANY CONFIRMED CROP: n={int(z.sum())}, anomalous {int(y[z].sum())}, normal {int((1 - y[z]).sum())}; correct {int((pred[z] == y[z]).sum())}/{int(z.sum())}"
              f" ; recall of anomalous {np.mean(pred[z][y[z] == 1] == 1) if (y[z] == 1).any() else float('nan'):.3f}; specificity {np.mean(pred[z][y[z] == 0] == 0) if (y[z] == 0).any() else float('nan'):.3f}")
        if len(set(y[z])) == 2: print(f"   AUC within these clips {roc_auc_score(y[z], s[z]):.3f}")
    nz = ~z
    if len(set(y[nz])) == 2 and z.sum():
        print(f"   for comparison, clips with >=1 crop: n={int(nz.sum())}, AUC {roc_auc_score(y[nz], s[nz]):.3f}, balanced accuracy {balanced_accuracy_score(y[nz], (s[nz] > 0).astype(int)):.3f}")
    # per group
    g_rows = []
    for g in sorted(set(grp)):
        m = grp == g
        g_rows.append(dict(dataset=tag, group=g, clips=int(m.sum()), anomalous=int(y[m].sum()), alerts=int(alert[m].sum()), alerts_0_crops=int((alert & m & (M == 0)).sum()),
                           alerts_1_crop=int((alert & m & (M == 1)).sum()), eligible_alerts=int((elig & m).sum()), clips_without_crops=int((z & m).sum())))
    G = pd.DataFrame(g_rows); G.to_csv(f"{OUT}/{tag}_eligibility_by_group.csv", index=False)
    print("\nby " + ("scene" if tag == "shanghaitech" else "UCF-Crime class folder") + ":"); print(G.drop(columns=["dataset"]).to_string(index=False))
    # alerts per true class (for UCF: which crime classes the eligible alerts come from) already in the table above
    d = pd.read_csv(f"{B4}/{tag}_deletion.csv"); a = d[d["group"].str.startswith("ALERTS")]
    print("\nstep4b deletion table (alerts): mean drop over the four fractions and flip% at 20%:")
    print(a[["method", "n", "mean_drop", "flip%@20"]].round(3).to_string(index=False))
    rows_all.append(dict(dataset=tag, clips=len(y), alerts=int(alert.sum()), eligible=int(elig.sum()), alerts_0=int((alert & (M == 0)).sum()), alerts_1=int((alert & (M == 1)).sum()), no_crop_clips=int(z.sum())))
pd.DataFrame(rows_all).to_csv(f"{OUT}/eligibility_summary.csv", index=False); print("\nsaved to", OUT)
