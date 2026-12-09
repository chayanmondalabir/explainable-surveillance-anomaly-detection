# STEP 6e: the border/resolution probe of Section 5.3, with score orientation, repeated partitions, paired and within-scene uncertainty.
#          CPU only, about 5 minutes.  Inputs: Step 3c ("all-backbones"), Step 2b, Step 3d-b (it holds the saved `border` array) and Step 4b outputs.
#
# The probe (as in Step 3b/3d): 9 numbers per clip, averaged over the 16 sampled frames -
#     black-border share at top, bottom, left, right | mean brightness of the top and bottom 6% bands | frame height, width, aspect ratio.
# Classifier: StandardScaler + class-balanced LogisticRegression, C in {0.001, 0.01, 0.1} by plain inner 3-fold CV (same recipe as the scene model).
# ORIENTATION: score = decision function of the classifier for class 1 (abnormal / anomaly).  It is NEVER flipped.  AUC < 0.5 therefore means that the
#              held-out ranking is reversed, which is what a probe that only learns scene-specific base rates produces on unseen scenes.
#
#   1  reproduces the numbers of the paper (ShanghaiTech: GroupKFold(5) by scene, UCF-Crime: groups from CLIP embeddings as used in Step 3b)
#   2  re-runs the probe under the protocols of the final model (leave-one-scene-out; UCF-Crime groups from ViT-B as in Section 4.1) with cluster-bootstrap intervals
#   3  repeats the probe over 20 random fold assignments
#   4  univariate AUC of each of the 9 numbers with cluster-bootstrap intervals; share of clips with black borders per class
#   5  ShanghaiTech: probe score vs anomaly rate per scene, and within-scene AUC with a permutation test (does the probe separate classes INSIDE a scene?)
#   6  paired difference between the final model and the probe on the same resampled groups (if the Step 4b scores are attached)
import os, sys, glob, warnings
import numpy as np, pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
OUT = os.environ.get("OUT", "/kaggle/working/step6e" if os.path.exists("/kaggle") else "./step6e"); os.makedirs(OUT, exist_ok=True)
B = int(os.environ.get("BOOT", 2000)); REPS = int(os.environ.get("REPS", 20))
FEATS = ["border_top", "border_bottom", "border_left", "border_right", "brightness_top_band", "brightness_bottom_band", "height", "width", "aspect_ratio"]


def find(pattern, must=None, required=True):
    hits = []
    for r in ["/kaggle/input", os.environ.get("RUN_ROOT", "./runs"), "."]: hits += glob.glob(os.path.join(r, "**", pattern), recursive=True)
    hits = sorted(set(hits))
    if must: hits = [h for h in hits if must in h] or hits
    print(f"  {pattern}: {hits[0] if hits else 'NOT FOUND'}")
    if not hits and required: sys.exit(f"{pattern} not found")
    return hits[0] if hits else None


print("Looking for the input files:")
CL = {t: np.load(find(f"clip/{t}_step2b.npz", "backbones"), allow_pickle=True) for t in ["shanghaitech", "ucf_crime"]}
VIT_UC = np.load(find("ucf_crime_step2b.npz", "step2b_features"), allow_pickle=True)
PT = {t: np.load(find(f"{t}_perturbed.npz"), allow_pickle=True) for t in ["shanghaitech", "ucf_crime"]}
ATTR = {t: find(f"{t}_attr.npz", required=False) for t in ["shanghaitech", "ucf_crime"]}
for t in CL: assert (CL[t]["names"].astype(str) == PT[t]["names"].astype(str)).all(), f"{t}: clip order differs between Step 3c and Step 3d-b"


def mk():
    return GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000)), {"logisticregression__C": [0.001, 0.01, 0.1]},
                        cv=3, scoring="f1_macro", n_jobs=-1)


def probe_scores(X, y, groups, splitter):
    s = np.zeros(len(y))
    for tr, te in splitter.split(X, y, groups): s[te] = mk().fit(X[tr], y[tr]).decision_function(X[te])
    return s


def draws(y, g, n, seed=0):
    ug = np.unique(g); by = {u: np.where(g == u)[0] for u in ug}; rng = np.random.RandomState(seed); out = []
    while len(out) < n:
        ii = np.concatenate([by[u] for u in rng.choice(ug, len(ug))])
        if 0 < y[ii].sum() < len(ii): out.append(ii)
    return out


def auc_ci(y, g, s, idx):
    a = np.array([roc_auc_score(y[ii], s[ii]) for ii in idx]); return roc_auc_score(y, s), *np.percentile(a, [2.5, 97.5]), float(np.mean(a > 0.5))


# ------------------------------------------------------------------ data
ysh = np.array([1 if str(l).lower().startswith("abn") else 0 for l in CL["shanghaitech"]["labels"]]); nsh = CL["shanghaitech"]["names"].astype(str)
scene = np.array([x.split("_")[0] for x in nsh]); Xsh = PT["shanghaitech"]["border"]
yuc = np.array([0 if str(l).lower().startswith("normal") else 1 for l in CL["ucf_crime"]["labels"]]); nuc = CL["ucf_crime"]["names"].astype(str); Xuc = PT["ucf_crime"]["border"]


def comps(Z, tau=0.97):
    Z = Z[:, :768]; Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9); S = Z @ Z.T; np.fill_diagonal(S, 0)
    return connected_components(csr_matrix(S > tau), directed=False)[1]


assert (VIT_UC["names"].astype(str) == nuc).all()
g_clip = comps(CL["ucf_crime"]["scene"]); g_vit = comps(VIT_UC["scene"])
print(f"\nUCF-Crime groups: from CLIP embeddings (used by the probe in Step 3b) {len(np.unique(g_clip))}; from ViT-B embeddings (Section 4.1) {len(np.unique(g_vit))}")
rows = []

# ------------------------------------------------------------------ 1 reproduction
print("\n=== 1. reproduction of the paper's probe numbers (same splitters as Step 3b) ===")
s_sh0 = probe_scores(Xsh, ysh, scene, GroupKFold(5)); s_uc0 = probe_scores(Xuc, yuc, g_clip, StratifiedGroupKFold(5, shuffle=True, random_state=42))
print(f"  ShanghaiTech, GroupKFold(5) by scene     AUC {roc_auc_score(ysh, s_sh0):.4f}   (paper: 0.3488)")
print(f"  UCF-Crime, CLIP-embedding groups, seed 42 AUC {roc_auc_score(yuc, s_uc0):.4f}   (paper: 0.7223)")

# ------------------------------------------------------------------ 2 final protocols with intervals
print("\n=== 2. probe under the protocols of the final model, unflipped scores, cluster-bootstrap 95% interval ===")
s_sh = probe_scores(Xsh, ysh, scene, GroupKFold(13)); s_uc = probe_scores(Xuc, yuc, g_vit, StratifiedGroupKFold(5, shuffle=True, random_state=42))
ish = draws(ysh, scene, B); iuc = draws(yuc, g_vit, B)
for nm, y_, g_, s_, ii in [("ShanghaiTech, leave-one-scene-out (13 scenes)", ysh, scene, s_sh, ish), ("UCF-Crime, ViT-B groups (333), seed 42", yuc, g_vit, s_uc, iuc)]:
    a, lo, hi, pg = auc_ci(y_, g_, s_, ii); print(f"  {nm:<48} AUC {a:.4f}  95% CI [{lo:.4f}, {hi:.4f}]  share of resamples with AUC > 0.5: {pg:.3f}")
    rows.append(dict(analysis="probe, final-model protocol", dataset=nm, auc=a, ci_low=lo, ci_high=hi, share_resamples_above_0p5=pg))

# ------------------------------------------------------------------ 3 repeated partitions
print(f"\n=== 3. {REPS} random fold assignments (5 folds, whole groups) ===")
for nm, X_, y_, g_ in [("ShanghaiTech", Xsh, ysh, scene), ("UCF-Crime", Xuc, yuc, g_vit)]:
    a = [roc_auc_score(y_, probe_scores(X_, y_, g_, StratifiedGroupKFold(5, shuffle=True, random_state=1000 + r))) for r in range(REPS)]
    print(f"  {nm:<14} AUC mean {np.mean(a):.4f}  SD {np.std(a, ddof=1):.4f}  range {np.min(a):.4f}-{np.max(a):.4f}  repetitions below 0.5: {int(np.sum(np.array(a) < 0.5))}/{REPS}")
    rows.append(dict(analysis=f"probe, {REPS} random 5-fold assignments", dataset=nm, auc=np.mean(a), sd=np.std(a, ddof=1), min=np.min(a), max=np.max(a), n_below_0p5=int(np.sum(np.array(a) < 0.5))))

# ------------------------------------------------------------------ 4 univariate
print("\n=== 4. each of the nine numbers alone (AUC of the raw value, higher value = more anomalous; not flipped) ===")
fr = []
for nm, X_, y_, g_, ii in [("ShanghaiTech", Xsh, ysh, scene, ish), ("UCF-Crime", Xuc, yuc, g_vit, iuc)]:
    for j, f in enumerate(FEATS):
        v = X_[:, j]; nun = len(np.unique(np.round(v, 6)))
        a = roc_auc_score(y_, v) if nun > 1 else 0.5; ab = np.array([roc_auc_score(y_[i], v[i]) for i in ii]) if nun > 1 else np.full(2, 0.5)
        fr.append(dict(dataset=nm, feature=f, n_distinct_values=nun, mean_normal=v[y_ == 0].mean(), mean_anomalous=v[y_ == 1].mean(), auc=a, ci_low=np.percentile(ab, 2.5), ci_high=np.percentile(ab, 97.5)))
FR = pd.DataFrame(fr); print(FR.round(4).to_string(index=False)); FR.to_csv(f"{OUT}/probe_features.csv", index=False)
anyb = (Xuc[:, :4] > 0).any(1); print(f"\nUCF-Crime clips with a black border: {int(anyb.sum())} of {len(yuc)}  (normal {int(anyb[yuc == 0].sum())} of {int((yuc == 0).sum())}; anomalous {int(anyb[yuc == 1].sum())} of {int((yuc == 1).sum())})")
anyb2 = (Xsh[:, :4] > 0).any(1); print(f"ShanghaiTech clips with a black border: {int(anyb2.sum())} of {len(ysh)}")
print(f"frame sizes (height x width) UCF-Crime: {pd.Series([f'{int(h)}x{int(w)}' for h, w in Xuc[:, 6:8]]).value_counts().head(6).to_dict()}")
print(f"frame sizes ShanghaiTech: {pd.Series([f'{int(h)}x{int(w)}' for h, w in Xsh[:, 6:8]]).value_counts().head(6).to_dict()}")

# ------------------------------------------------------------------ 5 ShanghaiTech scene analysis
print("\n=== 5. ShanghaiTech: what the probe can and cannot do ===")
T = pd.DataFrame(dict(scene=scene, y=ysh, s=s_sh)); sc = T.groupby("scene").agg(n=("y", "size"), n_abnormal=("y", "sum"), anomaly_rate=("y", "mean"), mean_probe_score=("s", "mean")).reset_index()
rho, p = spearmanr(sc.mean_probe_score, sc.anomaly_rate); print(f"  across the 13 scenes: Spearman correlation between mean held-out probe score and the scene's anomaly rate = {rho:+.3f} (p = {p:.3f})")
rng = np.random.RandomState(0)


def within(yv, sv, gv):
    w = []
    for u in np.unique(gv):
        m = gv == u
        if 0 < yv[m].sum() < m.sum(): w.append((roc_auc_score(yv[m], sv[m]), m.sum()))
    return np.average([a for a, _ in w], weights=[n for _, n in w]), len(w)


wa, nw = within(ysh, s_sh, scene)
null = []
for _ in range(5000):
    yp = ysh.copy()
    for u in np.unique(scene): m = np.where(scene == u)[0]; yp[m] = rng.permutation(ysh[m])
    null.append(within(yp, s_sh, scene)[0])
null = np.array(null); pw = (1 + np.sum(np.abs(null - 0.5) >= abs(wa - 0.5))) / (1 + len(null))
print(f"  within-scene AUC of the probe (scenes with both classes: {nw}; weighted by size): {wa:.4f}; two-sided permutation p-value (labels shuffled inside scenes) = {pw:.3f}")
ties = np.mean([len(np.unique(np.round(s_sh[scene == u], 8))) == 1 for u in np.unique(scene)]); print(f"  share of scenes in which the probe gives the same score to every clip: {ties:.2f}")
sc["within_scene_auc"] = [roc_auc_score(ysh[scene == u], s_sh[scene == u]) if 0 < ysh[scene == u].sum() < (scene == u).sum() else np.nan for u in sc.scene]
print(sc.round(3).to_string(index=False)); sc.to_csv(f"{OUT}/probe_scene_table.csv", index=False)
rows.append(dict(analysis="probe within-scene (ShanghaiTech)", dataset="ShanghaiTech", auc=wa, p_value=pw, spearman_scene_rate=rho, spearman_p=p))

# ------------------------------------------------------------------ 6 paired with the final model
print("\n=== 6. final model minus probe, paired on the same resampled groups ===")
for t, nm, y_, g_, s_, ii in [("shanghaitech", "ShanghaiTech", ysh, scene, s_sh, ish), ("ucf_crime", "UCF-Crime", yuc, g_vit, s_uc, iuc)]:
    if not ATTR[t]: print("  (Step 4b scores not attached: skipped)"); continue
    z = np.load(ATTR[t], allow_pickle=True); o = {n: i for i, n in enumerate(z["names"].astype(str))}; fin = np.array([z["score"][o[n]] for n in (nsh if t == "shanghaitech" else nuc)])
    d = np.array([roc_auc_score(y_[i], fin[i]) - roc_auc_score(y_[i], s_[i]) for i in ii]); lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"  {nm:<14} final model {roc_auc_score(y_, fin):.4f}  probe {roc_auc_score(y_, s_):.4f}  difference {roc_auc_score(y_, fin) - roc_auc_score(y_, s_):+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")
    rows.append(dict(analysis="final model minus probe (paired)", dataset=nm, auc=roc_auc_score(y_, fin) - roc_auc_score(y_, s_), ci_low=lo, ci_high=hi))

pd.DataFrame(rows).to_csv(f"{OUT}/probe_summary.csv", index=False)
pd.DataFrame({"clip": nsh, "label": ysh, "scene": scene, "probe_score_loso": s_sh, "probe_score_groupkfold5": s_sh0}).to_csv(f"{OUT}/probe_scores_shanghaitech.csv", index=False)
pd.DataFrame({"clip": nuc, "label": yuc, "group_vit": g_vit, "probe_score": s_uc, "probe_score_clipgroups": s_uc0}).to_csv(f"{OUT}/probe_scores_ucf.csv", index=False)
print("\n\n================ END OF SUMMARY ================\nSaved to", OUT)
