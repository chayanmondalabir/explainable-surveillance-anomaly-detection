# STEP 6d: UCF-Crime grouping rule, near-threshold pairs, sensitivity to the grouping threshold, and the effect of scene-grouped inner folds.
#   CPU only, about 20-40 minutes.   Inputs: Step 2b, Step 3c ("all-backbones"), Step 3d-b outputs.
#
# PART 1  UCF-Crime duplicate groups
#   rule used in the paper: clip embedding = mean of the 16 ViT-B (ImageNet-21k) frame embeddings (first 768 numbers of the Step 2b scene feature), L2-normalised;
#   two clips are linked when cosine similarity > 0.97; a group = a connected component of this graph (single linkage).
#   * lists every pair with similarity between 0.90 and 1.00 (near_threshold_pairs.csv) with labels and file names, so each can be checked against its source;
#   * group statistics for several thresholds and for two other rules (average linkage; CLIP embeddings instead of ViT-B);
#   * re-runs the FINAL model (CLIP scene+crops, trained on clean + edited copies) with the grouped five-fold CV for each rule, three fold seeds each.
# PART 2  ShanghaiTech: does it matter that the inner folds that choose C are grouped by clip and not by scene?
#   leave-one-scene-out, once with clip-grouped inner folds (the paper's final pipeline) and once with scene-grouped inner folds, for
#   (a) the final CLIP model, (b) CLIP scene+crops trained on clean frames only, (c) the ViT-B scene features of the leakage audit. Chosen C values are printed.
import os, sys, glob, warnings
import numpy as np, pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

OUT = os.environ.get("OUT", "/kaggle/working/step6d" if os.path.exists("/kaggle") else "./step6d"); os.makedirs(OUT, exist_ok=True)
SEEDS = [int(s) for s in os.environ.get("SEEDS", "42,43,44").split(",")]; B = int(os.environ.get("BOOT", 1000))
EDIT_KEYS = {"bars": "pert::add black bars (12% top+bottom)", "timestamp": "pert::add fake timestamp", "strip": "pert::strip existing black borders"}


def find(pattern, must=None):
    hits = []
    for r in ["/kaggle/input", os.environ.get("RUN_ROOT", "./runs"), "."]: hits += glob.glob(os.path.join(r, "**", pattern), recursive=True)
    hits = sorted(set(hits))
    if must: hits = [h for h in hits if must in h] or hits
    print(f"  {pattern}: {hits[0] if hits else 'NOT FOUND'}")
    if not hits: sys.exit(f"{pattern} not found")
    return hits[0]


print("Looking for the input files:")
CLIP_SH = np.load(find("clip/shanghaitech_step2b.npz", "backbones"), allow_pickle=True); CLIP_UC = np.load(find("clip/ucf_crime_step2b.npz", "backbones"), allow_pickle=True)
VIT_SH = np.load(find("shanghaitech_step2b.npz", "step2b_features"), allow_pickle=True); VIT_UC = np.load(find("ucf_crime_step2b.npz", "step2b_features"), allow_pickle=True)
PERT_SH = np.load(find("shanghaitech_perturbed.npz"), allow_pickle=True); PERT_UC = np.load(find("ucf_crime_perturbed.npz"), allow_pickle=True)


# ------------------------------------------------------------------ model (same recipe as everywhere else)
def fit_scores(Xtr, ytr, inner_groups, Xtests):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))
    gs = GridSearchCV(pipe, {"logisticregression__C": [0.001, 0.01, 0.1]}, cv=GroupKFold(3), scoring="f1_macro", n_jobs=-1).fit(Xtr, ytr, groups=inner_groups)
    return [gs.decision_function(X) for X in Xtests], gs.best_params_["logisticregression__C"]


def oof(Xo, y, outer_groups, splitter, inner="clip", copies=None, scene_ids=None):
    """copies: list of edited feature matrices (same row order as Xo) added to the training part; inner: 'clip' (paper) or 'scene'."""
    s = np.zeros(len(y)); Cs = []
    for tr, te in splitter.split(Xo, y, outer_groups):
        Xtr = np.concatenate([Xo[tr]] + [c[tr] for c in (copies or [])]); k = 1 + len(copies or [])
        ig = np.tile(tr, k) if inner == "clip" else np.tile(scene_ids[tr], k)
        (o,), C = fit_scores(Xtr, np.tile(y[tr], k), ig, [Xo[te]]); s[te] = o; Cs.append(C)
    return s, Cs


def boot_ci(y, g, s, n=B, seed=0):
    ug = np.unique(g); by = {u: np.where(g == u)[0] for u in ug}; rng = np.random.RandomState(seed); a = []
    while len(a) < n:
        ii = np.concatenate([by[u] for u in rng.choice(ug, len(ug))])
        if 0 < y[ii].sum() < len(ii): a.append(roc_auc_score(y[ii], s[ii]))
    return np.percentile(a, [2.5, 97.5])


# ================================================================== PART 1
print("\n================ PART 1: UCF-Crime grouping ================")
names = CLIP_UC["names"].astype(str); assert (VIT_UC["names"].astype(str) == names).all() and (PERT_UC["names"].astype(str) == names).all()
labels = CLIP_UC["labels"].astype(str); y = np.array([0 if l.lower().startswith("normal") else 1 for l in labels])
Zv = VIT_UC["scene"][:, :768]; Zv = Zv / (np.linalg.norm(Zv, axis=1, keepdims=True) + 1e-9)
Zc = CLIP_UC["scene"][:, :768]; Zc = Zc / (np.linalg.norm(Zc, axis=1, keepdims=True) + 1e-9)
Sv = Zv @ Zv.T; np.fill_diagonal(Sv, 0); Sc = Zc @ Zc.T; np.fill_diagonal(Sc, 0)
folder = np.array([n.split("/")[0] for n in names]); stem = np.array([os.path.splitext(n.split("/")[-1])[0] for n in names])


def comps(S, tau): return connected_components(csr_matrix(S > tau), directed=False)[1]


def avg_link(S, tau):
    Dm = 1 - S.copy(); np.fill_diagonal(Dm, 0); Dm = np.clip((Dm + Dm.T) / 2, 0, None)
    return fcluster(linkage(squareform(Dm, checks=False), "average"), 1 - tau, "distance") - 1


# near-threshold pairs
iu = np.triu_indices(len(names), 1); sim = Sv[iu]; keep = sim > 0.90
P = pd.DataFrame(dict(clip_a=names[iu[0]][keep], clip_b=names[iu[1]][keep], cosine_vit=sim[keep], cosine_clip=Sc[iu][keep], label_a=labels[iu[0]][keep], label_b=labels[iu[1]][keep]))
P["same_folder"] = [names[a].split("/")[0] == names[b].split("/")[0] for a, b in zip(iu[0][keep], iu[1][keep])]
P["merged_at_0.97"] = P.cosine_vit > 0.97; P["both_normal_or_both_anomalous"] = (P.label_a.str.lower().str.startswith("normal")) == (P.label_b.str.lower().str.startswith("normal"))
P.sort_values("cosine_vit", ascending=False).to_csv(f"{OUT}/near_threshold_pairs.csv", index=False)
hi = P[P["merged_at_0.97"]]; near = P[(P.cosine_vit > 0.95) & (P.cosine_vit <= 0.97)]
print(f"pairs with cosine > 0.97 (merged): {len(hi)}; of these in the same class folder: {int(hi.same_folder.sum())}; with the same normal/anomalous label: {int(hi.both_normal_or_both_anomalous.sum())}")
print(f"pairs with 0.95 < cosine <= 0.97 (just below the threshold, not merged): {len(near)}; same class folder: {int(near.same_folder.sum())}; same label: {int(near.both_normal_or_both_anomalous.sum())}")
print("merged pairs from different class folders (check these against their sources):")
print(hi[~hi.same_folder][["clip_a", "clip_b", "cosine_vit", "cosine_clip"]].round(4).to_string(index=False) if (~hi.same_folder).any() else "  none")

rules = {"components, tau=0.90 (ViT-B)": comps(Sv, 0.90), "components, tau=0.95 (ViT-B)": comps(Sv, 0.95), "components, tau=0.97 (ViT-B) [paper]": comps(Sv, 0.97),
         "components, tau=0.99 (ViT-B)": comps(Sv, 0.99), "no merging (each clip alone)": np.arange(len(names)), "average linkage, tau=0.97 (ViT-B)": avg_link(Sv, 0.97),
         "components, tau=0.97 (CLIP embedding)": comps(Sc, 0.97)}
rows = []
for r, g in rules.items():
    sizes = np.bincount(g); mix = sum(1 for u in np.unique(g) if len(set(y[g == u])) > 1)
    rows.append(dict(rule=r, n_groups=len(np.unique(g)), largest_group=int(sizes.max()), clips_in_merged_groups=int((sizes[g] > 1).sum()), groups_mixing_normal_and_anomalous=mix))
G = pd.DataFrame(rows); print("\n", G.to_string(index=False))
pd.DataFrame({"clip": names, "label": labels, **{f"group[{r}]": g for r, g in rules.items()}}).to_csv(f"{OUT}/ucf_group_assignments.csv", index=False)

print("\nfinal model (CLIP scene+crops, trained on clean + 3 edited copies), grouped five-fold CV for every rule and fold seed:")
Xo = np.c_[CLIP_UC["scene"], CLIP_UC["crop"]]; copies = [np.c_[PERT_UC[EDIT_KEYS[e]], CLIP_UC["crop"]] for e in ["bars", "timestamp", "strip"]]
res = []
for r, g in rules.items():
    aucs = []
    for sd in SEEDS:
        s, _ = oof(Xo, y, g, StratifiedGroupKFold(5, shuffle=True, random_state=sd), "clip", copies); aucs.append(roc_auc_score(y, s))
        if sd == SEEDS[0]: lo, hi_ = boot_ci(y, g, s)
    res.append(dict(rule=r, n_groups=len(np.unique(g)), auc_seed_first=aucs[0], auc_mean=np.mean(aucs), auc_min=np.min(aucs), auc_max=np.max(aucs), ci95_low_first_seed=lo, ci95_high_first_seed=hi_))
    print(f"  {r:<44} groups {len(np.unique(g)):>3}  AUC per seed {', '.join(f'{a:.4f}' for a in aucs)}")
R1 = pd.DataFrame(res); R1.to_csv(f"{OUT}/ucf_grouping_sensitivity.csv", index=False)

# ================================================================== PART 2
print("\n================ PART 2: ShanghaiTech, inner folds grouped by clip or by scene ================")
sn = CLIP_SH["names"].astype(str); assert (VIT_SH["names"].astype(str) == sn).all() and (PERT_SH["names"].astype(str) == sn).all()
ys = np.array([1 if str(l).lower().startswith("abn") else 0 for l in CLIP_SH["labels"]]); scene = np.array([x.split("_")[0] for x in sn]); sid = np.unique(scene, return_inverse=True)[1]
cfg = {"final CLIP model (scene+crops, edit-augmented)": (np.c_[CLIP_SH["scene"], CLIP_SH["crop"]], [np.c_[PERT_SH[EDIT_KEYS[e]], CLIP_SH["crop"]] for e in ["bars", "timestamp"]]),
       "CLIP scene+crops, clean frames only": (np.c_[CLIP_SH["scene"], CLIP_SH["crop"]], None),
       "ViT-B scene features (leakage audit)": (VIT_SH["scene"], None)}
rows2 = []; sc2 = {}
for nm, (X, cp) in cfg.items():
    for inner in ["clip", "scene"]:
        s, Cs = oof(X, ys, scene, GroupKFold(13), inner, cp, sid); sc2[(nm, inner)] = s; a = roc_auc_score(ys, s)
        rows2.append(dict(model=nm, inner_folds_grouped_by=inner, auc=a, chosen_C_per_fold=" ".join(str(c) for c in Cs)))
        print(f"  {nm:<46} inner folds grouped by {inner:<5}  AUC {a:.4f}   C per fold: {Cs}")
R2 = pd.DataFrame(rows2); R2.to_csv(f"{OUT}/shanghaitech_inner_fold_sensitivity.csv", index=False)
pd.DataFrame({"clip": sn, "label": ys, "scene": scene, **{f"{k[0]} | inner={k[1]}": v for k, v in sc2.items()}}).to_csv(f"{OUT}/shanghaitech_inner_fold_scores.csv", index=False)

# paired difference scene-grouped minus clip-grouped (cluster bootstrap over scenes)
ug = np.unique(scene); by = {u: np.where(scene == u)[0] for u in ug}; rng = np.random.RandomState(0); idx = []
while len(idx) < 2000:
    ii = np.concatenate([by[u] for u in rng.choice(ug, len(ug))])
    if 0 < ys[ii].sum() < len(ii): idx.append(ii)
print("\npaired difference, scene-grouped inner folds minus clip-grouped inner folds (95% interval over resampled scenes):")
for nm in cfg:
    d = np.array([roc_auc_score(ys[ii], sc2[(nm, 'scene')][ii]) - roc_auc_score(ys[ii], sc2[(nm, 'clip')][ii]) for ii in idx]); lo, hi_ = np.percentile(d, [2.5, 97.5])
    print(f"  {nm:<46} {roc_auc_score(ys, sc2[(nm, 'scene')]) - roc_auc_score(ys, sc2[(nm, 'clip')]):+.4f}  [{lo:+.4f}, {hi_:+.4f}]")

print("\n\n================ SUMMARY ================")
pd.set_option("display.width", 250, "display.max_colwidth", 80)
print(f"pairs > 0.97: {len(hi)} (same folder {int(hi.same_folder.sum())}, same label {int(hi.both_normal_or_both_anomalous.sum())}); pairs in (0.95, 0.97]: {len(near)} (same folder {int(near.same_folder.sum())}, same label {int(near.both_normal_or_both_anomalous.sum())})")
print(G.to_string(index=False)); print(R1.round(4).to_string(index=False)); print(R2.round(4).to_string(index=False))
print("top 25 pairs just below and just above the threshold (cosine_vit, files):")
print(P[(P.cosine_vit > 0.94) & (P.cosine_vit < 0.995)].sort_values("cosine_vit", ascending=False).head(25)[["clip_a", "clip_b", "cosine_vit", "cosine_clip", "same_folder"]].round(4).to_string(index=False))
print("Saved to", OUT)
