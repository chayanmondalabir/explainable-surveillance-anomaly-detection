# STEP 11b: ShanghaiTech length and file-size control. (follow-up to Step 11).   CPU only, about 15-30 minutes.
# Step 11 showed that on ShanghaiTech the number of frames of a video alone predicts the label (leave-one-scene-out AUC 0.90) and that frame size plus the file size
# of the first frame gives 0.98.  This step asks whether the final model's 0.960 is explained by such cues.
#   1  per-scene table: class counts, video length, frame file size, and the within-scene AUC of the final model, of the length, and of the file size
#   2  probes: length, file size, both (leave-one-scene-out), with intervals
#   3  final model: AUC inside length thirds, on length-matched pairs, on same-scene length-matched pairs, and the correlation of its score with length and file size inside each class
#   4  final model trained so that the classes are balanced inside length bins (length-blind training weights) and evaluated the same way
# Uses the same inputs as Step 11.
import os, sys, glob, warnings
import numpy as np, pandas as pd, cv2
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

# ---------------- PATHS (each can be overridden with an environment variable of the same name) ----------------
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
UCF_ROOT = f"{DATA_ROOT}/UCF-Crime/UCF-Crime"
SH_ANNOT = f"{DATA_ROOT}/ShanghaiTech/SHANGHAI/SHANGHAI_Test/SHANGHAI_test.txt"
SH_BASE = f"{DATA_ROOT}/ShanghaiTech/SHANGHAI/SHANGHAI_Test"
OUT = os.environ.get("OUT", "/kaggle/working/step11b" if os.path.exists("/kaggle") else "./step11b")
B = int(os.environ.get("BOOT", 1000)); SEEDS = [42, 43, 44, 45, 46]
# --------------------------------------
os.makedirs(OUT, exist_ok=True)
EDIT_KEYS = {"bars": "pert::add black bars (12% top+bottom)", "timestamp": "pert::add fake timestamp", "strip": "pert::strip existing black borders"}
IMG_EXTS = [".jpg", ".jpeg", ".png"]

def find(pattern, must=None):
    hits = []
    for r in ["/kaggle/input", os.environ.get("RUN_ROOT", "./runs"), "."]: hits += glob.glob(os.path.join(r, "**", pattern), recursive=True)
    hits = sorted(set(hits))
    if must: hits = [h for h in hits if must in h] or hits
    print(f"  {pattern}: {hits[0] if hits else 'NOT FOUND'}")
    if not hits: sys.exit(f"{pattern} not found")
    return hits[0]

def fit_scores(Xtr, ytr, inner_groups, Xtests):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))
    gs = GridSearchCV(pipe, {"logisticregression__C": [0.001, 0.01, 0.1]}, cv=GroupKFold(3), scoring="f1_macro", n_jobs=-1).fit(Xtr, ytr, groups=inner_groups)
    return [gs.decision_function(X) for X in Xtests], gs.best_params_["logisticregression__C"]

def oof(Xo, y, outer_groups, splitter, copies=None):
    s = np.zeros(len(y)); Cs = []
    for tr, te in splitter.split(Xo, y, outer_groups):
        Xtr = np.concatenate([Xo[tr]] + [c[tr] for c in (copies or [])]); k = 1 + len(copies or [])
        (o,), C = fit_scores(Xtr, np.tile(y[tr], k), np.tile(tr, k), [Xo[te]]); s[te] = o; Cs.append(C)
    return s, Cs

def boot_idx(y, g, n=B, seed=0):
    ug = np.unique(g); by = {u: np.where(g == u)[0] for u in ug}; rng = np.random.RandomState(seed); out = []
    while len(out) < n:
        ii = np.concatenate([by[u] for u in rng.choice(ug, len(ug))])
        if 0 < y[ii].sum() < len(ii): out.append(ii)
    return out
def auc_ci(y, g, s, idx=None):
    idx = idx or boot_idx(y, g); a = [roc_auc_score(y[ii], s[ii]) for ii in idx]; return roc_auc_score(y, s), *np.percentile(a, [2.5, 97.5])
def f(a, lo, hi, d=3): return f"{a:.{d}f} ({lo:.{d}f}-{hi:.{d}f})"

def probe(X, y, g, splitter_fn, seeds):
    """metadata-only probe: standardised, class-balanced logistic regression (C=1, nothing to tune), out-of-fold scores"""
    S = []
    for sd in seeds:
        s = np.zeros(len(y))
        for tr, te in splitter_fn(sd).split(X, y, g):
            m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)).fit(X[tr], y[tr]); s[te] = m.decision_function(X[te])
        S.append(s)
    return S


print("Looking for the input files:")
CLIP_SH = np.load(find("clip/shanghaitech_step2b.npz", "backbones"), allow_pickle=True); PERT_SH = np.load(find("shanghaitech_perturbed.npz"), allow_pickle=True)
names = CLIP_SH["names"].astype(str); y = np.array([1 if str(l).lower().startswith("abn") else 0 for l in CLIP_SH["labels"]]); scene = np.array([x.split("_")[0] for x in names]); sid = pd.factorize(scene)[0]
paths = {}
with open(SH_ANNOT) as fh:
    for line in fh:
        p = line.strip().split()
        if len(p) == 5: paths[os.path.basename(p[0])] = os.path.join(SH_BASE, p[0].split("/", 1)[1])
rows = []
for n in names:
    fs = next((sorted(glob.glob(os.path.join(paths[n], f"*{e}"))) for e in IMG_EXTS if glob.glob(os.path.join(paths[n], f"*{e}"))), []) if n in paths else []
    if not fs: sys.exit(f"frames of {n} not found: check DATA_ROOT")
    pick = [fs[i] for i in np.linspace(0, len(fs) - 1, 8).astype(int)]; im = cv2.imread(fs[0])
    rows.append(dict(clip=n, frames=len(fs), width=im.shape[1], height=im.shape[0], kb_first=os.path.getsize(fs[0]) / 1e3, kb_mean8=np.mean([os.path.getsize(p) for p in pick]) / 1e3))
M = pd.DataFrame(rows); M["label"] = y; M["scene"] = scene; M.to_csv(f"{OUT}/shanghaitech_clip_metadata.csv", index=False)
print(f"ShanghaiTech: {len(M)} videos, {y.sum()} abnormal, {len(np.unique(scene))} scenes; frame sizes: {M.groupby(['width','height']).size().to_dict()}")
lf = np.log(M.frames.values); kb = M.kb_mean8.values; idx_s = boot_idx(y, scene)

# final model out-of-fold scores
print("\nFinal model out-of-fold scores (CLIP scene+crops, edit-augmented, leave-one-scene-out) ...")
Xo = np.c_[CLIP_SH["scene"], CLIP_SH["crop"]]; copies = [np.c_[PERT_SH[EDIT_KEYS[e]], CLIP_SH["crop"]] for e in ["bars", "timestamp"]]
s_fin, _ = oof(Xo, y, scene, GroupKFold(13), copies); a, lo, hi = auc_ci(y, scene, s_fin, idx_s); print(f"  final model AUC {f(a, lo, hi, 4)}   (the paper reports 0.9600)")

def within_scene_auc(s, sign=1):
    """pairs of one abnormal and one normal video of the SAME scene; returns pooled pairwise AUC and number of pairs"""
    num = den = 0
    for u in np.unique(scene):
        ia = np.where((scene == u) & (y == 1))[0]; inn = np.where((scene == u) & (y == 0))[0]
        if len(ia) and len(inn): d = sign * (s[ia][:, None] - s[inn][None, :]); num += (d > 0).sum() + 0.5 * (d == 0).sum(); den += d.size
    return num / den, den
def pair_auc(s, sub, tol, same_scene=False):
    a_ = np.intersect1d(sub, np.where(y == 1)[0]); n_ = np.intersect1d(sub, np.where(y == 0)[0]); m = np.abs(lf[a_][:, None] - lf[n_][None, :]) < tol
    if same_scene: m &= scene[a_][:, None] == scene[n_][None, :]
    if m.sum() < 20: return np.nan, int(m.sum())
    d = s[a_][:, None] - s[n_][None, :]; return (((d > 0) & m).sum() + 0.5 * ((d == 0) & m).sum()) / m.sum(), int(m.sum())
def boot_pair(s, tol, same_scene=False, nb=300):
    est, npairs = pair_auc(s, np.arange(len(y)), tol, same_scene); bs = [pair_auc(s, ii, tol, same_scene)[0] for ii in idx_s[:nb]]; bs = [x for x in bs if not np.isnan(x)]
    return est, npairs, (np.percentile(bs, 2.5), np.percentile(bs, 97.5)) if len(bs) > 20 else (np.nan, np.nan)

# ---------------- 1 per-scene table
print("\n================ 1. Per scene: class counts, length, file size, and within-scene AUC ================")
fin_ws = {}; rowsT = []
print(f"{'scene':<6}{'normal':>7}{'abn.':>6}{'frames normal (median)':>24}{'frames abn.':>13}{'KB normal':>11}{'KB abn.':>9}{'AUC final':>11}{'AUC length*':>13}{'AUC KB*':>9}")
for u in np.unique(scene):
    m = scene == u; yn, ya = y[m] == 0, y[m] == 1
    r = dict(scene=u, n_normal=int(yn.sum()), n_abnormal=int(ya.sum()), frames_normal=np.median(M.frames[m][yn]) if yn.any() else np.nan, frames_abn=np.median(M.frames[m][ya]) if ya.any() else np.nan,
             kb_normal=np.median(kb[m][yn]) if yn.any() else np.nan, kb_abn=np.median(kb[m][ya]) if ya.any() else np.nan)
    if yn.any() and ya.any(): r.update(auc_final=roc_auc_score(y[m], s_fin[m]), auc_length=roc_auc_score(y[m], -lf[m]), auc_kb=roc_auc_score(y[m], kb[m]))
    rowsT.append(r); print(f"{u:<6}{r['n_normal']:>7}{r['n_abnormal']:>6}{r['frames_normal']:>24.0f}{r['frames_abn']:>13.0f}{r['kb_normal']:>11.1f}{r['kb_abn']:>9.1f}{r.get('auc_final', np.nan):>11.3f}{r.get('auc_length', np.nan):>13.3f}{r.get('auc_kb', np.nan):>9.3f}")
pd.DataFrame(rowsT).to_csv(f"{OUT}/shanghaitech_per_scene.csv", index=False); print("  * AUC length: shorter video = abnormal; AUC KB: larger file = abnormal (so values near 0.5 mean no cue, below 0.5 the opposite direction)")
for nm, s_, sg in [("final model", s_fin, 1), ("length (shorter = abnormal)", lf, -1), ("frame file size (KB)", kb, 1)]:
    a, n_ = within_scene_auc(s_, sg); print(f"  pooled within-scene pairwise AUC, {nm:<28} {a:.3f} over {n_} same-scene pairs")

# ---------------- 2 probes
print("\n================ 2. Probes on ShanghaiTech (leave-one-scene-out) ================")
sets = {"number of frames": lf[:, None], "file size of 8 frames (mean KB)": kb[:, None], "frames and file size": np.c_[lf, kb], "frames, file size, first-frame file size": np.c_[lf, kb, M.kb_first.values]}
for nm, X in sets.items():
    S = probe(X, y, sid, lambda sd: GroupKFold(13), [0]); a, lo, hi = auc_ci(y, scene, S[0], idx_s); print(f"  {nm:<44} AUC {f(a, lo, hi)}")

# ---------------- 3 final model against length
print("\n================ 3. Final model against length and file size ================")
from scipy.stats import spearmanr
for c, lab in [(0, "normal"), (1, "abnormal")]:
    m = y == c; print(f"  inside the {lab} class (n={m.sum()}): Spearman correlation of the model score with log frames {spearmanr(s_fin[m], lf[m]).correlation:+.2f}, with file size {spearmanr(s_fin[m], kb[m]).correlation:+.2f}")
q = pd.qcut(M.frames, 3, labels=["shortest third", "middle third", "longest third"], duplicates="drop")
for lab, S_ in M.groupby(q):
    ii = S_.index.values; cnt = f"n={len(ii):3d} ({int(y[ii].sum())} abnormal, {int((1 - y[ii]).sum())} normal)"; rng_ = f"frames {S_.frames.min()}-{S_.frames.max()}"
    if y[ii].sum() >= 5 and (1 - y[ii]).sum() >= 5: a, lo, hi = auc_ci(y[ii], scene[ii], s_fin[ii]); print(f"  {lab:<15} {rng_:<18} {cnt}  AUC {f(a, lo, hi)}")
    else: print(f"  {lab:<15} {rng_:<18} {cnt}  too few of one class")
for tol, ss in [(0.25, False), (0.5, False), (0.25, True), (0.5, True)]:
    est, npairs, (lo, hi) = boot_pair(s_fin, tol, ss); print(f"  length-matched pairs (within a factor {np.exp(tol):.2f}{', same scene' if ss else ''}): {npairs} pairs | pairwise AUC {est:.3f} (95% CI {lo:.3f}-{hi:.3f})")

# ---------------- 4 length-balanced training
print("\n================ 4. Final model trained with length-blind weights (classes balanced inside four length bins) ================")
bins = pd.qcut(lf, 4, labels=False, duplicates="drop"); w = np.zeros(len(y))
for b in np.unique(bins):
    for c in (0, 1):
        m = (bins == b) & (y == c); o = (bins == b) & (y == 1 - c)
        if m.any() and o.any(): w[m] = 1.0 / m.sum()
print("  clips per bin (normal / abnormal) and weight kept:", {int(b): (int(((bins == b) & (y == 0)).sum()), int(((bins == b) & (y == 1)).sum())) for b in np.unique(bins)}, "| clips with weight 0:", int((w == 0).sum()))
w = w / w[w > 0].mean()
s_w = np.zeros(len(y))
for tr, te in GroupKFold(13).split(Xo, y, scene):
    tr = tr[w[tr] > 0]; k = 1 + len(copies); Xtr = np.concatenate([Xo[tr]] + [c[tr] for c in copies]); ytr = np.tile(y[tr], k); wt = np.tile(w[tr], k)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    gs = GridSearchCV(pipe, {"logisticregression__C": [0.001, 0.01, 0.1]}, cv=GroupKFold(3), scoring="roc_auc", n_jobs=-1).fit(Xtr, ytr, groups=np.tile(tr, k), logisticregression__sample_weight=wt); s_w[te] = gs.decision_function(Xo[te])
a, lo, hi = auc_ci(y, scene, s_w, idx_s); print(f"  length-blind training: AUC {f(a, lo, hi, 4)}  (final model: {roc_auc_score(y, s_fin):.4f})")
d = [roc_auc_score(y[ii], s_w[ii]) - roc_auc_score(y[ii], s_fin[ii]) for ii in idx_s]; print(f"  paired difference (length-blind minus final): {roc_auc_score(y, s_w) - roc_auc_score(y, s_fin):+.4f} (95% CI {np.percentile(d, 2.5):+.4f} to {np.percentile(d, 97.5):+.4f})")
for tol, ss in [(0.25, False), (0.5, False), (0.5, True)]:
    est, npairs, (lo, hi) = boot_pair(s_w, tol, ss); print(f"  length-matched pairs (within a factor {np.exp(tol):.2f}{', same scene' if ss else ''}): {npairs} pairs | pairwise AUC {est:.3f} (95% CI {lo:.3f}-{hi:.3f})")
a_, n_ = within_scene_auc(s_w); print(f"  pooled within-scene pairwise AUC {a_:.3f} over {n_} pairs")
pd.DataFrame(dict(clip=names, label=y, scene=scene, frames=M.frames, kb_mean8=kb, score_final=s_fin, score_length_blind=s_w)).to_csv(f"{OUT}/shanghaitech_scores_length_control.csv", index=False)
print(f"\nSaved CSV files in {OUT}\n\n================ END OF SUMMARY ================")
