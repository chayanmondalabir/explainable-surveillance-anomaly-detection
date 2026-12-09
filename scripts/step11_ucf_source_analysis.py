# STEP 11: what can the trimmed UCF-Crime clips tell us, and what can they not?   CPU only, about 20-40 minutes.
# We only have the 340 trimmed clips (no untrimmed originals), so a true untrimmed test is not possible.  This step measures the three questions that matter here:
#   A  clip metadata alone (length, resolution, frame rate, file size, bit rate) as a probe: can the label be read from how the clip was cut and stored?
#   B  source-format groups (width x height @ frame rate): final-model AUC inside each group, and with whole format groups held out
#   C  clip length: final-model AUC inside length thirds and on length-matched pairs of one anomalous and one normal clip
#   D  the same metadata probe on ShanghaiTech (whole, untrimmed videos)
# Inputs: the UCF-Crime and ShanghaiTech datasets, Step 2b, Step 3c ("all-backbones"), Step 3d-b outputs (the same inputs as Step 6d).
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
OUT = os.environ.get("OUT", "/kaggle/working/step11" if os.path.exists("/kaggle") else "./step11")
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

# ------------------------------------------------------------------ inputs
print("Looking for the input files:")
CLIP_SH = np.load(find("clip/shanghaitech_step2b.npz", "backbones"), allow_pickle=True); CLIP_UC = np.load(find("clip/ucf_crime_step2b.npz", "backbones"), allow_pickle=True)
VIT_UC = np.load(find("ucf_crime_step2b.npz", "step2b_features"), allow_pickle=True); PERT_UC = np.load(find("ucf_crime_perturbed.npz"), allow_pickle=True)
names = CLIP_UC["names"].astype(str); labels = CLIP_UC["labels"].astype(str); y = np.array([0 if l.lower().startswith("normal") else 1 for l in labels])
Z = VIT_UC["scene"][:, :768]; Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9); Sm = Z @ Z.T; np.fill_diagonal(Sm, 0)
_, ug = connected_components(csr_matrix(Sm > 0.97), directed=False)
folder = np.array([n.split("/")[0] for n in names]); print(f"\nUCF-Crime: {len(names)} clips, {y.sum()} anomalous, {(1 - y).sum()} normal, {len(np.unique(ug))} duplicate groups")
print("clips per class folder:", dict(pd.Series(folder).value_counts())); print("examples of normal file names:", [n for n in names[y == 0]][:4], "| anomalous:", [n for n in names[y == 1]][:3])

# ------------------------------------------------------------------ metadata
def ucf_meta():
    rows = []
    for n in names:
        p = os.path.join(UCF_ROOT, *n.split("/")); cap = cv2.VideoCapture(p)
        fps = cap.get(cv2.CAP_PROP_FPS); nf = cap.get(cv2.CAP_PROP_FRAME_COUNT); w = cap.get(cv2.CAP_PROP_FRAME_WIDTH); h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        fc = int(cap.get(cv2.CAP_PROP_FOURCC)); cap.release(); sz = os.path.getsize(p) if os.path.exists(p) else np.nan
        dur = nf / fps if fps and fps > 0 else np.nan; rows.append(dict(clip=n, width=w, height=h, fps=fps, frames=nf, duration_s=dur, size_mb=sz / 1e6, kbps=sz * 8 / 1e3 / dur if dur and dur > 0 else np.nan,
                                                                                   codec="".join(chr((fc >> 8 * k) & 255) for k in range(4)) if fc else ""))
    return pd.DataFrame(rows)
M = ucf_meta(); M["label"] = y; M["group"] = ug
if M[["duration_s", "width", "height"]].isna().any().any() or (M.duration_s <= 0).any(): sys.exit("Some clips could not be opened: check DATA_ROOT (UCF_ROOT must contain the class folders).")
M.to_csv(f"{OUT}/ucf_clip_metadata.csv", index=False)
print("\nMetadata by class (median, 5th-95th percentile):")
for c, lab in [(1, "anomalous"), (0, "normal")]:
    S_ = M[M.label == c]; print(f"  {lab:<10} n={len(S_):3d} | duration {S_.duration_s.median():.1f} s ({S_.duration_s.quantile(.05):.1f}-{S_.duration_s.quantile(.95):.1f}) | fps {S_.fps.median():.1f} | width x height most common {S_.groupby(['width','height']).size().idxmax()} | size {S_.size_mb.median():.2f} MB | bit rate {S_.kbps.median():.0f} kbps")

# ------------------------------------------------------------------ A  metadata probes
print("\n================ A. UCF-Crime: label predicted from clip metadata ONLY (same grouped five-fold CV; mean of 5 fold seeds, interval for seed 42) ================")
ld = np.log(M.duration_s.values); sets = {"duration only": ld[:, None], "resolution and frame rate": M[["width", "height", "fps"]].values, "file size and bit rate": np.c_[np.log(M.size_mb.values + 1e-6), np.log(M.kbps.values + 1e-6)],
        "all metadata": np.c_[ld, M[["width", "height", "fps"]].values, np.log(M.size_mb.values + 1e-6), np.log(M.kbps.values + 1e-6)]}
idx_u = boot_idx(y, ug); rowsA = []
for nm, X in sets.items():
    S = probe(X, y, ug, lambda sd: StratifiedGroupKFold(5, shuffle=True, random_state=sd), SEEDS); a = [roc_auc_score(y, s) for s in S]; _, lo, hi = auc_ci(y, ug, S[0], idx_u)
    print(f"  {nm:<28} AUC {np.mean(a):.3f} (seed 42: {a[0]:.3f}, 95% CI {lo:.3f}-{hi:.3f}; range over seeds {min(a):.3f}-{max(a):.3f})"); rowsA.append(dict(probe=nm, auc_mean=np.mean(a), auc_seed42=a[0], ci_lo=lo, ci_hi=hi))
pd.DataFrame(rowsA).to_csv(f"{OUT}/ucf_metadata_probe.csv", index=False)

# ------------------------------------------------------------------ final model out-of-fold scores (as in Step 6d / the paper)
print("\nFinal model out-of-fold scores (CLIP scene+crops, edit-augmented, grouped 5-fold, seed 42) ...")
Xo = np.c_[CLIP_UC["scene"], CLIP_UC["crop"]]; copies = [np.c_[PERT_UC[EDIT_KEYS[e]], CLIP_UC["crop"]] for e in ["bars", "timestamp", "strip"]]
s_fin, _ = oof(Xo, y, ug, StratifiedGroupKFold(5, shuffle=True, random_state=42), copies); a, lo, hi = auc_ci(y, ug, s_fin, idx_u)
print(f"  final model AUC {f(a, lo, hi, 4)}   (the paper reports 0.9874)")
M["score"] = s_fin

# ------------------------------------------------------------------ B  source-format groups
print("\n================ B. UCF-Crime source-format groups (width x height @ frame rate) ================")
M["fmt"] = [f"{int(w)}x{int(h)}@{fp:.0f}" for w, h, fp in zip(M.width, M.height, M.fps)]
T = M.groupby("fmt").agg(clips=("label", "size"), anomalous=("label", "sum")).assign(normal=lambda d: d.clips - d.anomalous).sort_values("clips", ascending=False); print(T.to_string())
T.to_csv(f"{OUT}/ucf_format_groups.csv")
print("\n  final-model AUC inside each format group (groups with at least 5 clips of each class):")
rowsB = []
for fm, S_ in M.groupby("fmt"):
    if S_.label.sum() >= 5 and (1 - S_.label).sum() >= 5:
        ii = S_.index.values; a, lo, hi = auc_ci(y[ii], ug[ii], s_fin[ii]); print(f"    {fm:<14} n={len(ii):3d} ({int(S_.label.sum())} anomalous, {int((1 - S_.label).sum())} normal)  AUC {f(a, lo, hi)}"); rowsB.append(dict(fmt=fm, n=len(ii), auc=a, lo=lo, hi=hi))
if not rowsB: print("    no format group has at least 5 clips of each class")
pd.DataFrame(rowsB).to_csv(f"{OUT}/ucf_auc_within_format.csv", index=False)
fid = pd.factorize(M.fmt)[0]; nf = len(np.unique(fid)); print(f"\n  whole format groups held out ({nf} groups, GroupKFold with k = {min(5, nf)}):")
if nf >= 2:
    s_f, _ = oof(Xo, y, fid, GroupKFold(min(5, nf)), copies); a, lo, hi = auc_ci(y, ug, s_f); print(f"    pooled AUC {f(a, lo, hi, 4)}   (pooled over folds trained on different groups; compare with {roc_auc_score(y, s_fin):.4f} for the paper's folds)")
    # leave one format group out, groups that have both classes
    rowsL = []
    for fm, S_ in M.groupby("fmt"):
        if S_.label.sum() >= 5 and (1 - S_.label).sum() >= 5:
            te = S_.index.values; tr = np.setdiff1d(np.arange(len(y)), te); Xtr = np.concatenate([Xo[tr]] + [c[tr] for c in copies]); k = 1 + len(copies)
            (o,), C = fit_scores(Xtr, np.tile(y[tr], k), np.tile(tr, k), [Xo[te]]); a, lo, hi = auc_ci(y[te], ug[te], o); print(f"    leave out {fm:<14} n={len(te):3d}  AUC {f(a, lo, hi)} (trained on {len(tr)} clips, C={C})"); rowsL.append(dict(fmt=fm, n=len(te), auc=a, lo=lo, hi=hi))
    pd.DataFrame(rowsL).to_csv(f"{OUT}/ucf_leave_format_out.csv", index=False)

# ------------------------------------------------------------------ C  clip length
print("\n================ C. UCF-Crime: does clip length carry the result? ================")
q = pd.qcut(M.duration_s, 3, labels=["shortest third", "middle third", "longest third"], duplicates="drop")
for lab, S_ in M.groupby(q):
    ii = S_.index.values
    if y[ii].sum() >= 5 and (1 - y[ii]).sum() >= 5: a, lo, hi = auc_ci(y[ii], ug[ii], s_fin[ii]); print(f"  {lab:<15} duration {S_.duration_s.min():5.1f}-{S_.duration_s.max():5.1f} s  n={len(ii):3d} ({int(y[ii].sum())} anomalous, {int((1 - y[ii]).sum())} normal)  AUC {f(a, lo, hi)}")
    else: print(f"  {lab:<15} duration {S_.duration_s.min():5.1f}-{S_.duration_s.max():5.1f} s  n={len(ii):3d} ({int(y[ii].sum())} anomalous, {int((1 - y[ii]).sum())} normal)  too few clips of one class")
ia = np.where(y == 1)[0]; inn = np.where(y == 0)[0]
for tol in [0.25, 0.5]:
    ok = np.abs(ld[ia][:, None] - ld[inn][None, :]) < tol
    def pair_auc(sub):
        a_ = np.intersect1d(sub, ia); n_ = np.intersect1d(sub, inn); m = np.abs(ld[a_][:, None] - ld[n_][None, :]) < tol
        if m.sum() < 20: return np.nan
        d = s_fin[a_][:, None] - s_fin[n_][None, :]; return (((d > 0) & m).sum() + 0.5 * ((d == 0) & m).sum()) / m.sum()
    est = pair_auc(np.arange(len(y))); bs = [pair_auc(ii) for ii in idx_u[:500]]; bs = [x for x in bs if not np.isnan(x)]
    print(f"  length-matched pairs (|log duration ratio| < {tol}, i.e. within a factor {np.exp(tol):.2f}): {int(ok.sum())} of {ok.size} anomalous-normal pairs ({100 * ok.mean():.0f}%) | pairwise AUC {est:.3f} (95% CI {np.percentile(bs, 2.5):.3f}-{np.percentile(bs, 97.5):.3f})")

# ------------------------------------------------------------------ D  ShanghaiTech
print("\n================ D. ShanghaiTech (whole videos): length and size probe, leave-one-scene-out ================")
shn = CLIP_SH["names"].astype(str); ys = np.array([1 if str(l).lower().startswith("abn") else 0 for l in CLIP_SH["labels"]]); scene = np.array([x.split("_")[0] for x in shn])
fold_paths = {}
with open(SH_ANNOT) as fh:
    for line in fh:
        p = line.strip().split()
        if len(p) == 5: fold_paths[os.path.basename(p[0])] = os.path.join(SH_BASE, p[0].split("/", 1)[1])
rows = []
for n in shn:
    fl = fold_paths.get(n)
    fs = [] if fl is None else next((sorted(glob.glob(os.path.join(fl, f"*{e}"))) for e in IMG_EXTS if glob.glob(os.path.join(fl, f"*{e}"))), [])
    if fs: im = cv2.imread(fs[0]); rows.append(dict(clip=n, frames=len(fs), width=im.shape[1], height=im.shape[0], kb=os.path.getsize(fs[0]) / 1e3))
    else: rows.append(dict(clip=n, frames=np.nan, width=np.nan, height=np.nan, kb=np.nan))
SH = pd.DataFrame(rows); SH["label"] = ys; SH["scene"] = scene; SH.to_csv(f"{OUT}/shanghaitech_clip_metadata.csv", index=False)
if SH.frames.isna().any(): print("  frame folders not found for", int(SH.frames.isna().sum()), "clips: check DATA_ROOT; skipping part D")
else:
    print(f"  frames per video: anomalous median {SH[SH.label == 1].frames.median():.0f}, normal median {SH[SH.label == 0].frames.median():.0f}")
    Xs = np.c_[np.log(SH.frames.values), SH.width.values, SH.height.values, SH.kb.values]; sc_ids = pd.factorize(scene)[0]; idx_s = boot_idx(ys, scene)
    for nm, X in {"number of frames only": Xs[:, :1], "frames, frame size, and size of the first frame file": Xs}.items():
        S = probe(X, ys, sc_ids, lambda sd: GroupKFold(13), [0]); a, lo, hi = auc_ci(ys, scene, S[0], idx_s); print(f"  {nm:<52} leave-one-scene-out AUC {f(a, lo, hi)}")
print(f"\nSaved CSV files in {OUT}\n\n================ END OF SUMMARY ================")
