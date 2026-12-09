# STEP 12b: ShanghaiTech, pairs of one abnormal and one normal video that have the SAME frame file size (CPU only, about 1 minute).  Follow-up to Step 12.
# Input: shanghaitech_degraded_features.npz written by Step 12 (it holds the final model's out-of-fold scores s0, the labels, the scenes and the mean file size of the 16 sampled frames).
# Question: if file size cannot help (the two videos of a pair are equally large), does the final model still rank the abnormal video above the normal one?
import os, glob, numpy as np
from sklearn.metrics import roc_auc_score
# ---------------- PATHS (each can be overridden with an environment variable of the same name) ----------------
NPZ = os.environ.get("NPZ", "/kaggle/working/step12/shanghaitech_degraded_features.npz")      # (path of the file written by Step 12)
# --------------------------------------
Z = np.load(NPZ, allow_pickle=True); y = Z["y"]; scene = Z["scene"]; s = Z["s0"]; kb = Z["kb_orig q95"]; lk = np.log(kb)
print(f"{len(y)} videos, {y.sum()} abnormal; final-model AUC {roc_auc_score(y, s):.4f}; mean KB of 16 frames: normal {np.median(kb[y == 0]):.1f} (range {kb[y == 0].min():.0f}-{kb[y == 0].max():.0f}), abnormal {np.median(kb[y == 1]):.1f} ({kb[y == 1].min():.0f}-{kb[y == 1].max():.0f})")
ug = np.unique(scene); by = {u: np.where(scene == u)[0] for u in ug}; rng = np.random.RandomState(0); idx = []
while len(idx) < 1000:
    ii = np.concatenate([by[u] for u in rng.choice(ug, len(ug))])
    if 0 < y[ii].sum() < len(ii): idx.append(ii)
def pairs(sub, tol, other_scene):
    a_ = np.intersect1d(sub, np.where(y == 1)[0]); n_ = np.intersect1d(sub, np.where(y == 0)[0]); m = np.abs(lk[a_][:, None] - lk[n_][None, :]) < tol
    if other_scene: m &= scene[a_][:, None] != scene[n_][None, :]
    if m.sum() < 20: return np.nan, int(m.sum()), np.nan, 0
    d = s[a_][:, None] - s[n_][None, :]; au = (((d > 0) & m).sum() + 0.5 * ((d == 0) & m).sum()) / m.sum()
    return au, int(m.sum()), len(np.unique(np.where(m)[0])), len(np.unique(np.where(m)[1]))
print("\nPairs of one abnormal and one normal video whose mean frame file sizes differ by less than the given factor (the pair comes from DIFFERENT scenes, so scene cannot help either):")
for tol in [0.10, 0.20, 0.30]:
    est, npairs, na, nn = pairs(np.arange(len(y)), tol, True)
    bs = [pairs(ii, tol, True)[0] for ii in idx[:500]]; bs = [b for b in bs if not np.isnan(b)]
    print(f"  size within a factor {np.exp(tol):.2f}: {npairs} pairs ({na} abnormal and {nn} normal videos take part) | pairwise AUC of the final model {est:.3f} (95% CI {np.percentile(bs, 2.5):.3f}-{np.percentile(bs, 97.5):.3f})")
print("\nAUC inside thirds of the file size (all videos):")
q = np.quantile(kb, [1 / 3, 2 / 3]); lab = np.digitize(kb, q)
for k, nm in enumerate(["smallest third", "middle third", "largest third"]):
    ii = np.where(lab == k)[0]
    if y[ii].sum() >= 5 and (1 - y[ii]).sum() >= 5: print(f"  {nm:<15} {kb[ii].min():5.0f}-{kb[ii].max():5.0f} KB  n={len(ii)} ({int(y[ii].sum())} abnormal, {int((1 - y[ii]).sum())} normal)  AUC {roc_auc_score(y[ii], s[ii]):.3f}")
    else: print(f"  {nm:<15} {kb[ii].min():5.0f}-{kb[ii].max():5.0f} KB  n={len(ii)} ({int(y[ii].sum())} abnormal, {int((1 - y[ii]).sum())} normal)  too few of one class")
print("\n================ END OF SUMMARY ================")
