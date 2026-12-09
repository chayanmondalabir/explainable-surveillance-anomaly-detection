# STEP 14: per-scene results, scene influence, refitting, score scales, and false-alarm rates on ShanghaiTech.   CPU only, about 20-40 minutes.
# Part A (final model, uses the stored CLIP features, as Step 11b):
#   A1 per-scene table: class counts, errors at threshold 0, within-scene AUC, score levels per held-out scene
#   A2 score scales of the 13 scene models, and the pooled AUC after a score transformation FITTED INSIDE THE TRAINING FOLDS (Platt scaling on inner leave-one-scene-out scores of the training scenes)
#   A3 influence of every scene: pooled AUC without the scene (fixed predictions) and with REFITTING (models trained without the scene)
#   A4 paired scene bootstrap WITH REFITTING: scenes are resampled, the models are refitted on the sampled scenes and scored on the scenes that were not sampled; final model against scene-only features
# Part B (tracker and stride variants of Section 5.7, uses step5c_clip_scores.csv of Step 5c if it is attached):
#   operating-point comparison at threshold 0 (false-alarm rate, detection rate, balanced accuracy, counts) with paired scene resampling
# All fits use C = 0.1, the value that the inner validation chose in the 13 folds of the main analysis (so that fits can be repeated hundreds of times); the check line shows that this gives the paper's AUC.
import os, sys, glob, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
warnings.filterwarnings("ignore")
# ---------------- PATHS (each can be overridden with an environment variable of the same name) ----------------
RUN_ROOT = os.environ.get("RUN_ROOT", "./runs")
OUT = os.environ.get("OUT_DIR", "/kaggle/working/step14" if os.path.exists("/kaggle") else "./step14")
N_REFIT = int(os.environ.get("N_REFIT", 200)); N_BOOT = int(os.environ.get("N_BOOT", 1000)); C_FIX = 0.1; MARGIN = 0.010
# --------------------------------------
os.makedirs(OUT, exist_ok=True)
EDIT_KEYS = {"bars": "pert::add black bars (12% top+bottom)", "timestamp": "pert::add fake timestamp"}
def find(pattern, must=None, optional=False):
    hits = []
    for r in ["/kaggle/input", RUN_ROOT, "."]: hits += glob.glob(os.path.join(r, "**", pattern), recursive=True)
    hits = sorted(set(hits))
    if must: hits = [h for h in hits if must in h] or hits
    print(f"  {pattern}: {hits[0] if hits else 'NOT FOUND'}")
    if not hits and not optional: sys.exit(f"{pattern} not found")
    return hits[0] if hits else None

print("Looking for the input files:")
CLIP = np.load(find("clip/shanghaitech_step2b.npz", "backbones"), allow_pickle=True); PERT = np.load(find("shanghaitech_perturbed.npz"), allow_pickle=True); CSV5C = find("step5c_clip_scores.csv", optional=True)
names = CLIP["names"].astype(str); y = np.array([1 if str(l).lower().startswith("abn") else 0 for l in CLIP["labels"]]); scene = np.array([n.split("_")[0] for n in names]); U = list(np.unique(scene)); n = len(y)
Xo = np.c_[CLIP["scene"], CLIP["crop"]]; cp = [np.c_[PERT[EDIT_KEYS[e]], CLIP["crop"]] for e in EDIT_KEYS]; NS = CLIP["scene"].shape[1]
print(f"ShanghaiTech: {n} videos, {y.sum()} abnormal, {len(U)} scenes")

def fit(tr, cols=None):
    cols = slice(None) if cols is None else cols; X = np.concatenate([Xo[tr][:, cols]] + [c[tr][:, cols] for c in cp]); yy = np.tile(y[tr], 1 + len(cp))
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", C=C_FIX, max_iter=3000)).fit(X, yy)
def dec(m, idx, cols=None): return m.decision_function(Xo[idx][:, slice(None) if cols is None else cols])
by_scene = {u: np.where(scene == u)[0] for u in U}

# ------------------------------------------------ fits: 13 outer models and 78 pair models
print("\nFitting 13 outer models and 78 pair models (each leaves out one or two scenes) ...")
outer = Parallel(n_jobs=-1)(delayed(fit)(np.where(scene != u)[0]) for u in U)
s_fin = np.zeros(n)
for u, m in zip(U, outer): s_fin[by_scene[u]] = dec(m, by_scene[u])
pairs = [(a, b) for i, a in enumerate(U) for b in U[i + 1:]]
pm = Parallel(n_jobs=-1)(delayed(fit)(np.where((scene != a) & (scene != b))[0]) for a, b in pairs)
P = {}                                                 # P[(v, w)] = scores on scene w of the model trained without v and w
for (a, b), m in zip(pairs, pm): P[(a, b)] = dec(m, by_scene[b]); P[(b, a)] = dec(m, by_scene[a])
print(f"CHECK: pooled AUC with C = {C_FIX}: {roc_auc_score(y, s_fin):.4f}   (the paper reports 0.9600)")

def within(s, mask=None):
    num = den = 0
    for u in U:
        ia = np.where((scene == u) & (y == 1))[0]; inn = np.where((scene == u) & (y == 0))[0]
        if len(ia) and len(inn): d = s[ia][:, None] - s[inn][None, :]; num += (d > 0).sum() + 0.5 * (d == 0).sum(); den += d.size
    return num / den
ug = np.array(U); rng0 = np.random.RandomState(0); IDX = []
while len(IDX) < N_BOOT:
    ii = np.concatenate([by_scene[u] for u in rng0.choice(ug, len(ug))])
    if 0 < y[ii].sum() < len(ii): IDX.append(ii)

# ------------------------------------------------ A1 per-scene table
print("\n================ A1. Per scene (final model, threshold 0, each scene scored by the model that did not see it) ================")
print(f"{'scene':<6}{'normal':>7}{'abn.':>6}{'TN':>5}{'FP':>5}{'FN':>5}{'TP':>5}{'false-alarm %':>15}{'detection %':>13}{'within-scene AUC':>18}{'median score N':>16}{'median score A':>16}")
rowsA = []
for u in U:
    ii = by_scene[u]; yn, ya = ii[y[ii] == 0], ii[y[ii] == 1]; tn = int((s_fin[yn] <= 0).sum()); fp = len(yn) - tn; tp = int((s_fin[ya] > 0).sum()); fn = len(ya) - tp
    auc_u = roc_auc_score(y[ii], s_fin[ii]) if len(yn) and len(ya) else np.nan
    r = dict(scene=u, normal=len(yn), abnormal=len(ya), TN=tn, FP=fp, FN=fn, TP=tp, false_alarm_pct=100 * fp / len(yn) if len(yn) else np.nan, detection_pct=100 * tp / len(ya) if len(ya) else np.nan, within_scene_auc=auc_u, median_score_normal=np.median(s_fin[yn]) if len(yn) else np.nan, median_score_abnormal=np.median(s_fin[ya]) if len(ya) else np.nan)
    rowsA.append(r); print(f"{u:<6}{r['normal']:>7}{r['abnormal']:>6}{tn:>5}{fp:>5}{fn:>5}{tp:>5}{r['false_alarm_pct']:>15.1f}{r['detection_pct']:>13.1f}{auc_u:>18.3f}{r['median_score_normal']:>16.2f}{r['median_score_abnormal']:>16.2f}")
pd.DataFrame(rowsA).to_csv(f"{OUT}/A1_per_scene.csv", index=False)
fp_ = ((s_fin > 0) & (y == 0)).sum(); fn_ = ((s_fin <= 0) & (y == 1)).sum(); print(f"  total: false alarms {fp_} of {(y == 0).sum()} normal ({100 * fp_ / (y == 0).sum():.1f}%), missed {fn_} of {y.sum()} abnormal ({100 * fn_ / y.sum():.1f}%), balanced accuracy {balanced_accuracy_score(y, (s_fin > 0).astype(int)):.3f}")
ok = [r["within_scene_auc"] for r in rowsA if not np.isnan(r["within_scene_auc"])]; w_ = [r["normal"] * r["abnormal"] for r in rowsA if not np.isnan(r["within_scene_auc"])]
print(f"  scenes with both classes: {len(ok)} | unweighted mean of within-scene AUC {np.mean(ok):.3f} (min {np.min(ok):.3f}) | pair-weighted {np.average(ok, weights=w_):.3f} | pooled over scenes {roc_auc_score(y, s_fin):.3f}")
print(f"  scenes with only normal videos: {[str(r['scene']) for r in rowsA if r['abnormal'] == 0]}")

# ------------------------------------------------ A2 score scales and transformation fitted inside the training folds
print("\n================ A2. Score scales and a score transformation fitted inside the training folds ================")
raw_n = np.array([np.median(s_fin[(scene == u) & (y == 0)]) if ((scene == u) & (y == 0)).any() else np.nan for u in U])
print(f"  median score of the normal videos of a held-out scene, over the 13 models: min {np.nanmin(raw_n):.2f}, median {np.nanmedian(raw_n):.2f}, max {np.nanmax(raw_n):.2f}")
ab = np.array([np.median(s_fin[(scene == u) & (y == 1)]) if ((scene == u) & (y == 1)).any() else np.nan for u in U]); print(f"  median score of the abnormal videos: min {np.nanmin(ab):.2f}, median {np.nanmedian(ab):.2f}, max {np.nanmax(ab):.2f}")
s_cal = np.zeros(n)
for v in U:
    tr_idx = np.concatenate([by_scene[w] for w in U if w != v]); sc_tr = np.concatenate([P[(v, w)] for w in U if w != v]); pl = LogisticRegression(class_weight="balanced").fit(sc_tr[:, None], y[tr_idx])
    s_cal[by_scene[v]] = pl.decision_function(s_fin[by_scene[v]][:, None])
a_raw = roc_auc_score(y, s_fin); a_cal = roc_auc_score(y, s_cal); d = [roc_auc_score(y[ii], s_cal[ii]) - roc_auc_score(y[ii], s_fin[ii]) for ii in IDX]
print(f"  pooled AUC, raw scores: {a_raw:.4f} | after Platt scaling fitted on inner leave-one-scene-out scores of the training scenes: {a_cal:.4f} | paired difference {a_cal - a_raw:+.4f} (95% CI {np.percentile(d, 2.5):+.4f} to {np.percentile(d, 97.5):+.4f})")
for nm, s_ in [("raw, threshold 0", s_fin), ("after the transformation, threshold 0", s_cal)]:
    p = (s_ > 0).astype(int); print(f"  {nm:<38} balanced accuracy {balanced_accuracy_score(y, p):.3f} | false alarms {100 * ((p == 1) & (y == 0)).sum() / (y == 0).sum():.1f}% | detections {100 * ((p == 1) & (y == 1)).sum() / y.sum():.1f}%")
print(f"  macro within-scene AUC does not compare scores between models: {np.mean(ok):.3f} (see A1)")

# ------------------------------------------------ A3 influence of each scene
print("\n================ A3. Influence of each scene on the pooled AUC ================")
print(f"{'scene left out':<16}{'videos':>7}{'abn.':>6}{'AUC, fixed predictions':>25}{'AUC, models refitted without it':>34}")
rowsI = []
for v in U:
    keep = scene != v; a_fix = roc_auc_score(y[keep], s_fin[keep]); idx_ = np.concatenate([by_scene[w] for w in U if w != v]); sc_ = np.concatenate([P[(v, w)] for w in U if w != v]); a_ref = roc_auc_score(y[idx_], sc_)
    rowsI.append(dict(scene=v, videos=int((~keep).sum()), abnormal=int(y[~keep].sum()), auc_fixed=a_fix, auc_refit=a_ref)); print(f"{v:<16}{(~keep).sum():>7}{int(y[~keep].sum()):>6}{a_fix:>25.4f}{a_ref:>34.4f}")
I = pd.DataFrame(rowsI); I.to_csv(f"{OUT}/A3_scene_influence.csv", index=False)
print(f"  fixed predictions: range {I.auc_fixed.min():.4f} ({I.loc[I.auc_fixed.idxmin(), 'scene']} left out) to {I.auc_fixed.max():.4f} ({I.loc[I.auc_fixed.idxmax(), 'scene']} left out) | refitted: range {I.auc_refit.min():.4f} to {I.auc_refit.max():.4f} | all-scene value {a_raw:.4f}")

# ------------------------------------------------ A4 paired scene bootstrap with refitting
print(f"\n================ A4. Scene bootstrap WITH REFITTING ({N_REFIT} resamples; models are fitted on the sampled scenes and scored on the scenes not sampled) ================")
def one(b):
    r = np.random.RandomState(1000 + b); smp = r.choice(U, len(U)); inb = sorted(set(smp)); oob = [u for u in U if u not in inb]
    tr = np.concatenate([by_scene[u] for u in inb]); te = np.concatenate([by_scene[u] for u in oob]) if oob else np.array([], int)
    if len(te) == 0 or len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2: return None
    mf = fit(tr); ms = fit(tr, slice(0, NS)); return roc_auc_score(y[te], dec(mf, te)), roc_auc_score(y[te], dec(ms, te, slice(0, NS))), len(oob)
res = [r for r in Parallel(n_jobs=-1)(delayed(one)(b) for b in range(N_REFIT)) if r is not None]; A = np.array(res)
print(f"  valid resamples: {len(A)} (mean number of unsampled scenes: {A[:, 2].mean():.1f})")
print(f"  final model (scene + crops):  AUC median {np.median(A[:, 0]):.3f} (2.5th-97.5th percentile {np.percentile(A[:, 0], 2.5):.3f}-{np.percentile(A[:, 0], 97.5):.3f})")
print(f"  scene features only:          AUC median {np.median(A[:, 1]):.3f} ({np.percentile(A[:, 1], 2.5):.3f}-{np.percentile(A[:, 1], 97.5):.3f})")
dd = A[:, 0] - A[:, 1]; print(f"  paired difference (final minus scene only): mean {dd.mean():+.3f}, median {np.median(dd):+.3f} (95% interval {np.percentile(dd, 2.5):+.3f} to {np.percentile(dd, 97.5):+.3f}) | final higher in {100 * (dd > 0).mean():.0f}% of resamples, above the margin of {-MARGIN} in {100 * (dd > -MARGIN).mean():.0f}%")
pd.DataFrame(A, columns=["auc_final", "auc_scene_only", "n_unsampled_scenes"]).to_csv(f"{OUT}/A4_refit_bootstrap.csv", index=False)

# ------------------------------------------------ B tracker / stride operating points
if CSV5C:
    print("\n================ B. Tracker and stride variants: operating point at threshold 0 (ShanghaiTech, scores of Step 5c) ================")
    D = pd.read_csv(CSV5C); assert [str(x) for x in D["name"]] == list(names) or set(D["name"].astype(str)) == set(names), "clip names differ"
    D = D.set_index(D["name"].astype(str)).loc[names].reset_index(drop=True); yb = D["y"].values; sb = np.array([str(x).split("_")[0] for x in names]); cols = [c for c in D.columns if c not in ("name", "scene", "y")]
    byb = {u: np.where(sb == u)[0] for u in U}; rg = np.random.RandomState(0); IB = []
    while len(IB) < N_BOOT:
        ii = np.concatenate([byb[u] for u in rg.choice(U, len(U))])
        if 0 < yb[ii].sum() < len(ii): IB.append(ii)
    def met(s, ii=None):
        ii = np.arange(len(yb)) if ii is None else ii; p = (s[ii] > 0).astype(int); t = yb[ii]; return dict(auc=roc_auc_score(t, s[ii]), ba=balanced_accuracy_score(t, p), fpr=((p == 1) & (t == 0)).sum() / max((t == 0).sum(), 1), tpr=((p == 1) & (t == 1)).sum() / max((t == 1).sum(), 1))
    print(f"{'configuration':<22}{'AUC':>7}{'bal.acc.':>10}{'false alarms':>14}{'detections':>12}{'FP':>5}{'FN':>5}{'alerts':>8}{'within-scene AUC':>18}")
    rowsB = []
    for c in cols:
        s = D[c].values; m = met(s); p = s > 0; fp = int((p & (yb == 0)).sum()); fn = int((~p & (yb == 1)).sum())
        num = den = 0
        for u in U:
            ia = byb[u][yb[byb[u]] == 1]; inn = byb[u][yb[byb[u]] == 0]
            if len(ia) and len(inn): dd_ = s[ia][:, None] - s[inn][None, :]; num += (dd_ > 0).sum() + 0.5 * (dd_ == 0).sum(); den += dd_.size
        rowsB.append(dict(config=c, **m, FP=fp, FN=fn, alerts=int(p.sum()), within_scene_auc=num / den)); print(f"{c:<22}{m['auc']:>7.3f}{m['ba']:>10.3f}{100 * m['fpr']:>13.1f}%{100 * m['tpr']:>11.1f}%{fp:>5}{fn:>5}{int(p.sum()):>8}{num / den:>18.3f}")
    pd.DataFrame(rowsB).to_csv(f"{OUT}/B_operating_points.csv", index=False)
    print("\n  Paired scene resampling (same resamples for all); difference A - B with 95% interval:")
    pairsB = [(f"iou_s{k}", f"deepsort_s{k}") for k in [1, 2, 4, 8] if f"iou_s{k}" in cols and f"deepsort_s{k}" in cols] + [(f"{t}_s{k}", f"{t}_s1") for t in ["deepsort", "iou"] for k in [2, 4, 8] if f"{t}_s{k}" in cols and f"{t}_s1" in cols]
    rowsP = []
    for a, b in pairsB:
        ma, mb = met(D[a].values), met(D[b].values); bs = {k: [] for k in ma}
        for ii in IB:
            x, z = met(D[a].values, ii), met(D[b].values, ii)
            for k in ma: bs[k].append(x[k] - z[k])
        line = f"  {a:<12} - {b:<12}"
        for k, lab in [("auc", "AUC"), ("ba", "bal.acc."), ("fpr", "false-alarm rate"), ("tpr", "detection rate")]:
            lo, hi = np.percentile(bs[k], [2.5, 97.5]); line += f" | {lab} {ma[k] - mb[k]:+.3f} [{lo:+.3f}, {hi:+.3f}]"; rowsP.append(dict(A=a, B=b, measure=lab, diff=ma[k] - mb[k], lo=lo, hi=hi))
        print(line)
    pd.DataFrame(rowsP).to_csv(f"{OUT}/B_paired_operating_points.csv", index=False)
    ref = "deepsort_s1" if "deepsort_s1" in cols else cols[0]; oth = "iou_s1" if "iou_s1" in cols else cols[-1]
    print(f"\n  False alarms and misses per scene, {ref} against {oth}:"); print(f"  {'scene':<6}{'normal':>7}{'abn.':>6}   {ref + ' FP/FN':<22}{oth + ' FP/FN'}")
    for u in U:
        ii = byb[u]; f_ = lambda c: f"{int(((D[c].values[ii] > 0) & (yb[ii] == 0)).sum())}/{int(((D[c].values[ii] <= 0) & (yb[ii] == 1)).sum())}"; print(f"  {u:<6}{int((yb[ii] == 0).sum()):>7}{int(yb[ii].sum()):>6}   {f_(ref):<22}{f_(oth)}")
else: print("\nPart B skipped: step5c_clip_scores.csv not found (attach the Step 5c output).")
print(f"\nSaved CSV files in {OUT}\n\n================ END OF SUMMARY ================")
