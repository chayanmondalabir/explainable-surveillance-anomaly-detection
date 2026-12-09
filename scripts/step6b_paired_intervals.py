# STEP 6b: paired intervals for every named comparison.   CPU only, about 10-30 minutes.
#
# What it does
#   1. Re-fits the leave-one-scene-out (ShanghaiTech) and duplicate-grouped 5-fold (UCF-Crime) models of Table 4 and Step 3e
#      (same features, same classifier, same folds) and SAVES the pooled out-of-fold score of every clip for every configuration.
#   2. For each named comparison it resamples whole groups (scenes / near-duplicate groups) B times, computes both AUCs on the
#      SAME resample and reports the paired difference with a percentile 95% interval.
#   3. Prints unrounded AUCs and signed gains, and a verdict under a margin that is fixed here BEFORE looking at results:
#         MARGIN = 0.010 AUC  (the same loss that the paper's own acceptance rule allows)
#         "retained"  : lower end of the 95% interval of (new - reference) is above -MARGIN
#         "better"    : lower end above 0;  "worse": upper end below 0;  otherwise "inconclusive"
# Inputs (as Kaggle inputs): Step 3c output (folder "backbones"), Step 3d-b output, Step 2b output, Step 4b output.
import os, sys, glob, json, warnings
import numpy as np, pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

OUT = os.environ.get("OUT", "/kaggle/working/step6b" if os.path.exists("/kaggle") else "./step6b")
B = int(os.environ.get("BOOT", 2000))
MARGIN = 0.010
os.makedirs(OUT, exist_ok=True)
P_KEYS = {"bars": "pert::add black bars (12% top+bottom)", "timestamp": "pert::add fake timestamp", "strip": "pert::strip existing black borders"}


def find(pattern, must=None):
    hits = []
    for r in ["/kaggle/input", os.environ.get("RUN_ROOT", "./runs"), "."]:
        hits += glob.glob(os.path.join(r, "**", pattern), recursive=True)
    hits = sorted(set(hits))
    if must: hits = [h for h in hits if must in h] or hits
    print(f"  {pattern}: {hits[0] if hits else 'NOT FOUND'}" + (f"  (+{len(hits)-1} other)" if len(hits) > 1 else ""))
    return hits[0] if hits else None


print("Looking for the input files:")
PERT = {t: os.environ.get(f"PERT_{t}") or find(f"{t}_perturbed.npz") for t in ["shanghaitech", "ucf_crime"]}
VIT_UCF = os.environ.get("VIT_UCF") or find("ucf_crime_step2b.npz", "step2b_features")
ATTR = {t: os.environ.get(f"ATTR_{t}") or find(f"{t}_attr.npz") for t in ["shanghaitech", "ucf_crime"]}
if not (all(PERT.values()) and VIT_UCF):
    sys.exit("Some input files were not found. Check that Step 3c, 3d-b and 2b outputs are attached to the notebook.")
# every folder that holds <tag>_step2b.npz WITH a "crop" array is a backbone (clip, dinov2, mobilenetv2, vit ...), wherever it is attached
BBDIRS = {}
for r in ["/kaggle/input", os.environ.get("RUN_ROOT", "./runs")]:
    for f in sorted(glob.glob(os.path.join(r, "**", "shanghaitech_step2b.npz"), recursive=True)):
        try:
            if "crop" in np.load(f, allow_pickle=True).files:
                _nm = os.path.basename(os.path.dirname(f)); _nm = "vit" if _nm == "step2b_features" else _nm   # Step 2b folder = ViT-B (ImageNet-21k) features
                BBDIRS.setdefault(_nm, os.path.dirname(f))
        except Exception as ex: print("  skipped", f, ex)
BACKBONES = sorted(BBDIRS)
print("Backbones found:", {k: BBDIRS[k] for k in BACKBONES})
if "clip" not in BBDIRS: sys.exit("No CLIP backbone folder found.")
if not any(k.startswith("vit") for k in BBDIRS):
    print("WARNING: no ViT-B folder with crop features found; Table 4 needs it. Provide the Step 3c output that contains the ViT-B folder.")


# ------------------------------------------------------------------ models
def fit_scores(Xtr, ytr, ctr, Xtests):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))
    gs = GridSearchCV(pipe, {"logisticregression__C": [0.001, 0.01, 0.1]}, cv=GroupKFold(3), scoring="f1_macro", n_jobs=-1)
    gs.fit(Xtr, ytr, groups=ctr)
    return [gs.decision_function(X) for X in Xtests]


def oof(X, y, groups, splitter):
    s = np.zeros(len(y))
    for tr, te in splitter.split(X, y, groups): s[te] = fit_scores(X[tr], y[tr], tr, [X[te]])[0]
    return s


def oof_edit(Xo, Xp, perts, y, groups, splitter, regimes):
    """regimes: {name: [edits used in training]};  returns {(regime, 'clean'|edit): scores}"""
    S = {(r, c): np.zeros(len(y)) for r in regimes for c in ["clean"] + perts}
    for tr, te in splitter.split(Xo, y, groups):
        for r, tp in regimes.items():
            Xtr = np.concatenate([Xo[tr]] + [Xp[p][tr] for p in tp]); ytr = np.tile(y[tr], 1 + len(tp)); ctr = np.tile(tr, 1 + len(tp))
            outs = fit_scores(Xtr, ytr, ctr, [Xo[te]] + [Xp[p][te] for p in perts])
            for c, o in zip(["clean"] + perts, outs): S[(r, c)][te] = o
    return S


# ------------------------------------------------------------------ paired bootstrap
class Boot:
    def __init__(self, y, groups, n=B, seed=0):
        ug = np.unique(groups); by = {g: np.where(groups == g)[0] for g in ug}; rng = np.random.RandomState(seed)
        self.y = y; self.idx = []
        while len(self.idx) < n:
            ii = np.concatenate([by[g] for g in rng.choice(ug, len(ug))])
            if 0 < y[ii].sum() < len(ii): self.idx.append(ii)
        self.ng = len(ug)

    def metric(self, fn):                      # fn(idx) -> number, on the SAME resamples for every model
        return np.array([fn(ii) for ii in self.idx])

    def auc(self, s): return np.array([roc_auc_score(self.y[ii], s[ii]) for ii in self.idx])


def verdict(lo, hi):
    if lo > 0: return "better"
    if hi < 0: return "worse"
    if lo > -MARGIN: return "retained (within margin)"
    return "inconclusive"


ROWS = []; SCORES = {}


def compare(ds, bt, label, new_name, new_s, ref_name, ref_s, what="AUC"):
    if what == "AUC":
        a = roc_auc_score(bt.y, new_s); r = roc_auc_score(bt.y, ref_s); d = bt.auc(new_s) - bt.auc(ref_s)
    else:                                       # "changed" = share of predictions that flip, new_s / ref_s are 0/1 arrays
        a = new_s.mean() * 100; r = ref_s.mean() * 100; d = 100 * (bt.metric(lambda ii: new_s[ii].mean()) - bt.metric(lambda ii: ref_s[ii].mean()))
    lo, hi = np.percentile(d, [2.5, 97.5])
    ROWS.append(dict(dataset=ds, comparison=label, measure=what, new=new_name, reference=ref_name, new_value=a, reference_value=r, diff=a - r,
                     ci_low=lo, ci_high=hi, boot_share_diff_le_0=float(np.mean(d <= 0)), n_groups=bt.ng, n_boot=len(d),
                     verdict=verdict(lo, hi) if what == "AUC" else ""))


# ------------------------------------------------------------------ one dataset
def run_dataset(tag, ds, groups_fn, splitter, perts):
    print(f"\n===== {ds} =====")
    S = {}                                      # (backbone, features) -> scores
    d0 = None
    for bb in BACKBONES:
        f = os.path.join(BBDIRS[bb], f"{tag}_step2b.npz")
        if not os.path.isfile(f): print("  skip", bb, "(no file)"); continue
        d = np.load(f, allow_pickle=True)
        if d0 is None:
            d0 = d; names = d["names"].astype(str)
            y = np.array([1 if str(l).lower().startswith("abn") else 0 for l in d["labels"]]) if tag == "shanghaitech" else np.array([0 if str(l).lower().startswith("normal") else 1 for l in d["labels"]])
            groups = groups_fn(names)
        assert (d["names"].astype(str) == names).all(), f"{bb}: clip order differs"
        for feat, X in [("scene", d["scene"]), ("crops", d["crop"]), ("both", np.c_[d["scene"], d["crop"]])]:
            S[(bb, feat)] = oof(X, y, groups, splitter)
            print(f"  {bb:<12} {feat:<6} AUC {roc_auc_score(y, S[(bb, feat)]):.6f}")
    bt = Boot(y, groups)
    for (bb, feat), s in S.items(): SCORES[f"{ds}|{bb}|{feat}|R0"] = s

    # -- Table 4 / Section 5.2 comparisons
    for bb in BACKBONES:
        if (bb, "both") not in S: continue
        compare(ds, bt, "5.2 crops added to scene", f"{bb} scene+crops", S[(bb, "both")], f"{bb} scene", S[(bb, "scene")])
        compare(ds, bt, "5.2 crops alone vs scene", f"{bb} crops only", S[(bb, "crops")], f"{bb} scene", S[(bb, "scene")])
    for bb in BACKBONES:
        if bb == "clip" or (bb, "scene") not in S: continue
        compare(ds, bt, "5.2 CLIP vs other backbone (scene features)", "clip scene", S[("clip", "scene")], f"{bb} scene", S[(bb, "scene")])
        compare(ds, bt, "5.2 CLIP vs other backbone (scene+crops)", "clip scene+crops", S[("clip", "both")], f"{bb} scene+crops", S[(bb, "both")])

    # -- Section 5.3: CLIP, edits (as Step 3e)
    d = np.load(os.path.join(BBDIRS["clip"], f"{tag}_step2b.npz"), allow_pickle=True)
    p = np.load(PERT[tag], allow_pickle=True); assert (p["names"].astype(str) == names).all(), "perturbed file order differs"
    regimes = {"R0": []}; regimes["R1"] = list(perts)
    for e in perts: regimes[f"R2:{e}"] = [q for q in perts if q != e]
    E = {}
    for feat in ["scene", "both"]:
        Xo = d["scene"] if feat == "scene" else np.c_[d["scene"], d["crop"]]
        Xp = {e: (p[P_KEYS[e]] if feat == "scene" else np.c_[p[P_KEYS[e]], d["crop"]]) for e in perts}
        E[feat] = oof_edit(Xo, Xp, perts, y, groups, splitter, regimes)
        for k, v in E[feat].items(): SCORES[f"{ds}|clip|{feat}|{k[0]}|{k[1]}"] = v
    nm = {"scene": "CLIP scene", "both": "CLIP scene+crops"}
    for feat in ["scene", "both"]:
        compare(ds, bt, "5.3 edit-augmented training, clean AUC", f"{nm[feat]} R1 (augmented)", E[feat][("R1", "clean")], f"{nm[feat]} R0 (plain)", E[feat][("R0", "clean")])
        for e in perts:
            compare(ds, bt, f"5.3 unseen edit '{e}': AUC under the edit", f"{nm[feat]} R2 (edit held out)", E[feat][(f"R2:{e}", e)], f"{nm[feat]} R0 (plain)", E[feat][("R0", e)])
    for e in perts:
        compare(ds, bt, f"5.3 AUC under '{e}' (plain training)", "CLIP scene+crops", E["both"][("R0", e)], "CLIP scene", E["scene"][("R0", e)])
        chg = {f: (E[f][("R0", e)] > 0) != (E[f][("R0", "clean")] > 0) for f in ["scene", "both"]}
        compare(ds, bt, f"5.3 share of predictions changed by '{e}' (plain training)", "CLIP scene+crops", chg["both"].astype(float), "CLIP scene", chg["scene"].astype(float), what="changed")
        chg2 = {f: (E[f][(f"R2:{e}", e)] > 0) != (E[f][(f"R2:{e}", "clean")] > 0) for f in ["scene"]}
        compare(ds, bt, f"5.3 share changed by unseen edit '{e}', scene-only", "R2 (edit held out)", chg2["scene"].astype(float), "R0 (plain)", chg["scene"].astype(float), what="changed")

    # -- Section 5.4: final model (Step 4b scores) against the CLIP references
    a = ATTR.get(tag)
    if a:
        z = np.load(a, allow_pickle=True); an = z["names"].astype(str); order = {n: i for i, n in enumerate(an)}
        assert set(an) == set(names), "Step 4b clip list differs from Step 3c"
        fin = np.array([z["score"][order[n]] for n in names]); SCORES[f"{ds}|FINAL|step4b"] = fin
        print(f"  final model (Step 4b) AUC {roc_auc_score(y, fin):.6f}")
        compare(ds, bt, "5.4 final model vs CLIP scene-only", "final (CLIP scene+crops, augmented)", fin, "CLIP scene (plain)", E["scene"][("R0", "clean")])
        compare(ds, bt, "5.4 final model vs CLIP scene+crops (plain)", "final (CLIP scene+crops, augmented)", fin, "CLIP scene+crops (plain)", E["both"][("R0", "clean")])
        compare(ds, bt, "5.4 final model vs CLIP scene-only, augmented", "final (CLIP scene+crops, augmented)", fin, "CLIP scene R1 (augmented)", E["scene"][("R1", "clean")])
    else:
        print("  (Step 4b attr file not found: the 5.4 comparisons are skipped)")
    return names, y, groups


# ------------------------------------------------------------------ run
_n_scenes = len({x.split("_")[0] for x in np.load(os.path.join(BBDIRS["clip"], "shanghaitech_step2b.npz"), allow_pickle=True)["names"].astype(str)})
sh_names, sh_y, sh_g = run_dataset("shanghaitech", "ShanghaiTech", lambda n: np.array([x.split("_")[0] for x in n]),
                                   GroupKFold(_n_scenes), ["bars", "timestamp"])   # 13 scenes -> leave-one-scene-out
v = np.load(VIT_UCF, allow_pickle=True)


def ucf_groups(names):
    assert (v["names"].astype(str) == names).all(), "ViT file clip order differs from Step 3c"
    Z = v["scene"][:, :768]; Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9); S = Z @ Z.T; np.fill_diagonal(S, 0)
    return connected_components(csr_matrix(S > 0.97), directed=False)[1]


uc_names, uc_y, uc_g = run_dataset("ucf_crime", "UCF-Crime", ucf_groups, StratifiedGroupKFold(5, shuffle=True, random_state=42), ["bars", "timestamp", "strip"])

R = pd.DataFrame(ROWS); R.to_csv(f"{OUT}/paired_comparisons.csv", index=False)
for ds, nm_, yy, gg in [("ShanghaiTech", sh_names, sh_y, sh_g), ("UCF-Crime", uc_names, uc_y, uc_g)]:
    cols = [c for c in SCORES if c.startswith(ds + "|")]
    t = pd.DataFrame({"clip": nm_, "label": yy, "group": gg, **{c.split("|", 1)[1]: SCORES[c] for c in cols}}); t.to_csv(f"{OUT}/oof_scores_{ds.split('-')[0].lower()}.csv", index=False)
pd.DataFrame([dict(config=k, auc=roc_auc_score(sh_y if k.startswith("Shang") else uc_y, v_)) for k, v_ in SCORES.items() if k.split("|")[-1] not in ("bars", "timestamp", "strip")]).to_csv(f"{OUT}/auc_unrounded.csv", index=False)

print("\n\n================ SUMMARY ================")
pd.set_option("display.width", 250, "display.max_colwidth", 60)
print(f"margin = {MARGIN}, bootstrap resamples = {B} (whole groups, same resample for both models)")
print(R.round({"new_value": 4, "reference_value": 4, "diff": 4, "ci_low": 4, "ci_high": 4, "boot_share_diff_le_0": 3}).drop(columns=["measure", "n_boot"]).to_string(index=False))
print("Saved to", OUT)
