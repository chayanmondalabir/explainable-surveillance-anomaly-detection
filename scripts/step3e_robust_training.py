# STEP 3e: does edit-augmented training fix the CLIP scene-feature fragility?  (CPU only, uses files saved by Step 3c and 3d-b)
#  - tests CLIP scene AND CLIP scene+crops under the same edits (black bars, fake timestamp, strip existing borders)
#  - R0 = train on original frames only | R1 = train on original + all edited copies
#    R2 = leave-one-edit-out (train on original + the OTHER edits, test on the held-out edit)  <- the honest test
# Inputs: Step 3c output (folder "backbones"), Step 2b output (ViT-B features, only used to rebuild UCF groups), Step 3d-b output.
import os, numpy as np, pandas as pd, warnings
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
warnings.filterwarnings("ignore")

# ---------------- PATHS (each can be overridden with an environment variable of the same name) ----------------
BB_DIR = os.environ.get("BB_DIR", "./runs/backbones")
VIT_FEAT_DIR = os.environ.get("VIT_FEAT_DIR", "./runs/step2b_features")
PERT_DIR = os.environ.get("PERT_DIR", "./runs/step3d_clip_shortcut")
OUT = os.environ.get("OUT", "./runs/step3e")
N_BOOT = 1000
# --------------------------------------
P_KEYS = {"bars": "pert::add black bars (12% top+bottom)", "timestamp": "pert::add fake timestamp",
          "strip": "pert::strip existing black borders"}
os.makedirs(OUT, exist_ok=True)


def fit_scores(Xtr, ytr, ctr, Xtests):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))
    gs = GridSearchCV(pipe, {"logisticregression__C": [0.001, 0.01, 0.1]}, cv=GroupKFold(3), scoring="f1_macro", n_jobs=-1)
    gs.fit(Xtr, ytr, groups=ctr)          # inner CV grouped by clip, so edited copies of one clip never straddle inner folds
    return [gs.decision_function(X) for X in Xtests]


def boot_auc(y, groups, scores, n=N_BOOT, seed=0):
    ug = np.unique(groups); by = {g: np.where(groups == g)[0] for g in ug}; rng = np.random.RandomState(seed)
    out = {k: [] for k in scores}
    for _ in range(n):
        ii = np.concatenate([by[g] for g in rng.choice(ug, len(ug))])
        if len(set(y[ii])) < 2: continue
        for k, s in scores.items(): out[k].append(roc_auc_score(y[ii], s[ii]))
    return {k: np.array(v) for k, v in out.items()}


def ci(a): return f"[{np.percentile(a, 2.5):+.3f}, {np.percentile(a, 97.5):+.3f}]"


def run(tag, d, pert, y, groups, splitter, perts):
    n = len(y); rows = []
    regimes = {"R0 original only": []}
    regimes["R1 original + all edits"] = list(perts)
    for p in perts: regimes[f"R2 hold out '{p}'"] = [q for q in perts if q != p]
    for var in ["scene", "scene+crops"]:
        mk = (lambda sc: sc) if var == "scene" else (lambda sc: np.c_[sc, d["crop"]])
        Xo = mk(d["scene"]); Xp = {p: mk(pert[p]) for p in perts}
        S = {(r, c): np.zeros(n) for r in regimes for c in ["clean"] + perts}
        for tr, te in splitter.split(Xo, y, groups):
            for r, tp in regimes.items():
                Xtr = np.concatenate([Xo[tr]] + [Xp[p][tr] for p in tp]); ytr = np.tile(y[tr], 1 + len(tp)); ctr = np.tile(tr, 1 + len(tp))
                outs = fit_scores(Xtr, ytr, ctr, [Xo[te]] + [Xp[p][te] for p in perts])
                for c, o in zip(["clean"] + perts, outs): S[(r, c)][te] = o
        for r in regimes:
            clean = S[(r, "clean")]
            for p in perts:
                if r.startswith("R2") and f"'{p}'" not in r: continue
                sp = S[(r, p)]
                rows.append(dict(dataset=tag, features=var, regime=r, edit=p, clean_AUC=roc_auc_score(y, clean),
                                 edited_AUC=roc_auc_score(y, sp), edited_balAcc=balanced_accuracy_score(y, (sp > 0).astype(int)),
                                 pct_pred_changed=100 * np.mean((sp > 0) != (clean > 0)), mean_score_shift=float(np.mean(sp - clean))))
        # paired bootstrap: does augmented training change clean AUC / edited AUC?
        keys = {(r, c): S[(r, c)] for r in regimes for c in ["clean"] + perts}
        bt = boot_auc(y, groups, keys)
        d_clean = bt[("R1 original + all edits", "clean")] - bt[("R0 original only", "clean")]
        print(f"\n--- {tag} | CLIP {var} ---")
        print(f"  clean AUC: R0 {roc_auc_score(y, S[('R0 original only','clean')]):.4f}  R1 {roc_auc_score(y, S[('R1 original + all edits','clean')]):.4f}   (R1 minus R0 = {np.mean(d_clean):+.4f} {ci(d_clean)})")
        sub = pd.DataFrame([r for r in rows if r["dataset"] == tag and r["features"] == var])
        for p in perts:
            a = sub[(sub.edit == p) & (sub.regime == "R0 original only")].iloc[0]; b = sub[(sub.edit == p) & (sub.regime == "R1 original + all edits")].iloc[0]
            h = sub[(sub.edit == p) & (sub.regime == f"R2 hold out '{p}'")].iloc[0]
            dd = bt[(f"R2 hold out '{p}'", p)] - bt[("R0 original only", p)]
            print(f"  edit '{p}':  predictions changed  R0 {a.pct_pred_changed:5.1f}%  | R1 {b.pct_pred_changed:5.1f}%  | R2 (edit never seen in training) {h.pct_pred_changed:5.1f}%"
                  f"   || AUC under edit  R0 {a.edited_AUC:.3f}  R1 {b.edited_AUC:.3f}  R2 {h.edited_AUC:.3f}  (R2 minus R0 {np.mean(dd):+.3f} {ci(dd)})")
        # pre-set decision rule
        r0 = sub[sub.regime == "R0 original only"].pct_pred_changed.mean(); r2 = sub[sub.regime.str.startswith("R2")].pct_pred_changed.mean()
        drop = roc_auc_score(y, S[("R0 original only", "clean")]) - roc_auc_score(y, S[("R1 original + all edits", "clean")])
        if r0 < 1.0: verdict = "NOT APPLICABLE (baseline already changes <1% of predictions)"
        else: verdict = "PASS" if ((drop <= 0.01) and (r2 <= 0.5 * r0)) else "FAIL"
        print(f"  RULE (clean AUC drop <= 0.01 AND unseen-edit flips at most half of R0): clean drop {drop:+.4f}, flips R0 {r0:.1f}% -> R2 {r2:.1f}%  => {verdict}")
    # crops-only reference (pixels of crops are untouched by these edits)
    Xc = d["crop"]; sc = np.zeros(n)
    for tr, te in splitter.split(Xc, y, groups): sc[te] = fit_scores(Xc[tr], y[tr], tr, [Xc[te]])[0]
    print(f"  [reference] crops-only: clean AUC {roc_auc_score(y, sc):.4f}, balAcc {balanced_accuracy_score(y, (sc > 0).astype(int)):.4f}, 0% change under edits by construction")
    return rows


# ---------------- load ----------------
def load_ds(tag, fn):
    d = np.load(os.path.join(BB_DIR, "clip", fn)); p = np.load(os.path.join(PERT_DIR, f"{tag}_perturbed.npz"), allow_pickle=True)
    assert (p["names"] == d["names"]).all(), f"{tag}: clip order differs between Step 3c and 3d-b"
    pert = {k: p[v] for k, v in P_KEYS.items()}
    for k in pert: assert pert[k].shape == d["scene"].shape, f"{tag}/{k}: shape {pert[k].shape} vs {d['scene'].shape}"
    return d, pert

res = []
d, pert = load_ds("shanghaitech", "shanghaitech_step2b.npz")
rel = np.linalg.norm(pert["strip"] - d["scene"], axis=1) / np.linalg.norm(d["scene"], axis=1)
print(f"Pipeline consistency (ShanghaiTech has no black borders, so 'strip' should equal the original): mean relative difference {rel.mean():.4f}"
      + ("   <-- WARNING: large, the two runs may not be comparable" if rel.mean() > 0.02 else "   (ok)"))
y = (d["labels"] == "abnormal").astype(int); g = np.array([n.split("_")[0] for n in d["names"]])
res += run("ShanghaiTech (leave-one-scene-out)", d, pert, y, g, GroupKFold(len(set(g))), ["bars", "timestamp"])

d, pert = load_ds("ucf_crime", "ucf_crime_step2b.npz")
v = np.load(os.path.join(VIT_FEAT_DIR, "ucf_crime_step2b.npz")); assert (v["names"] == d["names"]).all()
Z = v["scene"][:, :768]; Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9); Sm = Z @ Z.T; np.fill_diagonal(Sm, 0)
_, ug = connected_components(csr_matrix(Sm > 0.97), directed=False)
y = np.array([0 if str(l).lower().startswith("normal") else 1 for l in d["labels"]])
res += run("UCF-Crime (grouped CV)", d, pert, y, ug, StratifiedGroupKFold(5, shuffle=True, random_state=42), ["bars", "timestamp", "strip"])

pd.DataFrame(res).to_csv(os.path.join(OUT, "step3e_results.csv"), index=False)
print("\nSaved", os.path.join(OUT, "step3e_results.csv"))
