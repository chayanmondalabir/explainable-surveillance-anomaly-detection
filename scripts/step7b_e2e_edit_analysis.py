# STEP 7b: END-TO-END EDIT TEST, part 2 (CPU, about 10-20 minutes).
# Compares, for the CLIP models of the paper, three ways of testing an edit:
#   clean       : original clips
#   feature     : the scene feature of the edited frames, crop feature of the ORIGINAL clip   (what Table 5 did)
#   end-to-end  : the edit is applied to the pixels, then detector, tracker, crops and encoder are run again (Step 7a)
# Models (trained on original clips, or with edited copies, exactly as in Step 3e; folds as in Step 6b):
#   scene R0 = CLIP scene only, plain training | both R0 = scene+crops, plain training | final = scene+crops with edit-augmented training (R1)
# Reports AUC and the share of predictions that change (sign of the score), with paired cluster-bootstrap 95% intervals (same resamples for all models).
# Inputs: Step 3c output, Step 3d-b output, Step 2b output (UCF groups), Step 7a output.
import os, sys, glob, warnings
import numpy as np, pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
OUT = os.environ.get("OUT", "/kaggle/working/step7b" if os.path.exists("/kaggle") else "./step7b"); os.makedirs(OUT, exist_ok=True)
B = int(os.environ.get("BOOT", 2000))
P_KEYS = {"bars": "pert::add black bars (12% top+bottom)", "timestamp": "pert::add fake timestamp", "strip": "pert::strip existing black borders"}

def find(pattern, must=None):
    hits = []
    for r in ["/kaggle/input", os.environ.get("RUN_ROOT", "./runs"), "."]: hits += glob.glob(os.path.join(r, "**", pattern), recursive=True)
    hits = sorted(set(hits))
    if must: hits = [h for h in hits if must in h] or hits
    print(f"  {pattern}: {hits[0] if hits else 'NOT FOUND'}" + (f" (+{len(hits) - 1} other)" if len(hits) > 1 else "")); return hits[0] if hits else None

CLIPF = {t: os.environ.get(f"CLIP_{t}") or find(f"{t}_step2b.npz", "clip") for t in ["shanghaitech", "ucf_crime"]}
PERT = {t: os.environ.get(f"PERT_{t}") or find(f"{t}_perturbed.npz") for t in ["shanghaitech", "ucf_crime"]}
VIT_UCF = os.environ.get("VIT_UCF") or find("ucf_crime_step2b.npz", "step2b_features")
E2E = {(t, e): find(f"{t}_e2e_{e}.npz") for t in ["shanghaitech", "ucf_crime"] for e in ["bars", "timestamp", "strip"]}

def fit_scores(Xtr, ytr, ctr, Xtests):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))
    gs = GridSearchCV(pipe, {"logisticregression__C": [0.001, 0.01, 0.1]}, cv=GroupKFold(3), scoring="f1_macro", n_jobs=-1)
    gs.fit(Xtr, ytr, groups=ctr); return [gs.decision_function(X) for X in Xtests]

class Boot:
    def __init__(self, y, groups, n=B, seed=0):
        ug = np.unique(groups); by = {g: np.where(groups == g)[0] for g in ug}; rng = np.random.RandomState(seed); self.y = y; self.idx = []
        while len(self.idx) < n:
            ii = np.concatenate([by[g] for g in rng.choice(ug, len(ug))])
            if 0 < y[ii].sum() < len(ii): self.idx.append(ii)
    def auc(self, s): return np.array([roc_auc_score(self.y[ii], s[ii]) for ii in self.idx])
    def mean(self, v): return np.array([v[ii].mean() for ii in self.idx])
def ci(a): lo, hi = np.percentile(a, [2.5, 97.5]); return lo, hi

ROWS = []
def add(ds, edit, what, a_name, a, b_name, b, bt, kind):
    if kind == "auc": va, vb, d = roc_auc_score(bt.y, a), roc_auc_score(bt.y, b), bt.auc(a) - bt.auc(b)
    else: va, vb, d = 100 * a.mean(), 100 * b.mean(), 100 * (bt.mean(a) - bt.mean(b))
    lo, hi = ci(d); ROWS.append(dict(dataset=ds, edit=edit, what=what, A=a_name, B=b_name, A_value=va, B_value=vb, diff=va - vb, ci_low=lo, ci_high=hi))
    print(f"  {edit:<9} {what:<34} {a_name:<24} {va:8.4f} | {b_name:<24} {vb:8.4f} | A-B {va - vb:+8.4f} [{lo:+.4f}, {hi:+.4f}]")

def run(tag, ds, y, groups, splitter, perts):
    c = np.load(CLIPF[tag], allow_pickle=True); names = c["names"].astype(str); p = np.load(PERT[tag], allow_pickle=True); assert (p["names"].astype(str) == names).all()
    e2e = {}
    for e in perts:
        z = np.load(E2E[(tag, e)], allow_pickle=True); assert list(z["names"].astype(str)) == list(names), f"{tag}/{e}: clip order differs"; assert z["done"].all(), f"{tag}/{e}: unfinished"
        e2e[e] = z
        sc_d = np.linalg.norm(z["scene"] - p[P_KEYS[e]], axis=1) / np.linalg.norm(p[P_KEYS[e]], axis=1)
        cr_d = np.array([np.linalg.norm(z["crop"][i] - c["crop"][i]) / np.linalg.norm(c["crop"][i]) if np.linalg.norm(c["crop"][i]) > 0 else np.nan for i in range(len(y))])
        print(f"  [{ds}/{e}] e2e scene feature vs Step 3d-b feature: mean rel. diff {sc_d.mean():.4f} (should be ~0) | crop feature changed vs clean: mean rel. diff {np.nanmean(cr_d):.3f}, "
              f"clips with no crop: clean {int((np.linalg.norm(c['crop'], axis=1) == 0).sum())}, edited {int((np.linalg.norm(z['crop'], axis=1) == 0).sum())}; mean crops {z['n_crops'].mean():.1f}")
    Xs, Xb = c["scene"], np.c_[c["scene"], c["crop"]]
    SC = {}     # (model, condition) -> scores ; condition = 'clean' | ('feature', e) | ('e2e', e)
    for k in ["scene R0", "both R0", "final R1"]:
        for cond in ["clean"] + [(m, e) for m in ["feature", "e2e"] for e in perts]: SC[(k, cond)] = np.zeros(len(y))
    for tr, te in splitter.split(Xs, y, groups):
        def tests(model):
            if model.startswith("scene"): L = [Xs[te]] + [p[P_KEYS[e]][te] for e in perts] + [e2e[e]["scene"][te] for e in perts]
            else: L = [Xb[te]] + [np.c_[p[P_KEYS[e]][te], c["crop"][te]] for e in perts] + [np.c_[e2e[e]["scene"][te], e2e[e]["crop"][te]] for e in perts]
            return L
        conds = ["clean"] + [("feature", e) for e in perts] + [("e2e", e) for e in perts]
        for model, X, tp in [("scene R0", Xs, []), ("both R0", Xb, []), ("final R1", Xb, list(perts))]:
            Xp = {e: (np.c_[p[P_KEYS[e]], c["crop"]] if X.shape[1] == 3072 else p[P_KEYS[e]]) for e in perts}
            Xtr = np.concatenate([X[tr]] + [Xp[e][tr] for e in tp]); ytr = np.tile(y[tr], 1 + len(tp)); ctr = np.tile(tr, 1 + len(tp))
            outs = fit_scores(Xtr, ytr, ctr, tests(model if model != "final R1" else "both"))
            for cd, o in zip(conds, outs): SC[(model, cd)][te] = o
    np.savez(os.path.join(OUT, f"{tag}_scores.npz"), **{f"{k[0]}|{k[1]}": v for k, v in SC.items()}, y=y, names=names)
    bt = Boot(y, groups); print(f"\n===== {ds}: {len(np.unique(groups))} groups, {len(y)} clips =====")
    for e in perts:
        print(f"\n-- edit '{e}' --")
        ch = lambda m, mode: ((SC[(m, (mode, e))] > 0) != (SC[(m, "clean")] > 0)).astype(float)
        for m in ["scene R0", "both R0", "final R1"]:
            add(ds, e, "AUC: edited minus clean (e2e)", m, SC[(m, ("e2e", e))], m + " clean", SC[(m, "clean")], bt, "auc")
            add(ds, e, "share changed: e2e minus feature-level", m + " e2e", ch(m, "e2e"), m + " feature", ch(m, "feature"), bt, "chg")
            print(f"      {m}: share of predictions changed: feature-level {100 * ch(m, 'feature').mean():.1f}%, end-to-end {100 * ch(m, 'e2e').mean():.1f}%;  AUC clean {roc_auc_score(y, SC[(m, 'clean')]):.4f}, feature {roc_auc_score(y, SC[(m, ('feature', e))]):.4f}, e2e {roc_auc_score(y, SC[(m, ('e2e', e))]):.4f}")
        add(ds, e, "AUC under e2e edit: scene+crops vs scene", "both R0", SC[("both R0", ("e2e", e))], "scene R0", SC[("scene R0", ("e2e", e))], bt, "auc")
        add(ds, e, "share changed (e2e): scene+crops vs scene", "both R0", ch("both R0", "e2e"), "scene R0", ch("scene R0", "e2e"), bt, "chg")
        add(ds, e, "AUC under e2e edit: final vs both R0", "final R1", SC[("final R1", ("e2e", e))], "both R0", SC[("both R0", ("e2e", e))], bt, "auc")
        add(ds, e, "share changed (e2e): final vs both R0", "final R1", ch("final R1", "e2e"), "both R0", ch("both R0", "e2e"), bt, "chg")

if __name__ == "__main__":
    ran = False
    if CLIPF["shanghaitech"] and PERT["shanghaitech"] and E2E[("shanghaitech", "bars")] and E2E[("shanghaitech", "timestamp")]:
        c = np.load(CLIPF["shanghaitech"], allow_pickle=True); y = (c["labels"] == "abnormal").astype(int); g = np.array([n.split("_")[0] for n in c["names"].astype(str)])
        run("shanghaitech", "ShanghaiTech (leave-one-scene-out)", y, g, GroupKFold(len(set(g))), ["bars", "timestamp"]); ran = True
    else: print("ShanghaiTech files (Step 3c, 3d-b, 7a bars + timestamp) not all found, skipped")
    if CLIPF["ucf_crime"] and PERT["ucf_crime"] and VIT_UCF and all(E2E[("ucf_crime", e)] for e in ["bars", "timestamp", "strip"]):
        c = np.load(CLIPF["ucf_crime"], allow_pickle=True); v = np.load(VIT_UCF, allow_pickle=True); assert (v["names"] == c["names"]).all()
        Z = v["scene"][:, :768]; Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9); Sm = Z @ Z.T; np.fill_diagonal(Sm, 0)
        _, ug = connected_components(csr_matrix(Sm > 0.97), directed=False)
        y = np.array([0 if str(l).lower().startswith("normal") else 1 for l in c["labels"]])
        run("ucf_crime", "UCF-Crime (grouped CV)", y, ug, StratifiedGroupKFold(5, shuffle=True, random_state=42), ["bars", "timestamp", "strip"]); ran = True
    else: print("UCF-Crime files (Step 3c, 3d-b, 2b, 7a bars + timestamp + strip) not all found, skipped")
    if not ran: sys.exit("Nothing to analyse.")
    pd.DataFrame(ROWS).to_csv(os.path.join(OUT, "e2e_edit_comparisons.csv"), index=False); print("\nSaved", OUT)
