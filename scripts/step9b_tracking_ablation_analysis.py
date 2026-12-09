# STEP 9b: TRACKING ABLATION, part 2 (CPU only).
# Part 1  PREDICTION: does tracking improve the AUC?  Same classifier, same splits, same edit-augmented training as the final model; only the crop set changes:
#           T  tracked crops (final model)            D1 detector-only: the 4 largest detections per frame, no tracking
#           D2 detector-only, count-matched: the same number of crops per frame as T (largest detections)
#           D3 untracked only: the 4 largest detections that do NOT overlap a confirmed track
#           R  random boxes, same frame, width, height and count as T         S  scene features only (no crops)
#         paired cluster bootstrap over scenes / duplicate groups; margin 0.010.
# Part 2  ATTRIBUTION: does the track membership give a meaningful object-level explanation?  The final model is kept; only the grouping of its crops changes:
#           true track membership versus membership shuffled among the crops of the same clip (same group sizes).
#           (a) how much of the variation of the crop-level attributions is explained by the grouping (eta squared);  (b) do crops of one group look alike (cosine);
#           (c) deletion: delete the top-ranked group (sum of its crop attributions) and measure the drop of confidence, true vs shuffled vs a random true group.
# Inputs: Step 4a output, Step 3d-b output, Step 2b output (UCF groups), Step 4b output (final models), Step 9a output.
import os, time, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
warnings.filterwarnings("ignore")

# ---------------- PATHS (each can be overridden with an environment variable of the same name) ----------------
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
RUN_ROOT = os.environ.get("RUN_ROOT", "./runs")
PARTS_DIR = f"{RUN_ROOT}/step4a"
PERT_DIR = f"{RUN_ROOT}/step3db/step3d_clip_shortcut"
VIT_FEAT_DIR = f"{RUN_ROOT}/step2b/step2b_features"
MODEL_DIR = f"{RUN_ROOT}/step4b"                 # contains shanghaitech_models.npz and ucf_crime_models.npz
ABL_DIR = f"{RUN_ROOT}/step9a"
OUT = os.environ.get("OUT_DIR", f"{RUN_ROOT}/step9b")
TAGS = os.environ.get("TAGS", "shanghaitech,ucf_crime").split(",")
N_BOOT = int(os.environ.get("N_BOOT", 2000)); N_SHUF = int(os.environ.get("N_SHUF", 50)); MARGIN = 0.010
# --------------------------------------
P_KEYS = {"bars": "pert::add black bars (12% top+bottom)", "timestamp": "pert::add fake timestamp", "strip": "pert::strip existing black borders"}
os.makedirs(OUT, exist_ok=True); D = 768

def mean_std(m): return np.concatenate([m.mean(0), m.std(0)]) if len(m) > 1 else np.concatenate([m.mean(0), np.zeros(m.shape[1])])
def scene_feat(sc): return mean_std(sc)
def crop_feat(emb, fpos):
    if len(emb) == 0: return np.zeros(2 * D)
    return mean_std(np.stack([emb[fpos == f].mean(0) for f in np.unique(fpos)]))
def featurize(scene, cemb, cfpos, crop_keep=None):
    sf = mean_std(scene); ck = np.ones(len(cemb), bool) if crop_keep is None else crop_keep
    return np.concatenate([sf, crop_feat(cemb[ck], cfpos[ck])])
def score(m, x): return float(((x - m["mu"]) / m["sd"]) @ m["w"] + m["b"])
def train_model(Xtr, ytr, ctr):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))
    gs = GridSearchCV(pipe, {"logisticregression__C": [0.001, 0.01, 0.1]}, cv=GroupKFold(3), scoring="f1_macro", n_jobs=-1).fit(Xtr, ytr, groups=ctr)
    sc, lr = gs.best_estimator_.named_steps["standardscaler"], gs.best_estimator_.named_steps["logisticregression"]
    return dict(mu=sc.mean_, sd=sc.scale_, w=lr.coef_[0], b=float(lr.intercept_[0]), C=gs.best_params_["logisticregression__C"])
def clip_slices(P, i):
    s0, s1, c0, c1 = P["scene_ptr"][i], P["scene_ptr"][i + 1], P["crop_ptr"][i], P["crop_ptr"][i + 1]
    return dict(scene=P["scene_emb"][s0:s1], cemb=P["crop_emb"][c0:c1], cfpos=P["crop_fpos"][c0:c1], cbox=P["crop_box"][c0:c1], tid=P["crop_track"][c0:c1])
def barea(b): return (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])

def top_per_frame(fpos, ar, nfun):
    """indices of the largest boxes of every frame; nfun(frame) = how many to take"""
    sel = []
    for f in np.unique(fpos):
        ii = np.where(fpos == f)[0]; ii = ii[np.argsort(-ar[ii], kind="stable")][:nfun(f)]; sel += ii.tolist()
    return np.array(sel, int)

def variant_sets(P, A, i):
    """crop sets (embeddings, frame positions, box areas) of every variant for clip i"""
    c = clip_slices(P, i); a0, a1 = A["det_ptr"][i], A["det_ptr"][i + 1]; r0, r1 = A["rnd_ptr"][i], A["rnd_ptr"][i + 1]
    de, df, db, dt = A["det_emb"][a0:a1], A["det_fpos"][a0:a1], A["det_box"][a0:a1], A["det_track"][a0:a1] >= 0; da = barea(db)
    out = {"T": (c["cemb"], c["cfpos"], barea(c["cbox"]))}
    k = top_per_frame(df, da, lambda f: 4); out["D1"] = (de[k], df[k], da[k])
    nT = {int(f): int((c["cfpos"] == f).sum()) for f in np.unique(df)}
    k = top_per_frame(df, da, lambda f: nT.get(int(f), 0)); out["D2"] = (de[k], df[k], da[k])
    un = np.where(~dt)[0]
    if len(un): k = un[top_per_frame(df[un], da[un], lambda f: 4)]
    else: k = np.zeros(0, int)
    out["D3"] = (de[k], df[k], da[k])
    out["R"] = (A["rnd_emb"][r0:r1], A["rnd_fpos"][r0:r1], barea(A["rnd_box"][r0:r1]))
    return out

def paired_boot(y, S, groups, ref, n_boot, seed=2024):
    """S: dict name -> pooled scores.  Same resamples of groups for every model.  returns auc CI and difference-to-ref CI"""
    rng = np.random.RandomState(seed); ug = np.unique(groups); gi = {g: np.where(groups == g)[0] for g in ug}
    A = {k: [] for k in S}
    for _ in range(n_boot):
        idx = np.concatenate([gi[g] for g in ug[rng.randint(0, len(ug), len(ug))]])
        if y[idx].min() == y[idx].max(): continue
        for k in S: A[k].append(roc_auc_score(y[idx], S[k][idx]))
    A = {k: np.array(v) for k, v in A.items()}; res = {}
    for k in S:
        d = A[k] - A[ref]
        res[k] = dict(auc=roc_auc_score(y, S[k]), lo=np.percentile(A[k], 2.5), hi=np.percentile(A[k], 97.5), diff=roc_auc_score(y, S[k]) - roc_auc_score(y, S[ref]), dlo=np.percentile(d, 2.5), dhi=np.percentile(d, 97.5))
    return res

def verdict(r):
    if r["dlo"] > 0: return "higher"
    if r["dhi"] < 0: return "worse"
    return "retained" if r["dlo"] > -MARGIN else "inconclusive"

def cluster_boot_mean(vals, clusters, n=2000, seed=7):
    rng = np.random.RandomState(seed); vals = np.asarray(vals, float); uc = np.unique(clusters); ci_ = {c: np.where(clusters == c)[0] for c in uc}; out = []
    for _ in range(n):
        idx = np.concatenate([ci_[c] for c in uc[rng.randint(0, len(uc), len(uc))]]); out.append(vals[idx].mean())
    return np.percentile(out, 2.5), np.percentile(out, 97.5)

def fmt_ci(x, lo, hi, d=3): return f"{x:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"


# ======================= Part 1: prediction =======================
def part1(tag, title, P, A, y, groups, splitter, perts, pert):
    n = len(y); print(f"\n================ PART 1 (prediction) - {title} ================")
    Sc = np.stack([scene_feat(clip_slices(P, i)["scene"]) for i in range(n)])
    VS = [variant_sets(P, A, i) for i in range(n)]
    names = ["T", "D1", "D2", "D3", "R"]; Xc = {v: np.stack([crop_feat(VS[i][v][0], VS[i][v][1]) for i in range(n)]) for v in names}
    print("crops per clip (mean) and mean box area relative to the tracked crops:")
    aT = np.concatenate([VS[i]["T"][2] for i in range(n)]).mean()
    stats = {}
    for v in names:
        cnt = np.mean([len(VS[i][v][0]) for i in range(n)]); ar = np.concatenate([VS[i][v][2] for i in range(n)]).mean() if cnt > 0 else 0
        zero = int(sum(len(VS[i][v][0]) == 0 for i in range(n))); stats[v] = (cnt, ar / aT, zero)
        print(f"  {v:<3} {cnt:5.1f} crops per clip | relative area {ar / aT:5.2f} | clips without crops: {zero}")
    X = {v: np.c_[Sc, Xc[v]] for v in names}; X["S"] = Sc.copy()
    XP = {v: {p: (np.c_[pert[p], Xc[v]] if v != "S" else pert[p]) for p in perts} for v in X}
    folds = list(splitter.split(Sc, y, groups)); fold_of = np.zeros(n, int)
    for k, (tr, te) in enumerate(folds): fold_of[te] = k
    S = {}
    for v in X:
        sc = np.zeros(n); t0 = time.time()
        for k, (tr, te) in enumerate(folds):
            m = train_model(np.concatenate([X[v][tr]] + [XP[v][p][tr] for p in perts]), np.tile(y[tr], 1 + len(perts)), np.tile(tr, 1 + len(perts)))
            for i in te: sc[i] = score(m, X[v][i])
        S[v] = sc; print(f"  trained {v}: AUC {roc_auc_score(y, sc):.4f} ({time.time() - t0:.0f}s)")
    print(f"  SANITY: variant T (final model) should give AUC 0.9600 on ShanghaiTech and 0.9874 on UCF-Crime; got {roc_auc_score(y, S['T']):.4f}")
    R = paired_boot(y, S, groups, "T", N_BOOT)
    lab = {"T": "T  tracked crops (final model)", "D1": "D1 detector-only, 4 largest per frame", "D2": "D2 detector-only, count-matched to T", "D3": "D3 untracked detections only", "R": "R  random boxes (size and count matched)", "S": "S  scene features only"}
    print(f"\n{title}: AUC (95% CI) and paired difference to T [95% CI] ({N_BOOT} resamples; margin -{MARGIN})")
    rows = []
    for v in ["T", "D1", "D2", "D3", "R", "S"]:
        r = R[v]; ba = balanced_accuracy_score(y, (S[v] > 0).astype(int))
        print(f"  {lab[v]:<44} AUC {r['auc']:.4f} ({r['lo']:.3f}-{r['hi']:.3f}) | BA {ba:.3f} | diff to T " + ("-" if v == "T" else f"{fmt_ci(r['diff'], r['dlo'], r['dhi'], 4)} -> {verdict(r)}"))
        rows.append(dict(dataset=tag, variant=v, description=lab[v], auc=r["auc"], auc_lo=r["lo"], auc_hi=r["hi"], balanced_acc=ba, diff_to_T=r["diff"], diff_lo=r["dlo"], diff_hi=r["dhi"],
                         verdict="" if v == "T" else verdict(r), crops_per_clip=stats.get(v, (0, 0, 0))[0], rel_area=stats.get(v, (0, 0, 0))[1], clips_without_crops=stats.get(v, (0, 0, 0))[2]))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"{tag}_prediction_variants.csv"), index=False)
    df = pd.DataFrame(dict(clip=P["names"], y=y, group=groups, fold=fold_of, **{f"score_{v}": S[v] for v in S})); df.to_csv(os.path.join(OUT, f"{tag}_prediction_scores.csv"), index=False)


# ======================= Part 2: attribution =======================
def eta2(v, g):
    tot = ((v - v.mean()) ** 2).sum()
    if tot < 1e-12: return np.nan
    return sum((g == u).sum() * (v[g == u].mean() - v.mean()) ** 2 for u in np.unique(g)) / tot

def within_between(Zn, g):
    C = Zn @ Zn.T; M = len(g); iu = np.triu_indices(M, 1); same = (g[:, None] == g[None, :])[iu]; c = C[iu]
    return (c[same].mean() - c[~same].mean()) if same.any() and (~same).any() else np.nan

def part2(tag, title, P, groups):
    n = len(P["names"]); print(f"\n================ PART 2 (attribution) - {title} ================")
    Mz = np.load(os.path.join(MODEL_DIR, f"{tag}_models.npz"), allow_pickle=True); assert (Mz["names"] == P["names"]).all()
    models = [dict(mu=Mz["mu"][k], sd=Mz["sd"][k], w=Mz["w"][k], b=float(Mz["b"][k])) for k in range(len(Mz["b"]))]; fold_of = Mz["fold_of"]
    rng = np.random.RandomState(0); rows = []
    for i in range(n):
        c = clip_slices(P, i); m = models[fold_of[i]]; M = len(c["cemb"]); tid = c["tid"]; G = len(np.unique(tid))
        s0 = score(m, featurize(c["scene"], c["cemb"], c["cfpos"])); sg = 1 if s0 > 0 else -1
        r = dict(clip=P["names"][i], cluster=groups[i], M=M, G=G, alert=int(sg > 0), s0=s0)
        if M >= 4 and 2 <= G < M:
            dc = np.zeros(M)
            for j in range(M):
                keep = np.ones(M, bool); keep[j] = False; dc[j] = s0 - score(m, featurize(c["scene"], c["cemb"], c["cfpos"], crop_keep=keep))
            Z = c["cemb"] / (np.linalg.norm(c["cemb"], axis=1, keepdims=True) + 1e-9)
            perms = [rng.permutation(tid) for _ in range(N_SHUF)]
            r["eta_true"] = eta2(sg * dc, tid); r["eta_shuf"] = np.nanmean([eta2(sg * dc, p) for p in perms])
            r["cos_true"] = within_between(Z, tid); r["cos_shuf"] = np.nanmean([within_between(Z, p) for p in perms])
            if sg > 0:                                                 # deletion of the top-ranked group(s), alerts only
                def drop_top(gl, k):
                    sc_ = {u: (sg * dc[gl == u]).sum() for u in np.unique(gl)}; order = [u for u, _ in sorted(sc_.items(), key=lambda kv: -kv[1])][:k]
                    keep = ~np.isin(gl, order); return sg * (s0 - score(m, featurize(c["scene"], c["cemb"], c["cfpos"], crop_keep=keep)))
                def drop_one(gl, u): return sg * (s0 - score(m, featurize(c["scene"], c["cemb"], c["cfpos"], crop_keep=(gl != u))))
                r["top1_true"] = drop_top(tid, 1); r["top1_shuf"] = np.mean([drop_top(p, 1) for p in perms[:20]])
                r["rand1_true"] = np.mean([drop_one(tid, u) for u in np.unique(tid)])
                if G >= 3: r["top2_true"] = drop_top(tid, 2); r["top2_shuf"] = np.mean([drop_top(p, 2) for p in perms[:20]])
        rows.append(r)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, f"{tag}_attribution_tracks.csv"), index=False)
    ok = df.dropna(subset=["eta_true"]); cl = ok["cluster"].values
    print(f"clips with >=4 crops and 2 or more but fewer than M tracks: {len(ok)} of {n} (alerts: {int(ok['alert'].sum())})")
    for col, name in [("eta", "(a) share of the variance of the crop attributions explained by the grouping (eta squared)"), ("cos", "(b) mean cosine of crop embeddings, same group minus different group")]:
        d = ok[f"{col}_true"] - ok[f"{col}_shuf"]; lo, hi = cluster_boot_mean(d.values, cl)
        print(f"  {name}\n      true tracks {ok[f'{col}_true'].mean():.3f} | shuffled {ok[f'{col}_shuf'].mean():.3f} | difference {fmt_ci(d.mean(), lo, hi)}")
    for k, lab in [(1, "top-1 group"), (2, "top-2 groups")]:
        a = df.dropna(subset=[f"top{k}_true"])
        if len(a) < 5: continue
        d = a[f"top{k}_true"] - a[f"top{k}_shuf"]; lo, hi = cluster_boot_mean(d.values, a["cluster"].values)
        extra = f" | random true group {a['rand1_true'].mean():.2f}" if k == 1 else ""
        print(f"  (c) deletion of the {lab} (alerts, {len(a)} clips): mean drop in confidence, true tracks {a[f'top{k}_true'].mean():.2f} | shuffled {a[f'top{k}_shuf'].mean():.2f}{extra} | true minus shuffled {fmt_ci(d.mean(), lo, hi, 2)}")


if __name__ == "__main__":
    v = np.load(os.path.join(VIT_FEAT_DIR, "ucf_crime_step2b.npz"))
    def load(tag):
        P = dict(np.load(os.path.join(PARTS_DIR, f"{tag}_parts.npz"))); p = np.load(os.path.join(PERT_DIR, f"{tag}_perturbed.npz"), allow_pickle=True)
        A = dict(np.load(os.path.join(ABL_DIR, f"{tag}_ablation_parts.npz")))
        assert (p["names"] == P["names"]).all() and (A["names"] == P["names"]).all(), f"{tag}: clip order differs"
        return P, A, {k: p[val] for k, val in P_KEYS.items()}
    if "shanghaitech" in TAGS:
        P, A, pert = load("shanghaitech"); y = (P["labels"] == "abnormal").astype(int); g = np.array([nm.split("_")[0] for nm in P["names"]])
        part1("shanghaitech", "ShanghaiTech (leave-one-scene-out)", P, A, y, g, GroupKFold(len(set(g))), ["bars", "timestamp"], pert)
        part2("shanghaitech", "ShanghaiTech", P, g)
    if "ucf_crime" in TAGS:
        P, A, pert = load("ucf_crime"); assert (v["names"] == P["names"]).all()
        Z = v["scene"][:, :768]; Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9); Sm = Z @ Z.T; np.fill_diagonal(Sm, 0)
        _, ug = connected_components(csr_matrix(Sm > 0.97), directed=False)
        y = np.array([0 if str(l).lower().startswith("normal") else 1 for l in P["labels"]])
        part1("ucf_crime", "UCF-Crime (grouped CV)", P, A, y, ug, StratifiedGroupKFold(5, shuffle=True, random_state=42), ["bars", "timestamp", "strip"], pert)
        part2("ucf_crime", "UCF-Crime", P, ug)
    print("\nSaved CSV files in", OUT)
