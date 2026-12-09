# STEP 4b: explanations + faithfulness tests for the FINAL model (CLIP ViT-B/16, scene+crops, edit-augmented training). CPU only.
# Inputs: Step 4a output, Step 3d-b output (edited-frame features, for the augmented training), Step 2b output (only to rebuild UCF groups).
# OPTIONAL (for the picture figures): also attach the UCF-Crime and ShanghaiTech datasets and set UCF_ROOT, SH_ANNOT and SH_BASE (environment variables); otherwise set MAKE_FIGURES = False.
import os, json, time, glob, warnings
from pathlib import Path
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
PARTS_DIR = os.environ.get("PARTS_DIR", "./runs/step4a")
PERT_DIR = os.environ.get("PERT_DIR", "./runs/step3d_clip_shortcut")
VIT_FEAT_DIR = os.environ.get("VIT_FEAT_DIR", "./runs/step2b_features")
OUT = os.environ.get("OUT", "./runs/step4b")
MAKE_FIGURES = True
UCF_ROOT = os.environ.get("UCF_ROOT", "./data/UCF-Crime/UCF-Crime")
SH_ANNOT = os.environ.get("SH_ANNOT", "./data/ShanghaiTech/SHANGHAI/SHANGHAI_Test/SHANGHAI_test.txt")
SH_BASE = os.environ.get("SH_BASE", "./data/ShanghaiTech/SHANGHAI/SHANGHAI_Test")
N_BOOT = 1000
N_RANDOM = 20
# --------------------------------------
P_KEYS = {"bars": "pert::add black bars (12% top+bottom)", "timestamp": "pert::add fake timestamp", "strip": "pert::strip existing black borders"}
COCO = {0: "person", 2: "car", 24: "backpack", 26: "handbag", 28: "suitcase"}
FRACS = [0.1, 0.2, 0.3, 0.5]   # 100% is left out on purpose: an all-zero crop vector is outside the training distribution
os.makedirs(OUT, exist_ok=True)
D = 768


def mean_std(m):
    return np.concatenate([m.mean(0), m.std(0)]) if len(m) > 1 else np.concatenate([m.mean(0), np.zeros(m.shape[1])])

def featurize(scene, cemb, cfpos, crop_keep=None, frame_keep=None):
    """Step 3c recipe, with optional removal of crops and/or whole frames."""
    fk = np.ones(len(scene), bool) if frame_keep is None else frame_keep
    sf = mean_std(scene[fk])
    ck = fk[cfpos] if len(cfpos) else np.zeros(0, bool)
    if crop_keep is not None: ck = ck & crop_keep
    if ck.sum() == 0: cf = np.zeros(2 * scene.shape[1])
    else:
        ce, fp = cemb[ck], cfpos[ck]
        cf = mean_std(np.stack([ce[fp == f].mean(0) for f in np.unique(fp)]))
    return np.concatenate([sf, cf])

def score(m, x): return float(((x - m["mu"]) / m["sd"]) @ m["w"] + m["b"])

def score_parts(m, x):
    z = (x - m["mu"]) / m["sd"] * m["w"]
    return float(z[:2 * D].sum()), float(z[2 * D:].sum()), float(m["b"])   # scene part, crop part, bias

def train_model(Xtr, ytr, ctr):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))
    gs = GridSearchCV(pipe, {"logisticregression__C": [0.001, 0.01, 0.1]}, cv=GroupKFold(3), scoring="f1_macro", n_jobs=-1).fit(Xtr, ytr, groups=ctr)
    sc, lr = gs.best_estimator_.named_steps["standardscaler"], gs.best_estimator_.named_steps["logisticregression"]
    return dict(mu=sc.mean_, sd=sc.scale_, w=lr.coef_[0], b=float(lr.intercept_[0]), C=gs.best_params_["logisticregression__C"])

def clip_slices(P, i):
    s0, s1, c0, c1 = P["scene_ptr"][i], P["scene_ptr"][i + 1], P["crop_ptr"][i], P["crop_ptr"][i + 1]
    return dict(scene=P["scene_emb"][s0:s1], sfi=P["scene_frame_idx"][s0:s1], cemb=P["crop_emb"][c0:c1], cfpos=P["crop_fpos"][c0:c1],
                cframe=P["crop_frame_idx"][c0:c1], cbox=P["crop_box"][c0:c1], conf=P["crop_conf"][c0:c1], cls=P["crop_cls"][c0:c1], tid=P["crop_track"][c0:c1])

def ci(a): return f"[{np.percentile(a, 2.5):+.3f}, {np.percentile(a, 97.5):+.3f}]"

def boot_mean(a, rng): return np.array([a[rng.randint(0, len(a), len(a))].mean() for _ in range(N_BOOT)])


# ---------------- explain one clip ----------------
def explain(c, m):
    sc, ce, fp = c["scene"], c["cemb"], c["cfpos"]; M, F = len(ce), len(sc)
    x = featurize(sc, ce, fp); s = score(m, x); sp, cp, b = score_parts(m, x)
    out = dict(score=s, scene_part=sp, crop_part=cp, bias=b, M=M, F=F)
    d_crop = np.zeros(M)
    for j in range(M):
        keep = np.ones(M, bool); keep[j] = False; d_crop[j] = s - score(m, featurize(sc, ce, fp, crop_keep=keep))
    d_track = {}
    for t in np.unique(c["tid"]):
        d_track[int(t)] = s - score(m, featurize(sc, ce, fp, crop_keep=(c["tid"] != t)))
    d_frame = np.zeros(F)
    if F >= 2:
        for f in range(F):
            fk = np.ones(F, bool); fk[f] = False; d_frame[f] = s - score(m, featurize(sc, ce, fp, frame_keep=fk))
    out.update(d_crop=d_crop, d_track=d_track, d_frame=d_frame)
    return out

def deletion(c, m, e, sgn, rng):
    """confidence drop (in the predicted-class direction) after deleting a fraction of crops, for several orderings."""
    sc, ce, fp = c["scene"], c["cemb"], c["cfpos"]; M = len(ce); s0 = score(m, featurize(sc, ce, fp))
    area = (c["cbox"][:, 2] - c["cbox"][:, 0]) * (c["cbox"][:, 3] - c["cbox"][:, 1])
    orders = {"attribution (ours)": np.argsort(-e), "box size": np.argsort(-area), "detector confidence": np.argsort(-c["conf"]), "least important": np.argsort(e)}
    res = {k: [] for k in list(orders) + ["random"]}; flips = {k: [] for k in res}
    for fr in FRACS:
        k = max(1, int(np.ceil(fr * M)))
        for name, o in orders.items():
            keep = np.ones(M, bool); keep[o[:k]] = False; s1 = score(m, featurize(sc, ce, fp, crop_keep=keep))
            res[name].append(sgn * (s0 - s1)); flips[name].append(float(np.sign(s1) != np.sign(s0)))
        d, f_ = [], []
        for _ in range(N_RANDOM):
            keep = np.ones(M, bool); keep[rng.permutation(M)[:k]] = False; s1 = score(m, featurize(sc, ce, fp, crop_keep=keep))
            d.append(sgn * (s0 - s1)); f_.append(float(np.sign(s1) != np.sign(s0)))
        res["random"].append(np.mean(d)); flips["random"].append(np.mean(f_))
    return res, flips


# ---------------- figures ----------------
def read_frames(tag, name, idxs):
    import cv2
    out = {}
    if tag == "shanghaitech":
        folder = None
        for line in open(SH_ANNOT):
            p = line.strip().split()
            if len(p) == 5 and os.path.basename(p[0]) == name: folder = os.path.join(SH_BASE, p[0].split("/", 1)[1])
        files = []
        for ext in [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"]:
            files = sorted(glob.glob(os.path.join(folder, f"*{ext}")))
            if files: break
        assert files, f'no frames found for {name} in {folder}'
        for j in idxs: out[j] = cv2.cvtColor(cv2.imread(files[j]), cv2.COLOR_BGR2RGB)
    else:
        cls, base = name.split("/", 1); path = os.path.join(UCF_ROOT, cls, base)
        cap = cv2.VideoCapture(path); k = 0; want = set(idxs)
        while k <= max(idxs):
            ok, fr = cap.read()
            if not ok: break
            if k in want: out[k] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            k += 1
        cap.release()
        assert all(j in out for j in idxs), f'could not read frames {idxs} of {path}'
    return out

def example_figure(tag, title, P, E, y, picks, path):
    import cv2, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib import cm, colors
    rows = [(kind, i) for kind, i in picks]
    if not rows: return
    fig, axes = plt.subplots(len(rows), 4, figsize=(16, 4.2 * len(rows)))
    axes = np.atleast_2d(axes)
    for r, (kind, i) in enumerate(rows):
        c = clip_slices(P, i); e = E[i]; sgn = 1 if e["score"] > 0 else -1
        order = np.argsort(-(sgn * e["d_frame"]))[:4]; order = np.sort(order)
        frames = read_frames(tag, str(P["names"][i]), [int(c["sfi"][f]) for f in order])
        vmax = max(1e-6, np.abs(e["d_crop"]).max()) if len(e["d_crop"]) else 1.0
        norm = colors.Normalize(-vmax, vmax)
        for k, f in enumerate(order):
            ax = axes[r, k]; img = frames[int(c["sfi"][f])].copy()
            for j in np.where(c["cfpos"] == f)[0]:
                col = tuple(int(255 * v) for v in cm.RdBu_r(norm(e["d_crop"][j]))[:3]); b = c["cbox"][j].astype(int)
                cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), col, max(2, img.shape[1] // 300))
                lab = f"#{int(c['tid'][j])} {e['d_crop'][j]:+.2f}"; org = (b[0], max(12, b[1] - 4)); fs = max(0.4, img.shape[1] / 1200)
                cv2.putText(img, lab, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 3, cv2.LINE_AA)      # dark outline so the label is readable on any background
                cv2.putText(img, lab, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
            ax.imshow(img); ax.axis("off"); ax.set_title(f"frame {int(c['sfi'][f])}", fontsize=9)
        top = max(e["d_track"].items(), key=lambda kv: sgn * kv[1]) if e["d_track"] else None
        axes[r, 0].set_ylabel("")
        axes[r, 0].text(0, 1.16, f"{kind}: {P['names'][i]} | truth={P['labels'][i]} | score={e['score']:+.2f} -> {'ANOMALY' if e['score'] > 0 else 'normal'} | scene {e['scene_part']:+.2f}, objects {e['crop_part']:+.2f}"
                        + (f" | key object: track #{top[0]} ({top[1]:+.2f})" if top else ""), transform=axes[r, 0].transAxes, fontsize=9, va="bottom")
    fig.suptitle(f"{title}  (box colour: red = pushes toward 'anomaly', blue = toward 'normal'; number = score change if that object is removed)", fontsize=11)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.01, hspace=0.45, wspace=0.03); fig.savefig(path, dpi=160); plt.close(fig)


def run(tag, title, P, y, groups, splitter, perts, pert):
    n = len(y); print(f"\n================ {title} ================")
    Xo = np.stack([featurize(clip_slices(P, i)["scene"], clip_slices(P, i)["cemb"], clip_slices(P, i)["cfpos"]) for i in range(n)])
    XP = {p: np.c_[pert[p], Xo[:, 2 * D:]] for p in perts}
    models, fold_of = [], np.zeros(n, int)
    for tr, te in splitter.split(Xo, y, groups):
        tp = perts
        m = train_model(np.concatenate([Xo[tr]] + [XP[p][tr] for p in tp]), np.tile(y[tr], 1 + len(tp)), np.tile(tr, 1 + len(tp)))
        models.append(m); fold_of[te] = len(models) - 1
    s = np.array([score(models[fold_of[i]], Xo[i]) for i in range(n)])
    print(f"sanity (should match Step 3e, R1): AUC {roc_auc_score(y, s):.4f}  balAcc {balanced_accuracy_score(y, (s > 0).astype(int)):.4f}")
    t0 = time.perf_counter(); E = [explain(clip_slices(P, i), models[fold_of[i]]) for i in range(n)]; dt = (time.perf_counter() - t0) / n
    print(f"explanation cost: {dt * 1000:.0f} ms per clip (CPU, includes object-, track- and frame-level attributions)")

    # evidence split
    sg = np.array([1 if e["score"] > 0 else -1 for e in E])
    sp = np.array([e["scene_part"] for e in E]); cp = np.array([e["crop_part"] for e in E]); bb = np.array([e["bias"] for e in E])
    share = np.abs(cp) / (np.abs(sp) + np.abs(cp))
    print(f"evidence for the predicted class (mean, logit units): scene {np.mean(sg * sp):+.2f} | tracked objects {np.mean(sg * cp):+.2f} | bias {np.mean(sg * bb):+.2f}; objects' share of |evidence| = {np.mean(share) * 100:.0f}%")

    # deletion test
    rng = np.random.RandomState(0); keys = ["attribution (ours)", "box size", "detector confidence", "random", "least important"]
    drops = {k: [] for k in keys}; flips = {k: [] for k in keys}; incl = []
    for i in range(n):
        c = clip_slices(P, i)
        if len(c["cemb"]) < 2: continue
        sgn = sg[i]; r, f = deletion(c, models[fold_of[i]], sgn * E[i]["d_crop"], sgn, rng); incl.append(i)
        for k in keys: drops[k].append(r[k]); flips[k].append(f[k])
    drops = {k: np.array(v) for k, v in drops.items()}; flips = {k: np.array(v) for k, v in flips.items()}; incl = np.array(incl)
    rows = []; brng = np.random.RandomState(1)
    for gname, gm in [("ALERTS (predicted anomaly)", sg[incl] > 0), ("predicted normal", sg[incl] < 0)]:
        if gm.sum() < 5: continue
        print(f"\nDELETION TEST - {gname}: {int(gm.sum())} clips with >=2 crops. Mean drop of confidence in the predicted class (logit units) after deleting the top fraction of crops")
        print("  (bigger = the ranking found the crops the model really relies on; 'random' = average of random orders)")
        print("  fraction deleted:        " + "".join(f"{int(f * 100):>8d}%" for f in FRACS) + "      mean")
        for k in keys:
            mu = drops[k][gm].mean(0); print(f"  {k:<24}" + "".join(f"{v:9.2f}" for v in mu) + f"   {mu.mean():9.3f}")
            rows.append(dict(dataset=tag, group=gname, method=k, n=int(gm.sum()), **{f"drop@{int(f * 100)}%": mu[j] for j, f in enumerate(FRACS)}, mean_drop=mu.mean(),
                             **{f"flip%@{int(f * 100)}": 100 * flips[k][gm].mean(0)[j] for j, f in enumerate(FRACS)}))
        for other in ["random", "box size", "detector confidence"]:
            d = drops["attribution (ours)"][gm].mean(1) - drops[other][gm].mean(1); bs = boot_mean(d, brng)
            print(f"  attribution minus {other:<20}: mean-drop difference {d.mean():+.3f} {ci(bs)}")
        print("  prediction flips (%), deleting 20% / 50% of crops:  " + " | ".join(f"{k}: {100 * flips[k][gm].mean(0)[1]:.0f}/{100 * flips[k][gm].mean(0)[3]:.0f}" for k in keys))
    print("  NOTE: single-object removal scores are, by construction, a strong ranking for this test; the informative comparisons are vs box-size and detector-confidence rankings.")
    print("  NOTE: the 100% column removes every crop (an input the model never saw in training), so it is not interpretable; use the 10-50% columns.")
    drops_all = drops

    # concentration + object classes
    top_share, byc = [], {}
    for i, e in enumerate(E):
        c = clip_slices(P, i)
        if not e["d_track"]: continue
        v = np.array([max(0.0, sg[i] * d) for d in e["d_track"].values()])
        if v.sum() > 0: top_share.append(v.max() / v.sum())
        if sg[i] > 0:
            for j in range(len(e["d_crop"])): byc.setdefault(COCO.get(int(c["cls"][j]), str(int(c["cls"][j]))), []).append(e["d_crop"][j])
    print(f"\nconcentration: in a typical clip the single most influential object accounts for {np.median(top_share) * 100:.0f}% of the positive object evidence (median)")
    print("mean score change per crop by object class, ALERT clips only (positive = pushes toward anomaly; values near 0 = no class dominates):")
    for k, v in sorted(byc.items(), key=lambda kv: -len(kv[1])): print(f"  {k:<10} n={len(v):5d}  mean {np.mean(v):+.3f}")

    # per-clip explanation file
    names = {0: "person", 2: "car", 24: "backpack", 26: "handbag", 28: "suitcase"}
    ex = []
    for i, e in enumerate(E):
        c = clip_slices(P, i)
        tr_info = []
        for t, d in sorted(e["d_track"].items(), key=lambda kv: -sg[i] * kv[1])[:3]:
            jj = np.where(c["tid"] == t)[0]
            tr_info.append(dict(track=t, cls=names.get(int(c["cls"][jj[0]]), "object"), effect=round(d, 3), supports_verdict=bool(sg[i] * d > 0), first_frame=int(c["cframe"][jj].min()), last_frame=int(c["cframe"][jj].max())))
        topf = [int(c["sfi"][f]) for f in np.argsort(-(sg[i] * e["d_frame"]))[:3]]
        top = tr_info[0] if tr_info else None
        txt = (f"{'ANOMALY' if e['score'] > 0 else 'Normal'} (score {e['score']:+.2f} = scene {e['scene_part']:+.2f} + tracked objects {e['crop_part']:+.2f} + baseline {e['bias']:+.2f})."
               + (f" Most influential object: {top['cls']} track #{top['track']} (removing it changes the score by {-top['effect']:+.2f}; it {'supports' if top['supports_verdict'] else 'argues against'} this verdict; frames {top['first_frame']}-{top['last_frame']})." if top else " No tracked objects.")
               + f" Most influential frames: {topf}.")
        ex.append(dict(clip=str(P["names"][i]), truth=str(P["labels"][i]), score=round(e["score"], 3), top_tracks=tr_info, top_frames=topf, text=txt))
    json.dump(ex, open(os.path.join(OUT, f"{tag}_explanations.json"), "w"), indent=1)
    np.savez(os.path.join(OUT, f"{tag}_models.npz"), mu=np.stack([m_["mu"] for m_ in models]), sd=np.stack([m_["sd"] for m_ in models]),
             w=np.stack([m_["w"] for m_ in models]), b=np.array([m_["b"] for m_ in models]), fold_of=fold_of, names=P["names"])
    np.savez(os.path.join(OUT, f"{tag}_attr.npz"), names=P["names"], score=np.array([e_["score"] for e_ in E]),
             d_crop=np.concatenate([e_["d_crop"] for e_ in E]), d_frame=np.concatenate([e_["d_frame"] for e_ in E]))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"{tag}_deletion.csv"), index=False)
    np.savez(os.path.join(OUT, f"{tag}_deletion_arrays.npz"), **{k.replace(" ", "_"): v for k, v in drops.items()})
    print("\nexample explanation texts:"); [print("  -", x["clip"], "|", x["text"]) for x in ex[:3]]

    if MAKE_FIGURES:
        if not (os.path.isfile(SH_ANNOT) and os.path.isdir(UCF_ROOT)):
            print(f"[picture figures skipped: dataset paths not found. Provide the UCF-Crime and ShanghaiTech datasets and fix UCF_ROOT / SH_ANNOT / SH_BASE.  UCF_ROOT exists: {os.path.isdir(UCF_ROOT)}, SH_ANNOT exists: {os.path.isfile(SH_ANNOT)}]")
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(5.5, 4))
            am = sg[incl] > 0
            for k, st in zip(keys, ["-", "--", "--", ":", "-."]): ax.plot([0] + [f * 100 for f in FRACS], [0] + list(drops[k][am].mean(0)), st, marker="o", label=k)
            ax.set_xlabel("% of tracked-object crops deleted"); ax.set_ylabel("drop in confidence (logit)"); ax.set_title(f"Deletion test (alerts only) - {title}", fontsize=9); ax.legend(fontsize=7); fig.tight_layout()
            fig.savefig(os.path.join(OUT, f"{tag}_deletion_curve.png"), dpi=200); plt.close(fig)
            picks = []; pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
            tp = [i for i in pos[np.argsort(-s[pos])] if s[i] > 0][:2]; fp_ = [i for i in neg[np.argsort(-s[neg])] if s[i] > 0][:1]; fn = [i for i in pos[np.argsort(s[pos])] if s[i] <= 0][:1]
            picks = [("true alarm", i) for i in tp] + [("false alarm", i) for i in fp_] + [("missed anomaly", i) for i in fn]
            example_figure(tag, title, P, E, y, picks, os.path.join(OUT, f"{tag}_examples.png")); print("figures saved")
        except Exception as ex_:
            print(f"[figures skipped: {type(ex_).__name__}: {ex_}]")
    return E, s


if __name__ == "__main__":
    v = np.load(os.path.join(VIT_FEAT_DIR, "ucf_crime_step2b.npz"))
    def load(tag):
        P = dict(np.load(os.path.join(PARTS_DIR, f"{tag}_parts.npz"))); p = np.load(os.path.join(PERT_DIR, f"{tag}_perturbed.npz"), allow_pickle=True)
        assert (p["names"] == P["names"]).all(), f"{tag}: clip order differs between 4a and 3d-b"
        return P, {k: p[val] for k, val in P_KEYS.items()}
    P, pert = load("shanghaitech")
    y = (P["labels"] == "abnormal").astype(int); g = np.array([n.split("_")[0] for n in P["names"]])
    run("shanghaitech", "ShanghaiTech (leave-one-scene-out)", P, y, g, GroupKFold(len(set(g))), ["bars", "timestamp"], pert)
    P, pert = load("ucf_crime"); assert (v["names"] == P["names"]).all()
    Z = v["scene"][:, :768]; Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9); Sm = Z @ Z.T; np.fill_diagonal(Sm, 0)
    _, ug = connected_components(csr_matrix(Sm > 0.97), directed=False)
    y = np.array([0 if str(l).lower().startswith("normal") else 1 for l in P["labels"]])
    run("ucf_crime", "UCF-Crime (grouped CV)", P, y, ug, StratifiedGroupKFold(5, shuffle=True, random_state=42), ["bars", "timestamp", "strip"], pert)
