# STEP 12: ShanghaiTech compression and detail control (needs GPU). (follow-up to Steps 11 and 11b).
# Step 11b found that, inside every ShanghaiTech scene, the abnormal videos have larger frame files than the normal ones (within-scene AUC of file size 1.000), i.e. the two classes were
# stored with different compression or detail.  Here every sampled frame is passed through the SAME degradation before CLIP encodes it again, so that this difference is removed or reduced:
#   jpeg30      : JPEG re-encoding at quality 30 (full resolution)
#   half        : half resolution (INTER_AREA) and back to full resolution (smooths fine detail and noise)
#   jpeg30+half : both
# The crops are cut again from the degraded frames at the stored boxes.  For each variant we report
#   (a) the size of the re-encoded frames: is the class difference gone?
#   (b) the AUC when the ORIGINAL fold models score the degraded clips (no retraining; shows whether the model relied on that difference)
#   (c) the AUC when the whole leave-one-scene-out model is trained AND tested on degraded frames (clean recipe, no edited copies), against the same recipe on the original features.
# Notebook: GPU on, internet on.  First cell:  !pip install transformers     Inputs: ShanghaiTech dataset, Step 4a output (parts), Step 4b output (final models).
import os, sys, glob, time, json
import cv2
import numpy as np
import pandas as pd

# ---------------- PATHS (each can be overridden with an environment variable of the same name) ----------------
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
RUN_ROOT = os.environ.get("RUN_ROOT", "./runs")
UCF_ROOT = f"{DATA_ROOT}/UCF-Crime/UCF-Crime"
SH_ANNOT = f"{DATA_ROOT}/ShanghaiTech/SHANGHAI/SHANGHAI_Test/SHANGHAI_test.txt"
SH_BASE = f"{DATA_ROOT}/ShanghaiTech/SHANGHAI/SHANGHAI_Test"
PARTS_DIR = f"{RUN_ROOT}/step4a"
MODEL_DIR = f"{RUN_ROOT}/step4b"
OUT_DIR = os.environ.get("OUT_DIR", f"{RUN_ROOT}/step12")
TAGS = os.environ.get("TAGS", "shanghaitech,ucf_crime").split(",")
LIMIT = int(os.environ.get("LIMIT", 0))          # 0 = all clips; e.g. LIMIT=5 for a quick test
# ----------------------------------------------------------------------------------
K = 16; PAD = 0.10; N_RAND = 3; D = 768
IMG_EXTS = [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"]
CLIP_MEAN = np.array([0.4815, 0.4578, 0.4082], np.float32)[None, None, None, :]
CLIP_STD = np.array([0.2686, 0.2613, 0.2758], np.float32)[None, None, None, :]
os.makedirs(OUT_DIR, exist_ok=True)


def mean_std(m): return np.concatenate([m.mean(0), m.std(0)]) if len(m) > 1 else np.concatenate([m.mean(0), np.zeros(m.shape[1])])
def featurize(scene, cemb, cfpos, crop_keep=None):
    ck = np.ones(len(cemb), bool) if crop_keep is None else crop_keep
    if ck.sum() == 0: cf = np.zeros(2 * D)
    else:
        ce, fp = cemb[ck], cfpos[ck]; cf = mean_std(np.stack([ce[fp == f].mean(0) for f in np.unique(fp)]))
    return np.concatenate([mean_std(scene), cf])
def score(m, x): return float(((x - m["mu"]) / m["sd"]) @ m["w"] + m["b"])
def clip_slices(P, i):
    s0, s1, c0, c1 = P["scene_ptr"][i], P["scene_ptr"][i + 1], P["crop_ptr"][i], P["crop_ptr"][i + 1]
    return dict(scene=P["scene_emb"][s0:s1], sfi=P["scene_frame_idx"][s0:s1], cemb=P["crop_emb"][c0:c1], cfpos=P["crop_fpos"][c0:c1], cbox=P["crop_box"][c0:c1], conf=P["crop_conf"][c0:c1], tid=P["crop_track"][c0:c1])

def pad_region(box, H, W):
    bw, bh = box[2] - box[0], box[3] - box[1]
    x1 = int(max(0, box[0] - PAD * bw)); y1 = int(max(0, box[1] - PAD * bh)); x2 = int(min(W, box[2] + PAD * bw)); y2 = int(min(H, box[3] + PAD * bh))
    return x1, y1, x2, y2
def crop_rgb(img, box):
    x1, y1, x2, y2 = pad_region(box, *img.shape[:2])
    if x2 - x1 < 8 or y2 - y1 < 8: return None
    return img[y1:y2, x1:x2]
def build_clip():
    if os.environ.get("DUMMY_EMBED") == "1":                                  # only for testing the script without a GPU: a fixed random projection of a tiny version of the image
        R = np.random.RandomState(0).randn(8 * 8 * 3, D).astype(np.float32)
        return lambda imgs: np.stack([cv2.resize(x, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1) / 255.0 for x in imgs]) @ R
    import torch
    from transformers import CLIPVisionModel
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device:", dev)
    model = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch16").to(dev).eval()
    def embed(imgs):
        out = []
        for i in range(0, len(imgs), 64):
            a = np.stack([cv2.resize(x, (224, 224), interpolation=cv2.INTER_AREA) for x in imgs[i:i + 64]]).astype(np.float32) / 255.0
            x = torch.from_numpy(((a - CLIP_MEAN) / CLIP_STD).transpose(0, 3, 1, 2).copy()).to(dev)
            with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
                out.append(model(pixel_values=x).pooler_output.float().cpu().numpy())
        return np.concatenate(out, 0)
    return embed

def sh_frame_files(folder):
    for ext in IMG_EXTS:
        fs = sorted(glob.glob(os.path.join(folder, f"*{ext}")))
        if fs: return fs
    return []
def sh_folders():
    out = {}
    with open(SH_ANNOT) as f:
        for line in f:
            p = line.strip().split()
            if len(p) == 5: out[os.path.basename(p[0])] = os.path.join(SH_BASE, p[0].split("/", 1)[1])
    return out
def read_frames(tag, name, idxs, folders):
    out = {}
    if tag == "shanghaitech":
        files = sh_frame_files(folders[name])
        for j in idxs: out[j] = cv2.cvtColor(cv2.imread(files[j]), cv2.COLOR_BGR2RGB)
    else:
        cls, base = name.split("/", 1); cap = cv2.VideoCapture(os.path.join(UCF_ROOT, cls, base)); k = 0; want = set(idxs)
        while k <= max(idxs):
            ok, fr = cap.read()
            if not ok: break
            if k in want: out[k] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            k += 1
        cap.release()
    return out




# ---------------------------------------------------------------- degradations
def t_jpeg(img, q=30):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q]); return cv2.cvtColor(cv2.imdecode(buf, 1), cv2.COLOR_BGR2RGB), len(buf) / 1e3
def t_half(img):
    h, w = img.shape[:2]; return cv2.resize(cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
TRANSFORMS = {"jpeg30": lambda im: t_jpeg(im)[0], "half": t_half, "jpeg30+half": lambda im: t_jpeg(t_half(im))[0]}

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.metrics import roc_auc_score
def auc_boot(y, g, s, n=1000, seed=0):
    ug = np.unique(g); by = {u: np.where(g == u)[0] for u in ug}; rng = np.random.RandomState(seed); a = []
    while len(a) < n:
        ii = np.concatenate([by[u] for u in rng.choice(ug, len(ug))])
        if 0 < y[ii].sum() < len(ii): a.append(ii)
    return a
def fmt(a, lo, hi, d=3): return f"{a:.{d}f} ({lo:.{d}f}-{hi:.{d}f})"
def loso(X, y, scene):
    s = np.zeros(len(y))
    for tr, te in GroupKFold(len(np.unique(scene))).split(X, y, scene):
        pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))
        gs = GridSearchCV(pipe, {"logisticregression__C": [0.001, 0.01, 0.1]}, cv=GroupKFold(3), scoring="f1_macro", n_jobs=-1).fit(X[tr], y[tr], groups=tr); s[te] = gs.decision_function(X[te])
    return s
def within_scene_pairs(v, y, scene, sign=1):
    num = den = 0
    for u in np.unique(scene):
        ia = np.where((scene == u) & (y == 1))[0]; inn = np.where((scene == u) & (y == 0))[0]
        if len(ia) and len(inn): d = sign * (v[ia][:, None] - v[inn][None, :]); num += (d > 0).sum() + 0.5 * (d == 0).sum(); den += d.size
    return num / den


def main():
    tag = "shanghaitech"; embed = build_clip()
    P = dict(np.load(os.path.join(PARTS_DIR, f"{tag}_parts.npz"))); Mz = np.load(os.path.join(MODEL_DIR, f"{tag}_models.npz"), allow_pickle=True); assert (Mz["names"] == P["names"]).all()
    models = [dict(mu=Mz["mu"][k], sd=Mz["sd"][k], w=Mz["w"][k], b=float(Mz["b"][k])) for k in range(len(Mz["b"]))]; fold_of = Mz["fold_of"]; folders = sh_folders()
    names = [str(n) for n in P["names"]]; y = (P["labels"] == "abnormal").astype(int); scene = np.array([n.split("_")[0] for n in names]); n = len(names); n = min(n, LIMIT) if LIMIT else n
    X0 = []; S0 = []; XT = {t: [] for t in TRANSFORMS}; KB = {t: [] for t in list(TRANSFORMS) + ["orig q95"]}; chk = []; t0 = time.time()
    for i in range(n):
        c = clip_slices(P, i); S, CE, cf = c["scene"], c["cemb"], c["cfpos"]; M = len(CE)
        frames = read_frames(tag, names[i], [int(v) for v in c["sfi"]], folders)
        if len(frames) < len(c["sfi"]): sys.exit(f"unreadable {names[i]}")
        F = [frames[int(v)] for v in c["sfi"]]; X0.append(featurize(S, CE, cf)); S0.append(score(models[fold_of[i]], X0[-1]))
        KB["orig q95"].append(np.mean([t_jpeg(f, 95)[1] for f in F]))
        for tn, T in TRANSFORMS.items():
            Fd = [T(f) for f in F]; imgs = list(Fd); idx = {}
            for j in range(M):
                cr = crop_rgb(Fd[int(cf[j])], c["cbox"][j])
                if cr is not None: idx[j] = len(imgs); imgs.append(cr)
            E = embed(imgs); S2 = E[:len(F)].copy(); C2 = CE.copy()
            for j, v in idx.items(): C2[j] = E[v]
            XT[tn].append(featurize(S2, C2, cf)); KB[tn].append(np.mean([t_jpeg(f, 30)[1] if tn == "jpeg30" else t_jpeg(f, 95)[1] for f in Fd]))
        if i < 3:                                                      # check: encoding the undegraded frames again reproduces the stored scene embeddings
            E0 = embed(F); chk.append(np.mean([np.linalg.norm(E0[k] - S[k]) / np.linalg.norm(S[k]) for k in range(len(F))]))
        if (i + 1) % 10 == 0: print(f"  {i + 1}/{n} clips | {time.time() - t0:.0f}s")
    X0 = np.array(X0); S0 = np.array(S0); y = y[:n]; scene = scene[:n]; XT = {t: np.array(v) for t, v in XT.items()}
    np.savez_compressed(os.path.join(OUT_DIR, "shanghaitech_degraded_features.npz"), names=np.array(names[:n]), y=y, scene=scene, X0=X0, s0=S0, **{f"X_{t}": v for t, v in XT.items()}, **{f"kb_{t}": np.array(v) for t, v in KB.items()})
    print(f"\nCHECK: re-encoding the undegraded frames reproduces the stored scene embeddings to a mean relative difference of {np.mean(chk):.4f} (should be about 0)")
    idx_b = auc_boot(y, scene, S0)
    print("\n(a) Size of the frames after the degradation (mean KB of the 16 sampled frames), and how well it still separates the classes INSIDE each scene (1.0 = every abnormal file larger than every normal one of the same scene)")
    for k, v in KB.items():
        v = np.array(v); print(f"   {k:<14} normal median {np.median(v[y == 0]):6.1f} KB | abnormal median {np.median(v[y == 1]):6.1f} KB | within-scene pairwise AUC {within_scene_pairs(v, y, scene):.3f}")
    print("\n(b) Original FINAL fold models score the degraded clips (no retraining)")
    a0 = roc_auc_score(y, S0); lo, hi = np.percentile([roc_auc_score(y[ii], S0[ii]) for ii in idx_b], [2.5, 97.5]); print(f"   original frames          AUC {fmt(a0, lo, hi, 4)} | mean score normal {S0[y == 0].mean():+.2f}, abnormal {S0[y == 1].mean():+.2f} | alerts {(S0 > 0).sum()}")
    rows = []
    for tn in TRANSFORMS:
        s = np.array([score(models[fold_of[i]], XT[tn][i]) for i in range(n)]); a = roc_auc_score(y, s); lo, hi = np.percentile([roc_auc_score(y[ii], s[ii]) for ii in idx_b], [2.5, 97.5])
        d = [roc_auc_score(y[ii], s[ii]) - roc_auc_score(y[ii], S0[ii]) for ii in idx_b]; dl, dh = np.percentile(d, [2.5, 97.5])
        print(f"   {tn:<24} AUC {fmt(a, lo, hi, 4)} | difference to original {a - a0:+.4f} ({dl:+.4f} to {dh:+.4f}) | mean score normal {s[y == 0].mean():+.2f}, abnormal {s[y == 1].mean():+.2f} | alerts {(s > 0).sum()}")
        rows.append(dict(variant=tn, mode="fold models, no retraining", auc=a, lo=lo, hi=hi, diff=a - a0, diff_lo=dl, diff_hi=dh))
    print("\n(c) Whole leave-one-scene-out model trained AND tested on the same kind of frames (clean recipe, no edited copies)")
    s_c = loso(X0, y, scene); ac = roc_auc_score(y, s_c); lo, hi = np.percentile([roc_auc_score(y[ii], s_c[ii]) for ii in idx_b], [2.5, 97.5]); print(f"   original frames          AUC {fmt(ac, lo, hi, 4)}")
    for tn in TRANSFORMS:
        s = loso(XT[tn], y, scene); a = roc_auc_score(y, s); lo, hi = np.percentile([roc_auc_score(y[ii], s[ii]) for ii in idx_b], [2.5, 97.5]); d = [roc_auc_score(y[ii], s[ii]) - roc_auc_score(y[ii], s_c[ii]) for ii in idx_b]; dl, dh = np.percentile(d, [2.5, 97.5])
        print(f"   {tn:<24} AUC {fmt(a, lo, hi, 4)} | difference to original {a - ac:+.4f} ({dl:+.4f} to {dh:+.4f}) | within-scene pairwise AUC {within_scene_pairs(s, y, scene):.3f}")
        rows.append(dict(variant=tn, mode="retrained and tested on degraded frames", auc=a, lo=lo, hi=hi, diff=a - ac, diff_lo=dl, diff_hi=dh))
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "shanghaitech_degradation_results.csv"), index=False)
    print(f"\nSaved files in {OUT_DIR}\n\n================ END OF SUMMARY ================")


if __name__ == "__main__":
    import sys
    main()
