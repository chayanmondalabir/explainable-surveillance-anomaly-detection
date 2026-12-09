# STEP 2b: track-guided crop features (+ scene features from the SAME frames) for UCF-Crime and ShanghaiTech.
# Notebook setup: GPU on. Inputs: (1) UCF-Crime dataset, (2) ShanghaiTech dataset,
# (3) Stage 1 output, (4) Stage 2 output, (5) Step 2a output.
# First cell:  !pip install transformers
import os, glob, json
from pathlib import Path
import cv2
import numpy as np

# ---------------- PATHS (each can be overridden with an environment variable of the same name) ----------------
UCF_ROOT = os.environ.get("UCF_ROOT", "./data/UCF-Crime/UCF-Crime")
UCF_DET_DIR = os.environ.get("UCF_DET_DIR", "./runs/step1/stage1_detections")
UCF_TRK_DIR = os.environ.get("UCF_TRK_DIR", "./runs/step2/stage2_tracks")
SH_ANNOT = os.environ.get("SH_ANNOT", "./data/ShanghaiTech/SHANGHAI/SHANGHAI_Test/SHANGHAI_test.txt")
SH_BASE = os.environ.get("SH_BASE", "./data/ShanghaiTech/SHANGHAI/SHANGHAI_Test")
SH_DET_DIR = os.environ.get("SH_DET_DIR", "./runs/step2a/shanghaitech_detections")
SH_TRK_DIR = os.environ.get("SH_TRK_DIR", "./runs/step2a/shanghaitech_tracks")
OUT_DIR = os.environ.get("OUT_DIR", "./runs/step2b_features")
# --------------------------------------------------

K = 16            # frames per clip (same in every step)
MAX_CROPS = 4     # keep at most this many crops per frame (largest boxes)
IOU_T = 0.5       # a detection counts as "track-validated" if it overlaps a confirmed track box this much
PAD = 0.10        # context padding around each crop
VIT_NAME = "google/vit-base-patch16-224-in21k"
IMG_EXTS = [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"]


# ---------- geometry helpers ----------
def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def ltwh_to_xyxy(b):
    return [b[0], b[1], b[0] + b[2], b[1] + b[3]]


def validated_boxes(dets, track_boxes_xyxy):
    """Detections that overlap a confirmed DeepSORT track box; largest first; capped."""
    keep = []
    for d in dets:
        bb = d["bbox_xyxy"]
        if any(iou(bb, tb) >= IOU_T for tb in track_boxes_xyxy):
            keep.append(bb)
    keep.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    return keep[:MAX_CROPS]


def crop_rgb(frame_rgb, box):
    h, w = frame_rgb.shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    x1 = int(max(0, box[0] - PAD * bw)); y1 = int(max(0, box[1] - PAD * bh))
    x2 = int(min(w, box[2] + PAD * bw)); y2 = int(min(h, box[3] + PAD * bh))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return frame_rgb[y1:y2, x1:x2]



# =====================================================================
# STEP 3c: ALL BACKBONES IN ONE RUN  (DINOv2, CLIP ViT-B/16, MobileNetV2)
# Frames are read ONCE per clip and fed to every backbone. Results are saved per backbone.
# Notebook: GPU on, internet on.  First cell:  !pip install transformers
# Uses the same 5 inputs as Step 2b, plus the Step 2b output (for the ViT-B reference + UCF groups).
# TIP: use  "Save Version -> Save & Run All (Commit)"  so it keeps running even if your browser disconnects.
# =====================================================================
import time, pickle, warnings
warnings.filterwarnings("ignore")
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, GroupKFold
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

VIT_FEAT_DIR = os.environ.get("VIT_FEAT_DIR", "./runs/step2b_features")   # existing ViT-B features
OUT_ROOT = os.environ.get("OUT_ROOT", "./runs/backbones")
BACKBONES = ["dinov2", "clip", "mobilenetv2"]        # ViT-B is loaded from VIT_FEAT_DIR
IMNET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
SPECS = {
    "dinov2":      dict(hf="facebook/dinov2-base",            mean=IMNET[0], std=IMNET[1]),
    "clip":        dict(hf="openai/clip-vit-base-patch16",    mean=[0.4815, 0.4578, 0.4082], std=[0.2686, 0.2613, 0.2758]),
    "mobilenetv2": dict(hf="google/mobilenet_v2_1.0_224",     mean=[0.5] * 3, std=[0.5] * 3),
    "vit":         dict(hf=VIT_NAME,                          mean=[0.5] * 3, std=[0.5] * 3),
}


# ---------------- shared helpers ----------------
def pick_indices(n):
    return np.unique(np.linspace(0, n - 1, num=min(K, n)).astype(int))


def lookup(json_path, key):
    if not os.path.isfile(json_path):
        return None
    with open(json_path) as f:
        r = json.load(f)
    return r, {fr["frame_index"]: fr[key] for fr in r["frames"]}


def ucf_clip_list(root):
    items = []
    for c in sorted(f for f in os.listdir(root) if os.path.isdir(os.path.join(root, f))):
        vids = sorted(glob.glob(os.path.join(root, c, "*.mp4")))
        vids += sorted(glob.glob(os.path.join(root, c, "*.mov")))
        vids += sorted(glob.glob(os.path.join(root, c, "*.MOV")))
        items += [{"path": v, "cls": c, "save_name": f"ucfcrime_{c}_{Path(v).stem}"} for v in vids]
    return items


def sh_frame_files(folder):
    for ext in IMG_EXTS:
        fs = sorted(glob.glob(os.path.join(folder, f"*{ext}")))
        if fs: return fs
    return []


def mean_std(m):
    return np.concatenate([m.mean(0), m.std(0)]) if len(m) > 1 else np.concatenate([m.mean(0), np.zeros(m.shape[1])])


# ---------------- backbones ----------------
def build(name):
    import torch
    from transformers import AutoModel, CLIPVisionModel, ViTModel, MobileNetV2Model
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); sp = SPECS[name]
    cls = {"dinov2": AutoModel, "clip": CLIPVisionModel, "vit": ViTModel, "mobilenetv2": MobileNetV2Model}[name]
    model = cls.from_pretrained(sp["hf"]).to(dev).eval()
    mean = np.array(sp["mean"], np.float32)[None, None, None, :]; std = np.array(sp["std"], np.float32)[None, None, None, :]

    def prep(imgs):
        a = np.stack([cv2.resize(i, (224, 224), interpolation=cv2.INTER_AREA) for i in imgs]).astype(np.float32) / 255.0
        return torch.from_numpy(((a - mean) / std).transpose(0, 3, 1, 2).copy()).to(dev)

    def feat(x):
        o = model(pixel_values=x)
        return o.pooler_output if name in ("clip", "mobilenetv2") else o.last_hidden_state[:, 0, :]

    def embed(imgs):
        out = []
        for i in range(0, len(imgs), 64):
            with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
                out.append(feat(prep(imgs[i:i + 64])).float().cpu().numpy())
        return np.concatenate(out, 0)

    def bench():
        x1 = torch.randn(1, 3, 224, 224, device=dev); x32 = torch.randn(32, 3, 224, 224, device=dev)
        def t(x, n):
            with torch.no_grad():
                for _ in range(5): feat(x)
                if dev.type == "cuda": torch.cuda.synchronize()
                s = time.time()
                for _ in range(n): feat(x)
                if dev.type == "cuda": torch.cuda.synchronize()
                return (time.time() - s) / n * 1000
        return t(x1, 30), t(x32, 10) / 32
    params = sum(p.numel() for p in model.parameters()) / 1e6
    return dict(embed=embed, bench=bench, params=params)


# ---------------- clip iterators (frames read once) ----------------
def iter_shanghai():
    with open(SH_ANNOT) as f:
        for line in f:
            p = line.strip().split()
            if len(p) != 5: continue
            name = os.path.basename(p[0]); folder = os.path.join(SH_BASE, p[0].split("/", 1)[1])
            files = sh_frame_files(folder)
            if not files: print(f"  [SKIP] no frames: {folder}"); continue
            det = lookup(os.path.join(SH_DET_DIR, name + ".json"), "detections")
            trk = lookup(os.path.join(SH_TRK_DIR, name + "_tracks.json"), "tracks")
            if det is None or trk is None: print(f"  [WARN] missing JSON for {name}")
            frames, boxes = [], []
            for j in pick_indices(len(files)).tolist():
                img = cv2.imread(files[j])
                if img is None: continue
                frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                tb = [ltwh_to_xyxy(t["bbox_ltwh"]) for t in trk[1].get(j, [])] if trk else []
                boxes.append(validated_boxes(det[1].get(j, []) if det else [], tb))
            if frames: yield name, ("abnormal" if int(p[2]) == 1 else "normal"), frames, boxes


def iter_ucf():
    items = ucf_clip_list(UCF_ROOT)
    for it in items:
        det = lookup(os.path.join(UCF_DET_DIR, it["save_name"] + ".json"), "detections")
        trk = lookup(os.path.join(UCF_TRK_DIR, it["save_name"] + "_tracks.json"), "tracks")
        if det is None or trk is None: print(f"  [WARN] missing JSON for {it['save_name']}")
        vc = cv2.VideoCapture(it["path"]); n = int(vc.get(cv2.CAP_PROP_FRAME_COUNT)); vc.release()
        idxs = pick_indices(n); want = set(idxs.tolist()); cap = cv2.VideoCapture(it["path"]); got = {}; k = 0
        while k <= idxs.max():
            ok, fr = cap.read()
            if not ok: break
            if k in want: got[k] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            k += 1
        cap.release()
        use = [j for j in idxs.tolist() if j in got]
        if not use: print(f"  [SKIP] unreadable: {it['path']}"); continue
        boxes = []
        for j in use:
            tb = [ltwh_to_xyxy(t["bbox_ltwh"]) for t in trk[1].get(j, [])] if trk else []
            boxes.append(validated_boxes(det[1].get(j, []) if det else [], tb))
        yield f"{it['cls']}/{os.path.basename(it['path'])}", it["cls"], [got[j] for j in use], boxes


def clip_feats(embed, frames, crops, owner):
    scene = embed(frames); sf = mean_std(scene); d = scene.shape[1]
    if not crops: return sf, np.zeros(2 * d), np.array([0.0, 0.0])
    ce = embed(crops); ow = np.array(owner)
    per = np.stack([ce[ow == fi].mean(0) for fi in sorted(set(owner))])
    return sf, mean_std(per), np.array([len(crops), len(set(owner)) / len(frames)])


def extract(tag, it_fn, models):
    done = all(os.path.isfile(os.path.join(OUT_ROOT, b, f"{tag}_step2b.npz")) for b in models)
    if done: print(f"{tag}: all backbones already extracted, skipping"); return
    acc = {b: dict(S=[], C=[], E=[]) for b in models}; names, labels = [], []; t0 = time.time(); n = 0
    for name, lab, frames, boxes in it_fn():
        crops, owner = [], []
        for fi, (fr, bs) in enumerate(zip(frames, boxes)):
            for b in bs:
                c = crop_rgb(fr, b)
                if c is not None: crops.append(c); owner.append(fi)
        for b, m in models.items():
            s, c, e = clip_feats(m["embed"], frames, crops, owner)
            acc[b]["S"].append(s); acc[b]["C"].append(c); acc[b]["E"].append(e)
        names.append(name); labels.append(lab); n += 1
        if n % 20 == 0: print(f"  {tag} {n} clips | {time.time() - t0:.0f}s")
    for b in models:
        os.makedirs(os.path.join(OUT_ROOT, b), exist_ok=True)
        np.savez(os.path.join(OUT_ROOT, b, f"{tag}_step2b.npz"), names=np.array(names), labels=np.array(labels),
                 scene=np.array(acc[b]["S"]), crop=np.array(acc[b]["C"]), extra=np.array(acc[b]["E"]))
        print(f"Saved {b}/{tag}: {len(names)} clips")


# ---------------- evaluation (same protocol as Step 2c) ----------------
def mk():
    pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))
    return GridSearchCV(pipe, {"logisticregression__C": [0.001, 0.01, 0.1]}, cv=3, scoring="f1_macro", n_jobs=-1)

def cv_eval(X, y, splitter, groups):
    oof = np.zeros(len(y)); pred = np.zeros(len(y), int)
    for tr, te in splitter.split(X, y, groups):
        m = mk().fit(X[tr], y[tr]); pred[te] = m.predict(X[te]); oof[te] = m.decision_function(X[te])
    return pred, oof

def evaluate_all(backbones_with_vit, ucf_groups):
    rows, oofs = [], {}
    for bb in backbones_with_vit:
        fdir = VIT_FEAT_DIR if bb == "vit" else os.path.join(OUT_ROOT, bb)
        for ds, fn in [("ShanghaiTech (scene-held-out)", "shanghaitech_step2b.npz"), ("UCF-Crime (grouped, binary)", "ucf_crime_step2b.npz")]:
            d = np.load(os.path.join(fdir, fn))
            if ds.startswith("Shang"):
                y = (d["labels"] == "abnormal").astype(int); g = np.array([n.split("_")[0] for n in d["names"]])
                mksp = lambda s: GroupKFold(5); seeds = [0]
            else:
                y = np.array([0 if str(l).lower().startswith("normal") else 1 for l in d["labels"]]); g = ucf_groups
                assert len(g) == len(y), "UCF clip count differs from groups"
                mksp = lambda s: StratifiedGroupKFold(5, shuffle=True, random_state=s); seeds = [42, 7, 123]
            for var, X in [("scene", d["scene"]), ("crops", d["crop"]), ("scene+crops", np.c_[d["scene"], d["crop"]])]:
                A, F, U = [], [], []
                for s in seeds:
                    p, o = cv_eval(X, y, mksp(s), g); A.append(accuracy_score(y, p)); F.append(f1_score(y, p, average="macro")); U.append(roc_auc_score(y, o))
                    if s == seeds[0]: oofs[f"{ds}|{bb}|{var}"] = dict(y=y, score=o, pred=p)
                rows.append(dict(dataset=ds, backbone=bb, features=var, acc=np.mean(A), acc_std=np.std(A), macroF1=np.mean(F), AUC=np.mean(U), AUC_std=np.std(U)))
                print(f"  {ds[:12]:<12} {bb:<12} {var:<12} acc {np.mean(A):.4f}  F1 {np.mean(F):.4f}  AUC {np.mean(U):.4f}")
    return pd.DataFrame(rows), oofs


if __name__ == "__main__":
    os.makedirs(OUT_ROOT, exist_ok=True)
    models = {b: build(b) for b in BACKBONES}
    extract("shanghaitech", iter_shanghai, models)
    extract("ucf_crime", iter_ucf, models)

    # model size and speed (this GPU; NOT an edge device)
    eff = []
    for b in ["vit"] + BACKBONES:
        m = models[b] if b in models else build(b)
        l1, l32 = m["bench"](); eff.append(dict(backbone=b, params_M=round(m["params"], 1), ms_per_image_batch1=round(l1, 2), ms_per_image_batch32=round(l32, 2)))
    eff = pd.DataFrame(eff); print("\n", eff.to_string(index=False)); eff.to_csv(os.path.join(OUT_ROOT, "efficiency.csv"), index=False)

    # UCF near-duplicate groups, fixed from the ViT-B features (same as before)
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse import csr_matrix
    v = np.load(os.path.join(VIT_FEAT_DIR, "ucf_crime_step2b.npz")); Z = v["scene"][:, :768]
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9); S = Z @ Z.T; np.fill_diagonal(S, 0)
    _, groups = connected_components(csr_matrix(S > 0.97), directed=False); print("UCF groups:", len(set(groups)))
    for b in BACKBONES:  # clip order must match the ViT-B reference
        for fn in ["shanghaitech_step2b.npz", "ucf_crime_step2b.npz"]:
            a = np.load(os.path.join(OUT_ROOT, b, fn))["names"]; r = np.load(os.path.join(VIT_FEAT_DIR, fn))["names"]
            assert len(a) == len(r) and (a == r).all(), f"clip list differs between {b} and ViT-B ({fn})"

    df, oofs = evaluate_all(["vit"] + BACKBONES, groups)
    df.to_csv(os.path.join(OUT_ROOT, "backbone_results.csv"), index=False)
    pickle.dump(oofs, open(os.path.join(OUT_ROOT, "oof_predictions.pkl"), "wb"))
    for ds in df["dataset"].unique():
        print(f"\n=== {ds}: accuracy / AUC ===")
        t = df[df.dataset == ds].assign(v=lambda x: x.acc.round(3).astype(str) + " / " + x.AUC.round(3).astype(str)).pivot(index="backbone", columns="features", values="v")
        print(t.to_string())
