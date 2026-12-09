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


# ---------- ViT embedder (CLS token after final LayerNorm = same space in every step) ----------
def load_embedder():
    import torch
    from transformers import ViTImageProcessor, ViTModel
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = ViTImageProcessor.from_pretrained(VIT_NAME)
    vit = ViTModel.from_pretrained(VIT_NAME).to(device).eval()

    def embed(images):
        out = []
        for i in range(0, len(images), 64):
            inp = proc(images=images[i:i + 64], return_tensors="pt").to(device)
            with torch.no_grad():
                out.append(vit(**inp).last_hidden_state[:, 0, :].cpu().numpy())
        return np.concatenate(out, axis=0)
    return embed


# ---------- features for one clip ----------
def mean_std(m):
    return np.concatenate([m.mean(0), m.std(0)]) if len(m) > 1 else np.concatenate([m.mean(0), np.zeros(m.shape[1])])


def clip_features(frames_rgb, boxes_per_frame, embed):
    scene = embed(frames_rgb)                           # (K, 768)
    scene_feat = mean_std(scene)                        # (1536,)
    crops, owner = [], []
    for fi, (fr, boxes) in enumerate(zip(frames_rgb, boxes_per_frame)):
        for b in boxes:
            c = crop_rgb(fr, b)
            if c is not None:
                crops.append(c); owner.append(fi)
    dim = scene.shape[1]
    if not crops:
        return scene_feat, np.zeros(2 * dim), np.array([0.0, 0.0])
    ce = embed(crops); owner = np.array(owner)
    per_frame = np.stack([ce[owner == fi].mean(0) for fi in sorted(set(owner))])   # one vector per frame that has crops
    crop_feat = mean_std(per_frame)
    extra = np.array([len(crops), len(set(owner)) / len(frames_rgb)])
    return scene_feat, crop_feat, extra


def pick_indices(n):
    return np.unique(np.linspace(0, n - 1, num=min(K, n)).astype(int))


def lookup(json_path, key):
    if not os.path.isfile(json_path):
        return None
    with open(json_path) as f:
        r = json.load(f)
    return r, {fr["frame_index"]: fr[key] for fr in r["frames"]}


# ---------- UCF-Crime ----------
def ucf_clip_list(root):
    items = []
    for c in sorted(f for f in os.listdir(root) if os.path.isdir(os.path.join(root, f))):
        vids = sorted(glob.glob(os.path.join(root, c, "*.mp4")))
        vids += sorted(glob.glob(os.path.join(root, c, "*.mov")))
        vids += sorted(glob.glob(os.path.join(root, c, "*.MOV")))
        items += [{"path": v, "cls": c, "save_name": f"ucfcrime_{c}_{Path(v).stem}"} for v in vids]
    return items


def run_ucf(embed):
    items = ucf_clip_list(UCF_ROOT)
    print(f"UCF-Crime: {len(items)} clips")
    names, labels, S, C, E = [], [], [], [], []
    for i, it in enumerate(items):
        det = lookup(os.path.join(UCF_DET_DIR, it["save_name"] + ".json"), "detections")
        trk = lookup(os.path.join(UCF_TRK_DIR, it["save_name"] + "_tracks.json"), "tracks")
        if det is None or trk is None:
            print(f"  [WARN] missing detection/track JSON for {it['save_name']} -> no crops for this clip")
        vc = cv2.VideoCapture(it["path"]); n = int(vc.get(cv2.CAP_PROP_FRAME_COUNT)); vc.release()
        idxs = pick_indices(n); want = set(idxs.tolist())
        cap = cv2.VideoCapture(it["path"]); got = {}; k = 0
        while k <= idxs.max():
            ok, fr = cap.read()
            if not ok: break
            if k in want: got[k] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            k += 1
        cap.release()
        use = [j for j in idxs.tolist() if j in got]
        if not use:
            print(f"  [SKIP] could not read frames: {it['path']}"); continue
        frames = [got[j] for j in use]
        boxes = []
        for j in use:
            dets = det[1].get(j, []) if det else []
            tb = [ltwh_to_xyxy(t["bbox_ltwh"]) for t in trk[1].get(j, [])] if trk else []
            boxes.append(validated_boxes(dets, tb))
        s, c, e = clip_features(frames, boxes, embed)
        names.append(f"{it['cls']}/{os.path.basename(it['path'])}"); labels.append(it["cls"])
        S.append(s); C.append(c); E.append(e)
        if (i + 1) % 20 == 0: print(f"  {i + 1}/{len(items)}")
    return dict(names=np.array(names), labels=np.array(labels), scene=np.array(S), crop=np.array(C), extra=np.array(E))


# ---------- ShanghaiTech ----------
def sh_frame_files(folder):
    for ext in IMG_EXTS:
        fs = sorted(glob.glob(os.path.join(folder, f"*{ext}")))
        if fs: return fs
    return []


def run_shanghai(embed):
    clips = []
    with open(SH_ANNOT) as f:
        for line in f:
            p = line.strip().split()
            if len(p) != 5: continue
            clips.append({"name": os.path.basename(p[0]), "folder": os.path.join(SH_BASE, p[0].split("/", 1)[1]),
                          "label": "abnormal" if int(p[2]) == 1 else "normal"})
    print(f"ShanghaiTech: {len(clips)} clips")
    names, labels, S, C, E = [], [], [], [], []
    for i, cl in enumerate(clips):
        files = sh_frame_files(cl["folder"])
        det = lookup(os.path.join(SH_DET_DIR, cl["name"] + ".json"), "detections")
        trk = lookup(os.path.join(SH_TRK_DIR, cl["name"] + "_tracks.json"), "tracks")
        if not files:
            print(f"  [SKIP] no frames: {cl['folder']}"); continue
        if det is None or trk is None:
            print(f"  [WARN] missing detection/track JSON for {cl['name']}")
        idxs = pick_indices(len(files)); frames, boxes = [], []
        for j in idxs.tolist():
            img = cv2.imread(files[j])
            if img is None: continue
            frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            dets = det[1].get(j, []) if det else []
            tb = [ltwh_to_xyxy(t["bbox_ltwh"]) for t in trk[1].get(j, [])] if trk else []
            boxes.append(validated_boxes(dets, tb))
        if not frames: continue
        s, c, e = clip_features(frames, boxes, embed)
        names.append(cl["name"]); labels.append(cl["label"]); S.append(s); C.append(c); E.append(e)
        if (i + 1) % 20 == 0: print(f"  {i + 1}/{len(clips)}")
    return dict(names=np.array(names), labels=np.array(labels), scene=np.array(S), crop=np.array(C), extra=np.array(E))




# =====================================================================
# STEP 3d: SHORTCUT TEST  (appended to the Step 2b helpers above)
# Needs GPU. Uses the same inputs as Step 2b plus the Step 2b output (for FEAT_DIR).
# Set FEAT_DIR below; the paths at the top of this file stay the same as in Step 2b.
# =====================================================================
import warnings
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, GroupKFold
from sklearn.metrics import accuracy_score, roc_auc_score

FEAT_DIR = os.environ.get("FEAT_DIR", "./runs/backbones/clip")   # CLIP features from Step 3c
OUT3B = os.environ.get("OUT3B", "./runs/step3d_clip_shortcut")


# ---------- perturbations (applied to a whole RGB frame) ----------
def p_letterbox(fr):
    pad = int(round(0.12 * fr.shape[0]))
    return np.pad(fr, ((pad, pad), (0, 0), (0, 0)), mode="constant")

def p_timestamp(fr):
    out = fr.copy(); h, w = out.shape[:2]
    cv2.rectangle(out, (0, 0), (int(0.48 * w), int(0.09 * h)), (0, 0, 0), -1)
    cv2.putText(out, "2018-06-14 15:32:07", (int(0.01 * w), int(0.065 * h)),
                cv2.FONT_HERSHEY_SIMPLEX, max(0.4, h / 600.0), (255, 255, 255), 1, cv2.LINE_AA)
    return out

def p_strip(fr):
    """remove existing near-black border rows/columns (if any)."""
    rows = np.where(fr.max(axis=(1, 2)) > 20)[0]; cols = np.where(fr.max(axis=(0, 2)) > 20)[0]
    if len(rows) == 0 or len(cols) == 0: return fr
    out = fr[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    if out.shape[0] < 0.4 * fr.shape[0] or out.shape[1] < 0.4 * fr.shape[1]: return fr
    return out

PERTS = {"add black bars (12% top+bottom)": p_letterbox,
         "add fake timestamp": p_timestamp,
         "strip existing black borders": p_strip}


# ---------- border statistics (no network needed) ----------
def border_stats(fr):
    h, w = fr.shape[:2]; g = fr.max(axis=2)
    rb = (g.max(axis=1) <= 20); cb = (g.max(axis=0) <= 20)
    def run(v):  # leading run of True
        n = 0
        for x in v:
            if x: n += 1
            else: break
        return n
    t, b, l, r = run(rb) / h, run(rb[::-1]) / h, run(cb) / w, run(cb[::-1]) / w
    band = max(2, int(0.06 * h))
    return [t, b, l, r, fr[:band].mean() / 255, fr[-band:].mean() / 255, h, w, w / h]


# ---------- read the same 16 frames as Step 2b ----------
def frames_ucf(it):
    vc = cv2.VideoCapture(it["path"]); n = int(vc.get(cv2.CAP_PROP_FRAME_COUNT)); vc.release()
    idxs = pick_indices(n); want = set(idxs.tolist()); cap = cv2.VideoCapture(it["path"]); got = {}; k = 0
    while k <= idxs.max():
        ok, fr = cap.read()
        if not ok: break
        if k in want: got[k] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        k += 1
    cap.release()
    return [got[j] for j in idxs.tolist() if j in got]

def frames_sh(cl):
    files = sh_frame_files(cl["folder"]); out = []
    for j in pick_indices(len(files)).tolist():
        img = cv2.imread(files[j])
        if img is not None: out.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return out

def sh_clips():
    clips = []
    with open(SH_ANNOT) as f:
        for line in f:
            p = line.strip().split()
            if len(p) != 5: continue
            clips.append({"name": os.path.basename(p[0]), "folder": os.path.join(SH_BASE, p[0].split("/", 1)[1])})
    return clips


def extract_perturbed(tag, embed):
    path = os.path.join(OUT3B, f"{tag}_perturbed.npz")
    if os.path.isfile(path):
        print(f"{tag}: found {path}, skipping extraction"); return dict(np.load(path))
    orig = np.load(os.path.join(FEAT_DIR, "shanghaitech_step2b.npz" if tag == "shanghaitech" else "ucf_crime_step2b.npz"))
    order = {n: i for i, n in enumerate(orig["names"])}
    if tag == "shanghaitech":
        items = [(c["name"], lambda c=c: frames_sh(c)) for c in sh_clips()]
    else:
        items = [(f"{it['cls']}/{os.path.basename(it['path'])}", lambda it=it: frames_ucf(it)) for it in ucf_clip_list(UCF_ROOT)]
    res = {k: np.zeros((len(order), 1536)) for k in PERTS}; border = np.zeros((len(order), 9)); changed = {k: 0 for k in PERTS}
    done = np.zeros(len(order), bool)
    for i, (name, getter) in enumerate(items):
        if name not in order: continue
        frames = getter()
        if not frames: continue
        r = order[name]; border[r] = np.mean([border_stats(f) for f in frames], axis=0)
        for k, fn in PERTS.items():
            pf = [fn(f) for f in frames]
            changed[k] += int(any(a.shape != b.shape or not np.array_equal(a, b) for a, b in zip(frames, pf)))
            res[k][r] = mean_std(embed(pf))
        done[r] = True
        if (i + 1) % 20 == 0: print(f"  {tag} {i + 1}/{len(items)}")
    assert done.all(), f"{tag}: {int((~done).sum())} clips could not be re-read"
    print(f"{tag}: clips actually altered by each perturbation: {changed}")
    out = {"border": border, "names": orig["names"]}
    for k in PERTS: out["pert::" + k] = res[k]
    os.makedirs(OUT3B, exist_ok=True); np.savez(path, **out)
    return out


# ---------- evaluation ----------
def mk():
    pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))
    return GridSearchCV(pipe, {"logisticregression__C": [0.001, 0.01, 0.1]}, cv=3, scoring="f1_macro", n_jobs=-1)

def evaluate(tag, y, groups, splitter, Xs, pert, border):
    n = len(y); s0 = np.zeros(n); sp = {k: np.zeros(n) for k in PERTS}; pb = np.zeros(n)
    for tr, te in splitter.split(Xs, y, groups):
        m = mk().fit(Xs[tr], y[tr]); s0[te] = m.decision_function(Xs[te])
        for k in PERTS: sp[k][te] = m.decision_function(pert[k][te])
        mb = mk().fit(border[tr], y[tr]); pb[te] = mb.decision_function(border[te])
    print(f"\n===== {tag}: SCENE-ONLY model (CLIP), trained on original frames, tested on edited frames =====")
    print(f"  original frames          acc {accuracy_score(y, s0 > 0):.4f}  AUC {roc_auc_score(y, s0):.4f}")
    for k in PERTS:
        flip = np.mean((s0 > 0) != (sp[k] > 0)); toward = np.mean((sp[k] > 0) & ~(s0 > 0)); away = np.mean(~(sp[k] > 0) & (s0 > 0))
        print(f"  {k:<34} acc {accuracy_score(y, sp[k] > 0):.4f}  AUC {roc_auc_score(y, sp[k]):.4f} | "
              f"predictions changed {flip*100:.1f}% (to anomaly {toward*100:.1f}%, to normal {away*100:.1f}%) | mean score shift {np.mean(sp[k]-s0):+.3f}")
    print(f"  CROPS-ONLY model: crop pixels are identical under these edits (boxes are shifted with the frame), so it is unchanged by construction.")
    print(f"  BORDER-ONLY probe (black-border sizes, edge brightness, resolution, aspect ratio; no scene content): "
          f"acc {accuracy_score(y, pb > 0):.4f}  AUC {roc_auc_score(y, pb):.4f}   (0.5 = no shortcut)")


# ---------- CLIP ViT-B/16 embedder (same preprocessing as Step 3c) ----------
def load_embedder():
    import torch
    from transformers import CLIPVisionModel
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch16").to(dev).eval()
    mean = np.array([0.4815, 0.4578, 0.4082], np.float32)[None, None, None, :]
    std = np.array([0.2686, 0.2613, 0.2758], np.float32)[None, None, None, :]

    def embed(imgs):
        out = []
        for i in range(0, len(imgs), 64):
            a = np.stack([cv2.resize(x, (224, 224), interpolation=cv2.INTER_AREA) for x in imgs[i:i + 64]]).astype(np.float32) / 255.0
            x = torch.from_numpy(((a - mean) / std).transpose(0, 3, 1, 2).copy()).to(dev)
            with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
                out.append(model(pixel_values=x).pooler_output.float().cpu().numpy())
        return np.concatenate(out, 0)
    return embed


if __name__ == "__main__":
    os.makedirs(OUT3B, exist_ok=True)
    embed = load_embedder()
    # ShanghaiTech
    sh = extract_perturbed("shanghaitech", embed); o = np.load(os.path.join(FEAT_DIR, "shanghaitech_step2b.npz"))
    y = (o["labels"] == "abnormal").astype(int); groups = np.array([n.split("_")[0] for n in o["names"]])
    evaluate("ShanghaiTech (leave-scenes-out)", y, groups, GroupKFold(5), o["scene"],
             {k: sh["pert::" + k] for k in PERTS}, sh["border"])
    # UCF
    uc = extract_perturbed("ucf_crime", embed); o = np.load(os.path.join(FEAT_DIR, "ucf_crime_step2b.npz"))
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse import csr_matrix
    Z = o["scene"][:, :768]; Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9); S = Z @ Z.T; np.fill_diagonal(S, 0)
    _, g = connected_components(csr_matrix(S > 0.97), directed=False)
    yu = np.array([0 if str(l).lower().startswith("normal") else 1 for l in o["labels"]])
    evaluate("UCF-Crime binary (grouped)", yu, g, StratifiedGroupKFold(5, shuffle=True, random_state=42), o["scene"],
             {k: uc["pert::" + k] for k in PERTS}, uc["border"])
