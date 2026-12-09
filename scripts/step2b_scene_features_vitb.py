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


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    embed = load_embedder()
    for tag, fn in [("shanghaitech", run_shanghai), ("ucf_crime", run_ucf)]:
        res = fn(embed)
        np.savez(os.path.join(OUT_DIR, f"{tag}_step2b.npz"), **res)
        print(f"Saved {tag}: {len(res['names'])} clips | clips with at least one crop: "
              f"{int((res['extra'][:, 0] > 0).sum())} | mean crops per clip: {res['extra'][:, 0].mean():.1f}")
