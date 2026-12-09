# STEP 4a: save the building blocks of the final CLIP pipeline so we can EXPLAIN it (needs GPU).
# For every clip we save: one CLIP embedding per sampled frame, one CLIP embedding per tracked-object crop,
# and for every crop its frame, box, confidence, class and DeepSORT track id.
# Notebook: GPU on, internet on.  First cell:  !pip install transformers
# Uses the same 5 inputs as Step 2b (UCF dataset, ShanghaiTech dataset, Stage 1 output, Stage 2 output, Step 2a output)
# plus the Step 3c output (only used for a consistency check).  Use Save Version -> Save & Run All (Commit).
import os, glob, json, time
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
CLIP_FEAT_DIR = os.environ.get("CLIP_FEAT_DIR", "./runs/backbones/clip")
OUT_DIR = os.environ.get("OUT_DIR", "./runs/step4a")
# -------------------------------------------------------------------------

K = 16; MAX_CROPS = 4; IOU_T = 0.5; PAD = 0.10        # identical to Step 2b / 3c
IMG_EXTS = [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"]
CLIP_MEAN = np.array([0.4815, 0.4578, 0.4082], np.float32)[None, None, None, :]
CLIP_STD = np.array([0.2686, 0.2613, 0.2758], np.float32)[None, None, None, :]


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]); ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0

def ltwh_to_xyxy(b): return [b[0], b[1], b[0] + b[2], b[1] + b[3]]

def crop_rgb(frame_rgb, box):
    h, w = frame_rgb.shape[:2]; bw, bh = box[2] - box[0], box[3] - box[1]
    x1 = int(max(0, box[0] - PAD * bw)); y1 = int(max(0, box[1] - PAD * bh))
    x2 = int(min(w, box[2] + PAD * bw)); y2 = int(min(h, box[3] + PAD * bh))
    if x2 - x1 < 8 or y2 - y1 < 8: return None
    return frame_rgb[y1:y2, x1:x2]

def pick_indices(n): return np.unique(np.linspace(0, n - 1, num=min(K, n)).astype(int))

def lookup(json_path, key):
    if not os.path.isfile(json_path): return None
    with open(json_path) as f: r = json.load(f)
    return r, {fr["frame_index"]: fr[key] for fr in r["frames"]}

def ucf_clip_list(root):
    items = []
    for c in sorted(f for f in os.listdir(root) if os.path.isdir(os.path.join(root, f))):
        vids = sorted(glob.glob(os.path.join(root, c, "*.mp4"))) + sorted(glob.glob(os.path.join(root, c, "*.mov"))) + sorted(glob.glob(os.path.join(root, c, "*.MOV")))
        items += [{"path": v, "cls": c, "save_name": f"ucfcrime_{c}_{Path(v).stem}"} for v in vids]
    return items

def sh_frame_files(folder):
    for ext in IMG_EXTS:
        fs = sorted(glob.glob(os.path.join(folder, f"*{ext}")))
        if fs: return fs
    return []

def mean_std(m):
    return np.concatenate([m.mean(0), m.std(0)]) if len(m) > 1 else np.concatenate([m.mean(0), np.zeros(m.shape[1])])

def clip_features_from_parts(scene_emb, crop_emb, crop_fpos):
    """Exactly the Step 3c recipe: scene = mean/std of frame embeddings; crops = mean/std over frames of the per-frame mean crop embedding."""
    sf = mean_std(scene_emb)
    if len(crop_emb) == 0: return sf, np.zeros(2 * scene_emb.shape[1])
    per = np.stack([crop_emb[crop_fpos == f].mean(0) for f in sorted(set(crop_fpos.tolist()))])
    return sf, mean_std(per)


def select_crops(dets, tracks):
    """Same selection as Step 2b (detections overlapping a confirmed track, largest first, max 4) + remember WHICH track."""
    keep = []
    for d in dets:
        bb = d["bbox_xyxy"]; best, bid = 0.0, None
        for tid, tb in tracks:
            v = iou(bb, tb)
            if v >= IOU_T and v > best: best, bid = v, tid
        if bid is not None: keep.append((bb, float(d.get("confidence", 0.0)), int(d.get("class_id", -1)), bid))
    keep.sort(key=lambda t: (t[0][2] - t[0][0]) * (t[0][3] - t[0][1]), reverse=True)
    return keep[:MAX_CROPS]

def track_list(trk_frame):
    out = []
    for t in trk_frame:
        try: tid = int(t["track_id"])
        except Exception: tid = abs(hash(str(t["track_id"]))) % 10**6
        out.append((tid, ltwh_to_xyxy(t["bbox_ltwh"])))
    return out


def build_clip():
    import torch
    from transformers import CLIPVisionModel
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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


def iter_shanghai():
    with open(SH_ANNOT) as f:
        for line in f:
            p = line.strip().split()
            if len(p) != 5: continue
            name = os.path.basename(p[0]); folder = os.path.join(SH_BASE, p[0].split("/", 1)[1]); files = sh_frame_files(folder)
            if not files: print(f"  [SKIP] no frames: {folder}"); continue
            det = lookup(os.path.join(SH_DET_DIR, name + ".json"), "detections"); trk = lookup(os.path.join(SH_TRK_DIR, name + "_tracks.json"), "tracks")
            if det is None or trk is None: print(f"  [WARN] missing JSON for {name}")
            frames, fidx, boxes = [], [], []
            for j in pick_indices(len(files)).tolist():
                img = cv2.imread(files[j])
                if img is None: continue
                frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); fidx.append(j)
                boxes.append(select_crops(det[1].get(j, []) if det else [], track_list(trk[1].get(j, [])) if trk else []))
            if frames: yield name, ("abnormal" if int(p[2]) == 1 else "normal"), frames, fidx, boxes


def iter_ucf():
    for it in ucf_clip_list(UCF_ROOT):
        det = lookup(os.path.join(UCF_DET_DIR, it["save_name"] + ".json"), "detections"); trk = lookup(os.path.join(UCF_TRK_DIR, it["save_name"] + "_tracks.json"), "tracks")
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
        boxes = [select_crops(det[1].get(j, []) if det else [], track_list(trk[1].get(j, [])) if trk else []) for j in use]
        yield f"{it['cls']}/{os.path.basename(it['path'])}", it["cls"], [got[j] for j in use], use, boxes


def extract(tag, it_fn, embed, ref_file):
    path = os.path.join(OUT_DIR, f"{tag}_parts.npz")
    if os.path.isfile(path): print(f"{tag}: {path} exists, skipping"); return
    names, labels, hw = [], [], []
    S, SF, SP = [], [], [0]; C, CP, CFPOS, CFRAME, CBOX, CCONF, CCLS, CTID = [], [0], [], [], [], [], [], []
    t0 = time.time()
    for name, lab, frames, fidx, boxes in it_fn():
        crops, meta = [], []
        for fpos, (fr, items) in enumerate(zip(frames, boxes)):
            for (bb, conf, cls, tid) in items:
                c = crop_rgb(fr, bb)
                if c is not None: crops.append(c); meta.append((fpos, bb, conf, cls, tid))
        S.append(embed(frames)); SF += fidx; SP.append(SP[-1] + len(frames))
        if crops:
            C.append(embed(crops))
            for fpos, bb, conf, cls, tid in meta:
                CFPOS.append(fpos); CFRAME.append(fidx[fpos]); CBOX.append(bb); CCONF.append(conf); CCLS.append(cls); CTID.append(tid)
        CP.append(CP[-1] + len(crops)); names.append(name); labels.append(lab); hw.append(frames[0].shape[:2])
        if len(names) % 20 == 0: print(f"  {tag} {len(names)} clips | {time.time() - t0:.0f}s")
    out = dict(names=np.array(names), labels=np.array(labels), frame_hw=np.array(hw),
               scene_emb=np.concatenate(S, 0), scene_frame_idx=np.array(SF), scene_ptr=np.array(SP),
               crop_emb=np.concatenate(C, 0) if C else np.zeros((0, 768), np.float32), crop_ptr=np.array(CP),
               crop_fpos=np.array(CFPOS), crop_frame_idx=np.array(CFRAME), crop_box=np.array(CBOX, dtype=np.float32),
               crop_conf=np.array(CCONF, dtype=np.float32), crop_cls=np.array(CCLS), crop_track=np.array(CTID))
    os.makedirs(OUT_DIR, exist_ok=True); np.savez(path, **out)
    print(f"Saved {path}: {len(names)} clips, {len(out['crop_emb'])} crops")
    # consistency with Step 3c features
    if ref_file and os.path.isfile(ref_file):
        r = np.load(ref_file)
        if len(r["names"]) == len(names) and (r["names"] == out["names"]).all():
            ds, dc = [], []
            for i in range(len(names)):
                s0, s1 = SP[i], SP[i + 1]; c0, c1 = CP[i], CP[i + 1]
                sf, cf = clip_features_from_parts(out["scene_emb"][s0:s1], out["crop_emb"][c0:c1], out["crop_fpos"][c0:c1])
                ds.append(np.linalg.norm(sf - r["scene"][i]) / np.linalg.norm(r["scene"][i]))
                dc.append(np.linalg.norm(cf - r["crop"][i]) / (np.linalg.norm(r["crop"][i]) + 1e-9) if np.linalg.norm(r["crop"][i]) > 0 else float(np.linalg.norm(cf) > 0))
            print(f"  CONSISTENCY vs Step 3c: scene mean rel. diff {np.mean(ds):.4f}, crops mean rel. diff {np.mean(dc):.4f}  (should be near 0; fp16 noise < ~0.01)")
        else:
            print("  [WARN] clip list differs from the Step 3c file -> consistency check skipped")


if __name__ == "__main__":
    embed = build_clip()
    extract("shanghaitech", iter_shanghai, embed, os.path.join(CLIP_FEAT_DIR, "shanghaitech_step2b.npz"))
    extract("ucf_crime", iter_ucf, embed, os.path.join(CLIP_FEAT_DIR, "ucf_crime_step2b.npz"))
