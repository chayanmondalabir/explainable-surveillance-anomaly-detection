# STEP 9a: TRACKING ABLATION, part 1 (needs GPU).
# Question: is the benefit of the tracked crops due to TRACKING, or just to using object crops at all?
# For the SAME 16 frames of every clip that Step 4a used, and the SAME stored detections (Step 1 / Step 2a), we save the CLIP embedding of
#   (a) the 12 largest detections of every frame, whether or not they belong to a confirmed track (plus a flag 'tracked', the track id, and a flag
#       'sel' that marks the crops the final pipeline really used), so that Step 9b can build "detector-only" crop sets offline;
#   (b) one RANDOM box for every crop of the final pipeline (same frame, same width and height, random position) = a size- and count-matched control.
# Notebook: GPU on, internet on.  First cell:  !pip install transformers
# Uses the same inputs as Step 4a (UCF-Crime, ShanghaiTech, Step 1 output, Step 2a output) + the Step 4a output.
# Then fix the path lines below (copy the same values you used in Step 4a).
import os, glob, json, time
from pathlib import Path
import cv2
import numpy as np

# ---------------- PATHS (each can be overridden with an environment variable of the same name) ----------------
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
RUN_ROOT = os.environ.get("RUN_ROOT", "./runs")
UCF_ROOT = f"{DATA_ROOT}/UCF-Crime/UCF-Crime"
UCF_DET_DIR = f"{RUN_ROOT}/step1/stage1_detections"
UCF_TRK_DIR = f"{RUN_ROOT}/step2/stage2_tracks"
SH_ANNOT = f"{DATA_ROOT}/ShanghaiTech/SHANGHAI/SHANGHAI_Test/SHANGHAI_test.txt"
SH_BASE = f"{DATA_ROOT}/ShanghaiTech/SHANGHAI/SHANGHAI_Test"
SH_DET_DIR = f"{RUN_ROOT}/step2a/shanghaitech_detections"
SH_TRK_DIR = f"{RUN_ROOT}/step2a/shanghaitech_tracks"
PARTS_DIR = f"{RUN_ROOT}/step4a"                 # output of Step 4a (used only for the consistency check)
OUT_DIR = os.environ.get("OUT_DIR", f"{RUN_ROOT}/step9a")
TAGS = os.environ.get("TAGS", "shanghaitech,ucf_crime").split(",")
# -------------------------------------------------------------------------------------------

K = 16; MAX_CROPS = 4; IOU_T = 0.5; PAD = 0.10; N_DET = 12            # K, MAX_CROPS, IOU_T, PAD identical to Steps 2b, 4a
IMG_EXTS = [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"]
CLIP_MEAN = np.array([0.4815, 0.4578, 0.4082], np.float32)[None, None, None, :]
CLIP_STD = np.array([0.2686, 0.2613, 0.2758], np.float32)[None, None, None, :]
os.makedirs(OUT_DIR, exist_ok=True)
MISSING = []


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]); ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1); ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0
def ltwh_to_xyxy(b): return [b[0], b[1], b[0] + b[2], b[1] + b[3]]
def area(b): return (b[2] - b[0]) * (b[3] - b[1])
def crop_rgb(frame_rgb, box):
    h, w = frame_rgb.shape[:2]; bw, bh = box[2] - box[0], box[3] - box[1]
    x1 = int(max(0, box[0] - PAD * bw)); y1 = int(max(0, box[1] - PAD * bh)); x2 = int(min(w, box[2] + PAD * bw)); y2 = int(min(h, box[3] + PAD * bh))
    if x2 - x1 < 8 or y2 - y1 < 8: return None
    return frame_rgb[y1:y2, x1:x2]
def pick_indices(n): return np.unique(np.linspace(0, n - 1, num=min(K, n)).astype(int))
MISSING = []
def lookup(json_path, key):
    if not os.path.isfile(json_path): MISSING.append(json_path); return None
    with open(json_path) as f: r = json.load(f)
    return r, {fr["frame_index"]: fr[key] for fr in r["frames"]}
def track_list(trk_frame):
    out = []
    for t in trk_frame:
        try: tid = int(t["track_id"])
        except Exception: tid = abs(hash(str(t["track_id"]))) % 10 ** 6
        out.append((tid, ltwh_to_xyxy(t["bbox_ltwh"])))
    return out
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


def annotate(dets, tracks):
    """every detection with: box, confidence, class, 'tracked' (overlaps a confirmed track, IoU>=0.5) and the id of that track (-1 if none)"""
    out = []
    for d in dets:
        bb = d["bbox_xyxy"]; best, bid = 0.0, -1
        for tid, tb in tracks:
            v = iou(bb, tb)
            if v >= IOU_T and v > best: best, bid = v, tid
        out.append((bb, float(d.get("confidence", 0.0)), int(d.get("class_id", -1)), bid))
    return out


def iter_shanghai():
    with open(SH_ANNOT) as f:
        for line in f:
            p = line.strip().split()
            if len(p) != 5: continue
            name = os.path.basename(p[0]); folder = os.path.join(SH_BASE, p[0].split("/", 1)[1]); files = sh_frame_files(folder)
            if not files: continue
            det = lookup(os.path.join(SH_DET_DIR, name + ".json"), "detections"); trk = lookup(os.path.join(SH_TRK_DIR, name + "_tracks.json"), "tracks")
            if det is None or trk is None: MISSING.append(name)
            frames, fidx, anns = [], [], []
            for j in pick_indices(len(files)).tolist():
                img = cv2.imread(files[j])
                if img is None: continue
                frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); fidx.append(j)
                anns.append(annotate(det[1].get(j, []) if det else [], track_list(trk[1].get(j, [])) if trk else []))
            if frames: yield name, frames, fidx, anns


def iter_ucf():
    for it in ucf_clip_list(UCF_ROOT):
        det = lookup(os.path.join(UCF_DET_DIR, it["save_name"] + ".json"), "detections"); trk = lookup(os.path.join(UCF_TRK_DIR, it["save_name"] + "_tracks.json"), "tracks")
        if det is None or trk is None: MISSING.append(it["save_name"])
        vc = cv2.VideoCapture(it["path"]); n = int(vc.get(cv2.CAP_PROP_FRAME_COUNT)); vc.release()
        idxs = pick_indices(n); want = set(idxs.tolist()); cap = cv2.VideoCapture(it["path"]); got = {}; k = 0
        while k <= idxs.max():
            ok, fr = cap.read()
            if not ok: break
            if k in want: got[k] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            k += 1
        cap.release()
        use = [j for j in idxs.tolist() if j in got]
        if not use: continue
        anns = [annotate(det[1].get(j, []) if det else [], track_list(trk[1].get(j, [])) if trk else []) for j in use]
        yield f"{it['cls']}/{os.path.basename(it['path'])}", [got[j] for j in use], use, anns


def build_clip():
    if os.environ.get("DUMMY_EMBED") == "1":                     # only for testing the script without a GPU
        rs = np.random.RandomState(0); return lambda imgs: rs.randn(len(imgs), 768).astype(np.float32)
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


def extract(tag, it_fn, embed):
    path = os.path.join(OUT_DIR, f"{tag}_ablation_parts.npz")
    if os.path.isfile(path): print(f"{tag}: {path} exists, skipping"); return
    names = []; DP = [0]; RP = [0]
    DF, DFI, DB, DC, DK, DT, DS, DE, RF, RB, RE = [], [], [], [], [], [], [], [], [], [], []
    t0 = time.time(); sel_total = 0
    for ci, (name, frames, fidx, anns) in enumerate(it_fn()):
        rng = np.random.RandomState(1000 + ci)
        crops, meta, rcrops, rmeta = [], [], [], []
        for fpos, (fr, ann) in enumerate(zip(frames, anns)):
            H, W = fr.shape[:2]
            tracked = sorted([a for a in ann if a[3] >= 0], key=lambda a: area(a[0]), reverse=True)[:MAX_CROPS]      # = the crops of the final pipeline
            sel_ids = {id(a) for a in tracked}
            top = sorted(ann, key=lambda a: area(a[0]), reverse=True)[:N_DET]
            keep = top + [a for a in tracked if id(a) not in {id(t) for t in top}]
            for a in keep:
                c = crop_rgb(fr, a[0])
                if c is not None: crops.append(c); meta.append((fpos, fidx[fpos], a[0], a[1], a[2], a[3], id(a) in sel_ids))
            for a in tracked:                                         # one random box per crop of the final pipeline: same frame, same width and height
                bw, bh = min(a[0][2] - a[0][0], W - 1), min(a[0][3] - a[0][1], H - 1)
                x1 = rng.uniform(0, W - bw); y1 = rng.uniform(0, H - bh); rb = [x1, y1, x1 + bw, y1 + bh]
                c = crop_rgb(fr, rb)
                if c is not None: rcrops.append(c); rmeta.append((fpos, rb))
        if crops:
            DE.append(embed(crops))
            for fpos, fi, bb, conf, cls, tid, sel in meta:
                DF.append(fpos); DFI.append(fi); DB.append(bb); DC.append(conf); DK.append(cls); DT.append(tid); DS.append(sel)
            sel_total += sum(m[-1] for m in meta)
        if rcrops:
            RE.append(embed(rcrops))
            for fpos, rb in rmeta: RF.append(fpos); RB.append(rb)
        DP.append(DP[-1] + len(crops)); RP.append(RP[-1] + len(rcrops)); names.append(name)
        if len(names) % 20 == 0: print(f"  {tag} {len(names)} clips | {time.time() - t0:.0f}s")
    out = dict(names=np.array(names), det_ptr=np.array(DP), det_fpos=np.array(DF), det_frame_idx=np.array(DFI), det_box=np.array(DB, np.float32).reshape(-1, 4),
               det_conf=np.array(DC, np.float32), det_cls=np.array(DK), det_track=np.array(DT), det_sel=np.array(DS, bool),
               det_emb=np.concatenate(DE, 0) if DE else np.zeros((0, 768), np.float32),
               rnd_ptr=np.array(RP), rnd_fpos=np.array(RF), rnd_box=np.array(RB, np.float32).reshape(-1, 4),
               rnd_emb=np.concatenate(RE, 0) if RE else np.zeros((0, 768), np.float32))
    if MISSING or len(out["det_emb"]) == 0:
        print(f"\nSTOP: {len(MISSING)} detection/track JSON files were not found, and {len(out['det_emb'])} detection crops were found. First missing file: {MISSING[0] if MISSING else '-'}")
        print("Fix SH_DET_DIR / SH_TRK_DIR / UCF_DET_DIR / UCF_TRK_DIR to the same folders as in Step 4a. Nothing was saved."); raise SystemExit(1)
    if len(MISSING) > 0.05 * max(1, len(names)) or len(out["det_emb"]) == 0:
        raise RuntimeError(f"STOP: detection/track JSON files were not found for {len(MISSING)} of {len(names)} clips (first: {MISSING[:3]}). The paths UCF_DET_DIR / UCF_TRK_DIR / SH_DET_DIR / SH_TRK_DIR are wrong. Nothing was saved.")
    np.savez(path, **out); print(f"Saved {path}: {len(names)} clips, {len(out['det_emb'])} detection crops ({sel_total} used by the final pipeline), {len(out['rnd_emb'])} random crops, {time.time() - t0:.0f}s")
    # consistency with Step 4a: the 'sel' crops must be the stored crops of the final pipeline
    pp = os.path.join(PARTS_DIR, f"{tag}_parts.npz")
    if os.path.isfile(pp):
        P = np.load(pp)
        if len(P["names"]) == len(names) and (P["names"] == out["names"]).all():
            nsel = np.array([out["det_sel"][out["det_ptr"][i]:out["det_ptr"][i + 1]].sum() for i in range(len(names))]); nst = np.diff(P["crop_ptr"])
            print(f"  CHECK vs Step 4a: crops of the final pipeline reproduced in {int((nsel == nst).sum())}/{len(names)} clips (total {int(nsel.sum())} vs {int(nst.sum())})")
            dd = []
            for i in range(len(names)):
                a0, a1 = out["det_ptr"][i], out["det_ptr"][i + 1]; b0, b1 = P["crop_ptr"][i], P["crop_ptr"][i + 1]
                m = out["det_sel"][a0:a1]
                if m.sum() == b1 - b0 and m.sum() > 0:
                    A = out["det_emb"][a0:a1][m]; B = P["crop_emb"][b0:b1]
                    dd.append(np.linalg.norm(np.sort(A.sum(1)) - np.sort(B.sum(1))) / (np.linalg.norm(B.sum(1)) + 1e-9))
            if dd: print(f"  embedding check (sum of embedding entries, sorted): mean relative difference {np.mean(dd):.4f} (should be about 0; fp16 noise < 0.01)")
        else: print("  [WARN] clip list differs from Step 4a -> check skipped")


if __name__ == "__main__":
    for nm, d in [("SH_DET_DIR", SH_DET_DIR), ("SH_TRK_DIR", SH_TRK_DIR), ("UCF_DET_DIR", UCF_DET_DIR), ("UCF_TRK_DIR", UCF_TRK_DIR), ("PARTS_DIR", PARTS_DIR)]:
        print(f"{nm:<12} {'OK, ' + str(len(os.listdir(d))) + ' entries' if os.path.isdir(d) else 'NOT FOUND'}  {d}")
    embed = build_clip()
    for tag in TAGS:
        MISSING.clear()
        extract(tag, iter_shanghai if tag == "shanghaitech" else iter_ucf, embed)
