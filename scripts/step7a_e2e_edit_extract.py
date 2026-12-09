# STEP 7a: END-TO-END EDIT TEST, part 1 (needs GPU).
# The edit (black bars / fake timestamp / border strip) is applied to the PIXELS of EVERY frame BEFORE the detector, the tracker and the crop encoder.
# So detections, tracks, crops and the crop features can all change, not only the scene features.
# For each clip we save the 1536-d scene feature and the 1536-d crop feature of the edited clip (same recipe as Step 3c / 4a).
# Notebook: GPU on, internet on.  First cell:  !pip install transformers ultralytics deep-sort-realtime
# Uses the same inputs as Step 4a (UCF-Crime dataset, ShanghaiTech dataset) plus the Step 3c output (for the check against the stored clean features).
# Choose what to run with environment variables (set them in the first code cell with os.environ[...] = ...):
#   TAGS   = shanghaitech,ucf_crime      (which datasets)           default: shanghaitech
#   EDITS  = bars,timestamp,strip,none   ('none' = unedited, a sanity check of the pipeline)   default: none,bars,timestamp
#   CHECK_N = 10   (for 'none' only the first CHECK_N clips are run)
#   RESUME_DIR = folder of an earlier output of this step (to continue an unfinished job)
import os, glob, json, time
from pathlib import Path
import cv2, numpy as np

DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
RUN_ROOT = os.environ.get("RUN_ROOT", "./runs")
UCF_ROOT = f"{DATA_ROOT}/UCF-Crime/UCF-Crime"
SH_ANNOT = f"{DATA_ROOT}/ShanghaiTech/SHANGHAI/SHANGHAI_Test/SHANGHAI_test.txt"
SH_BASE = f"{DATA_ROOT}/ShanghaiTech/SHANGHAI/SHANGHAI_Test"
CLIP_FEAT_DIR = f"{RUN_ROOT}/step3c/backbones/clip"
OUT = os.environ.get("OUT_DIR", f"{RUN_ROOT}/step7a")
RESUME_DIR = os.environ.get("RESUME_DIR", "")
TAGS = os.environ.get("TAGS", "shanghaitech").split(",")
EDITS = os.environ.get("EDITS", "none,bars,timestamp").split(",")
CHECK_N = int(os.environ.get("CHECK_N", "10"))
os.makedirs(OUT, exist_ok=True)

K = 16; MAX_CROPS = 4; IOU_T = 0.5; PAD = 0.10; CAP = 3000          # identical to Steps 1, 2, 4a (Step 1 stopped reading a UCF video after 3000 frames)
IMG_EXTS = [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"]
CLASSES = [0, 2, 24, 26, 28]
CLIP_MEAN = np.array([0.4815, 0.4578, 0.4082], np.float32)[None, None, None, :]
CLIP_STD = np.array([0.2686, 0.2613, 0.2758], np.float32)[None, None, None, :]


# ---------- the three edits (same parameters as Step 3d-b; applied here to BGR frames, the operations do not depend on channel order) ----------
def e_bars(fr):
    pad = int(round(0.12 * fr.shape[0])); return np.pad(fr, ((pad, pad), (0, 0), (0, 0)), mode="constant")
def e_timestamp(fr):
    out = fr.copy(); h, w = out.shape[:2]
    cv2.rectangle(out, (0, 0), (int(0.48 * w), int(0.09 * h)), (0, 0, 0), -1)
    cv2.putText(out, "2018-06-14 15:32:07", (int(0.01 * w), int(0.065 * h)), cv2.FONT_HERSHEY_SIMPLEX, max(0.4, h / 600.0), (255, 255, 255), 1, cv2.LINE_AA)
    return out
def e_strip(fr):
    rows = np.where(fr.max(axis=(1, 2)) > 20)[0]; cols = np.where(fr.max(axis=(0, 2)) > 20)[0]
    if len(rows) == 0 or len(cols) == 0: return fr
    out = fr[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    if out.shape[0] < 0.4 * fr.shape[0] or out.shape[1] < 0.4 * fr.shape[1]: return fr
    return out
EDIT_FN = {"none": lambda f: f, "bars": e_bars, "timestamp": e_timestamp, "strip": e_strip}


# ---------- helpers copied from Step 4a ----------
def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]); ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1); ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0
def crop_rgb(frame_rgb, box):
    h, w = frame_rgb.shape[:2]; bw, bh = box[2] - box[0], box[3] - box[1]
    x1 = int(max(0, box[0] - PAD * bw)); y1 = int(max(0, box[1] - PAD * bh)); x2 = int(min(w, box[2] + PAD * bw)); y2 = int(min(h, box[3] + PAD * bh))
    if x2 - x1 < 8 or y2 - y1 < 8: return None
    return frame_rgb[y1:y2, x1:x2]
def pick_indices(n): return np.unique(np.linspace(0, n - 1, num=min(K, n)).astype(int))
def mean_std(m): return np.concatenate([m.mean(0), m.std(0)]) if len(m) > 1 else np.concatenate([m.mean(0), np.zeros(m.shape[1])])
def clip_features(scene_emb, crop_emb, crop_fpos):
    sf = mean_std(scene_emb)
    if len(crop_emb) == 0: return sf, np.zeros(2 * scene_emb.shape[1])
    per = np.stack([crop_emb[crop_fpos == f].mean(0) for f in sorted(set(crop_fpos.tolist()))])
    return sf, mean_std(per)
def select_crops(dets, tracks):
    keep = []
    for d in dets:
        bb = d["bbox_xyxy"]; best, bid = 0.0, None
        for tid, tb in tracks:
            v = iou(bb, tb)
            if v >= IOU_T and v > best: best, bid = v, tid
        if bid is not None: keep.append((bb, d["confidence"], d["class_id"], bid))
    keep.sort(key=lambda t: (t[0][2] - t[0][0]) * (t[0][3] - t[0][1]), reverse=True)
    return keep[:MAX_CROPS]
def sh_frame_files(folder):
    for ext in IMG_EXTS:
        fs = sorted(glob.glob(os.path.join(folder, f"*{ext}")))
        if fs: return fs
    return []


def clip_lists():
    sh = []
    for line in open(SH_ANNOT):
        p = line.strip().split()
        if len(p) == 5: sh.append(dict(name=os.path.basename(p[0]), folder=os.path.join(SH_BASE, p[0].split("/", 1)[1])))
    ucf = []
    for c in sorted(f for f in os.listdir(UCF_ROOT) if os.path.isdir(os.path.join(UCF_ROOT, f))):
        vids = sorted(glob.glob(os.path.join(UCF_ROOT, c, "*.mp4"))) + sorted(glob.glob(os.path.join(UCF_ROOT, c, "*.mov"))) + sorted(glob.glob(os.path.join(UCF_ROOT, c, "*.MOV")))
        ucf += [dict(name=f"{c}/{os.path.basename(v)}", path=v) for v in vids]
    return dict(shanghaitech=sh, ucf_crime=ucf)


def frame_stream(tag, it):
    """yield (frame_index, BGR frame) and the total number of frames used for the sampling positions"""
    if tag == "shanghaitech":
        files = sh_frame_files(it["folder"]); n = len(files)
        def gen():
            for j, f in enumerate(files):
                img = cv2.imread(f)
                if img is not None: yield j, img
        return n, gen()
    cap = cv2.VideoCapture(it["path"]); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    def gen():
        k = 0
        while k < CAP:
            ok, fr = cap.read()
            if not ok: break
            yield k, fr; k += 1
        cap.release()
    return n, gen()


def build_models():
    import torch
    from transformers import CLIPVisionModel
    from ultralytics import YOLO
    from deep_sort_realtime.deepsort_tracker import DeepSort
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch16").to(dev).eval()
    def embed(imgs):
        out = []
        for i in range(0, len(imgs), 64):
            a = np.stack([cv2.resize(x, (224, 224), interpolation=cv2.INTER_AREA) for x in imgs[i:i + 64]]).astype(np.float32) / 255.0
            x = torch.from_numpy(((a - CLIP_MEAN) / CLIP_STD).transpose(0, 3, 1, 2).copy()).to(dev)
            with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
                out.append(clip(pixel_values=x).pooler_output.float().cpu().numpy())
        return np.concatenate(out, 0)
    yolo = YOLO("yolo11n.pt")
    return embed, yolo, (lambda: DeepSort(max_age=30))


def process_clip(tag, it, edit, embed, yolo, new_tracker):
    n, stream = frame_stream(tag, it); want = set(pick_indices(n).tolist()); fn = EDIT_FN[edit]
    tracker = new_tracker(); got = {}                       # frame_index -> (RGB frame, detections, tracks)
    for j, fr in stream:
        ef = fn(fr)
        res = yolo(ef, classes=CLASSES, verbose=False)[0]
        dets = [dict(bbox_xyxy=[round(v, 1) for v in b.xyxy[0].tolist()], confidence=round(float(b.conf[0]), 4), class_id=int(b.cls[0])) for b in res.boxes]
        ds_in = [([d["bbox_xyxy"][0], d["bbox_xyxy"][1], d["bbox_xyxy"][2] - d["bbox_xyxy"][0], d["bbox_xyxy"][3] - d["bbox_xyxy"][1]], d["confidence"], d["class_id"]) for d in dets]
        trks = tracker.update_tracks(ds_in, frame=ef); tl = []
        for t in trks:
            if not t.is_confirmed(): continue
            l, top, w, h = [round(v, 1) for v in t.to_ltwh()]
            try: tid = int(t.track_id)
            except Exception: tid = abs(hash(str(t.track_id))) % 10 ** 6
            tl.append((tid, [l, top, l + w, top + h]))
        if j in want: got[j] = (cv2.cvtColor(ef, cv2.COLOR_BGR2RGB), dets, tl)
    use = [j for j in sorted(want) if j in got]
    if not use: return None
    frames = [got[j][0] for j in use]; crops, cpos = [], []
    for fpos, j in enumerate(use):
        for (bb, conf, cls, tid) in select_crops(got[j][1], got[j][2]):
            c = crop_rgb(frames[fpos], bb)
            if c is not None: crops.append(c); cpos.append(fpos)
    S = embed(frames); C = embed(crops) if crops else np.zeros((0, 768), np.float32)
    sf, cf = clip_features(S, C, np.array(cpos))
    return sf, cf, len(crops), len(use), frames[0].shape[:2]


def run_job(tag, edit, items, embed, yolo, new_tracker, ref):
    path = os.path.join(OUT, f"{tag}_e2e_{edit}.npz")
    names = [it["name"] for it in items]
    if edit == "none": items = items[:CHECK_N]; names = names[:CHECK_N]
    N = len(items); scene = np.zeros((N, 1536), np.float32); crop = np.zeros((N, 1536), np.float32); ncrop = np.zeros(N, int); nfr = np.zeros(N, int); hw = np.zeros((N, 2), int); done = np.zeros(N, bool)
    for src in [path, os.path.join(RESUME_DIR, f"{tag}_e2e_{edit}.npz") if RESUME_DIR else ""]:
        if src and os.path.isfile(src):
            z = np.load(src, allow_pickle=True)
            if len(z["names"]) == N and list(z["names"]) == names:
                scene, crop, ncrop, nfr, hw, done = z["scene"], z["crop"], z["n_crops"], z["n_frames"], z["frame_hw"], z["done"].astype(bool); print(f"  resuming {tag}/{edit}: {int(done.sum())}/{N} done"); break
    t0 = time.time(); k0 = int(done.sum())
    for i, it in enumerate(items):
        if done[i]: continue
        r = process_clip(tag, it, edit, embed, yolo, new_tracker)
        if r is None: print(f"  [SKIP] {names[i]}"); continue
        scene[i], crop[i], ncrop[i], nfr[i], hw[i] = r[0], r[1], r[2], r[3], r[4]; done[i] = True
        if (i + 1) % 5 == 0:
            el = time.time() - t0; left = (N - int(done.sum())) * el / max(1, int(done.sum()) - k0)
            print(f"  {tag}/{edit}: {int(done.sum())}/{N} clips | {el / 60:.1f} min elapsed | about {left / 60:.0f} min left")
        if (i + 1) % 20 == 0: np.savez(path, names=np.array(names), scene=scene, crop=crop, n_crops=ncrop, n_frames=nfr, frame_hw=hw, done=done)
    np.savez(path, names=np.array(names), scene=scene, crop=crop, n_crops=ncrop, n_frames=nfr, frame_hw=hw, done=done)
    print(f"Saved {path}: {int(done.sum())}/{N} clips, {(time.time() - t0) / 60:.1f} min")
    if edit == "none" and ref is not None:
        r = np.load(ref, allow_pickle=True); idx = {str(nm): j for j, nm in enumerate(r["names"])}; ds, dc, same = [], [], 0
        for i, nm in enumerate(names):
            j = idx.get(nm)
            if j is None or not done[i]: continue
            ds.append(np.linalg.norm(scene[i] - r["scene"][j]) / np.linalg.norm(r["scene"][j]))
            nr = np.linalg.norm(r["crop"][j]); dc.append(np.linalg.norm(crop[i] - r["crop"][j]) / nr if nr > 0 else float(np.linalg.norm(crop[i]) > 0)); same += int((np.linalg.norm(crop[i]) > 0) == (nr > 0))
        print(f"  CHECK vs stored clean features ({len(ds)} clips): scene rel. diff mean {np.mean(ds):.4f}; crop rel. diff mean {np.mean(dc):.4f}, median {np.median(dc):.4f}; same 'has crops' status in {same}/{len(ds)}")
        print("  (scene should be ~0; crop may differ a little because DeepSORT is re-run, but should be small)")


if __name__ == "__main__":
    lists = clip_lists(); embed, yolo, new_tracker = build_models()
    for tag in TAGS:
        ref = os.path.join(CLIP_FEAT_DIR, "shanghaitech_step2b.npz" if tag == "shanghaitech" else "ucf_crime_step2b.npz")
        for edit in EDITS:
            if tag == "shanghaitech" and edit == "strip": print("skip: ShanghaiTech has no black borders, 'strip' changes no clip"); continue
            print(f"\n=== {tag} | edit = {edit} | {len(lists[tag])} clips ===")
            run_job(tag, edit, lists[tag], embed, yolo, new_tracker, ref if os.path.isfile(ref) else None)
