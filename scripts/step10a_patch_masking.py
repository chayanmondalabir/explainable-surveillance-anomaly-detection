# STEP 10a: INDEPENDENT PIXEL-LEVEL PERTURBATION TEST (needs GPU).
# The deletion test of Step 4b removes crops from the clip VECTOR, the same quantity that defines the ranking.  Here the evidence is removed in the PIXELS of the ORIGINAL frames,
# and the frames and the remaining crops are RE-ENCODED by CLIP before the final model scores the clip again:
#   whole TRACK  : every box of the track in the 16 sampled frames is masked (its crops disappear from the object pooling, as the object is gone)
#   single CROP  : only one box in one frame is masked
# Rankings compared (top-1 item):  attribution (ours) | box size | detector confidence | random (3 random items per clip)
# Controls:  REGION = the boxes of the attribution-top track are moved to random places that contain no detected object (same frames, same sizes) -> effect of masking itself;
#            NOOP   = the same frames and crops are re-encoded without any mask -> re-encoding noise.
# Two fills:  'gray' = the mean colour of the frame;  'inpaint' = OpenCV Telea inpainting (a plausible replacement of the background).
# For every item we save: starting score s0, verdict sign, the score after masking, the drop in the direction of the verdict, flip, number of frames that lose ALL their crops, and the feature-level change of Step 4b.
# Notebook: GPU on, internet on.  First cell:  !pip install transformers
# Inputs: UCF-Crime dataset, ShanghaiTech dataset, Step 4a output (parts), Step 4b output (final models).   Choose datasets with TAGS (default both).
import os, glob, time, json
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
OUT_DIR = os.environ.get("OUT_DIR", f"{RUN_ROOT}/step10a")
TAGS = os.environ.get("TAGS", "shanghaitech,ucf_crime").split(",")
LIMIT = int(os.environ.get("LIMIT", 0))          # 0 = all clips; e.g. LIMIT=5 for a quick test
# ----------------------------------------------------------------------------------
K = 16; PAD = 0.10; N_RAND = 3; D = 768
IMG_EXTS = [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"]
CLIP_MEAN = np.array([0.4815, 0.4578, 0.4082], np.float32)[None, None, None, :]
CLIP_STD = np.array([0.2686, 0.2613, 0.2758], np.float32)[None, None, None, :]
FILLS = ["gray", "inpaint"]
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
def apply_mask(img, regions, fill):
    if not regions: return img
    if fill == "gray":
        out = img.copy(); col = img.reshape(-1, 3).mean(0).astype(np.uint8)
        for (x1, y1, x2, y2) in regions: out[y1:y2, x1:x2] = col
        return out
    mask = np.zeros(img.shape[:2], np.uint8)
    for (x1, y1, x2, y2) in regions: mask[y1:y2, x1:x2] = 255
    return cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)
def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]); ix2, iy2 = min(a[2], b[2]), min(a[3], b[3]); inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0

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


def run_tag(tag, embed):
    P = dict(np.load(os.path.join(PARTS_DIR, f"{tag}_parts.npz"))); Mz = np.load(os.path.join(MODEL_DIR, f"{tag}_models.npz"), allow_pickle=True)
    assert (Mz["names"] == P["names"]).all(); models = [dict(mu=Mz["mu"][k], sd=Mz["sd"][k], w=Mz["w"][k], b=float(Mz["b"][k])) for k in range(len(Mz["b"]))]; fold_of = Mz["fold_of"]
    folders = sh_folders() if tag == "shanghaitech" else None
    n = len(P["names"]); n = min(n, LIMIT) if LIMIT else n; rows = []; t0 = time.time(); chk = []
    path = os.path.join(OUT_DIR, f"{tag}_patch_masking.csv")
    for i in range(n):
        c = clip_slices(P, i); name = str(P["names"][i]); m = models[fold_of[i]]; M = len(c["cemb"]); tid = c["tid"]; tracks = list(np.unique(tid)); G = len(tracks)
        S, CE, cf = c["scene"], c["cemb"], c["cfpos"]; s0 = score(m, featurize(S, CE, cf)); sgn = 1 if s0 > 0 else -1; rng = np.random.RandomState(500 + i)
        if M < 2 or G < 2: continue
        frames = read_frames(tag, name, [int(v) for v in c["sfi"]], folders)
        if len(frames) < len(c["sfi"]): print("  [SKIP] unreadable", name); continue
        F = [frames[int(v)] for v in c["sfi"]]; H, W = F[0].shape[:2]
        area = (c["cbox"][:, 2] - c["cbox"][:, 0]) * (c["cbox"][:, 3] - c["cbox"][:, 1])
        # feature-level attributions (Step 4b definition)
        d_crop = np.array([s0 - score(m, featurize(S, CE, cf, crop_keep=np.arange(M) != j)) for j in range(M)])
        d_track = {t: s0 - score(m, featurize(S, CE, cf, crop_keep=(tid != t))) for t in tracks}
        t_attr = max(tracks, key=lambda t: sgn * d_track[t]); t_size = max(tracks, key=lambda t: area[tid == t].sum()); t_conf = max(tracks, key=lambda t: c["conf"][tid == t].mean())
        t_rand = [tracks[k] for k in rng.permutation(G)[:N_RAND]]
        c_attr = int(np.argmax(sgn * d_crop)); c_rand = [int(k) for k in rng.permutation(M)[:N_RAND]]
        # items: (method, item id, set of crop indices that disappear, {frame position: [regions]}, feature-level change)
        def regions_of(js):
            r = {}
            for j in js: r.setdefault(int(cf[j]), []).append(pad_region(c["cbox"][j], H, W))
            return r
        def random_regions(js):
            r = {}
            for j in js:
                f = int(cf[j]); x1, y1, x2, y2 = pad_region(c["cbox"][j], H, W); w, h = x2 - x1, y2 - y1; others = c["cbox"][cf == f]; best = None
                for _ in range(40):
                    nx = rng.randint(0, max(1, W - w)); ny = rng.randint(0, max(1, H - h)); cand = [nx, ny, nx + w, ny + h]
                    if all(iou(cand, o) == 0 for o in others): best = cand; break
                if best is None: best = cand
                r.setdefault(f, []).append(tuple(int(v) for v in best))
            return r
        js_t = lambda t: np.where(tid == t)[0].tolist()
        items = [("track attribution", t_attr, js_t(t_attr), regions_of(js_t(t_attr)), sgn * d_track[t_attr], True),
                 ("track box size", t_size, js_t(t_size), regions_of(js_t(t_size)), sgn * d_track[t_size], True),
                 ("track detector confidence", t_conf, js_t(t_conf), regions_of(js_t(t_conf)), sgn * d_track[t_conf], True)]
        items += [(f"track random", t, js_t(t), regions_of(js_t(t)), sgn * d_track[t], True) for t in t_rand]
        items += [("region control", t_attr, [], random_regions(js_t(t_attr)), np.nan, True)]
        items += [("crop attribution", c_attr, [c_attr], regions_of([c_attr]), sgn * d_crop[c_attr], True)]
        items += [("crop random", j, [j], regions_of([j]), sgn * d_crop[j], True) for j in c_rand]
        # build every image that has to be encoded for this clip (frames with masks + the remaining crops of those frames), once
        jobs, imgs = [], []
        for (meth, iid, gone, regs, fd, with_fills) in items:
            for fill in FILLS:
                masked = {f: apply_mask(F[f], r, fill) for f, r in regs.items()}
                fi = {}; ci = {}
                for f, im in masked.items(): fi[f] = len(imgs); imgs.append(im)
                for j in range(M):
                    if j in gone or int(cf[j]) not in masked: continue
                    cr = crop_rgb(masked[int(cf[j])], c["cbox"][j])
                    if cr is not None: ci[j] = len(imgs); imgs.append(cr)
                jobs.append((meth, iid, fill, gone, fd, fi, ci, regs))
        # NOOP: the frames and crops of the attribution-top track are re-encoded without any mask
        regs0 = regions_of(js_t(t_attr)); fi = {}; ci = {}
        for f in regs0: fi[f] = len(imgs); imgs.append(F[f])
        for j in range(M):
            if int(cf[j]) in regs0:
                cr = crop_rgb(F[int(cf[j])], c["cbox"][j])
                if cr is not None: ci[j] = len(imgs); imgs.append(cr)
        jobs.append(("no-mask re-encoding", t_attr, "none", [], np.nan, fi, ci, regs0))
        E = embed(imgs)
        if i < 5:                                                    # check: re-encoding the unmasked frames reproduces the stored scene embeddings
            chk.append(np.mean([np.linalg.norm(E[v] - S[f]) / np.linalg.norm(S[f]) for f, v in fi.items()]))
        for (meth, iid, fill, gone, fd, fi, ci, regs) in jobs:
            S2 = S.copy(); C2 = CE.copy()
            for f, v in fi.items(): S2[f] = E[v]
            for j, v in ci.items(): C2[j] = E[v]
            keep = np.ones(M, bool); keep[list(gone)] = False
            s1 = score(m, featurize(S2, C2, cf, crop_keep=keep))
            before = set(cf.tolist()); after = set(cf[keep].tolist())
            marea = sum((r[2] - r[0]) * (r[3] - r[1]) for rs_ in regs.values() for r in rs_) / (H * W * max(1, len(regs)))      # mean masked share of a masked frame
            rows.append(dict(dataset=tag, clip=name, idx=i, s0=s0, sgn=sgn, n_crops=M, n_tracks=G, method=meth, fill=fill, item=int(iid), n_boxes=sum(len(v) for v in regs.values()), frames_masked=len(regs),
                             area_frac=marea, frames_lost=len(before - after), s1=s1, drop=sgn * (s0 - s1), flip=int(np.sign(s1) != np.sign(s0)), feat_drop=fd))
        if (i + 1) % 10 == 0:
            print(f"  {tag}: {i + 1}/{n} clips | {time.time() - t0:.0f}s"); pd.DataFrame(rows).to_csv(path, index=False)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Saved {path}: {len(rows)} rows from {len(set(r['clip'] for r in rows))} clips, {time.time() - t0:.0f}s")
    if chk: print(f"  CHECK: re-encoding unmasked frames reproduces the stored scene embeddings to a mean relative difference of {np.mean(chk):.4f} (should be about 0; fp16 noise < 0.01)")


if __name__ == "__main__":
    embed = build_clip()
    for tag in TAGS: run_tag(tag, embed)
