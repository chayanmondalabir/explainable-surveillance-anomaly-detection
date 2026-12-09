# STEP 8: TIMED STREAMING RUN.  GPU, about 30-60 minutes.
# The ShanghaiTech clips are played as ONE continuous live stream, frame by frame, at a fixed frame rate (real time, with sleeps).
# One worker does everything in order: decode every frame, detect + track every stride-th frame, keep the 16 evenly spaced processed frames and their crops,
# and when the last frame of a clip has arrived: embed (clip stage), classify, and generate the explanation (score split, importance of every crop, track and frame, text).
# A clip is the window of the evaluated models: a complete window of 16 evenly spaced samples spans the whole clip, so a decision is possible only after the last frame of the clip has arrived.
# Reported separately:
#   (a) PACED run (real time): per-frame lag, delay from the last frame of a clip to the decision and to the explanation, time to first alert from the start of a clip, backlog.
#   (b) UNPACED run (frames available at once): wall time per stage, real-time factor with decoding, scheduling and explanation included.
#   (c) the cached estimate of Section 5.7 is NOT computed here; Table 9 stays labelled as 'cached detections' and is compared in the printout.
# Inputs: ShanghaiTech dataset + Step 4b output (shanghaitech_models.npz).  First cell:  !pip install -q ultralytics deep-sort-realtime transformers
# Environment variables: CONFIGS="iou:2,deepsort:1" (tracker:stride), N_CLIPS=40, FPS=30, PACED=1, UNPACED=1, OUT_DIR
import os, sys, time, glob, json, queue, threading, platform
import numpy as np, cv2

DATA_ROOT = os.environ.get("DATA_ROOT", "./data"); RUN_ROOT = os.environ.get("RUN_ROOT", "./runs")
SH_ANNOT = f"{DATA_ROOT}/ShanghaiTech/SHANGHAI/SHANGHAI_Test/SHANGHAI_test.txt"; SH_BASE = f"{DATA_ROOT}/ShanghaiTech/SHANGHAI/SHANGHAI_Test"
MODELS_NPZ = f"{RUN_ROOT}/step4b/shanghaitech_models.npz"; OUT_DIR = os.environ.get("OUT_DIR", f"{RUN_ROOT}/step8"); YOLO_WEIGHTS = "yolo11n.pt"
CONFIGS = [(c.split(":")[0], int(c.split(":")[1])) for c in os.environ.get("CONFIGS", "iou:2,deepsort:1").split(",")]
N_CLIPS = int(os.environ.get("N_CLIPS", 40)); FPS = float(os.environ.get("FPS", 30)); DO_PACED = os.environ.get("PACED", "1") == "1"; DO_UNPACED = os.environ.get("UNPACED", "1") == "1"
CLASSES = [0, 2, 24, 26, 28]; K = 16; MAX_CROPS = 4; IOU_T = 0.5; PAD = 0.10; D = 768; WARM = 5
IMG_EXTS = [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"]; COCO = {0: "person", 2: "car", 24: "backpack", 26: "handbag", 28: "suitcase"}


# ---------------- helpers (same as Steps 4a, 4b, 5b) ----------------
def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1); ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0
def crop_rgb(fr, b):
    h, w = fr.shape[:2]; bw, bh = b[2] - b[0], b[3] - b[1]
    x1, y1, x2, y2 = int(max(0, b[0] - PAD * bw)), int(max(0, b[1] - PAD * bh)), int(min(w, b[2] + PAD * bw)), int(min(h, b[3] + PAD * bh))
    return None if (x2 - x1 < 8 or y2 - y1 < 8) else fr[y1:y2, x1:x2]
def pick_indices(n): return np.unique(np.linspace(0, n - 1, num=min(K, n)).astype(int))
def mean_std(m): return np.concatenate([m.mean(0), m.std(0)]) if len(m) > 1 else np.concatenate([m.mean(0), np.zeros(m.shape[1])])
def featurize(scene, cemb, cfpos, crop_keep=None, frame_keep=None):
    fk = np.ones(len(scene), bool) if frame_keep is None else frame_keep
    sf = mean_std(scene[fk]); ck = fk[cfpos] if len(cfpos) else np.zeros(0, bool)
    if crop_keep is not None: ck = ck & crop_keep
    if ck.sum() == 0: cf = np.zeros(2 * scene.shape[1])
    else:
        ce, fp = cemb[ck], cfpos[ck]; cf = mean_std(np.stack([ce[fp == f].mean(0) for f in np.unique(fp)]))
    return np.concatenate([sf, cf])
def score(m, x): return float(((x - m["mu"]) / m["sd"]) @ m["w"] + m["b"])
def score_parts(m, x):
    z = (x - m["mu"]) / m["sd"] * m["w"]; return float(z[:2 * D].sum()), float(z[2 * D:].sum()), float(m["b"])
def sh_frame_files(folder):
    for ext in IMG_EXTS:
        fs = sorted(glob.glob(os.path.join(folder, f"*{ext}")))
        if fs: return fs
    return []

class IoUTracker:
    def __init__(self, max_age=30, n_init=3, iou_t=0.3): self.max_age, self.n_init, self.iou_t = max_age, n_init, iou_t; self.reset()
    def reset(self): self.tr = []
    def update(self, dets, frame=None):
        boxes = [d[0] for d in dets]; pairs = []
        for ti, t in enumerate(self.tr):
            for di, b in enumerate(boxes):
                v = iou(t["box"], b)
                if v >= self.iou_t: pairs.append((v, ti, di))
        pairs.sort(reverse=True); used_t, used_d = set(), set()
        for v, ti, di in pairs:
            if ti in used_t or di in used_d: continue
            used_t.add(ti); used_d.add(di); t = self.tr[ti]; t["box"] = boxes[di]; t["hits"] += 1; t["tsu"] = 0
        for ti, t in enumerate(self.tr):
            if ti not in used_t: t["tsu"] += 1
        for di, b in enumerate(boxes):
            if di not in used_d: self.tr.append(dict(box=b, hits=1, tsu=0))
        self.tr = [t for t in self.tr if t["tsu"] <= self.max_age]
        return [(list(t["box"]), -1) for t in self.tr if t["hits"] >= self.n_init and t["tsu"] == 0]     # (box, track id); the IoU tracker has no identity

def make_tracker(kind):
    if kind == "iou": t = IoUTracker(); return t.update, t.reset
    from deep_sort_realtime.deepsort_tracker import DeepSort
    ds = DeepSort(max_age=30)
    def update(dets, frame_bgr):
        raw = [([d[0][0], d[0][1], d[0][2] - d[0][0], d[0][3] - d[0][1]], d[1], d[2]) for d in dets]; out = []
        for t in ds.update_tracks(raw, frame=frame_bgr):
            if t.is_confirmed():                                                           # same rule as Step 4a (every confirmed track)
                l, tp, w, h = t.to_ltwh(); out.append(([l, tp, l + w, tp + h], int(t.track_id) if str(t.track_id).isdigit() else abs(hash(str(t.track_id))) % 10 ** 6))
        return out
    def reset():
        try: ds.delete_all_tracks()
        except Exception: ds.tracker.tracks = []; ds.tracker._next_id = 1
    return update, reset

def select_crops(dets, tracks):
    keep = []
    for (bb, conf, cls) in dets:
        best, bid = 0.0, None
        for (tb, tid) in tracks:
            v = iou(bb, tb)
            if v >= IOU_T and v > best: best, bid = v, tid
        if bid is not None: keep.append((bb, conf, cls, bid))
    keep.sort(key=lambda t: (t[0][2] - t[0][0]) * (t[0][3] - t[0][1]), reverse=True)
    return keep[:MAX_CROPS]


# ---------------- explanation (Section 3.6: score split, exact score change on removal of every crop, track and frame, fixed text template) ----------------
def explain(sc, ce, fp, tid, cframe, ccls, sfi, m):
    M, F = len(ce), len(sc); x = featurize(sc, ce, fp); s = score(m, x); sp, cp, b = score_parts(m, x)
    d_crop = np.zeros(M)
    for j in range(M):
        keep = np.ones(M, bool); keep[j] = False; d_crop[j] = s - score(m, featurize(sc, ce, fp, crop_keep=keep))
    d_track = {}
    for t in np.unique(tid):
        if t >= 0: d_track[int(t)] = s - score(m, featurize(sc, ce, fp, crop_keep=(tid != t)))
    d_frame = np.zeros(F)
    if F >= 2:
        for f in range(F):
            fk = np.ones(F, bool); fk[f] = False; d_frame[f] = s - score(m, featurize(sc, ce, fp, frame_keep=fk))
    verdict = "ANOMALY" if s > 0 else "normal"; sgn = 1.0 if s > 0 else -1.0
    txt = f"{verdict} (score {s:+.2f}): scene part {sp:+.2f}, object part {cp:+.2f}, bias {b:+.2f}."
    if M:
        j = int(np.argmax(sgn * d_crop)); name = COCO.get(int(ccls[j]), "object")
        if d_track:
            t = max(d_track, key=lambda k: sgn * d_track[k]); fr = cframe[tid == t]
            txt += f" Key object: {name}, track {t}, frames {int(fr.min())}-{int(fr.max())}, score change on removal {d_track[t]:+.2f}."
        else: txt += f" Key object: {name} in frame {int(cframe[j])}, score change on removal {d_crop[j]:+.2f}."
    if F >= 2: txt += " Key frames: " + ", ".join(str(int(sfi[i])) for i in np.argsort(-sgn * d_frame)[:2]) + "."
    return txt


# ---------------- models ----------------
def get_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"
def sync(dev):
    import torch
    if dev == "cuda": torch.cuda.synchronize()
def load_detector(dev):
    from ultralytics import YOLO
    model = YOLO(YOLO_WEIGHTS); yd = 0 if dev == "cuda" else dev
    def detect(fr):
        r = model.predict(fr, classes=CLASSES, verbose=False, device=yd)[0]; out = []
        if r.boxes is not None and len(r.boxes):
            xy, cf, cl = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy(); out = [(xy[i].tolist(), float(cf[i]), int(cl[i])) for i in range(len(xy))]
        return out
    return detect
def load_embedder(dev):
    import torch
    from transformers import CLIPVisionModel
    model = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch16").to(dev).eval()
    mean = np.array([0.4815, 0.4578, 0.4082], np.float32)[None, None, None, :]; std = np.array([0.2686, 0.2613, 0.2758], np.float32)[None, None, None, :]
    def embed(imgs):
        out = []
        for i in range(0, len(imgs), 64):
            a = np.stack([cv2.resize(x, (224, 224), interpolation=cv2.INTER_AREA) for x in imgs[i:i + 64]]).astype(np.float32) / 255.0
            x = torch.from_numpy(((a - mean) / std).transpose(0, 3, 1, 2).copy()).to(dev)
            with torch.no_grad(), torch.autocast(device_type=dev, dtype=torch.float16, enabled=(dev == "cuda")): out.append(model(pixel_values=x).pooler_output.float().cpu().numpy())
        return np.concatenate(out, 0)
    return embed


# ---------------- the stream ----------------
def load_clips():
    items = []
    for line in open(SH_ANNOT):
        p = line.strip().split()
        if len(p) != 5: continue
        files = sh_frame_files(os.path.join(SH_BASE, p[0].split("/", 1)[1]))
        if files: items.append(dict(name=os.path.basename(p[0]), files=files, y=int(int(p[2]) == 1)))
    return items

def pick_stream(items, n, seed=0):
    rng = np.random.RandomState(seed); ab = [i for i, it in enumerate(items) if it["y"] == 1]; no = [i for i, it in enumerate(items) if it["y"] == 0]
    na = min(len(ab), max(1, round(n * 0.4))); sel = list(rng.choice(ab, na, replace=False)) + list(rng.choice(no, min(len(no), n - na), replace=False)); rng.shuffle(sel)
    return [items[i] for i in sel]

def run_stream(cfg, clips, detect, embed, sync_fn, models, fold_of, paced):
    kind, stride = cfg; upd, rst = make_tracker(kind); rst()
    flat = [(ci, j, p) for ci, it in enumerate(clips) for j, p in enumerate(it["files"])]; nfr = len(flat)
    q = queue.Queue(); t0 = time.perf_counter() + 1.0; arr = [t0 + k / FPS for k in range(nfr)]
    def producer():
        for k, (ci, j, p) in enumerate(flat):
            if paced:
                dt = arr[k] - time.perf_counter()
                if dt > 0: time.sleep(dt)
            q.put(k)
    th = threading.Thread(target=producer, daemon=True); th.start()
    T = dict(decode=0.0, detect=0.0, track=0.0, embed=0.0, classify=0.0, explain=0.0); lag = []; backlog = []; res = []; st = None
    if not paced: t0 = time.perf_counter()
    for _ in range(nfr):
        k = q.get(); backlog.append(q.qsize()); ci, j, path = flat[k]; it = clips[ci]; n = len(it["files"])
        if j == 0:
            rst(); proc = list(range(0, n, stride)); sel = set(proc[i] for i in pick_indices(len(proc)).tolist())
            st = dict(frames=[], fidx=[], crops=[], cfpos=[], cmeta=[])
        ta = time.perf_counter(); fr = cv2.imread(path); T["decode"] += time.perf_counter() - ta
        if j % stride == 0:
            tb = time.perf_counter(); sync_fn(); dets = detect(fr); sync_fn(); tc = time.perf_counter(); T["detect"] += tc - tb
            trk = upd(dets, fr); td = time.perf_counter(); T["track"] += td - tc
            if j in sel:
                rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB); pos = len(st["frames"]); st["frames"].append(rgb); st["fidx"].append(j)
                for (bb, conf, cls, tid) in select_crops(dets, trk):
                    c = crop_rgb(rgb, bb)
                    if c is not None: st["crops"].append(c); st["cfpos"].append(pos); st["cmeta"].append((j, cls, tid))
        t_done = time.perf_counter(); lag.append(t_done - arr[k]) if paced else None
        if j == n - 1:                                                       # window complete: last frame of the clip handled
            ts = time.perf_counter(); sync_fn()
            se = embed(st["frames"]); ce = embed(st["crops"]) if st["crops"] else np.zeros((0, se.shape[1]), np.float32); sync_fn(); te = time.perf_counter(); T["embed"] += te - ts
            fp = np.array(st["cfpos"], int); m = models[fold_of[it["name"]]]; x = featurize(se, ce, fp); s = score(m, x); tcl = time.perf_counter(); T["classify"] += tcl - te
            tid = np.array([c[2] for c in st["cmeta"]], int); cframe = np.array([c[0] for c in st["cmeta"]], int); ccls = np.array([c[1] for c in st["cmeta"]], int)
            txt = explain(se, ce, fp, tid, cframe, ccls, np.array(st["fidx"]), m) if s > 0 else ""; tex = time.perf_counter(); T["explain"] += tex - tcl
            res.append(dict(name=it["name"], y=it["y"], n=n, score=s, alert=bool(s > 0), clip_stage_ms=(tcl - ts) * 1000, explain_ms=(tex - tcl) * 1000,
                            delay_decision_s=(tcl - arr[k]) if paced else None, delay_explanation_s=(tex - arr[k]) if paced else None, n_crops=len(st["crops"]), text=txt))
    wall = time.perf_counter() - t0
    return dict(cfg=f"{kind} s{stride}", paced=paced, frames=nfr, clips=len(clips), stream_s=nfr / FPS, wall_s=wall, rtf=wall / (nfr / FPS), stage_s=T, lag=lag, backlog=backlog, clips_res=res)

def summarise(R):
    nfr = R["frames"]; T = R["stage_s"]; print("\n" + "-" * 100)
    print(f"{R['cfg']} | {'PACED (real time, ' + str(FPS) + ' fps)' if R['paced'] else 'UNPACED (all frames available at once)'} | {R['clips']} clips, {nfr} frames, stream length {R['stream_s']:.0f} s, wall time {R['wall_s']:.0f} s")
    print(f"  per source frame (ms): decode {1000 * T['decode'] / nfr:.2f} | detect {1000 * T['detect'] / nfr:.2f} | track {1000 * T['track'] / nfr:.2f} | clip stage {1000 * T['embed'] / nfr:.2f} | classify {1000 * T['classify'] / nfr:.3f} | explanation {1000 * T['explain'] / nfr:.2f}   "
          f"(total {1000 * sum(T.values()) / nfr:.2f})")
    print(f"  real-time factor (wall time / stream length, decoding + scheduling + clip stage + explanation included): {R['rtf']:.3f}" + ("   [paced: about 1 by construction, see lag and backlog]" if R["paced"] else ""))
    c = R["clips_res"]; al = [r for r in c if r["alert"]]
    print(f"  clip stage per clip (ms): median {np.median([r['clip_stage_ms'] for r in c]):.0f}, p95 {np.percentile([r['clip_stage_ms'] for r in c], 95):.0f} | explanation per alert (ms): median {np.median([r['explain_ms'] for r in al]) if al else float('nan'):.0f}, max {max([r['explain_ms'] for r in al]) if al else float('nan'):.0f}")
    print(f"  alerts {len(al)} of {len(c)} clips; true alerts {sum(r['y'] for r in al)}, false alerts {sum(1 - r['y'] for r in al)}; anomalous clips {sum(r['y'] for r in c)}")
    if R["paced"]:
        lg = np.array(R["lag"]) * 1000; bl = np.array(R["backlog"]); dd = np.array([r["delay_decision_s"] for r in c]); de = np.array([r["delay_explanation_s"] for r in c])
        print(f"  per-frame lag (arrival to handled, ms): median {np.median(lg):.1f}, p95 {np.percentile(lg, 95):.1f}, max {lg.max():.0f}; backlog in frames: median {np.median(bl):.0f}, max {bl.max()}")
        print(f"  DELAY after the last frame of a clip (steady state, all clips): decision median {np.median(dd):.2f} s, p95 {np.percentile(dd, 95):.2f} s, max {dd.max():.2f} s | explanation median {np.median(de):.2f} s, p95 {np.percentile(de, 95):.2f} s")
        first = [(r["n"] - 1) / FPS + r["delay_decision_s"] for r in c if r["alert"] and r["y"] == 1]; first_e = [(r["n"] - 1) / FPS + r["delay_explanation_s"] for r in c if r["alert"] and r["y"] == 1]
        dur = np.array([r["n"] / FPS for r in c])
        print(f"  clip (= complete window) duration: median {np.median(dur):.1f} s, range {dur.min():.1f}-{dur.max():.1f} s")
        if first: print(f"  TIME TO FIRST ALERT, measured from the first frame of an anomalous clip: median {np.median(first):.1f} s (range {min(first):.1f}-{max(first):.1f}); with explanation: median {np.median(first_e):.1f} s ({len(first)} alerted anomalous clips)")
    print("-" * 100)

def main(detect, embed, sync_fn, dev):
    os.makedirs(OUT_DIR, exist_ok=True)
    M = np.load(MODELS_NPZ, allow_pickle=True); models = [dict(mu=M["mu"][k], sd=M["sd"][k], w=M["w"][k], b=float(M["b"][k])) for k in range(len(M["b"]))]
    fold = {str(n): int(f) for n, f in zip(M["names"], M["fold_of"])}
    clips = pick_stream([it for it in load_clips() if it["name"] in fold], N_CLIPS); print(f"stream: {len(clips)} clips ({sum(it['y'] for it in clips)} anomalous), {sum(len(it['files']) for it in clips)} frames at {FPS} fps")
    wf = cv2.imread(clips[0]["files"][0]); rgb = cv2.cvtColor(wf, cv2.COLOR_BGR2RGB)
    for _ in range(WARM): detect(wf)
    for kind, _s in CONFIGS:
        u, r = make_tracker(kind)
        for _ in range(WARM): u(detect(wf), wf)
        r()
    dummy = [rgb] * 16
    for _ in range(3): embed(dummy); embed([rgb] * 40)
    sync_fn(); out = []
    for cfg in CONFIGS:
        for paced in ([True] if DO_PACED else []) + ([False] if DO_UNPACED else []):
            R = run_stream(cfg, clips, detect, embed, sync_fn, models, fold, paced); summarise(R); out.append(R)
    print("\nEXAMPLE EXPLANATION TEXT:", next((r["text"] for R in out for r in R["clips_res"] if r["alert"]), "(none)"))
    print(f"\ndevice {dev}, python {platform.python_version()}")
    json.dump(out, open(os.path.join(OUT_DIR, "step8_streaming.json"), "w"), indent=1, default=float)
    print("saved", OUT_DIR)

if __name__ == "__main__":
    dev = get_device(); print("device:", dev); main(load_detector(dev), load_embedder(dev), lambda: sync(dev), dev)
