# STEP 5a: MEASURED speed of the full pipeline  (YOLO11n -> DeepSORT -> CLIP/MobileNetV2 clip classifier).
# Runs on Kaggle (GPU) AND on a MacBook Air M4 (uses MPS if available, else CPU). Run it on both and keep both JSON files.
# It times real videos, frame by frame, with warm-up and device synchronisation, and reports median / p95, not only means.
#
# Kaggle:  first cell  !pip install -q ultralytics deep-sort-realtime transformers   (GPU + internet on), then run this file.
# Mac:     pip install ultralytics deep-sort-realtime transformers opencv-python psutil   (inside a venv), then  python step5a_benchmark.py
# Put 5+ video files (e.g. UCF-Crime .mp4 clips; mix of Normal and crime classes) in VIDEO_DIR.
import os, sys, time, glob, json, platform, resource
import numpy as np
import cv2

# ---------------- PATHS (each can be overridden with an environment variable of the same name) ----------------
VIDEO_DIR = os.environ.get("VIDEO_DIR", "./data/UCF-Crime/UCF-Crime/Normal")   # on the Mac: e.g. "/Users/you/bench_videos"
YOLO_WEIGHTS = "yolo11n.pt"          # same weights as Stage 1 / Step 2a (downloaded automatically by ultralytics if absent)
N_VIDEOS = 8
MAX_FRAMES = 300                     # frames processed per video (one "clip window")
OUT_JSON = "benchmark_result.json"   # on Kaggle use "/kaggle/working/benchmark_kaggle.json"
BACKBONES = ["clip", "mobilenetv2"]
# --------------------------------------
CLASSES = [0, 2, 24, 26, 28]; K = 16; MAX_CROPS = 4; IOU_T = 0.5; PAD = 0.10; WARM = 5


# ---------------- small helpers (tested without a GPU) ----------------
def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1); ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0

def select_crops(dets, track_boxes):
    keep = [d[0] for d in dets if any(iou(d[0], tb) >= IOU_T for tb in track_boxes)]
    keep.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    return keep[:MAX_CROPS]

def crop_rgb(fr, b):
    h, w = fr.shape[:2]; bw, bh = b[2] - b[0], b[3] - b[1]
    x1, y1, x2, y2 = int(max(0, b[0] - PAD * bw)), int(max(0, b[1] - PAD * bh)), int(min(w, b[2] + PAD * bw)), int(min(h, b[3] + PAD * bh))
    return None if (x2 - x1 < 8 or y2 - y1 < 8) else fr[y1:y2, x1:x2]

def mean_std(m): return np.concatenate([m.mean(0), m.std(0)]) if len(m) > 1 else np.concatenate([m.mean(0), np.zeros(m.shape[1])])

def stats(a):
    a = np.asarray(a, float)
    return dict(median=float(np.median(a)), p95=float(np.percentile(a, 95)), mean=float(a.mean()), n=int(len(a))) if len(a) else dict(median=0, p95=0, mean=0, n=0)


# ---------------- model loading (needs torch etc.) ----------------
def get_device():
    import torch
    if torch.cuda.is_available(): return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available(): return "mps"
    return "cpu"

def sync(dev):
    import torch
    if dev == "cuda": torch.cuda.synchronize()
    elif dev == "mps": torch.mps.synchronize()

def load_detector(dev):
    from ultralytics import YOLO
    model = YOLO(YOLO_WEIGHTS); yd = 0 if dev == "cuda" else dev
    def detect(frame_bgr):
        r = model.predict(frame_bgr, classes=CLASSES, verbose=False, device=yd)[0]; dets = []
        if r.boxes is not None and len(r.boxes):
            xy, cf, cl = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()
            dets = [(xy[i].tolist(), float(cf[i]), int(cl[i])) for i in range(len(xy))]
        return dets, dict(r.speed)
    return detect

def load_tracker():
    from deep_sort_realtime.deepsort_tracker import DeepSort
    ds = DeepSort(max_age=30)
    def update(dets, frame_bgr):
        raw = [([d[0][0], d[0][1], d[0][2] - d[0][0], d[0][3] - d[0][1]], d[1], d[2]) for d in dets]
        out = []
        for t in ds.update_tracks(raw, frame=frame_bgr):
            if t.is_confirmed() and t.time_since_update == 0:
                l, tp, w, h = t.to_ltwh(); out.append([l, tp, l + w, tp + h])
        return out
    return update

def load_embedder(name, dev):
    import torch
    from transformers import CLIPVisionModel, MobileNetV2Model
    if name == "clip":
        model = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch16"); mean, std = [0.4815, 0.4578, 0.4082], [0.2686, 0.2613, 0.2758]
    else:
        model = MobileNetV2Model.from_pretrained("google/mobilenet_v2_1.0_224"); mean, std = [0.5] * 3, [0.5] * 3
    model = model.to(dev).eval(); mean = np.array(mean, np.float32)[None, None, None, :]; std = np.array(std, np.float32)[None, None, None, :]
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    def embed(imgs):
        out = []
        for i in range(0, len(imgs), 64):
            a = np.stack([cv2.resize(x, (224, 224), interpolation=cv2.INTER_AREA) for x in imgs[i:i + 64]]).astype(np.float32) / 255.0
            x = torch.from_numpy(((a - mean) / std).transpose(0, 3, 1, 2).copy()).to(dev)
            with torch.no_grad(), torch.autocast(device_type=dev, dtype=torch.float16, enabled=(dev == "cuda")):
                o = model(pixel_values=x); out.append((o.pooler_output if name != "vit" else o.last_hidden_state[:, 0]).float().cpu().numpy())
        return np.concatenate(out, 0)
    embed.params_M = n_params
    return embed


# ---------------- the measured pipeline ----------------
def run_video(path, detect, track, embedders, dev, sync_fn):
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = min(MAX_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    want = set(np.unique(np.linspace(0, n - 1, num=min(K, n)).astype(int)).tolist())
    rec = {k: [] for k in ["decode", "detect_total", "yolo_pre", "yolo_inf", "yolo_post", "track", "ndet"]}; kept = {}
    for k in range(n):
        t0 = time.perf_counter(); ok, fr = cap.read(); rec["decode"].append((time.perf_counter() - t0) * 1000)
        if not ok: n = k; break
        sync_fn(); t0 = time.perf_counter(); dets, sp = detect(fr); sync_fn(); rec["detect_total"].append((time.perf_counter() - t0) * 1000)
        rec["yolo_pre"].append(sp.get("preprocess", 0)); rec["yolo_inf"].append(sp.get("inference", 0)); rec["yolo_post"].append(sp.get("postprocess", 0)); rec["ndet"].append(len(dets))
        t0 = time.perf_counter(); tb = track(dets, fr); rec["track"].append((time.perf_counter() - t0) * 1000)
        if k in want: kept[k] = (cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), select_crops(dets, tb))
    cap.release()
    frames = [v[0] for v in kept.values()]; crops = []
    for fr, boxes in kept.values():
        for b in boxes:
            c = crop_rgb(fr, b)
            if c is not None: crops.append(c)
    clip = {}
    for name, emb in embedders.items():
        sync_fn(); t0 = time.perf_counter(); s = emb(frames); sync_fn(); t_scene = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter(); c = emb(crops) if crops else np.zeros((0, s.shape[1])); sync_fn(); t_crop = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter(); x = np.concatenate([mean_std(s), mean_std(c) if len(c) else np.zeros(2 * s.shape[1])]); score = float(x @ np.random.randn(len(x))); t_cls = (time.perf_counter() - t0) * 1000
        clip[name] = dict(scene_ms=t_scene, crops_ms=t_crop, classify_ms=t_cls, total_ms=t_scene + t_crop + t_cls, n_crops=len(crops), n_frames=len(frames))
    per_frame_ms = float(np.sum(rec["decode"]) + np.sum(rec["detect_total"]) + np.sum(rec["track"]))
    for name in clip:
        total = per_frame_ms + clip[name]["total_ms"]; clip[name]["real_time_factor"] = total / 1000.0 / (n / fps)   # <1 = faster than real time
    return dict(video=os.path.basename(path), frames=n, fps=fps, per_frame_ms_total=per_frame_ms, rec=rec, clip=clip)


def summarize(results, machine):
    agg = {k: [] for k in results[0]["rec"]}
    for r in results:
        for k in agg: agg[k] += r["rec"][k]
    out = dict(machine=machine, n_videos=len(results), frames_total=int(sum(r["frames"] for r in results)))
    out["per_frame_ms"] = {k: stats(v) for k, v in agg.items() if k != "ndet"}
    det_track = np.array(agg["detect_total"]) + np.array(agg["track"]); out["per_frame_ms"]["detect+track"] = stats(det_track)
    out["per_frame_ms"]["decode+detect+track"] = stats(det_track + np.array(agg["decode"]))
    out["detections_per_frame"] = stats(agg["ndet"])
    out["fps_detect_track_median"] = 1000.0 / out["per_frame_ms"]["detect+track"]["median"]
    out["clip_stage"] = {}
    for name in results[0]["clip"]:
        out["clip_stage"][name] = {k: stats([r["clip"][name][k] for r in results]) for k in ["scene_ms", "crops_ms", "classify_ms", "total_ms", "n_crops", "real_time_factor"]}
    return out


def print_report(o):
    m = o["machine"]; print("\n" + "=" * 78); print(f"MACHINE: {m['platform']} | device={m['device']} ({m.get('gpu', '')}) | torch {m.get('torch')} | precision for embedders: {m['precision']}")
    print(f"{o['n_videos']} videos, {o['frames_total']} frames; detections per frame median {o['detections_per_frame']['median']:.0f}")
    print("\nPER FRAME (ms; median / p95):")
    for k in ["decode", "yolo_pre", "yolo_inf", "yolo_post", "detect_total", "track", "detect+track", "decode+detect+track"]:
        s = o["per_frame_ms"][k]; print(f"  {k:<22} {s['median']:8.2f} / {s['p95']:8.2f}")
    print(f"  => detection + tracking runs at about {o['fps_detect_track_median']:.1f} frames/s (median frame)")
    print("\nPER CLIP (16 sampled frames + tracked-object crops; ms median / p95):")
    for name, d in o["clip_stage"].items():
        print(f"  [{name}] scene {d['scene_ms']['median']:.1f} / {d['scene_ms']['p95']:.1f} | crops {d['crops_ms']['median']:.1f} / {d['crops_ms']['p95']:.1f} (median {d['n_crops']['median']:.0f} crops) | classify {d['classify_ms']['median']:.2f} | total {d['total_ms']['median']:.1f}")
        print(f"      real-time factor over the {MAX_FRAMES}-frame window (all stages, one stream, sequential): median {d['real_time_factor']['median']:.2f}, p95 {d['real_time_factor']['p95']:.2f}   (<1.0 = faster than real time)")
    print(f"\nPeak memory: {m.get('peak_gpu_mb', 'n/a')} MB GPU | {m['peak_rss_mb']:.0f} MB process RSS")
    print("NOT included: object-removal explanation (measured earlier: 30-40 ms per clip on a Kaggle CPU) and Grad-CAM (not measured for speed).")
    print("=" * 78)


def machine_info(dev, embedders):
    import torch
    m = dict(platform=platform.platform(), processor=platform.processor() or platform.machine(), python=platform.python_version(), torch=torch.__version__, device=dev,
             precision="fp16 autocast" if dev == "cuda" else "fp32")
    if dev == "cuda": m["gpu"] = torch.cuda.get_device_name(0)
    try:
        import ultralytics; m["ultralytics"] = ultralytics.__version__
    except Exception: pass
    m["params_M"] = {k: round(v.params_M, 1) for k, v in embedders.items()}
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss; m["peak_rss_mb"] = ru / (1e6 if sys.platform == "darwin" else 1e3)
    if dev == "cuda": m["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 1e6)
    return m


if __name__ == "__main__":
    vids = sorted(glob.glob(os.path.join(VIDEO_DIR, "*.mp4")) + glob.glob(os.path.join(VIDEO_DIR, "*.mov")) + glob.glob(os.path.join(VIDEO_DIR, "*.MOV")) + glob.glob(os.path.join(VIDEO_DIR, "*.avi")))
    assert vids, f"no videos in {VIDEO_DIR}"
    vids = [vids[i] for i in np.linspace(0, len(vids) - 1, min(N_VIDEOS, len(vids))).astype(int)]
    dev = get_device(); print("device:", dev)
    detect = load_detector(dev); track = load_tracker(); embedders = {b: load_embedder(b, dev) for b in BACKBONES}
    sync_fn = lambda: sync(dev)
    # warm-up (first calls are slow: kernel compilation, caches)
    wf = cv2.VideoCapture(vids[0]).read()[1]
    for _ in range(WARM): detect(wf)
    dummy = [np.random.randint(0, 255, (240, 320, 3), np.uint8) for _ in range(16)]
    for e in embedders.values():
        for _ in range(2): e(dummy); e(dummy * 3)
    sync_fn()
    results = []
    for i, v in enumerate(vids):
        track = load_tracker()            # fresh tracker per video
        results.append(run_video(v, detect, track, embedders, dev, sync_fn)); print(f"  {i + 1}/{len(vids)} {os.path.basename(v)}: {results[-1]['frames']} frames, per-frame total {results[-1]['per_frame_ms_total'] / max(1, results[-1]['frames']):.1f} ms")
    out = summarize(results, machine_info(dev, embedders)); print_report(out)
    json.dump(out, open(OUT_JSON, "w"), indent=1); print("saved", OUT_JSON)
