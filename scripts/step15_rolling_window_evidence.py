# STEP 15: ROLLING-WINDOW EVIDENCE TEST.  GPU (Kaggle T4), about 2-3 hours for all 199 test clips.
# Both configurations (DeepSORT, stride 1 = accuracy reference; IoU tracker, stride 2 = real-time configuration) process every ShanghaiTech test clip as a continuous stream
# with the SAME rolling window: 16 samples, one sample every 8 frames (a window is 128 frames, about 4 s at 30 fps), moving by 8 samples (64 frames, 50% overlap).
# Each window is scored by the fold model of the final pipeline (the scene of the clip was not seen in training). If a window raises an alert, the full explanation is computed
# (score split, exact score change on removal of every crop and track). The script then measures (a) how often an alert comes with a usable explanation,
# (b) how stable the key evidence is across adjacent windows, (c) how much the two configurations agree.  Scene-resampled 95% intervals.
# Inputs: the ShanghaiTech dataset + the output of Step 4b (shanghaitech_models.npz).  First cell:  !pip install -q ultralytics deep-sort-realtime transformers
# It saves one file per clip, so an interrupted run can be started again and continues where it stopped.
# Optional environment variables: CONFIGS="deepsort:1,iou:2"  N_CLIPS=0 (0 = all)  OUT_DIR  ANALYSIS_ONLY=1 (only re-run the analysis)
import os, sys, glob, json, pickle, platform, time
import numpy as np, cv2

CONFIGS = [(c.split(":")[0], int(c.split(":")[1])) for c in os.environ.get("CONFIGS", "deepsort:1,iou:2").split(",")]
N_CLIPS = int(os.environ.get("N_CLIPS", 0)); ANALYSIS_ONLY = os.environ.get("ANALYSIS_ONLY", "0") == "1"
FPS = 30.0; G = 8; W = 16; HOP = 8; N_BOOT = 1000; SEED = 0                         # grid step (frames), window (samples), hop (samples)
CLASSES = [0, 2, 24, 26, 28]; MAX_CROPS = 4; IOU_T = 0.5; PAD = 0.10; D = 768; MATCH_IOU = 0.5
COCO = {0: "person", 2: "car", 24: "backpack", 26: "handbag", 28: "suitcase"}; IMG_EXTS = [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"]
IN_ROOT = os.environ.get("IN_ROOT", "/kaggle/input" if os.path.exists("/kaggle/input") else ".")
OUT_DIR = os.environ.get("OUT_DIR", "/kaggle/working/step15" if os.path.exists("/kaggle") else "./step15")

def find_file(name, env):
    if os.environ.get(env): return os.environ[env]
    hits = sorted(glob.glob(os.path.join(IN_ROOT, "**", name), recursive=True))
    if not hits: sys.exit(f"Could not find {name} under {IN_ROOT}. Provide the dataset / Step 4b output, or set {env}.")
    return hits[0]

# ---------------- helpers (same as Steps 4a, 4b, 8) ----------------
def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1); ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0
def crop_rgb(fr, b):
    h, w = fr.shape[:2]; bw, bh = b[2] - b[0], b[3] - b[1]
    x1, y1, x2, y2 = int(max(0, b[0] - PAD * bw)), int(max(0, b[1] - PAD * bh)), int(min(w, b[2] + PAD * bw)), int(min(h, b[3] + PAD * bh))
    return None if (x2 - x1 < 8 or y2 - y1 < 8) else fr[y1:y2, x1:x2]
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
    z = (x - m["mu"]) / m["sd"] * m["w"]; return float(z[:2 * D].sum()), float(z[2 * D:].sum())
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
        return [(list(t["box"]), -1) for t in self.tr if t["hits"] >= self.n_init and t["tsu"] == 0]     # no identity
def make_tracker(kind):
    if kind == "iou": t = IoUTracker(); return t.update, t.reset
    from deep_sort_realtime.deepsort_tracker import DeepSort
    ds = DeepSort(max_age=30)
    def update(dets, frame_bgr):
        raw = [([d[0][0], d[0][1], d[0][2] - d[0][0], d[0][3] - d[0][1]], d[1], d[2]) for d in dets]; out = []
        for t in ds.update_tracks(raw, frame=frame_bgr):
            if t.is_confirmed():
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

def explain_numbers(sc, ce, fp, tid, m):
    """exact score change on removal of every crop and of every track (Eq. 4); the window is already an alert (score > 0)"""
    M = len(ce); x = featurize(sc, ce, fp); s = score(m, x); d_crop = np.zeros(M)
    for j in range(M):
        keep = np.ones(M, bool); keep[j] = False; d_crop[j] = s - score(m, featurize(sc, ce, fp, crop_keep=keep))
    d_track = {int(t): s - score(m, featurize(sc, ce, fp, crop_keep=(tid != t))) for t in np.unique(tid) if t >= 0}
    return d_crop, d_track

def get_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"
def load_detector(dev):
    from ultralytics import YOLO
    model = YOLO("yolo11n.pt"); yd = 0 if dev == "cuda" else dev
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

# ---------------- one clip, all configurations, one pass over the frames ----------------
def process_clip(it, detect, embed, trackers, model):
    files = it["files"]; n = len(files); gj, gframes = [], []; gc = {c: [] for c in CONFIGS}
    for c in CONFIGS: trackers[c][1]()
    for j, path in enumerate(files):
        run = [c for c in CONFIGS if j % c[1] == 0]
        if not run: continue
        fr = cv2.imread(path); dets = detect(fr); isg = (j % G == 0); rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB) if isg else None
        for c in run:
            trk = trackers[c][0](dets, fr)
            if isg:
                lst = []
                for (bb, conf, cls, tid) in select_crops(dets, trk):
                    cr = crop_rgb(rgb, bb)
                    if cr is not None: lst.append((cr, bb, cls, tid))
                gc[c].append(lst)
        if isg: gj.append(j); gframes.append(rgb)
    nG = len(gj); se = embed(gframes); starts = [0] if nG <= W else list(range(0, nG - W + 1, HOP)); out = []
    for c in CONFIGS:
        flat = [(gp, e) for gp, lst in enumerate(gc[c]) for e in lst]
        ce_all = embed([e[1][0] for e in flat]) if flat else np.zeros((0, se.shape[1]), np.float32)
        gpos = np.array([e[0] for e in flat], int); boxes = [e[1][1] for e in flat]; cls = np.array([e[1][2] for e in flat], int); tid = np.array([e[1][3] for e in flat], int)
        for wi, s0 in enumerate(starts):
            s1 = min(s0 + W, nG); mk = (gpos >= s0) & (gpos < s1); idx = np.where(mk)[0]; fp = gpos[idx] - s0; sc = se[s0:s1]; ce = ce_all[idx]
            x = featurize(sc, ce, fp); s = score(model, x); sp, cp = score_parts(model, x)
            rec = dict(name=it["name"], scene=it["name"].split("_")[0], y=it["y"], cfg=f"{c[0]}:{c[1]}", w=wi, s0=s0, t0=gj[s0] / FPS, t1=gj[s1 - 1] / FPS, score=s, alert=bool(s > 0), sp=sp, cp=cp, ncrops=len(idx), crops=[], dtrack={})
            if s > 0 and len(idx):
                d_crop, d_track = explain_numbers(sc, ce, fp, tid[idx], model)
                rec["crops"] = [(int(gpos[i]), [float(v) for v in boxes[i]], int(cls[i]), int(tid[i]), float(d_crop[k])) for k, i in enumerate(idx)]; rec["dtrack"] = d_track
            out.append(rec)
    return out

def run_extraction():
    os.makedirs(os.path.join(OUT_DIR, "clips"), exist_ok=True)
    annot = find_file("SHANGHAI_test.txt", "ANNOT"); base = os.path.dirname(annot); mp = find_file("shanghaitech_models.npz", "MODELS_NPZ")
    print("annotation:", annot, "| models:", mp)
    M = np.load(mp, allow_pickle=True); models = [dict(mu=M["mu"][k], sd=M["sd"][k], w=M["w"][k], b=float(M["b"][k])) for k in range(len(M["b"]))]; fold = {str(n): int(f) for n, f in zip(M["names"], M["fold_of"])}
    items = []
    for line in open(annot):
        p = line.strip().split()
        if len(p) != 5: continue
        files = sh_frame_files(os.path.join(base, p[0].split("/", 1)[1])); nm = os.path.basename(p[0])
        if files and nm in fold: items.append(dict(name=nm, files=files, y=int(int(p[2]) == 1)))
    if N_CLIPS: items = items[:N_CLIPS]
    print(f"{len(items)} clips ({sum(i['y'] for i in items)} anomalous); configurations {CONFIGS}; window {W} samples x {G} frames, hop {HOP} samples")
    for c in CONFIGS: assert G % c[1] == 0, "the grid step must be a multiple of every stride"
    dev = get_device(); print("device:", dev); detect = load_detector(dev); embed = load_embedder(dev); trackers = {c: make_tracker(c[0]) for c in CONFIGS}
    t0 = time.time()
    for k, it in enumerate(items):
        fn = os.path.join(OUT_DIR, "clips", it["name"] + ".pkl")
        if os.path.exists(fn): continue
        recs = process_clip(it, detect, embed, trackers, models[fold[it["name"]]]); pickle.dump(recs, open(fn, "wb"))
        print(f"  [{k + 1}/{len(items)}] {it['name']}: {len(recs) // len(CONFIGS)} windows per configuration, {time.time() - t0:.0f} s", flush=True)
    return items

# ---------------- analysis ----------------
def load_records():
    recs = []
    for fn in sorted(glob.glob(os.path.join(OUT_DIR, "clips", "*.pkl"))): recs += pickle.load(open(fn, "rb"))
    return recs
def same_crop(a, b): return a[0] == b[0] and iou(a[1], b[1]) >= MATCH_IOU
def top(crops): return max(crops, key=lambda c: c[4]) if crops else None

def build(recs):
    """per configuration, per clip: numerators and denominators of every measure, keyed by scene"""
    byc = {}
    for r in recs: byc.setdefault((r["cfg"], r["name"]), []).append(r)
    cfgs = sorted({r["cfg"] for r in recs}); stats = {}
    def add(cfg, scene, key, num, den): d = stats.setdefault(cfg, {}).setdefault(scene, {}); a = d.get(key, (0.0, 0.0)); d[key] = (a[0] + num, a[1] + den)
    for (cfg, name), L in byc.items():
        L.sort(key=lambda r: r["w"]); sc = L[0]["scene"]; y = L[0]["y"]
        for r in L:
            add(cfg, sc, "alert_rate_abn" if y else "alert_rate_norm", r["alert"], 1)
            if r["alert"]:
                add(cfg, sc, "has_object_evidence", r["ncrops"] > 0, 1)
                t = top(r["crops"]); add(cfg, sc, "usable_explanation", t is not None and t[4] > 0, 1)
                add(cfg, sc, "names_a_track", len(r["dtrack"]) > 0, 1)
        add(cfg, sc, "clip_detected_abn" if y else "clip_false_alarm_norm", any(r["alert"] for r in L), 1)
        for a, b in zip(L[:-1], L[1:]):
            add(cfg, sc, "adjacent_same_verdict", a["alert"] == b["alert"], 1)
            if a["alert"] and b["alert"] and a["crops"] and b["crops"]:
                lo = b["s0"]; hi = a["s0"] + W                                              # shared frames (grid positions) lo .. hi-1
                ca = [c for c in a["crops"] if lo <= c[0] < hi]; cb = [c for c in b["crops"] if lo <= c[0] < hi]
                if ca and cb:
                    ta, tb = top(ca), top(cb); matched = [(i, j) for i, x in enumerate(ca) for j, z in enumerate(cb) if same_crop(x, z)]
                    add(cfg, sc, "key_crop_same_in_shared_frames", same_crop(ta, tb), 1); add(cfg, sc, "chance_key_crop_same", len(matched) / (len(ca) * len(cb)), 1)
                    add(cfg, sc, "crop_present_in_both_windows", len(matched) / len(ca), 1)
                    if len(matched) >= 3:
                        from scipy.stats import spearmanr
                        rho = spearmanr([ca[i][4] for i, j in matched], [cb[j][4] for i, j in matched])[0]
                        if rho == rho: add(cfg, sc, "rank_corr_matched_crops", rho, 1)
                if a["dtrack"] and b["dtrack"]:
                    ka = max(a["dtrack"], key=a["dtrack"].get); kb = max(b["dtrack"], key=b["dtrack"].get)
                    add(cfg, sc, "key_track_same", ka == kb, 1); add(cfg, sc, "key_track_still_present", ka in {c[3] for c in b["crops"]}, 1)
    # agreement between the two configurations on the same window
    if len(cfgs) == 2:
        A = {(r["name"], r["w"]): r for r in recs if r["cfg"] == cfgs[0]}; B = {(r["name"], r["w"]): r for r in recs if r["cfg"] == cfgs[1]}; pair = "pair"
        for k in A:
            if k not in B: continue
            a, b = A[k], B[k]; sc = a["scene"]; add(pair, sc, "same_verdict", a["alert"] == b["alert"], 1)
            if a["alert"] and b["alert"] and a["crops"] and b["crops"]: add(pair, sc, "same_key_crop_both_alert", same_crop(top(a["crops"]), top(b["crops"])), 1)
    return stats
def ratio(stats, cfg, key, scenes):
    n = sum(stats[cfg].get(s, {}).get(key, (0, 0))[0] for s in scenes); d = sum(stats[cfg].get(s, {}).get(key, (0, 0))[1] for s in scenes); return n / d if d else float("nan")
def analyse(recs):
    stats = build(recs); scenes = sorted({r["scene"] for r in recs}); cfgs = sorted({r["cfg"] for r in recs}); rng = np.random.RandomState(SEED)
    boots = [list(rng.choice(scenes, len(scenes), replace=True)) for _ in range(N_BOOT)]
    def ci(cfg, key):
        v = np.array([ratio(stats, cfg, key, b) for b in boots]); return np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)
    nclip = len({r["name"] for r in recs}); print(f"\n{nclip} clips, {len(scenes)} scenes; windows: " + ", ".join(f"{c} {sum(1 for r in recs if r['cfg'] == c)}" for c in cfgs))
    w_ = [r["t1"] - r["t0"] for r in recs if r["cfg"] == cfgs[0]]; print(f"window length {np.median(w_):.1f} s (median); hop {HOP * G / FPS:.1f} s; shared part of two adjacent windows {(W - HOP) * G / FPS:.1f} s")
    rows = [("alert_rate_norm", "windows of NORMAL clips with an alert (false-alert rate)"), ("alert_rate_abn", "windows of ABNORMAL clips with an alert (whole-clip label; includes normal parts)"),
            ("clip_false_alarm_norm", "normal clips with at least one alert"), ("clip_detected_abn", "abnormal clips with at least one alert"),
            ("has_object_evidence", "alerts with at least one confirmed crop in the window"), ("usable_explanation", "alerts whose top-ranked crop supports the verdict (usable crop-level explanation)"),
            ("names_a_track", "alerts whose explanation can name a persistent track"),
            ("adjacent_same_verdict", "adjacent window pairs with the same verdict"),
            ("key_crop_same_in_shared_frames", "alert pairs: same top-ranked crop in the shared frames"), ("chance_key_crop_same", "   chance level of the line above (two random picks)"),
            ("crop_present_in_both_windows", "alert pairs: share of crops of the first window in the shared frames that are also crops of the second"),
            ("key_track_same", "alert pairs: same key track identity"), ("key_track_still_present", "alert pairs: key track of the first window is still present in the second"),
            ("rank_corr_matched_crops", "alert pairs: Spearman correlation of crop importance over matched crops (mean)")]
    print("\n================ Per configuration (value, 95% interval over scenes, denominator) ================")
    print(f"{'measure':<100}" + "".join(f"{c:>34}" for c in cfgs))
    for k, lab in rows:
        line = f"{lab:<100}"
        for c in cfgs:
            v = ratio(stats, c, k, scenes); den = sum(stats[c][s].get(k, (0, 0))[1] for s in stats[c])
            line += f"{'n/a (0)':>34}" if den == 0 else f"{v:>10.3f} ({ci(c, k)[0]:.3f}-{ci(c, k)[1]:.3f}) n={den:<6.0f}".rjust(34)
        print(line)
    if len(cfgs) == 2:
        print(f"\n================ Paired difference {cfgs[0]} minus {cfgs[1]} (same scene resamples) ================")
        for k, lab in rows:
            if any(sum(stats[c][s].get(k, (0, 0))[1] for s in stats[c]) == 0 for c in cfgs): continue
            d = np.array([ratio(stats, cfgs[0], k, b) - ratio(stats, cfgs[1], k, b) for b in boots]); pt = ratio(stats, cfgs[0], k, scenes) - ratio(stats, cfgs[1], k, scenes)
            print(f"  {lab:<98}{pt:+.3f} [{np.nanpercentile(d, 2.5):+.3f}, {np.nanpercentile(d, 97.5):+.3f}]")
        print("\n================ Agreement of the two configurations on the same window ================")
        for k, lab in [("same_verdict", "windows with the same verdict"), ("same_key_crop_both_alert", "windows alerted by both: same top-ranked crop")]:
            den = sum(stats["pair"][s].get(k, (0, 0))[1] for s in stats["pair"]); v = ratio(stats, "pair", k, scenes)
            v_ci = np.nanpercentile([ratio(stats, "pair", k, b) for b in boots], [2.5, 97.5]); print(f"  {lab:<60}{v:.3f} ({v_ci[0]:.3f}-{v_ci[1]:.3f}), n={den:.0f}")
        A = {(r["name"], r["w"]): r["score"] for r in recs if r["cfg"] == cfgs[0]}; B = {(r["name"], r["w"]): r["score"] for r in recs if r["cfg"] == cfgs[1]}; ks = [k for k in A if k in B]
        print(f"  correlation of the window scores of the two configurations: {np.corrcoef([A[k] for k in ks], [B[k] for k in ks])[0, 1]:.3f} ({len(ks)} windows)")
    print("\n================ Per scene (alerted windows / windows, usable explanations) ================")
    for c in cfgs:
        print(" ", c, " ".join(f"{s}:{stats[c][s].get('usable_explanation', (0, 0))[0]:.0f}/{stats[c][s].get('has_object_evidence', (0, 0))[1]:.0f}" for s in scenes))
    os.makedirs(OUT_DIR, exist_ok=True)
    import csv
    with open(os.path.join(OUT_DIR, "step15_windows.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["name", "scene", "y", "cfg", "window", "t0_s", "t1_s", "score", "alert", "scene_part", "object_part", "n_crops", "top_crop_change", "n_tracks_named"])
        for r in recs: t = top(r["crops"]); w.writerow([r["name"], r["scene"], r["y"], r["cfg"], r["w"], f"{r['t0']:.2f}", f"{r['t1']:.2f}", f"{r['score']:.4f}", int(r["alert"]), f"{r['sp']:.4f}", f"{r['cp']:.4f}", r["ncrops"], "" if t is None else f"{t[4]:.4f}", len(r["dtrack"])])
    print("\nSaved", OUT_DIR, "(step15_windows.csv, clips/*.pkl)\n================ END OF SUMMARY ================")

if __name__ == "__main__":
    if not ANALYSIS_ONLY: run_extraction()
    analyse(load_records())
