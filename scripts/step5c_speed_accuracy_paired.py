# STEP 5c (= Step 5b + per-clip scores + paired intervals).
# Same speed-accuracy study as Step 5b, but (i) it SAVES the per-clip scores and features of every configuration, (ii) it also scores DeepSORT with the track rule of the final model
#   ('deepsort-allconf': every confirmed track, also one that was not matched in this frame; this is what Step 4a / the final model uses), next to the benchmark rule
#   ('deepsort': confirmed AND matched in this frame), and (iii) it prints paired scene-cluster bootstrap intervals for every comparison of Section 5.7.
# Inputs: ShanghaiTech dataset + Step 4b output (shanghaitech_models.npz and shanghaitech_attr.npz). Expect a few hours on a T4 (about as long as Step 5b).
# Original text of Step 5b follows.
# STEP 5b: speed-accuracy trade-off on ShanghaiTech (frame stride x tracker). Answers: is there ANY configuration that is real-time AND still accurate?
# Kaggle notebook, GPU on, internet on.  First cell:  !pip install -q ultralytics deep-sort-realtime transformers
# Inputs: ShanghaiTech dataset + the Step 4b output (needs shanghaitech_models.npz) (+ yolo11n.pt is downloaded automatically).
# Method: YOLO11n runs ONCE on every frame of a clip (cached, timed). Then for each (tracker, stride) the tracker sees only every stride-th frame,
# the 16 sampled frames + tracked-object crops are embedded with CLIP, and the clip is scored with the SAME leave-one-scene-out model that
# never saw that scene (from Step 4b). Cost per config = detection time of the processed frames + tracker time + CLIP clip stage.
# Trackers: "deepsort" (as in the paper pipeline, appearance embedder) and "iou" (greedy IoU tracker, no appearance, no motion model; pure numpy).
import os, sys, time, glob, json, platform
import numpy as np
import cv2
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

# ---------------- PATHS (each can be overridden with an environment variable of the same name) ----------------
import os
# Root of the datasets  (contains UCF-Crime/UCF-Crime and ShanghaiTech/SHANGHAI/SHANGHAI_Test)
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
# Root of intermediate outputs of earlier steps (e.g. $RUN_ROOT/step4a)
RUN_ROOT = os.environ.get("RUN_ROOT", "./runs")
SH_ANNOT = f"{DATA_ROOT}/ShanghaiTech/SHANGHAI/SHANGHAI_Test/SHANGHAI_test.txt"
SH_BASE = f"{DATA_ROOT}/ShanghaiTech/SHANGHAI/SHANGHAI_Test"
MODELS_NPZ = f"{RUN_ROOT}/step4b/shanghaitech_models.npz"
YOLO_WEIGHTS = "yolo11n.pt"
OUT_DIR = os.environ.get("OUT_DIR", f"{RUN_ROOT}/step5c")
ATTR_NPZ = f"{RUN_ROOT}/step4b/shanghaitech_attr.npz"
N_BOOT_PAIRED = 2000; MARGIN = 0.010
MAX_CLIPS = None          # use 12 for a quick smoke test, None for all 199
TRACKERS = ["deepsort", "iou"]
STRIDES = [1, 2, 4, 8]
N_BOOT = 1000
# --------------------------------------
CLASSES = [0, 2, 24, 26, 28]; K = 16; MAX_CROPS = 4; IOU_T = 0.5; PAD = 0.10; WARM = 5; D = 768
IMG_EXTS = [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"]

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




# ---------------- extra helpers ----------------
def pick_indices(n): return np.unique(np.linspace(0, n - 1, num=min(K, n)).astype(int))

def sh_frame_files(folder):
    for ext in IMG_EXTS:
        fs = sorted(glob.glob(os.path.join(folder, f"*{ext}")))
        if fs: return fs
    return []

def featurize(scene, cemb, cfpos):
    """Same recipe as Step 3c / 4b: scene mean+std, crops = mean+std over frames of the per-frame mean crop embedding."""
    sf = mean_std(scene)
    if len(cemb) == 0: return np.concatenate([sf, np.zeros(2 * scene.shape[1])])
    per = np.stack([cemb[cfpos == f].mean(0) for f in np.unique(cfpos)])
    return np.concatenate([sf, mean_std(per)])

def score(m, x): return float(((x - m["mu"]) / m["sd"]) @ m["w"] + m["b"])


class IoUTracker:
    """Greedy IoU matching, no appearance, no motion model. A track is reported when it has >=3 hits and was matched in this frame."""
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
        return [list(t["box"]) for t in self.tr if t["hits"] >= self.n_init and t["tsu"] == 0]


def make_tracker(kind):
    if kind == "iou":
        t = IoUTracker(); return (lambda d, f: (lambda r: (r, r))(t.update(d, f))), t.reset
    from deep_sort_realtime.deepsort_tracker import DeepSort
    ds = DeepSort(max_age=30)
    def update(dets, frame_bgr):
        raw = [([d[0][0], d[0][1], d[0][2] - d[0][0], d[0][3] - d[0][1]], d[1], d[2]) for d in dets]; matched, allc = [], []
        for t in ds.update_tracks(raw, frame=frame_bgr):
            if t.is_confirmed():
                l, tp, w, h = t.to_ltwh(); b = [l, tp, l + w, tp + h]; allc.append(b)
                if t.time_since_update == 0: matched.append(b)
        return matched, allc
    def reset():
        try: ds.delete_all_tracks()
        except Exception: ds.tracker.tracks = []; ds.tracker._next_id = 1
    return update, reset


def load_clips():
    items = []
    with open(SH_ANNOT) as f:
        for line in f:
            p = line.strip().split()
            if len(p) != 5: continue
            files = sh_frame_files(os.path.join(SH_BASE, p[0].split("/", 1)[1]))
            if files: items.append(dict(name=os.path.basename(p[0]), files=files, y=int(int(p[2]) == 1)))
    return items


def process_clip(it, detect, trackers, embed, sync_fn, strides):
    """Returns {(tracker, stride): dict(...)} for one clip."""
    frames = [cv2.imread(f) for f in it["files"]]; frames = [f for f in frames if f is not None]; n = len(frames)
    dets, t_det = [], []
    for fr in frames:
        sync_fn(); t0 = time.perf_counter(); d, _ = detect(fr); sync_fn(); t_det.append((time.perf_counter() - t0) * 1000); dets.append(d)
    out = {}
    for kind, (upd, rst) in trackers.items():
        for s in strides:
            rst(); proc = list(range(0, n, s)); tb = {}; tba = {}; t_trk = []
            for j in proc:
                t0 = time.perf_counter(); tb[j], tba[j] = upd(dets[j], frames[j]); t_trk.append((time.perf_counter() - t0) * 1000)
            pos = pick_indices(len(proc)); sel = [proc[q] for q in pos]
            sc_frames = [cv2.cvtColor(frames[j], cv2.COLOR_BGR2RGB) for j in sel]
            sync_fn(); t0 = time.perf_counter(); se = embed(sc_frames); sync_fn(); t_scene = (time.perf_counter() - t0) * 1000
            for vname, boxes in ([(kind, tb)] + ([(kind + "-allconf", tba)] if kind == "deepsort" else [])):
                crops, cfpos = [], []
                for q, j in enumerate(sel):
                    for b in select_crops(dets[j], boxes[j]):
                        c = crop_rgb(sc_frames[q], b)
                        if c is not None: crops.append(c); cfpos.append(q)
                sync_fn(); t0 = time.perf_counter(); ce = embed(crops) if crops else np.zeros((0, se.shape[1]), np.float32); sync_fn(); t_clip = t_scene + (time.perf_counter() - t0) * 1000
                out[(vname, s)] = dict(x=featurize(se, ce, np.array(cfpos, int)), n=n, det_ms=float(sum(t_det[j] for j in proc)), trk_ms=float(sum(t_trk)), clip_ms=t_clip,
                                      trk_each=t_trk, n_crops=len(crops))
    return out


def boot_auc(y, s, g, rng):
    u = np.unique(g); res = []
    for _ in range(N_BOOT):
        pick = rng.choice(u, len(u)); idx = np.concatenate([np.where(g == k)[0] for k in pick])
        if 0 < y[idx].sum() < len(idx): res.append(roc_auc_score(y[idx], s[idx]))
    return np.percentile(res, [2.5, 97.5])


def report(R, y, g, models, fold_of, clip_names, items, out_dir):
    rng = np.random.RandomState(0); rows = []
    base = None
    print("\n" + "=" * 100)
    print(f"{'tracker':<9}{'stride':>6} | {'AUC':>6} {'95% CI':>15} {'balAcc':>7} | {'crops/clip':>10} {'0-crop':>7} | {'track ms med/p95':>17} | {'ms/src frame':>12} {'max fps':>8} {'RTF@25':>7} {'RTF@30':>7}")
    for (kind, s), lst in R.items():
        sc = np.array([score(models[fold_of[i]], lst[i]["x"]) for i in range(len(lst))])
        auc = roc_auc_score(y, sc); ba = balanced_accuracy_score(y, (sc > 0).astype(int)); lo, hi = boot_auc(y, sc, g, rng)
        tr = np.concatenate([l["trk_each"] for l in lst]); nfr = sum(l["n"] for l in lst); tot = sum(l["det_ms"] + l["trk_ms"] + l["clip_ms"] for l in lst)
        per_src = tot / nfr; ncr = np.array([l["n_crops"] for l in lst])
        row = dict(tracker=kind, stride=s, auc=auc, ci_lo=lo, ci_hi=hi, balacc=ba, crops_per_clip=float(ncr.mean()), zero_crop_clips=float((ncr == 0).mean()),
                   track_ms_median=float(np.median(tr)), track_ms_p95=float(np.percentile(tr, 95)), det_ms_per_src=sum(l["det_ms"] for l in lst) / nfr,
                   trk_ms_per_src=sum(l["trk_ms"] for l in lst) / nfr, clip_ms_per_src=sum(l["clip_ms"] for l in lst) / nfr, ms_per_source_frame=per_src,
                   max_fps=1000 / per_src, rtf25=per_src * 25 / 1000, rtf30=per_src * 30 / 1000)
        rows.append(row)
        print(f"{kind:<9}{s:>6} | {auc:6.3f} [{lo:.3f},{hi:.3f}] {ba:7.3f} | {row['crops_per_clip']:10.1f} {row['zero_crop_clips']:7.1%} | {row['track_ms_median']:7.1f}/{row['track_ms_p95']:7.1f} | {per_src:12.2f} {1000 / per_src:8.1f} {row['rtf25']:7.2f} {row['rtf30']:7.2f}")
    print("RTF < 1.0 = faster than real time at that stream rate (source fps of ShanghaiTech is not stored with the frame folders, so 25 and 30 are both shown).")
    print("Reference (Step 4b, pre-extracted detections, every frame): AUC 0.960, balAcc 0.878. Small differences at stride 1 come from re-running detection/tracking live.")
    print("=" * 100)
    json.dump(rows, open(os.path.join(out_dir, "step5b_results.json"), "w"), indent=1)
    try:
        import pandas as pd; pd.DataFrame(rows).to_csv(os.path.join(out_dir, "step5b_results.csv"), index=False)
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        for kind, mk in zip(["deepsort", "iou"], ["o", "s"]):
            r = [x for x in rows if x["tracker"] == kind]
            if not r: continue
            ax.errorbar([x["rtf30"] for x in r], [x["auc"] for x in r], yerr=[[x["auc"] - x["ci_lo"] for x in r], [x["ci_hi"] - x["auc"] for x in r]], marker=mk, capsize=2, label=kind, lw=1)
            for x in r: ax.annotate(f"s={x['stride']}", (x["rtf30"], x["auc"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.axvline(1.0, color="k", ls="--", lw=0.8); ax.set_xlabel("real-time factor at 30 fps (lower is faster; <1 = real time)"); ax.set_ylabel("ShanghaiTech LOSO AUC")
        ax.set_title("Speed-accuracy trade-off (Kaggle T4)", fontsize=9); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(out_dir, "step5b_tradeoff.png"), dpi=200); plt.close(fig)
    except Exception as ex_: print(f"[plot/csv skipped: {type(ex_).__name__}: {ex_}]")
    return rows


# ---------------- paired intervals (Section 5.7) ----------------
def verdict(lo, hi):
    if lo > 0: return "better"
    if hi < 0: return "worse"
    if lo > -MARGIN: return "retained (within margin)"
    return "inconclusive"

def paired_report(R, y, g, models, fold_of, names, out_dir):
    import pandas as pd
    S = {k: np.array([score(models[fold_of[i]], l[i]["x"]) for i in range(len(l))]) for k, l in R.items()}
    pd.DataFrame({"name": names, "scene": g, "y": y, **{f"{k[0]}_s{k[1]}": v for k, v in S.items()}}).to_csv(os.path.join(out_dir, "step5c_clip_scores.csv"), index=False)
    np.savez_compressed(os.path.join(out_dir, "step5c_features.npz"), names=np.array(names), y=y, fold_of=fold_of, **{f"{k[0]}_s{k[1]}": np.stack([l["x"] for l in v]).astype(np.float32) for k, v in R.items()})
    ug = np.unique(g); by = {k: np.where(g == k)[0] for k in ug}; rng = np.random.RandomState(0); idx = []
    while len(idx) < N_BOOT_PAIRED:
        ii = np.concatenate([by[k] for k in rng.choice(ug, len(ug))])
        if 0 < y[ii].sum() < len(ii): idx.append(ii)
    def auc(s): return np.array([roc_auc_score(y[ii], s[ii]) for ii in idx])
    def bal(s): return np.array([balanced_accuracy_score(y[ii], (s[ii] > 0).astype(int)) for ii in idx])
    rows = []
    def cmp(label, a, b):
        for meas, f, fv in [("AUC", auc, lambda s: roc_auc_score(y, s)), ("balanced accuracy", bal, lambda s: balanced_accuracy_score(y, (s > 0).astype(int)))]:
            d = f(S[a]) - f(S[b]); lo, hi = np.percentile(d, [2.5, 97.5]); va, vb = fv(S[a]), fv(S[b])
            rows.append(dict(comparison=label, measure=meas, A=f"{a[0]} s{a[1]}", B=f"{b[0]} s{b[1]}", A_value=va, B_value=vb, diff=va - vb, ci_low=lo, ci_high=hi, verdict=verdict(lo, hi) if meas == "AUC" else ""))
            print(f"  {label:<44} {meas:<17} {a[0]:>16} s{a[1]} {va:7.4f} | {b[0]:>16} s{b[1]} {vb:7.4f} | A-B {va - vb:+.4f} [{lo:+.4f}, {hi:+.4f}] {rows[-1]['verdict']}")
    print(f"\nPAIRED COMPARISONS (clusters = {len(ug)} scenes, {N_BOOT_PAIRED} resamples, same resamples for every model; margin {MARGIN}):")
    for s_ in STRIDES:
        if ("iou", s_) in S and ("deepsort", s_) in S: cmp("IoU vs DeepSORT (same stride)", ("iou", s_), ("deepsort", s_))
    for k in ["deepsort", "iou"]:
        for s_ in STRIDES[1:]:
            if (k, s_) in S and (k, 1) in S: cmp(f"{k}: stride {s_} vs stride 1", (k, s_), (k, 1))
    if ("deepsort-allconf", 1) in S: cmp("DeepSORT stride 1: all confirmed vs matched only", ("deepsort-allconf", 1), ("deepsort", 1))
    if ("deepsort-allconf", 1) in S and ("iou", 2) in S: cmp("IoU s2 vs DeepSORT all-confirmed s1 (reference)", ("iou", 2), ("deepsort-allconf", 1))
    # link to the stored final model (Step 4b out-of-fold scores, features extracted once from stored detections and tracks)
    if os.path.isfile(ATTR_NPZ):
        A = np.load(ATTR_NPZ, allow_pickle=True); pos = {str(n): i for i, n in enumerate(A["names"])}; ref = np.array([float(A["score"][pos[n]]) for n in names])
        S[("final-model-stored", 0)] = ref
        for k in [("deepsort-allconf", 1), ("deepsort", 1)]:
            if k in S:
                print(f"  MAPPING to the final model (Step 4b stored scores) for {k[0]} s1: AUC {roc_auc_score(y, S[k]):.4f} vs {roc_auc_score(y, ref):.4f}; balanced accuracy {balanced_accuracy_score(y, (S[k] > 0).astype(int)):.4f} vs {balanced_accuracy_score(y, (ref > 0).astype(int)):.4f}; "
                      f"same verdict in {100 * np.mean((S[k] > 0) == (ref > 0)):.1f}% of clips; score correlation {np.corrcoef(S[k], ref)[0, 1]:.4f}; mean |score difference| {np.mean(np.abs(S[k] - ref)):.3f}")
                cmp("live pipeline vs stored final model (stride 1)", k, ("final-model-stored", 0))
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "step5c_paired_comparisons.csv"), index=False)


def main(detect, embed, sync_fn, dev, items=None, models_npz=None):
    os.makedirs(OUT_DIR, exist_ok=True)
    M = np.load(models_npz or MODELS_NPZ, allow_pickle=True); models = [dict(mu=M["mu"][k], sd=M["sd"][k], w=M["w"][k], b=float(M["b"][k])) for k in range(len(M["b"]))]
    idx = {str(n): i for i, n in enumerate(M["names"])}; fold_all = M["fold_of"]
    items = items if items is not None else load_clips()
    items = [it for it in items if it["name"] in idx]
    if MAX_CLIPS: items = items[:MAX_CLIPS]
    assert items, "no clip matched the names in shanghaitech_models.npz"
    fold_of = np.array([fold_all[idx[it["name"]]] for it in items]); y = np.array([it["y"] for it in items]); g = np.array([it["name"].split("_")[0] for it in items])
    trackers = {k: make_tracker(k) for k in TRACKERS}
    wf = cv2.imread(items[0]["files"][0])
    for _ in range(WARM): detect(wf)
    for k, (u, r) in trackers.items():
        for _ in range(WARM): u(detect(wf)[0], wf)
        r()
    dummy = [np.random.randint(0, 255, (240, 320, 3), np.uint8) for _ in range(16)]
    for _ in range(2): embed(dummy); embed(dummy * 3)
    sync_fn()
    R = {(v, s): [] for k in TRACKERS for v in ([k] + (['deepsort-allconf'] if k == 'deepsort' else [])) for s in STRIDES}; t0 = time.time()
    for i, it in enumerate(items):
        o = process_clip(it, detect, trackers, embed, sync_fn, STRIDES)
        for key, v in o.items(): R[key].append(v)
        if (i + 1) % 10 == 0 or i == len(items) - 1: print(f"  {i + 1}/{len(items)} clips | {time.time() - t0:.0f}s")
    rows = report(R, y, g, models, fold_of, None, items, OUT_DIR)
    paired_report(R, y, g, models, fold_of, [it['name'] for it in items], OUT_DIR)
    print(f"\nclips {len(items)} ({int(y.sum())} abnormal), device {dev}, python {platform.python_version()}")
    return rows


if __name__ == "__main__":
    dev = get_device(); print("device:", dev)
    detect = load_detector(dev); embed = load_embedder("clip", dev)
    main(detect, embed, lambda: sync(dev), dev)
