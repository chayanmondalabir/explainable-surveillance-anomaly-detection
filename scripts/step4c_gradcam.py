# STEP 4c: Grad-CAM for the final CLIP model, with NUMBERS (not just pictures).  Needs GPU.
#  1) Grad-CAM on every sampled frame, aimed at the model's real clip score (not a forced class)
#  2) focus score: how much Grad-CAM mass falls inside detected object boxes vs. what chance would give
#  3) agreement: does Grad-CAM rank objects/frames like the object-removal attribution of Step 4b?
#  4) patch-deletion test: blank the most-highlighted patches vs random / least-highlighted patches
# Notebook: GPU on, internet on.  First cell:  !pip install transformers
# Inputs: Step 4a output, Step 4b output (the *_models.npz and *_attr.npz files), UCF-Crime + ShanghaiTech datasets.
# TIP: first run with MAX_CLIPS = 10 to check it works, then set MAX_CLIPS = None and use Save & Run All (Commit).
import os, glob, json, time, warnings
import cv2, numpy as np, pandas as pd
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")

# ---------------- PATHS (each can be overridden with an environment variable of the same name) ----------------
import os
# Root of the datasets  (contains UCF-Crime/UCF-Crime and ShanghaiTech/SHANGHAI/SHANGHAI_Test)
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
# Root of intermediate outputs of earlier steps (e.g. $RUN_ROOT/step4a)
RUN_ROOT = os.environ.get("RUN_ROOT", "./runs")
PARTS_DIR = f"{RUN_ROOT}/step4a"
B_DIR = f"{RUN_ROOT}/step4b"
UCF_ROOT = f"{DATA_ROOT}/UCF-Crime/UCF-Crime"
SH_ANNOT = f"{DATA_ROOT}/ShanghaiTech/SHANGHAI/SHANGHAI_Test/SHANGHAI_test.txt"
SH_BASE = f"{DATA_ROOT}/ShanghaiTech/SHANGHAI/SHANGHAI_Test"
OUT = f"{RUN_ROOT}/step4c"
MAX_CLIPS = 10          # None = all clips
N_RANDOM = 2
FRACS = [0.1, 0.2, 0.3]
N_BOOT = 1000
# --------------------------------------
D = 768; GRID = 14; PATCH = 16
CLIP_MEAN = np.array([0.4815, 0.4578, 0.4082], np.float32)[None, None, None, :]
CLIP_STD = np.array([0.2686, 0.2613, 0.2758], np.float32)[None, None, None, :]
os.makedirs(OUT, exist_ok=True)


# =============== pure numpy helpers (tested without a GPU) ===============
def mean_std(m):
    return np.concatenate([m.mean(0), m.std(0)]) if len(m) > 1 else np.concatenate([m.mean(0), np.zeros(m.shape[1])])

def crop_feature(cemb, cfpos):
    if len(cemb) == 0: return np.zeros(2 * D)
    return mean_std(np.stack([cemb[cfpos == f].mean(0) for f in np.unique(cfpos)]))

def clip_slices(P, i):
    s0, s1, c0, c1 = P["scene_ptr"][i], P["scene_ptr"][i + 1], P["crop_ptr"][i], P["crop_ptr"][i + 1]
    return dict(sfi=P["scene_frame_idx"][s0:s1], cemb=P["crop_emb"][c0:c1], cfpos=P["crop_fpos"][c0:c1], cbox=P["crop_box"][c0:c1], s0=s0, s1=s1, c0=c0, c1=c1)

def box_mask(boxes, h, w):
    m = np.zeros((h, w), bool)
    for b in boxes:
        x1, y1, x2, y2 = int(max(0, b[0])), int(max(0, b[1])), int(min(w, b[2])), int(min(h, b[3]))
        if x2 > x1 and y2 > y1: m[y1:y2, x1:x2] = True
    return m

def upsample(cam_flat, h, w):
    return cv2.resize(cam_flat.reshape(GRID, GRID).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

def focus_ratio(cam_up, mask):
    """share of Grad-CAM mass inside the boxes divided by the share of image area they cover (1.0 = no better than chance)."""
    tot = cam_up.sum(); af = mask.mean()
    if tot <= 0 or af <= 0 or af >= 1: return None
    return float((cam_up[mask].sum() / tot) / af), float(cam_up[mask].sum() / tot)

def patch_mask(cam_f, frac, mode, rng):
    k = max(1, int(np.ceil(frac * cam_f.size))); m = np.zeros(cam_f.size, bool)
    if mode == "top": idx = np.argsort(-cam_f, kind="stable")[:k]
    elif mode == "bottom": idx = np.argsort(cam_f, kind="stable")[:k]
    else: idx = rng.permutation(cam_f.size)[:k]
    m[idx] = True
    return m

def safe_spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 4 or np.ptp(a) == 0 or np.ptp(b) == 0: return None
    r = spearmanr(a, b).correlation
    return None if np.isnan(r) else float(r)

def boot_mean(a, rng): return np.array([a[rng.randint(0, len(a), len(a))].mean() for _ in range(N_BOOT)])
def ci(a): return f"[{np.percentile(a, 2.5):+.3f}, {np.percentile(a, 97.5):+.3f}]"


def read_frames(tag, name, idxs):
    out = {}
    if tag == "shanghaitech":
        folder = None
        for line in open(SH_ANNOT):
            p = line.strip().split()
            if len(p) == 5 and os.path.basename(p[0]) == name: folder = os.path.join(SH_BASE, p[0].split("/", 1)[1])
        files = []
        for ext in [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"]:
            files = sorted(glob.glob(os.path.join(folder, f"*{ext}")))
            if files: break
        for j in idxs:
            img = cv2.imread(files[j])
            if img is not None: out[j] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        cls, base = name.split("/", 1); cap = cv2.VideoCapture(os.path.join(UCF_ROOT, cls, base)); k = 0; want = set(idxs)
        while k <= max(idxs):
            ok, fr = cap.read()
            if not ok: break
            if k in want: out[k] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            k += 1
        cap.release()
    return out


# =============== torch part ===============
def load_model():
    import torch
    from transformers import CLIPVisionModel
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch16").to(dev).eval()
    for p in model.parameters(): p.requires_grad_(False)
    return dict(model=model, dev=dev)

def _prep(frames, dev):
    import torch
    a = np.stack([cv2.resize(x, (224, 224), interpolation=cv2.INTER_AREA) for x in frames]).astype(np.float32) / 255.0
    return torch.from_numpy(((a - CLIP_MEAN) / CLIP_STD).transpose(0, 3, 1, 2).copy()).to(dev)

def _clip_score(E, xc, m, dev):
    import torch
    mu, sd, w = [torch.tensor(m[k], dtype=torch.float32, device=dev) for k in ("mu", "sd", "w")]
    x = torch.cat([E.mean(0), E.std(0, unbiased=False), xc]); return (((x - mu) / sd) * w).sum() + float(m["b"])

def gradcam_clip(M, frames, xc_np, m):
    """Grad-CAM at the input of CLIP's last transformer block (hidden_states[-2]), target = the clip score in the direction of the model's verdict."""
    import torch
    model, dev = M["model"], M["dev"]
    X = _prep(frames, dev).requires_grad_(True)          # input needs grad so the graph is built (weights are frozen)
    out = model(pixel_values=X, output_hidden_states=True)
    hs = out.hidden_states[-2]; hs.retain_grad()          # (F, 1+196, 768)
    s = _clip_score(out.pooler_output, torch.tensor(xc_np, dtype=torch.float32, device=dev), m, dev)
    sg = 1.0 if s.item() > 0 else -1.0
    (sg * s).backward()
    g = hs.grad[:, 1:, :]; a = hs.detach()[:, 1:, :]
    cam = torch.relu((g.mean(1, keepdim=True) * a).sum(-1))   # (F, 196)
    return cam.cpu().numpy(), float(s.item())

def masked_score(M, frames, patch_masks, xc_np, m):
    import torch
    model, dev = M["model"], M["dev"]
    X = _prep(frames, dev).detach()
    pm = torch.from_numpy(np.asarray(patch_masks)).to(dev).float().view(len(frames), 1, GRID, GRID)
    pm = pm.repeat_interleave(PATCH, 2).repeat_interleave(PATCH, 3)
    with torch.no_grad():
        E = model(pixel_values=X * (1 - pm)).pooler_output
        return float(_clip_score(E, torch.tensor(xc_np, dtype=torch.float32, device=dev), m, dev).item())


# =============== main per-dataset loop ===============
def run(tag, title, M):
    P = dict(np.load(os.path.join(PARTS_DIR, f"{tag}_parts.npz"))); MD = np.load(os.path.join(B_DIR, f"{tag}_models.npz")); A = np.load(os.path.join(B_DIR, f"{tag}_attr.npz"))
    assert (MD["names"] == P["names"]).all() and (A["names"] == P["names"]).all(), "clip order differs between 4a and 4b"
    n = len(P["names"]); order = list(range(n)) if MAX_CLIPS is None else list(np.linspace(0, n - 1, MAX_CLIPS).astype(int))
    rng = np.random.RandomState(0); print(f"\n================ {title}: {len(order)} clips ================")
    focus, mass, chance, rho_obj, rho_frame, s_diff = [], [], [], [], [], []
    top_black, all_black, top_black_by = [], [], {"alert": [], "normal": []}
    drops = {k: [] for k in ["Grad-CAM (top patches)", "random patches", "Grad-CAM (least-highlighted)"]}; skipped = 0; t0 = time.time()
    for ii, i in enumerate(order):
        c = clip_slices(P, i); F = len(c["sfi"])
        if F < 2: continue
        fr = read_frames(tag, str(P["names"][i]), [int(j) for j in c["sfi"]])
        if any(int(j) not in fr for j in c["sfi"]): skipped += 1; continue
        frames = [fr[int(j)] for j in c["sfi"]]; k = int(MD["fold_of"][i])
        m = dict(mu=MD["mu"][k], sd=MD["sd"][k], w=MD["w"][k], b=float(MD["b"][k])); xc = crop_feature(c["cemb"], c["cfpos"])
        cam, s = gradcam_clip(M, frames, xc, m); s_diff.append(abs(s - float(A["score"][i]))); sgn = 1.0 if s > 0 else -1.0
        # focus score
        ups = {}
        for f in range(F):
            h, w = frames[f].shape[:2]; ups[f] = upsample(cam[f], h, w)
            idx = np.where(c["cfpos"] == f)[0]
            if len(idx):
                msk = box_mask(c["cbox"][idx], h, w); r = focus_ratio(ups[f], msk)
                if r is not None: focus.append(r[0]); mass.append(r[1]); chance.append(float(msk.mean()))
        # agreement with Step 4b attributions
        dcrop = A["d_crop"][c["c0"]:c["c1"]]; dfr = A["d_frame"][c["s0"]:c["s1"]]
        if len(dcrop) >= 4:
            bm = []
            for j in range(len(dcrop)):
                x1, y1, x2, y2 = [int(v) for v in c["cbox"][j]]; u = ups[int(c["cfpos"][j])]
                reg = u[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]; bm.append(reg.mean() if reg.size else 0.0)
            r = safe_spearman(bm, sgn * dcrop)
            if r is not None: rho_obj.append(r)
        r = safe_spearman(cam.sum(1), sgn * dfr)
        if r is not None: rho_frame.append(r)
        br = np.array([float(f.mean()) for f in frames]); tb = bool(br[int(np.argmax(sgn * dfr))] < 12)   # is the most influential frame (near-)black?
        top_black.append(tb); all_black.append(float(np.mean(br < 12))); top_black_by["alert" if s > 0 else "normal"].append(tb)
        # patch deletion
        row = {k_: [] for k_ in drops}
        for fr_ in FRACS:
            top = [patch_mask(cam[f], fr_, "top", rng) for f in range(F)]; bot = [patch_mask(cam[f], fr_, "bottom", rng) for f in range(F)]
            rnd = np.mean([sgn * (s - masked_score(M, frames, [patch_mask(cam[f], fr_, "random", rng) for f in range(F)], xc, m)) for _ in range(N_RANDOM)])
            row["Grad-CAM (top patches)"].append(sgn * (s - masked_score(M, frames, top, xc, m)))
            row["Grad-CAM (least-highlighted)"].append(sgn * (s - masked_score(M, frames, bot, xc, m))); row["random patches"].append(rnd)
        for k_ in drops: drops[k_].append(row[k_])
        if (ii + 1) % 10 == 0: print(f"  {ii + 1}/{len(order)} clips | {time.time() - t0:.0f}s")
    drops = {k_: np.array(v) for k_, v in drops.items()}; brng = np.random.RandomState(1)
    print(f"(sanity) mean |fp32 score - Step 4b score| = {np.mean(s_diff):.3f}  (small = same model; {skipped} clips skipped for unreadable frames)")
    print(f"\nFOCUS ON OBJECTS (frames that contain detected objects: {len(focus)}):")
    print(f"  boxes cover {np.mean(chance) * 100:.1f}% of the frame on average but hold {np.mean(mass) * 100:.1f}% of the Grad-CAM mass")
    fo = np.array(focus); print(f"  focus ratio (1.0 = chance): mean {fo.mean():.2f} {ci(boot_mean(fo, brng))}, median {np.median(fo):.2f}; above 1.0 in {np.mean(fo > 1) * 100:.0f}% of frames")
    for nm, arr in [("object ranking (Grad-CAM vs object-removal attribution)", rho_obj), ("frame ranking (Grad-CAM vs frame-removal attribution)", rho_frame)]:
        a = np.array(arr)
        if len(a): print(f"AGREEMENT, {nm}: Spearman rho mean {a.mean():+.2f} {ci(boot_mean(a, brng))} over {len(a)} clips; positive in {np.mean(a > 0) * 100:.0f}%")
    print(f"\nBLACK-FRAME CHECK: the most influential frame is near-black in {np.mean(top_black) * 100:.0f}% of clips (alerts {np.mean(top_black_by['alert']) * 100 if top_black_by['alert'] else float('nan'):.0f}%, normal {np.mean(top_black_by['normal']) * 100 if top_black_by['normal'] else float('nan'):.0f}%), while near-black frames are {np.mean(all_black) * 100:.1f}% of all sampled frames")
    print("\nPATCH-DELETION TEST: mean drop of confidence (logit) after blanking this fraction of patches in every frame")
    print("  fraction blanked:          " + "".join(f"{int(f * 100):>8d}%" for f in FRACS))
    for k_, v in drops.items(): print(f"  {k_:<28}" + "".join(f"{x:9.2f}" for x in v.mean(0)))
    d = drops["Grad-CAM (top patches)"].mean(1) - drops["random patches"].mean(1); print(f"  top minus random: {d.mean():+.3f} {ci(boot_mean(d, brng))}")
    pd.DataFrame([dict(dataset=tag, method=k_, **{f"drop@{int(f * 100)}%": v.mean(0)[j] for j, f in enumerate(FRACS)}) for k_, v in drops.items()]).to_csv(os.path.join(OUT, f"{tag}_patch_deletion.csv"), index=False)
    pd.DataFrame(dict(focus_ratio=focus, mass_in_boxes=mass, box_area_fraction=chance)).to_csv(os.path.join(OUT, f"{tag}_focus.csv"), index=False)
    return P, MD, A


def example_figure(tag, title, P, MD, A, M, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    y = (P["labels"] == "abnormal").astype(int) if tag == "shanghaitech" else np.array([0 if str(l).lower().startswith("normal") else 1 for l in P["labels"]])
    s = A["score"]; pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    picks = [("true alarm", i) for i in [i for i in pos[np.argsort(-s[pos])] if s[i] > 0][:2]] + [("false alarm", i) for i in [i for i in neg[np.argsort(-s[neg])] if s[i] > 0][:1]] \
        + [("missed anomaly", i) for i in [i for i in pos[np.argsort(s[pos])] if s[i] <= 0][:1]]
    if not picks: return
    fig, axes = plt.subplots(len(picks), 4, figsize=(16, 4.2 * len(picks))); axes = np.atleast_2d(axes)
    for r, (kind, i) in enumerate(picks):
        c = clip_slices(P, i); F = len(c["sfi"]); fr = read_frames(tag, str(P["names"][i]), [int(j) for j in c["sfi"]])
        frames = [fr[int(j)] for j in c["sfi"]]; k = int(MD["fold_of"][i]); m = dict(mu=MD["mu"][k], sd=MD["sd"][k], w=MD["w"][k], b=float(MD["b"][k]))
        cam, sc = gradcam_clip(M, frames, crop_feature(c["cemb"], c["cfpos"]), m); sgn = 1.0 if sc > 0 else -1.0
        top = np.sort(np.argsort(-(sgn * A["d_frame"][c["s0"]:c["s1"]]))[:4]); vmax = max(cam.max(), 1e-9)
        for q, f in enumerate(top):
            h, w = frames[f].shape[:2]; u = np.clip(upsample(cam[f], h, w) / vmax, 0, 1)
            heat = cv2.cvtColor(cv2.applyColorMap((u * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
            img = (0.55 * frames[f] + 0.45 * heat).astype(np.uint8)
            for j in np.where(c["cfpos"] == f)[0]:
                b = c["cbox"][j].astype(int); cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (255, 255, 255), max(1, w // 400))
            axes[r, q].imshow(img); axes[r, q].axis("off"); axes[r, q].set_title(f"frame {int(c['sfi'][f])}", fontsize=9)
        axes[r, 0].text(0, 1.16, f"{kind}: {P['names'][i]} | truth={P['labels'][i]} | score={float(A['score'][i]):+.2f} -> {'ANOMALY' if A['score'][i] > 0 else 'normal'}", transform=axes[r, 0].transAxes, fontsize=9, va="bottom")
    fig.suptitle(f"{title}: Grad-CAM (red = most evidence for the model's verdict; white boxes = tracked objects)", fontsize=11)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.01, hspace=0.45, wspace=0.03); fig.savefig(path, dpi=160); plt.close(fig)


if __name__ == "__main__":
    M = load_model()
    FIG_ONLY = os.environ.get("FIG_ONLY", "0") == "1"      # 1 = redraw only the example figures (fast); the score printed in them is the STORED Step 4b score
    for tag, title in [("shanghaitech", "ShanghaiTech (leave-one-scene-out)"), ("ucf_crime", "UCF-Crime (grouped CV)")]:
        if FIG_ONLY:
            P = dict(np.load(os.path.join(PARTS_DIR, f"{tag}_parts.npz"))); MD = np.load(os.path.join(B_DIR, f"{tag}_models.npz")); A = np.load(os.path.join(B_DIR, f"{tag}_attr.npz"))
        else:
            P, MD, A = run(tag, title, M)
        try: example_figure(tag, title, P, MD, A, M, os.path.join(OUT, f"{tag}_gradcam_examples.png")); print("figure saved")
        except Exception as e: print(f"[figure skipped: {type(e).__name__}: {e}]")
