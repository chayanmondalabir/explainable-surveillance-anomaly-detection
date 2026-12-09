# STEP 13: video-level-supervised temporal pooling and multiple-instance heads on the SAME frozen CLIP features and the SAME folds.
# Every head sees the same 16 frame tokens of a clip (the stored CLIP scene embedding of the frame, and for the "scene + crops" input also the mean CLIP embedding of the tracked crops of that frame,
# zero if the frame has none, plus a flag), is trained with the clip label only, and gives one clip score; an alert is raised when the score is above 0.
#   H0  mean and standard deviation over the frames + linear classifier   (our recipe of Section 3.5, trained on clean frames, no edited copies, so that all heads have the same training data)
#   H1  mean over the frames + linear classifier
#   H2  top-k multiple-instance head:  a linear score per frame, clip score = mean of the k = 4 highest frame scores (the readout of Sultani et al. with max replaced by top-k, as in RTFM-style training)
#   H3  attention-based multiple-instance head (gated attention pooling of Ilse et al., 64 hidden units), clip score = linear function of the attention-weighted frame embedding
#   H4  temporal transformer head: linear projection to 128, learned positions, one transformer encoder layer (2 heads), masked mean over frames, linear score
# Folds: ShanghaiTech leave-one-scene-out (13 folds); UCF-Crime duplicate-grouped five-fold (StratifiedGroupKFold, seed 42), exactly as in the paper.  Hyper-parameters (L2 strength) chosen by inner
# three-fold CV on the training part only; each head is trained with 3 seeds and the scores of the seeds are averaged.  Intervals: bootstrap over scenes / duplicate groups, the same resamples for all heads.
# Inputs: Step 4a output (parts), Step 2b output (for the UCF duplicate groups).   CPU is enough (about 20-40 minutes); a GPU is used if present.
import os, sys, time, warnings
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
warnings.filterwarnings("ignore")
# ---------------- PATHS (each can be overridden with an environment variable of the same name) ----------------
RUN_ROOT = os.environ.get("RUN_ROOT", "./runs")
PARTS_DIR = f"{RUN_ROOT}/step4a"
VIT_FEAT_DIR = f"{RUN_ROOT}/step2b/step2b_features"
OUT = os.environ.get("OUT_DIR", f"{RUN_ROOT}/step13")
TAGS = os.environ.get("TAGS", "shanghaitech,ucf_crime").split(",")
N_BOOT = int(os.environ.get("N_BOOT", 1000)); SEEDS = [0, 1, 2]; EPOCHS = int(os.environ.get("EPOCHS", 100)); MARGIN = 0.010
# --------------------------------------
os.makedirs(OUT, exist_ok=True); K = 16; D = 768; dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device:", dev)
LAMS = [1e-3, 1e-2, 1e-1]

def build_tokens(P):
    n = len(P["names"]); T = np.zeros((n, K, 2 * D + 1), np.float32); Mk = np.zeros((n, K), bool)
    for i in range(n):
        s0, s1, c0, c1 = P["scene_ptr"][i], P["scene_ptr"][i + 1], P["crop_ptr"][i], P["crop_ptr"][i + 1]
        S = P["scene_emb"][s0:s1]; ce = P["crop_emb"][c0:c1]; fp = P["crop_fpos"][c0:c1]; m = min(len(S), K); T[i, :m, :D] = S[:m]; Mk[i, :m] = True
        for f in range(m):
            sel = fp == f
            if sel.any(): T[i, f, D:2 * D] = ce[sel].mean(0); T[i, f, 2 * D] = 1.0
    return T, Mk

def pooled(T, Mk, cols, std=True):
    out = []
    for t, m in zip(T[:, :, cols], Mk):
        v = t[m]; out.append(np.concatenate([v.mean(0), v.std(0)]) if std else v.mean(0))
    return np.array(out)

# ------------------------------------------------------------------ neural heads
class TopK(nn.Module):
    def __init__(s, d, k=4): super().__init__(); s.lin = nn.Linear(d, 1); s.k = k
    def forward(s, x, m):
        sc = s.lin(x).squeeze(-1).masked_fill(~m, -1e9); k = min(s.k, K); top = sc.topk(k, dim=1).values; valid = (top > -1e8).float()
        return (top * valid).sum(1) / valid.sum(1).clamp(min=1)
class ABMIL(nn.Module):
    def __init__(s, d, h=64): super().__init__(); s.V = nn.Linear(d, h); s.U = nn.Linear(d, h); s.w = nn.Linear(h, 1); s.out = nn.Linear(d, 1)
    def forward(s, x, m):
        a = s.w(torch.tanh(s.V(x)) * torch.sigmoid(s.U(x))).squeeze(-1).masked_fill(~m, -1e9); a = torch.softmax(a, 1); return s.out((a.unsqueeze(-1) * x).sum(1)).squeeze(-1)
class TemporalTF(nn.Module):
    def __init__(s, d, h=128):
        super().__init__(); s.proj = nn.Linear(d, h); s.pos = nn.Parameter(torch.zeros(1, K, h)); layer = nn.TransformerEncoderLayer(h, 2, 256, dropout=0.1, batch_first=True); s.enc = nn.TransformerEncoder(layer, 1); s.out = nn.Linear(h, 1)
    def forward(s, x, m):
        z = s.enc(s.proj(x) + s.pos, src_key_padding_mask=~m); mf = m.float().unsqueeze(-1); return s.out((z * mf).sum(1) / mf.sum(1).clamp(min=1)).squeeze(-1)
HEADS = {"H2 top-k MIL": TopK, "H3 attention MIL": ABMIL, "H4 temporal transformer": TemporalTF}

def fit_predict_nn(cls, Xtr, Mtr, ytr, Xte, Mte, lam, seed, return_model=False):
    torch.manual_seed(seed); np.random.seed(seed)
    mu = (Xtr * Mtr[..., None]).sum((0, 1)) / Mtr.sum(); var = (((Xtr - mu) ** 2) * Mtr[..., None]).sum((0, 1)) / Mtr.sum(); sd = np.sqrt(var) + 1e-6
    f = lambda X: torch.tensor((X - mu) / sd, dtype=torch.float32, device=dev)
    xt, xe = f(Xtr), f(Xte); mt = torch.tensor(Mtr, device=dev); me = torch.tensor(Mte, device=dev); yt = torch.tensor(ytr, dtype=torch.float32, device=dev)
    net = cls(Xtr.shape[-1]).to(dev); opt = torch.optim.Adam(net.parameters(), lr=1e-3); posw = torch.tensor((1 - ytr).sum() / max(ytr.sum(), 1), dtype=torch.float32, device=dev)
    for ep in range(EPOCHS):
        net.train(); opt.zero_grad(); lo = F.binary_cross_entropy_with_logits(net(xt, mt), yt, pos_weight=posw)
        lo = lo + lam * sum((p ** 2).sum() for n_, p in net.named_parameters() if p.dim() > 1); lo.backward(); opt.step()
    net.eval()
    with torch.no_grad(): out = net(xe, me).cpu().numpy()
    return (out, sum(p.numel() for p in net.parameters())) if return_model else out

def lr_scores(Xtr, ytr, gtr, Xte):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))
    gs = GridSearchCV(pipe, {"logisticregression__C": [0.001, 0.01, 0.1]}, cv=GroupKFold(3), scoring="f1_macro", n_jobs=-1).fit(Xtr, ytr, groups=gtr); return gs.decision_function(Xte)

def choose_lam(cls, Xtr, Mtr, ytr, gtr):
    best, bs = LAMS[0], -1
    for lam in LAMS:
        sc = []
        for a, b in GroupKFold(3).split(Xtr, ytr, gtr):
            if len(np.unique(ytr[a])) < 2 or len(np.unique(ytr[b])) < 2: continue
            sc.append(roc_auc_score(ytr[b], fit_predict_nn(cls, Xtr[a], Mtr[a], ytr[a], Xtr[b], Mtr[b], lam, 0)))
        if sc and np.mean(sc) > bs: best, bs = lam, np.mean(sc)
    return best

def boot_idx(y, g, n=N_BOOT, seed=0):
    ug = np.unique(g); by = {u: np.where(g == u)[0] for u in ug}; rng = np.random.RandomState(seed); out = []
    while len(out) < n:
        ii = np.concatenate([by[u] for u in rng.choice(ug, len(ug))])
        if 0 < y[ii].sum() < len(ii): out.append(ii)
    return out
def run(tag, T, Mk, y, groups, splitter, tidx):
    folds = list(splitter.split(T, y, groups)); idx = boot_idx(y, groups); res = {}; npar = {}; tms = {}
    for inp, cols in [("scene", list(range(D))), ("scene + crops", list(range(2 * D + 1)))]:
        X = T[:, :, cols]; print(f"\n---- {tag} | input: {inp} ({X.shape[-1]} numbers per frame) ----")
        S = {h: np.zeros(len(y)) for h in ["H0 mean+std, linear [paper]", "H1 mean, linear", *HEADS]}; seeds_auc = {h: [] for h in HEADS}
        Pstd = pooled(T, Mk, cols, True); Pmean = pooled(T, Mk, cols, False)
        for fi, (tr, te) in enumerate(folds):
            t0 = time.time()
            S["H0 mean+std, linear [paper]"][te] = lr_scores(Pstd[tr], y[tr], tr, Pstd[te]); S["H1 mean, linear"][te] = lr_scores(Pmean[tr], y[tr], tr, Pmean[te])
            for h, cls in HEADS.items():
                lam = choose_lam(cls, X[tr], Mk[tr], y[tr], tr if tag == "shanghaitech" else groups[tr]); outs = []
                for sd in SEEDS:
                    o, npar[h] = fit_predict_nn(cls, X[tr], Mk[tr], y[tr], X[te], Mk[te], lam, sd, True); outs.append(o)
                S[h][te] = np.mean(outs, 0)
            print(f"   fold {fi + 1}/{len(folds)} done in {time.time() - t0:.0f}s")
        base = "H0 mean+std, linear [paper]"; a_base = [roc_auc_score(y[ii], S[base][ii]) for ii in idx]
        for h, s in S.items():
            a = roc_auc_score(y, s); ab = [roc_auc_score(y[ii], s[ii]) for ii in idx]; lo, hi = np.percentile(ab, [2.5, 97.5]); d = np.array(ab) - np.array(a_base); dl, dh = np.percentile(d, [2.5, 97.5]); df = a - roc_auc_score(y, S[base])
            verdict = "reference" if h == base else ("retained" if dl > -MARGIN else ("worse" if dh < 0 else ("higher" if dl > 0 else "inconclusive")))
            if h != base and dl > 0: verdict = "higher"
            pred = (s > 0).astype(int); ba = balanced_accuracy_score(y, pred); fpr = ((pred == 1) & (y == 0)).sum() / max((y == 0).sum(), 1); tpr = ((pred == 1) & (y == 1)).sum() / max((y == 1).sum(), 1)
            res[(inp, h)] = dict(dataset=tag, input=inp, head=h, auc=a, ci_lo=lo, ci_hi=hi, diff_to_paper_recipe=df, diff_lo=dl, diff_hi=dh, verdict=verdict, balanced_acc_at_0=ba, fpr_at_0=fpr, tpr_at_0=tpr, alerts=int(pred.sum()), parameters=npar.get(h, np.nan))
            print(f"   {h:<30} AUC {a:.4f} ({lo:.4f}-{hi:.4f}) | vs paper recipe {df:+.4f} ({dl:+.4f} to {dh:+.4f}) {verdict:<12} | bal. acc {ba:.3f} | false alarms {100 * fpr:4.1f}% | detections {100 * tpr:4.1f}% | alerts {int(pred.sum())} | parameters {npar.get(h, '-')}")
        pd.DataFrame({"clip": [str(n) for n in tidx], "label": y, **{f"{inp} | {h}": s for h, s in S.items()}}).to_csv(os.path.join(OUT, f"{tag}_scores_{inp.replace(' + ', '_')}.csv"), index=False)
    pd.DataFrame(list(res.values())).to_csv(os.path.join(OUT, f"{tag}_heads.csv"), index=False)

if __name__ == "__main__":
    for tag in TAGS:
        P = dict(np.load(os.path.join(PARTS_DIR, f"{tag}_parts.npz"), allow_pickle=True)); T, Mk = build_tokens(P); names = [str(n) for n in P["names"]]
        if tag == "shanghaitech":
            y = (P["labels"] == "abnormal").astype(int); g = np.array([n.split("_")[0] for n in names]); run(tag, T, Mk, y, g, GroupKFold(len(set(g))), names)
        else:
            v = np.load(os.path.join(VIT_FEAT_DIR, "ucf_crime_step2b.npz"), allow_pickle=True); assert [str(n) for n in v["names"]] == names
            Z = v["scene"][:, :768]; Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9); Sm = Z @ Z.T; np.fill_diagonal(Sm, 0); _, g = connected_components(csr_matrix(Sm > 0.97), directed=False)
            y = np.array([0 if str(l).lower().startswith("normal") else 1 for l in P["labels"]]); run(tag, T, Mk, y, g, StratifiedGroupKFold(5, shuffle=True, random_state=42), names)
    print(f"\nSaved CSV files in {OUT}\n\n================ END OF SUMMARY ================")
