# STEP 10b: analysis of the pixel-level masking test (CPU only).  Input: the CSV files of Step 10a.
# Tables: (1) whole tracks: attribution vs box size vs detector confidence vs random, and the two controls, by outcome stratum
#         (2) the same, normalised by the starting margin, and by margin tertile  (3) whole track vs single crop  (4) agreement with the feature-level deletion
# Intervals: bootstrap over scenes (ShanghaiTech) or near-duplicate groups (UCF-Crime), 2000 resamples; differences are paired within clip.
import os, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
warnings.filterwarnings("ignore")
RUN_ROOT = os.environ.get("RUN_ROOT", "./runs")
IN_DIR = os.environ.get("IN_DIR", f"{RUN_ROOT}/step10a")
PARTS_DIR = f"{RUN_ROOT}/step4a"
VIT_FEAT_DIR = f"{RUN_ROOT}/step2b/step2b_features"
OUT = os.environ.get("OUT_DIR", f"{RUN_ROOT}/step10b")
TAGS = os.environ.get("TAGS", "shanghaitech,ucf_crime").split(",")
N_BOOT = int(os.environ.get("N_BOOT", 2000))
os.makedirs(OUT, exist_ok=True)

def boot_ci(vals, clusters, n=N_BOOT, seed=11):
    vals = np.asarray(vals, float); ok = ~np.isnan(vals); vals, clusters = vals[ok], np.asarray(clusters)[ok]
    if len(vals) < 3: return np.nan, np.nan
    rng = np.random.RandomState(seed); uc = np.unique(clusters); ix = {c: np.where(clusters == c)[0] for c in uc}; out = []
    for _ in range(n):
        idx = np.concatenate([ix[c] for c in uc[rng.randint(0, len(uc), len(uc))]]); out.append(vals[idx].mean())
    return np.percentile(out, 2.5), np.percentile(out, 97.5)
def f(v, d=2): return "  nan" if v is None or np.isnan(v) else f"{v:.{d}f}"
def fc(x, lo, hi, d=2): return f"{x:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"

def wide(rows, y, groups, fill):
    r = rows[rows["fill"].isin([fill, "none"])]; out = {}
    def pick(method): return r[r["method"] == method].groupby("clip").agg(drop=("drop", "mean"), flip=("flip", "mean"), lost=("frames_lost", "mean"), feat=("feat_drop", "mean"))
    base = r[r["method"] == "track attribution"].groupby("clip").agg(s0=("s0", "first"), idx=("idx", "first"))
    W = base.copy()
    for key, meth in [("attr", "track attribution"), ("size", "track box size"), ("conf", "track detector confidence"), ("rand", "track random"), ("region", "region control"), ("noop", "no-mask re-encoding"), ("cattr", "crop attribution"), ("crand", "crop random")]:
        p = pick(meth); W[f"{key}_drop"] = p["drop"]; W[f"{key}_flip"] = p["flip"]; W[f"{key}_lost"] = p["lost"]; W[f"{key}_feat"] = p["feat"]
    W["y"] = [y[c] for c in W.index]; W["g"] = [groups[c] for c in W.index]; W["margin"] = W["s0"].abs(); W["alert"] = W["s0"] > 0
    return W.dropna(subset=["attr_drop", "rand_drop"])

def strata(W):
    return {"all alerts": W[W["alert"]], "true alarms (alert, anomalous)": W[W["alert"] & (W["y"] == 1)], "false alarms (alert, normal)": W[W["alert"] & (W["y"] == 0)],
            "missed anomalies (no alert, anomalous)": W[~W["alert"] & (W["y"] == 1)], "true negatives (no alert, normal)": W[~W["alert"] & (W["y"] == 0)]}

def analyse(tag, rows, y, groups):
    for fill in ["gray", "inpaint"]:
        W = wide(rows, y, groups, fill); print(f"\n================ {tag} | fill = {fill} | {len(W)} clips (with >=2 tracks) ================")
        nz = W["noop_drop"].dropna(); print(f"re-encoding noise (no mask): mean drop {nz.mean():+.3f}, mean |drop| {nz.abs().mean():.3f} logits")
        print("\n(1) WHOLE-TRACK MASKING: mean drop of the confidence in the direction of the verdict (logits) | flip rate (%) of the verdict")
        print(f"{'stratum':<42}{'n':>5}  {'attribution':>13}{'box size':>13}{'det. conf.':>13}{'random':>13}{'region ctrl':>13}")
        res = []
        for sname, S in strata(W).items():
            if len(S) == 0: continue
            print(f"{sname:<42}{len(S):>5}  " + "".join(f"{S[k + '_drop'].mean():>7.2f}|{100 * S[k + '_flip'].mean():>4.0f}%" for k in ["attr", "size", "conf", "rand", "region"]))
            if len(S) >= 8:
                for other in ["rand", "size", "conf", "region"]:
                    d = S["attr_drop"] - S[other + "_drop"]; lo, hi = boot_ci(d.values, S["g"].values)
                    print(f"{'':<47}attribution minus {other:<7}: {fc(d.mean(), lo, hi)}")
                    res.append(dict(dataset=tag, fill=fill, stratum=sname, n=len(S), contrast=f"attribution - {other}", diff=d.mean(), lo=lo, hi=hi))
        A = W[W["alert"]]
        print("\n(2) STARTING MARGIN (alerts): normalised drop = drop / starting score (share of the margin that is removed)")
        for k in ["attr", "size", "conf", "rand", "region"]: print(f"  {k:<8} mean normalised drop {(A[k + '_drop'] / A['margin']).mean():.2f} | median {(A[k + '_drop'] / A['margin']).median():.2f}")
        d = (A["attr_drop"] - A["rand_drop"]) / A["margin"]; lo, hi = boot_ci(d.values, A["g"].values); print(f"  attribution minus random, normalised: {fc(d.mean(), lo, hi)}")
        if len(A) >= 9:
            q = pd.qcut(A["margin"], 3, labels=["low margin", "middle", "high margin"], duplicates="drop")
            for lab, S in A.groupby(q):
                dd = (S["attr_drop"] - S["rand_drop"]) / S["margin"]; lo, hi = boot_ci(dd.values, S["g"].values)
                print(f"  {lab:<12} n={len(S):3d} margin {S['margin'].min():.2f}-{S['margin'].max():.2f} | flip: attribution {100 * S['attr_flip'].mean():3.0f}% random {100 * S['rand_flip'].mean():3.0f}% | normalised drop attribution {(S['attr_drop'] / S['margin']).mean():.2f} random {(S['rand_drop'] / S['margin']).mean():.2f} | difference {fc(dd.mean(), lo, hi)}")
        print("\n(3) WHOLE TRACK vs SINGLE CROP (alerts)")
        B = A.dropna(subset=["cattr_drop", "crand_drop"])
        for k, lab in [("attr", "top track (attribution)"), ("cattr", "top crop (attribution)"), ("rand", "random track"), ("crand", "random crop")]: print(f"  {lab:<26} mean drop {B[k + '_drop'].mean():.2f} | flip {100 * B[k + '_flip'].mean():.0f}% | frames losing all crops {B[k + '_lost'].mean():.2f}")
        d = B["attr_drop"] - B["cattr_drop"]; lo, hi = boot_ci(d.values, B["g"].values); print(f"  top track minus top crop: {fc(d.mean(), lo, hi)}")
        d = B["cattr_drop"] - B["crand_drop"]; lo, hi = boot_ci(d.values, B["g"].values); print(f"  top crop minus random crop: {fc(d.mean(), lo, hi)}")
        print("\n(4) CHANGE IN FRAME POOLING (alerts): attribution-top track, drop by whether any frame loses all its crops")
        for lab, S in [("no frame loses its crops", A[A["attr_lost"] == 0]), ("at least one frame loses its crops", A[A["attr_lost"] > 0])]:
            if len(S): print(f"  {lab:<36} n={len(S):3d} | attribution {S['attr_drop'].mean():.2f} | random {S['rand_drop'].mean():.2f} | difference {S['attr_drop'].mean() - S['rand_drop'].mean():+.2f}")
        rr = rows[(rows["fill"] == fill) & rows["feat_drop"].notna() & (rows["s0"] > 0)]
        if len(rr) > 10:
            rho = spearmanr(rr["feat_drop"], rr["drop"]).correlation; print(f"\n(5) AGREEMENT with the feature-level change of Step 4b (alerts, all track and crop items, n={len(rr)}): Spearman rho = {rho:.2f}")
            for meth in ["track attribution", "crop attribution"]:
                s_ = rr[rr["method"] == meth]; print(f"  {meth:<20} feature-level {s_['feat_drop'].mean():.2f} vs pixel-level {s_['drop'].mean():.2f}")
        pd.DataFrame(res).to_csv(os.path.join(OUT, f"{tag}_{fill}_contrasts.csv"), index=False)

if __name__ == "__main__":
    for tag in TAGS:
        rows = pd.read_csv(os.path.join(IN_DIR, f"{tag}_patch_masking.csv")); P = np.load(os.path.join(PARTS_DIR, f"{tag}_parts.npz"))
        names = [str(n) for n in P["names"]]
        if tag == "shanghaitech":
            y = {n: int(l == "abnormal") for n, l in zip(names, P["labels"])}; groups = {n: n.split("_")[0] for n in names}
        else:
            v = np.load(os.path.join(VIT_FEAT_DIR, "ucf_crime_step2b.npz")); Z = v["scene"][:, :768]; Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9); Sm = Z @ Z.T; np.fill_diagonal(Sm, 0)
            _, ug = connected_components(csr_matrix(Sm > 0.97), directed=False); assert [str(n) for n in v["names"]] == names
            y = {n: int(not str(l).lower().startswith("normal")) for n, l in zip(names, P["labels"])}; groups = {n: int(g) for n, g in zip(names, ug)}
        analyse(tag, rows, y, groups)
