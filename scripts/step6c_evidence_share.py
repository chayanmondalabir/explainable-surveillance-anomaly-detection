# STEP 6c: how the "object share" of Section 5.5 is computed, with every numerator, denominator and clip count.
#          CPU only, about one minute.  Inputs: Step 4a output (*_parts.npz) and Step 4b output (*_models.npz, *_attr.npz).
#
# For every clip it recomputes, with the stored final models and features, the three parts of the clip score
#     score = scene part + object part + baseline            (logit units)
# exactly as Step 4b does (scene part = first 1536 standardised features x weights, object part = the last 1536, baseline = intercept),
# checks that the parts add up to the stored Step 4b score, and then reports the object share in FOUR ways, so that the one used in the paper is explicit:
#   A  mean over clips of  |object| / (|scene| + |object|)          <- what the paper reports (a mean of per-clip ratios)
#   B  mean|object| / (mean|scene| + mean|object|)                  (ratio of means of the absolute values)
#   C  mean(signed object) / (mean(signed scene) + mean(signed object))  (the ratio of the two displayed signed means)
#   D  median over clips of the per-clip ratio
# It also writes one row per clip (evidence_per_clip.csv) and prints the stored score of clip 03_0032.
import os, glob, sys, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

OUT = os.environ.get("OUT", "/kaggle/working/step6c" if os.path.exists("/kaggle") else "./step6c")
os.makedirs(OUT, exist_ok=True)
D = 768


def find(name):
    hits = []
    for r in ["/kaggle/input", os.environ.get("RUN_ROOT", "./runs"), "."]:
        hits += glob.glob(os.path.join(r, "**", name), recursive=True)
    hits = sorted(set(hits)); print(f"  {name}: {hits[0] if hits else 'NOT FOUND'}" + (f"  (+{len(hits)-1} other)" if len(hits) > 1 else ""))
    if not hits: sys.exit(f"{name} not found: attach the Step 4a and Step 4b outputs.")
    return hits[0]


def mean_std(m):
    return np.concatenate([m.mean(0), m.std(0)]) if len(m) > 1 else np.concatenate([m.mean(0), np.zeros(m.shape[1])])


def featurize(scene, cemb, cfpos):                      # identical to Step 4b, no removal
    sf = mean_std(scene)
    if len(cfpos) == 0: cf = np.zeros(2 * scene.shape[1])
    else: cf = mean_std(np.stack([cemb[cfpos == f].mean(0) for f in np.unique(cfpos)]))
    return np.concatenate([sf, cf])


def clip_slices(P, i):
    s0, s1, c0, c1 = P["scene_ptr"][i], P["scene_ptr"][i + 1], P["crop_ptr"][i], P["crop_ptr"][i + 1]
    return dict(scene=P["scene_emb"][s0:s1], cemb=P["crop_emb"][c0:c1], cfpos=P["crop_fpos"][c0:c1])


rows = []; summ = []
for tag, ds in [("shanghaitech", "ShanghaiTech"), ("ucf_crime", "UCF-Crime")]:
    print(f"\n===== {ds} =====")
    P = dict(np.load(find(f"{tag}_parts.npz"), allow_pickle=True)); MD = np.load(find(f"{tag}_models.npz"), allow_pickle=True); A = np.load(find(f"{tag}_attr.npz"), allow_pickle=True)
    names = P["names"].astype(str); assert (MD["names"].astype(str) == names).all() and (A["names"].astype(str) == names).all()
    n = len(names); sp = np.zeros(n); cp = np.zeros(n); bb = np.zeros(n); ncrop = np.zeros(n, int); stored = A["score"].astype(float)
    for i in range(n):
        c = clip_slices(P, i); k = int(MD["fold_of"][i])
        x = featurize(c["scene"], c["cemb"], c["cfpos"]); z = (x - MD["mu"][k]) / MD["sd"][k] * MD["w"][k]
        sp[i] = z[:2 * D].sum(); cp[i] = z[2 * D:].sum(); bb[i] = float(MD["b"][k]); ncrop[i] = len(c["cemb"])
    tot = sp + cp + bb
    print(f"  check: recomputed score - stored Step 4b score: max |difference| = {np.abs(tot - stored).max():.5f}, mean = {np.abs(tot - stored).mean():.5f}")
    sg = np.where(stored > 0, 1.0, -1.0)
    ratio = np.abs(cp) / (np.abs(sp) + np.abs(cp))
    for i in range(n): rows.append(dict(dataset=ds, clip=names[i], n_crops=int(ncrop[i]), scene_part=sp[i], object_part=cp[i], baseline=bb[i], recomputed_score=tot[i], stored_score=stored[i],
                                        predicted="anomaly" if sg[i] > 0 else "normal", object_ratio=ratio[i]))

    def block(label, m):
        if m.sum() == 0: return
        a = dict(dataset=ds, subset=label, n_clips=int(m.sum()),
                 mean_signed_scene=np.mean((sg * sp)[m]), mean_signed_object=np.mean((sg * cp)[m]), mean_signed_baseline=np.mean((sg * bb)[m]),
                 mean_abs_scene=np.mean(np.abs(sp)[m]), mean_abs_object=np.mean(np.abs(cp)[m]),
                 A_mean_of_clip_ratios=100 * np.mean(ratio[m]), B_ratio_of_mean_abs=100 * np.mean(np.abs(cp)[m]) / (np.mean(np.abs(sp)[m]) + np.mean(np.abs(cp)[m])),
                 C_ratio_of_signed_means=100 * np.mean((sg * cp)[m]) / (np.mean((sg * sp)[m]) + np.mean((sg * cp)[m])), D_median_of_clip_ratios=100 * np.median(ratio[m]),
                 share_of_clips_object_part_pushes_toward_verdict=100 * np.mean((sg * cp)[m] > 0))
        summ.append(a)
    block("all clips", np.ones(n, bool)); block("predicted anomaly (alerts)", sg > 0); block("predicted normal", sg < 0); block("clips with at least one crop", ncrop > 0)
    print(f"  clips: {n}; with no crop at all: {(ncrop == 0).sum()}; predicted anomaly: {(sg > 0).sum()}")
    if tag == "shanghaitech":
        for nm in names:
            if "03_0032" in nm:
                i = list(names).index(nm); print(f"  clip {nm}: stored Step 4b score {stored[i]:+.5f}  (= scene {sp[i]:+.3f} + objects {cp[i]:+.3f} + baseline {bb[i]:+.3f}; recomputed {tot[i]:+.5f})")

pd.DataFrame(rows).to_csv(f"{OUT}/evidence_per_clip.csv", index=False)
S = pd.DataFrame(summ); S.to_csv(f"{OUT}/evidence_share_summary.csv", index=False)
print("\n\n================ SUMMARY ================")
pd.set_option("display.width", 250)
print(S.round(3).T.to_string())
print("Saved to", OUT)
