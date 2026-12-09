# STEP 7c: does the re-run pipeline of Step 7a reproduce the stored clean features?  (CPU, seconds)
# Inputs: Step 7a output (contains shanghaitech_e2e_none.npz, _bars.npz, _timestamp.npz), Step 3c output (clip features), Step 4a output (shanghaitech_parts.npz).
import os, glob, numpy as np
def find(pat, must=None):
    hits = sorted(set(sum([glob.glob(os.path.join(r, "**", pat), recursive=True) for r in ["/kaggle/input", os.environ.get("RUN_ROOT", "./runs"), "."]], [])))
    if must: hits = [h for h in hits if must in h] or hits
    print(f"  {pat}: {hits[0] if hits else 'NOT FOUND'}"); return hits[0] if hits else None
ref = np.load(find("shanghaitech_step2b.npz", "clip"), allow_pickle=True); P = np.load(find("shanghaitech_parts.npz"), allow_pickle=True)
names = ref["names"].astype(str); assert (P["names"].astype(str) == names).all()
n_clean = np.diff(P["crop_ptr"]); idx = {n: i for i, n in enumerate(names)}
def rel(a, b): return np.linalg.norm(a - b) / np.linalg.norm(b) if np.linalg.norm(b) > 0 else float("nan")
z = np.load(find("shanghaitech_e2e_none.npz"), allow_pickle=True); nm = z["names"].astype(str); j = [idx[n] for n in nm]
print(f"\nUNEDITED clips re-run through detector, tracker and encoder ({len(nm)} clips) versus the stored clean features:")
print(f"  scene feature relative difference: mean {np.mean([rel(z['scene'][i], ref['scene'][j[i]]) for i in range(len(nm))]):.4f}")
print(f"  crop feature relative difference:  mean {np.mean([rel(z['crop'][i], ref['crop'][j[i]]) for i in range(len(nm))]):.4f}, per clip {[round(rel(z['crop'][i], ref['crop'][j[i]]), 3) for i in range(len(nm))]}")
print(f"  number of crops: re-run {z['n_crops'].tolist()} | stored {n_clean[j].tolist()}")
for e in ["bars", "timestamp"]:
    q = np.load(find(f"shanghaitech_e2e_{e}.npz"), allow_pickle=True); assert (q["names"].astype(str) == names).all()
    d = np.array([rel(q["crop"][i], ref["crop"][i]) for i in range(len(names))])
    print(f"\nEDIT '{e}' (199 clips): crops per clip: stored clean mean {n_clean.mean():.1f}, edited mean {q['n_crops'].mean():.1f}; share of clips whose number of crops changed {100 * np.mean(q['n_crops'] != n_clean):.1f}%; "
          f"crop feature relative change mean {np.nanmean(d):.3f}, median {np.nanmedian(d):.3f}; clips with fewer crops {int((q['n_crops'] < n_clean).sum())}, more {int((q['n_crops'] > n_clean).sum())}")
