"""
Export the machine-readable release tables (small CSV/JSON files) from the saved outputs of Steps 2b, 4a and 4b.

What it writes to $OUT (default ./release), for each dataset (shanghaitech, ucf_crime):

  clips_<tag>.csv               one row per clip: identifier, label, class or scene, duplicate group,
                                outer fold, number of sampled frames, number of confirmed crops and tracks
  splits_outer_<tag>.csv        long format (fold, clip, role = train/test) for every outer fold
  splits_inner_<tag>.csv        inner 3-fold assignment of the training clips of every outer fold
                                (GroupKFold(3) over clip index; the edited copies of a clip stay together)
  oof_scores_<tag>.csv          out-of-fold score of the final model, decision (score > 0) and its decomposition
                                into scene part, object part and bias; crop and track counts
  deletion_trajectories_<tag>.csv   long format: clip, ordering, deleted fraction, confidence drop (logit units)
  near_duplicate_groups_ucf_crime.csv   members of every duplicate group and the pairs with cosine > 0.97
  model_coefficients_<tag>.npz  per-fold standardiser (mu, sd), weights w and bias b of the final model
  inner_selection_<tag>.csv     (only with --refit) the regularisation C chosen by the inner search in every outer fold
  MANIFEST.json                 file list with SHA-256 checksums, row counts and the consistency checks that were run

Nothing here contains video frames. Clip identifiers point to the original benchmarks.

Inputs (override with the environment variables PARTS_DIR, MODELS_DIR, VIT_FEAT_DIR, PERT_DIR):
  $PARTS_DIR/<tag>_parts.npz            Step 4a
  $MODELS_DIR/<tag>_models.npz          Step 4b
  $MODELS_DIR/<tag>_attr.npz            Step 4b
  $MODELS_DIR/<tag>_deletion_arrays.npz Step 4b
  $VIT_FEAT_DIR/ucf_crime_step2b.npz    Step 2b (only to rebuild the UCF-Crime duplicate groups)
  $PERT_DIR/<tag>_perturbed.npz         Step 3d-b (only with --refit)

Usage
-----
    python scripts/export_release_tables.py                 # tables only (a few seconds)
    python scripts/export_release_tables.py --refit         # also re-fit the 13 + 5 final models, check that they
                                                            # equal the saved ones and record the chosen C
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

PARTS_DIR = os.environ.get("PARTS_DIR", "./runs/step4a")
MODELS_DIR = os.environ.get("MODELS_DIR", "./runs/step4b")
VIT_FEAT_DIR = os.environ.get("VIT_FEAT_DIR", "./runs/step2b_features")
PERT_DIR = os.environ.get("PERT_DIR", "./runs/step3d_clip_shortcut")
D = 768
FRACS = [0.1, 0.2, 0.3, 0.5]
DELETION_KEYS = ["attribution_(ours)", "box_size", "detector_confidence", "random", "least_important"]
P_KEYS = {"bars": "pert::add black bars (12% top+bottom)", "timestamp": "pert::add fake timestamp",
          "strip": "pert::strip existing black borders"}
PERTS = {"shanghaitech": ["bars", "timestamp"], "ucf_crime": ["bars", "timestamp", "strip"]}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mean_std(m):
    return np.concatenate([m.mean(0), m.std(0)]) if len(m) > 1 else np.concatenate([m.mean(0), np.zeros(m.shape[1])])


def featurize(scene, cemb, cfpos):
    """Clip feature of the final model: mean+std of the scene embeddings, mean+std of the per-frame mean crop embedding."""
    sf = mean_std(scene)
    if len(cemb) == 0:
        return np.concatenate([sf, np.zeros(2 * scene.shape[1])])
    cf = mean_std(np.stack([cemb[cfpos == f].mean(0) for f in np.unique(cfpos)]))
    return np.concatenate([sf, cf])


def clip_slices(P, i):
    s0, s1, c0, c1 = P["scene_ptr"][i], P["scene_ptr"][i + 1], P["crop_ptr"][i], P["crop_ptr"][i + 1]
    return dict(scene=P["scene_emb"][s0:s1], cemb=P["crop_emb"][c0:c1], cfpos=P["crop_fpos"][c0:c1], tid=P["crop_track"][c0:c1])


def ucf_groups(vit_path, names):
    v = np.load(vit_path, allow_pickle=True)
    assert (v["names"].astype(str) == names).all(), "clip order differs between Step 2b and Step 4a"
    Z = v["scene"][:, :D]
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
    S = Z @ Z.T
    np.fill_diagonal(S, 0)
    groups = connected_components(csr_matrix(S > 0.97), directed=False)[1]
    return groups, S


def build(tag, args, manifest):
    out = args.out
    P = dict(np.load(os.path.join(PARTS_DIR, f"{tag}_parts.npz"), allow_pickle=True))
    M = np.load(os.path.join(MODELS_DIR, f"{tag}_models.npz"), allow_pickle=True)
    A = np.load(os.path.join(MODELS_DIR, f"{tag}_attr.npz"), allow_pickle=True)
    names = P["names"].astype(str)
    n = len(names)
    assert (M["names"].astype(str) == names).all() and (A["names"].astype(str) == names).all(), "clip order differs between steps"
    checks = {}

    # ---- labels, classes, groups -------------------------------------------------------------
    if tag == "shanghaitech":
        y = (P["labels"].astype(str) == "abnormal").astype(int)
        scene = np.array([nm.split("_")[0] for nm in names])
        group = scene
        cls = np.array([""] * n)
    else:
        y = np.array([0 if str(l).lower().startswith("normal") else 1 for l in P["labels"]])
        g, S = ucf_groups(os.path.join(VIT_FEAT_DIR, "ucf_crime_step2b.npz"), names)
        group = np.array([f"G{k:04d}" for k in g])
        scene = np.array([""] * n)
        cls = np.array([nm.split("/")[0] for nm in names])
    fold_of = M["fold_of"].astype(int)
    K = int(fold_of.max()) + 1

    # ---- re-create the outer split and check it equals the stored one -----------------------------
    if tag == "shanghaitech":
        splitter = GroupKFold(len(set(group)))
        split_groups = group
    else:
        splitter = StratifiedGroupKFold(5, shuffle=True, random_state=42)
        split_groups = np.array([int(s[1:]) for s in group])
    rebuilt = np.full(n, -1)
    for k, (_, te) in enumerate(splitter.split(np.zeros(n), y, split_groups)):
        rebuilt[te] = k
    checks["outer_split_rebuilt_equals_stored"] = bool((rebuilt == fold_of).all())
    if not checks["outer_split_rebuilt_equals_stored"]:
        print(f"[{tag}] WARNING: rebuilt outer folds differ from the stored ones (scikit-learn version?). The STORED folds are exported.")

    # ---- per-clip counts and score decomposition ----------------------------------------------
    n_frames, n_crops, n_tracks = [], [], []
    s_scene, s_obj, s_bias, s_re = [], [], [], []
    for i in range(n):
        c = clip_slices(P, i)
        n_frames.append(len(c["scene"]))
        n_crops.append(len(c["cemb"]))
        n_tracks.append(len(set(c["tid"].tolist())) if len(c["cemb"]) else 0)
        x = featurize(c["scene"], c["cemb"], c["cfpos"])
        k = fold_of[i]
        z = (x - M["mu"][k]) / M["sd"][k] * M["w"][k]
        s_scene.append(float(z[:2 * D].sum()))
        s_obj.append(float(z[2 * D:].sum()))
        s_bias.append(float(M["b"][k]))
        s_re.append(s_scene[-1] + s_obj[-1] + s_bias[-1])
    stored = A["score"].astype(float)
    checks["max_abs_diff_recomputed_vs_stored_score"] = float(np.max(np.abs(np.array(s_re) - stored)))
    assert checks["max_abs_diff_recomputed_vs_stored_score"] < 1e-4, "recomputed scores do not match the stored scores"

    clips = pd.DataFrame(dict(clip=names, dataset=tag, label=y, label_name=np.where(y == 1, "anomalous", "normal"),
                              video_class=cls, scene=scene, group=group, outer_fold=fold_of,
                              n_sampled_frames=n_frames, n_crops=n_crops, n_tracks=n_tracks))
    clips.to_csv(os.path.join(out, f"clips_{tag}.csv"), index=False)

    oof = pd.DataFrame(dict(clip=names, label=y, group=group, outer_fold=fold_of, score=stored,
                            alert=(stored > 0).astype(int), score_scene_part=s_scene, score_object_part=s_obj,
                            score_bias=s_bias, n_crops=n_crops, n_tracks=n_tracks))
    oof.to_csv(os.path.join(out, f"oof_scores_{tag}.csv"), index=False, float_format="%.8g")

    rows = [dict(fold=k, clip=names[i], role="test" if fold_of[i] == k else "train") for k in range(K) for i in range(n)]
    pd.DataFrame(rows).to_csv(os.path.join(out, f"splits_outer_{tag}.csv"), index=False)

    # ---- inner folds (GroupKFold(3) over the tiled clip index, as in the training function) ----------
    n_copies = 1 + len(PERTS[tag])
    inner = []
    for k in range(K):
        tr = np.where(fold_of != k)[0]
        ctr = np.tile(tr, n_copies)
        assign = {}
        for j, (_, va) in enumerate(GroupKFold(3).split(np.zeros(len(ctr)), np.zeros(len(ctr)), groups=ctr)):
            for ci_ in np.unique(ctr[va]):
                assign.setdefault(int(ci_), set()).add(j)
        assert all(len(v) == 1 for v in assign.values()), "edited copies of a clip fell into different inner folds"
        inner += [dict(outer_fold=k, clip=names[i], inner_fold=next(iter(assign[int(i)]))) for i in tr]
    pd.DataFrame(inner).to_csv(os.path.join(out, f"splits_inner_{tag}.csv"), index=False)
    checks["inner_copies_stay_together"] = True

    # ---- deletion trajectories ------------------------------------------------------------------------
    path = os.path.join(MODELS_DIR, f"{tag}_deletion_arrays.npz")
    if os.path.isfile(path):
        Dz = np.load(path)
        incl = [i for i in range(n) if n_crops[i] >= 2]
        recs = []
        for key in DELETION_KEYS:
            if key not in Dz.files:
                continue
            arr = Dz[key]
            assert arr.shape == (len(incl), len(FRACS)), f"{key}: shape {arr.shape} != ({len(incl)}, {len(FRACS)})"
            for r, i in enumerate(incl):
                for j, f in enumerate(FRACS):
                    recs.append(dict(clip=names[i], label=int(y[i]), alert=int(stored[i] > 0), ordering=key.replace("_", " "),
                                     deleted_fraction=f, confidence_drop=float(arr[r, j])))
        pd.DataFrame(recs).to_csv(os.path.join(out, f"deletion_trajectories_{tag}.csv"), index=False, float_format="%.8g")
        checks["deletion_clips_with_>=2_crops"] = len(incl)
    else:
        print(f"[{tag}] {path} not found: deletion trajectories skipped")

    # ---- coefficients ---------------------------------------------------------------------------------
    os.makedirs(os.path.join(out, "models"), exist_ok=True)
    np.savez_compressed(os.path.join(out, "models", f"model_coefficients_{tag}.npz"),
                        mu=M["mu"], sd=M["sd"], w=M["w"], b=M["b"], fold_of=fold_of, names=names)

    # ---- duplicate groups (UCF-Crime) ---------------------------------------------------------------------
    if tag == "ucf_crime":
        gtab = (clips.groupby("group").agg(size=("clip", "size"), members=("clip", lambda s: ";".join(s)),
                                           labels=("label", lambda s: ";".join(map(str, s)))).reset_index())
        gtab.to_csv(os.path.join(out, "near_duplicate_groups_ucf_crime.csv"), index=False)
        ii, jj = np.where(np.triu(S > 0.97))
        pd.DataFrame(dict(clip_a=names[ii], clip_b=names[jj], cosine_vit_b=S[ii, jj], group=group[ii])).to_csv(
            os.path.join(out, "near_duplicate_pairs_ucf_crime.csv"), index=False, float_format="%.6f")
        checks["n_groups"] = int(len(gtab))
        checks["n_multi_clip_groups"] = int((gtab["size"] > 1).sum())
    else:
        sc = clips.groupby("scene").agg(clips=("clip", "size"), anomalous=("label", "sum")).reset_index()
        sc["normal"] = sc["clips"] - sc["anomalous"]
        sc.to_csv(os.path.join(out, "shanghaitech_scene_counts.csv"), index=False)

    # ---- optional: re-fit and record the chosen C -------------------------------------------------------------
    if args.refit:
        os.environ.setdefault("OUT", os.path.join(out, "_scratch"))
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import step4b_explain as s4
        p = np.load(os.path.join(PERT_DIR, f"{tag}_perturbed.npz"), allow_pickle=True)
        assert (p["names"].astype(str) == names).all()
        Xo = np.stack([featurize(**{k_: v_ for k_, v_ in clip_slices(P, i).items() if k_ != "tid"}) for i in range(n)])
        XP = {q: np.c_[p[P_KEYS[q]], Xo[:, 2 * D:]] for q in PERTS[tag]}
        sel = []
        for k in range(K):
            tr = np.where(fold_of != k)[0]
            m = s4.train_model(np.concatenate([Xo[tr]] + [XP[q][tr] for q in PERTS[tag]]),
                               np.tile(y[tr], n_copies), np.tile(tr, n_copies))
            same = bool(np.allclose(m["w"], M["w"][k], atol=1e-5) and abs(m["b"] - M["b"][k]) < 1e-5)
            sel.append(dict(outer_fold=k, chosen_C=m["C"], refit_equals_stored=same))
        pd.DataFrame(sel).to_csv(os.path.join(out, f"inner_selection_{tag}.csv"), index=False)
        checks["refit_all_equal_stored"] = all(s["refit_equals_stored"] for s in sel)

    manifest["checks"][tag] = checks
    print(f"[{tag}] {n} clips, {K} outer folds, checks: {checks}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="./release")
    ap.add_argument("--datasets", nargs="+", default=["shanghaitech", "ucf_crime"])
    ap.add_argument("--refit", action="store_true", help="re-fit the final models, compare with the saved ones, record chosen C")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    manifest = dict(checks={}, files={})
    for tag in args.datasets:
        build(tag, args, manifest)
    for root, _, files in os.walk(args.out):
        if "_scratch" in root:
            continue
        for f in sorted(files):
            if f == "MANIFEST.json":
                continue
            p = os.path.join(root, f)
            rel = os.path.relpath(p, args.out)
            entry = dict(bytes=os.path.getsize(p), sha256=sha256(p))
            if f.endswith(".csv"):
                entry["rows"] = int(sum(1 for _ in open(p, encoding="utf-8")) - 1)
            manifest["files"][rel] = entry
    json.dump(manifest, open(os.path.join(args.out, "MANIFEST.json"), "w"), indent=1)
    shutil.rmtree(os.path.join(args.out, "_scratch"), ignore_errors=True)
    print("wrote", os.path.join(args.out, "MANIFEST.json"))


if __name__ == "__main__":
    main()
