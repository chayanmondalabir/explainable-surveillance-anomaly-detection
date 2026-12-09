# STEP 2c: matched, repeated leakage audit (random split vs held-out groups)  -- CPU only, a few minutes
#
# Why this script exists
#   The original audit compared ONE random split with ONE grouped split.  The split indices are saved,
#   class counts, randomisation, training fraction, the majority rate of the real evaluation partition, and a matched
#   comparison over repeated partitions.  This script does exactly that with the same ViT-B scene features
#   (Step 2b) and the same classifier recipe as the rest of the paper.
#
# Design (both arms are matched)
#   * features   : ViT-B (ImageNet-21k) scene feature, mean + std over 16 frames (1536-d)
#   * classifier : StandardScaler + class-balanced LogisticRegression, C in {0.001, 0.01, 0.1}
#                  chosen by inner 3-fold CV on the TRAINING part only (stratified for the random arm,
#                  grouped for the held-out arm), macro-F1
#   * outer CV   : 5 folds, repeated R times with different seeds; every clip is tested exactly once per repeat
#   * random arm : stratified shuffled 5-fold  -> test = 20% of the clips, train = 80%
#   * grouped arm: groups (ShanghaiTech scenes / UCF near-duplicate groups) are shuffled and dealt into 5 folds,
#                  so whole groups are held out; train fraction is about 80% on average (reported per fold)
#   * metrics    : pooled out-of-fold accuracy and balanced accuracy at score 0, and AUC
#   * reference  : the deterministic leave-one-scene-out value that Table 4 reports
#
# Run:  RUN_ROOT=/kaggle/working/runs  (or wherever step2b/ lives)  python step2c_protocol_audit.py
import os, json, itertools, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
warnings.filterwarnings("ignore")

RUN_ROOT = os.environ.get("RUN_ROOT", "./runs")
VIT_DIR = os.environ.get("VIT_DIR", f"{RUN_ROOT}/step2b/step2b_features")
OUT = f"{RUN_ROOT}/step2c"
R = int(os.environ.get("N_REPEATS", 50))            # number of repeated partitions
K = 5                                                # outer folds
UCF_THR = 0.97                                       # cosine threshold of the near-duplicate graph
os.makedirs(OUT, exist_ok=True)


FEAT = os.environ.get("FEAT", "step3c")              # step3c = the ViT-B features of Table 4 (default); step2b = the original audit features


def find_feature_file(tag):
    """ViT-B scene features. Default: the Step 3c backbone folder (same features as Table 4)."""
    import glob
    if FEAT == "step2b":
        return os.path.join(VIT_DIR, f"{tag}_step2b.npz")
    for pat in (f"{RUN_ROOT}/step3c/backbones/vit/{tag}*.npz", f"{RUN_ROOT}/step3c/backbones/vit*/{tag}*.npz",
                f"{RUN_ROOT}/step3c/**/vit*/{tag}*.npz"):
        hit = sorted(glob.glob(pat, recursive=True))
        if hit: return hit[0]
    raise FileNotFoundError(f"No Step 3c ViT-B file for {tag}. List them with: find {RUN_ROOT}/step3c -name '*{tag}*'  and set FEAT_FILE_{tag.upper()}")


def load(tag):
    path = os.environ.get(f"FEAT_FILE_{tag.upper()}") or find_feature_file(tag)
    d = np.load(path, allow_pickle=True)
    print(tag, "-> using", path, "| keys:", list(d.keys()), "| scene shape:", d["scene"].shape)
    return d


def fit_scores(Xtr, ytr, gtr, Xte, grouped, seed):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))
    n_groups = len(np.unique(gtr))
    if grouped and n_groups >= 3:
        cv = GroupKFold(3); kw = dict(groups=gtr)
    else:
        cv = StratifiedKFold(3, shuffle=True, random_state=seed); kw = {}
    gs = GridSearchCV(pipe, {"logisticregression__C": [0.001, 0.01, 0.1]}, cv=cv, scoring="f1_macro", n_jobs=1)
    gs.fit(Xtr, ytr, **kw)
    return gs.decision_function(Xte)


def scene_folds(groups, seed):
    """Whole groups stay together. Groups are taken in a random order and each one goes to the fold that currently
    holds the fewest clips, so every test fold has about 20% of the clips (matched to the random arm)."""
    rng = np.random.RandomState(seed)
    ug = np.array(sorted(set(groups))); rng.shuffle(ug)
    size = {g: int((groups == g).sum()) for g in ug}
    load = np.zeros(K); fold_of = {}
    for g in ug:
        k = int(np.argmin(load + 1e-6 * rng.rand(K))); fold_of[g] = k; load[k] += size[g]
    f = np.array([fold_of[g] for g in groups])
    return [(np.where(f != k)[0], np.where(f == k)[0]) for k in range(K)]


def splits(arm, X, y, groups, seed, ds):
    if arm == "random":
        return list(StratifiedKFold(K, shuffle=True, random_state=seed).split(X, y))
    if ds == "ShanghaiTech":
        return scene_folds(groups, seed)
    return list(StratifiedGroupKFold(K, shuffle=True, random_state=seed).split(X, y, groups))


def one_repeat(ds, arm, X, y, groups, names, seed):
    s = np.zeros(len(y)); fold_id = np.zeros(len(y), int); rows = []
    for k, (tr, te) in enumerate(splits(arm, X, y, groups, seed, ds)):
        s[te] = fit_scores(X[tr], y[tr], groups[tr], X[te], grouped=(arm != "random"), seed=seed)
        fold_id[te] = k
        rows.append(dict(dataset=ds, arm=arm, repeat=seed, fold=k, n_train=len(tr), n_test=len(te),
                         train_frac=len(tr) / len(y), test_normal=int((y[te] == 0).sum()), test_abnormal=int((y[te] == 1).sum()),
                         train_normal=int((y[tr] == 0).sum()), train_abnormal=int((y[tr] == 1).sum()),
                         n_test_groups=len(set(groups[te])), fold_majority_acc=max((y[te] == 0).mean(), (y[te] == 1).mean())))
    pred = (s > 0).astype(int)
    res = dict(dataset=ds, arm=arm, repeat=seed, acc=float((pred == y).mean()), bal_acc=float(balanced_accuracy_score(y, pred)),
               auc=float(roc_auc_score(y, s)))
    part = pd.DataFrame(dict(dataset=ds, arm=arm, repeat=seed, clip=names, label=y, group=groups, fold=fold_id))
    return res, rows, part


def run_dataset(ds, X, y, groups, names, arms):
    out = Parallel(n_jobs=-1)(delayed(one_repeat)(ds, arm, X, y, groups, names, seed)
                              for arm in arms for seed in range(R))
    return [o[0] for o in out], [r for o in out for r in o[1]], [o[2] for o in out]


# ---------------------------------------------------------------- ShanghaiTech
d = load("shanghaitech")
names = np.array([str(n) for n in d["names"]])
X = d["scene"].astype(np.float64)
y = (np.array([str(l) for l in d["labels"]]) == "abnormal").astype(int)
g = np.array([n.split("_")[0] for n in names])
print(f"ShanghaiTech: {len(y)} clips, {(y==0).sum()} normal / {(y==1).sum()} abnormal, {len(set(g))} scenes, majority {max(y.mean(), 1-y.mean()):.4f}")
res, folds, parts = run_dataset("ShanghaiTech", X, y, g, names, ["random", "scenes held out"])
# deterministic leave-one-scene-out reference (the protocol of Table 4)
s = np.zeros(len(y))
for tr, te in GroupKFold(len(set(g))).split(X, y, g):
    s[te] = fit_scores(X[tr], y[tr], g[tr], X[te], grouped=True, seed=0)
p = (s > 0).astype(int)
loso = dict(dataset="ShanghaiTech", arm="leave-one-scene-out (deterministic)", repeat=0, acc=float((p == y).mean()),
            bal_acc=float(balanced_accuracy_score(y, p)), auc=float(roc_auc_score(y, s)))
all_res, all_folds, all_parts = res + [loso], folds, parts
sh_maj = max(y.mean(), 1 - y.mean())

# ---------------------------------------------------------------- UCF-Crime
d = load("ucf_crime")
names = np.array([str(n) for n in d["names"]])
X = d["scene"].astype(np.float64)
dg = np.load(os.path.join(VIT_DIR, "ucf_crime_step2b.npz"), allow_pickle=True)      # the groups were always built from these
assert [str(n) for n in dg["names"]] == list(names), "clip order differs between Step 2b and the feature file"
y = np.array([0 if str(l).lower().startswith("normal") else 1 for l in d["labels"]])
Z = dg["scene"][:, :768].astype(np.float64); Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9); Sm = Z @ Z.T; np.fill_diagonal(Sm, 0)
_, grp = connected_components(csr_matrix(Sm > UCF_THR), directed=False)
print(f"UCF-Crime: {len(y)} clips, {(y==0).sum()} normal / {(y==1).sum()} anomalous, {len(set(grp))} duplicate groups (cos > {UCF_THR}), majority {max(y.mean(), 1-y.mean()):.4f}")
res, folds, parts = run_dataset("UCF-Crime", X, y, grp, names, ["random", "duplicate groups held out"])
all_res += res; all_folds += folds; all_parts += parts
ucf_maj = max(y.mean(), 1 - y.mean())

# ---------------------------------------------------------------- save + summarise
df = pd.DataFrame(all_res); fo = pd.DataFrame(all_folds); pa = pd.concat(all_parts)
df.to_csv(f"{OUT}/audit_repeats.csv", index=False)
fo.to_csv(f"{OUT}/audit_fold_counts.csv", index=False)
pa.to_csv(f"{OUT}/audit_partitions.csv", index=False)          # clip -> fold for every repeat (the 'split indices')

rows = []
for (ds, arm), t in df.groupby(["dataset", "arm"]):
    r = dict(dataset=ds, arm=arm, repeats=len(t), majority_rate_pooled=sh_maj if ds == "ShanghaiTech" else ucf_maj)
    for m in ("acc", "bal_acc", "auc"):
        r[f"{m}_mean"] = t[m].mean(); r[f"{m}_sd"] = t[m].std(ddof=1) if len(t) > 1 else np.nan
        r[f"{m}_p2.5"] = np.percentile(t[m], 2.5); r[f"{m}_p97.5"] = np.percentile(t[m], 97.5)
    f = fo[(fo.dataset == ds) & (fo.arm == arm)]
    if len(f):
        r.update(train_frac_mean=f.train_frac.mean(), train_frac_min=f.train_frac.min(), train_frac_max=f.train_frac.max(),
                 fold_majority_mean=f.fold_majority_acc.mean(), fold_majority_min=f.fold_majority_acc.min(), fold_majority_max=f.fold_majority_acc.max())
    rows.append(r)
summ = pd.DataFrame(rows); summ.to_csv(f"{OUT}/audit_summary.csv", index=False)

# paired differences per repeat (random minus held-out), same seed = same repeat index
pair = []
for ds, held in (("ShanghaiTech", "scenes held out"), ("UCF-Crime", "duplicate groups held out")):
    a = df[(df.dataset == ds) & (df.arm == "random")].set_index("repeat"); b = df[(df.dataset == ds) & (df.arm == held)].set_index("repeat")
    for m in ("acc", "bal_acc", "auc"):
        dd = (a[m] - b[m]).values
        pair.append(dict(dataset=ds, metric=m, mean_diff_random_minus_heldout=dd.mean(), sd=dd.std(ddof=1), p2_5=np.percentile(dd, 2.5),
                         p97_5=np.percentile(dd, 97.5), share_of_repeats_random_higher=float((dd > 0).mean())))
pd.DataFrame(pair).to_csv(f"{OUT}/audit_paired_differences.csv", index=False)

json.dump(dict(repeats=R, outer_folds=K, ucf_cosine_threshold=UCF_THR, classifier="StandardScaler+LogisticRegression(class_weight=balanced)",
               C_grid=[0.001, 0.01, 0.1], inner_cv="3-fold (stratified for random arm, grouped for held-out arms), macro-F1",
               features=f"ViT-B in21k scene mean+std over 16 frames (1536-d), source: {FEAT}"), open(f"{OUT}/audit_config.json", "w"), indent=2)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print("\n=== SUMMARY (mean, sd and 95% range over repeated partitions) ===")
print(summ[["dataset", "arm", "repeats", "majority_rate_pooled", "acc_mean", "acc_sd", "acc_p2.5", "acc_p97.5", "bal_acc_mean", "auc_mean", "auc_sd", "auc_p2.5", "auc_p97.5"]].round(4).to_string(index=False))
print("\n=== TRAIN FRACTION AND FOLD MAJORITY RATE (per fold) ===")
print(summ[["dataset", "arm", "train_frac_mean", "train_frac_min", "train_frac_max", "fold_majority_mean", "fold_majority_min", "fold_majority_max"]].dropna().round(4).to_string(index=False))
print("\n=== PAIRED DIFFERENCE (random minus held-out, per repeat) ===")
print(pd.DataFrame(pair).round(4).to_string(index=False))
print("\nFiles written to", OUT)
