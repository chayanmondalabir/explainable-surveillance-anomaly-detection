# STEP 6a: leakage audit with repeated, matched partitions.   CPU only, a few minutes.
#
# Question: with the SAME features and the SAME classifier, how much does the score change when the test clips come from
#           scenes the model has seen (random split) versus scenes it has never seen (scene-held-out split)?
#
# Design (matched):
#   * features   : ViT-B (ImageNet-21k) scene features, 1536 numbers per clip (mean + std of 16 frame embeddings), from Step 2b
#   * classifier : standardised, class-balanced logistic regression, C in {0.001, 0.01, 0.1} chosen by an inner 3-fold CV
#                  on the training part only (the inner CV follows the same rule as the outer split)
#   * outer split: 5 folds, pooled out-of-fold scores, i.e. about 80% of the clips are used for training in every fold
#                  - "random"      : stratified 5-fold, clips shuffled
#                  - "scene-held-out": stratified GROUP 5-fold, all clips of a scene stay together
#   * repetitions: R = 20 different random partitions (seeds 1000 ... 1019) for BOTH protocols; the difference is computed
#                  per repetition (paired), then summarised
#   * extra row  : leave-one-scene-out (13 folds), which is the protocol of Table 4
#   * UCF-Crime  : the same comparison, with the near-duplicate groups (cosine > 0.97) used as the "scene"
import os, glob, sys, json, warnings
import numpy as np, pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score
warnings.filterwarnings("ignore")

# ---------------- PATHS (used only if the automatic search fails) ----------------
SH_FILE = os.environ.get("SH_FILE", "")      # full path of the ViT-B ShanghaiTech file, e.g. .../step2b_features/shanghaitech_step2b.npz
UCF_FILE = os.environ.get("UCF_FILE", "")    # full path of the ViT-B UCF-Crime file,   e.g. .../step2b_features/ucf_crime_step2b.npz
OUT = os.environ.get("OUT", "/kaggle/working/step6a" if os.path.exists("/kaggle") else "./step6a")
R = int(os.environ.get("REPS", 20))
# ----------------------------------------------------------------------------
os.makedirs(OUT, exist_ok=True)


def find(name):
    roots = ["/kaggle/input", os.environ.get("RUN_ROOT", "./runs"), "."]
    hits = []
    for r in roots:
        hits += glob.glob(os.path.join(r, "**", name), recursive=True)
    hits = sorted(set(hits))
    good = [h for h in hits if "step2b_features" in h]
    print(f"  files called {name}:", *hits, sep="\n    ")
    if good: return good[0]
    if len(hits) == 1: return hits[0]
    sys.exit(f"Could not decide which {name} is the ViT-B file. Set SH_FILE / UCF_FILE at the top of the script.")


SH_FILE = SH_FILE or find("shanghaitech_step2b.npz")
UCF_FILE = UCF_FILE or find("ucf_crime_step2b.npz")
print("Using:", SH_FILE, UCF_FILE, sep="\n  ")


def fit_predict(Xtr, ytr, gtr, Xte, grouped):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))
    cv = GroupKFold(3) if grouped else StratifiedKFold(3, shuffle=True, random_state=0)
    gs = GridSearchCV(pipe, {"logisticregression__C": [0.001, 0.01, 0.1]}, cv=cv, scoring="f1_macro", n_jobs=-1)
    gs.fit(Xtr, ytr, groups=gtr if grouped else None)
    return gs.decision_function(Xte), gs.best_params_["logisticregression__C"]


def run_protocol(X, y, g, splitter, grouped, tag):
    """pooled out-of-fold scores + a table describing every fold"""
    sc = np.zeros(len(y)); folds = np.zeros(len(y), int); rows = []
    for k, (tr, te) in enumerate(splitter.split(X, y, g)):
        s, C = fit_predict(X[tr], y[tr], g[tr], X[te], grouped)
        sc[te] = s; folds[te] = k
        maj = max(y[te].mean(), 1 - y[te].mean())
        rows.append(dict(protocol=tag, fold=k, n_train=len(tr), n_test=len(te), train_fraction=round(len(tr) / len(y), 3),
                         train_normal=int((y[tr] == 0).sum()), train_abnormal=int((y[tr] == 1).sum()),
                         test_normal=int((y[te] == 0).sum()), test_abnormal=int((y[te] == 1).sum()),
                         test_majority_rate=round(maj, 3), n_test_groups=len(set(g[te])), C=C))
    pred = (sc > 0).astype(int)
    m = dict(accuracy=100 * accuracy_score(y, pred), bal_acc=balanced_accuracy_score(y, pred), auc=roc_auc_score(y, sc))
    return m, folds, pd.DataFrame(rows)


def audit(name, X, y, g, names):
    print(f"\n===== {name}: {len(y)} clips, {len(set(g))} groups, {int((y == 0).sum())} normal / {int((y == 1).sum())} abnormal; "
          f"majority-class rate of the whole set = {max(y.mean(), 1 - y.mean()):.3f}")
    reps, fold_tabs, assign = [], [], {"clip": names, "group": g, "label": y}
    for r in range(R):
        seed = 1000 + r
        a, fa, ta = run_protocol(X, y, g, StratifiedKFold(5, shuffle=True, random_state=seed), False, "random")
        b, fb, tb = run_protocol(X, y, g, StratifiedGroupKFold(5, shuffle=True, random_state=seed), True, "held-out")
        reps.append(dict(rep=r, seed=seed, **{f"random_{k}": v for k, v in a.items()}, **{f"heldout_{k}": v for k, v in b.items()},
                         diff_acc=a["accuracy"] - b["accuracy"], diff_auc=a["auc"] - b["auc"], diff_bal=a["bal_acc"] - b["bal_acc"]))
        assign[f"random_rep{r:02d}"] = fa; assign[f"heldout_rep{r:02d}"] = fb
        ta["rep"] = r; tb["rep"] = r; fold_tabs += [ta, tb]
        print(f"  rep {r:2d}: random acc {a['accuracy']:.1f} auc {a['auc']:.3f} | held-out acc {b['accuracy']:.1f} auc {b['auc']:.3f}")
    loso, _, tl = run_protocol(X, y, g, GroupKFold(len(set(g))), True, "leave-one-group-out")
    print(f"  leave-one-group-out: acc {loso['accuracy']:.1f} bal {loso['bal_acc']:.3f} auc {loso['auc']:.3f}")
    rep = pd.DataFrame(reps)
    safe = name.split()[0].lower()
    rep.to_csv(f"{OUT}/{safe}_repeats.csv", index=False)
    pd.concat(fold_tabs + [tl.assign(rep=-1)]).to_csv(f"{OUT}/{safe}_fold_counts.csv", index=False)
    pd.DataFrame(assign).to_csv(f"{OUT}/{safe}_split_assignment.csv", index=False)
    summ = []
    for col in ["random_accuracy", "heldout_accuracy", "random_bal_acc", "heldout_bal_acc", "random_auc", "heldout_auc",
                "diff_acc", "diff_bal", "diff_auc"]:
        v = rep[col].values
        summ.append(dict(dataset=name, measure=col, mean=v.mean(), sd=v.std(ddof=1), min=v.min(), max=v.max(),
                         p2_5=np.percentile(v, 2.5), p97_5=np.percentile(v, 97.5)))
    summ.append(dict(dataset=name, measure="leave_one_group_out_accuracy", mean=loso["accuracy"]))
    summ.append(dict(dataset=name, measure="leave_one_group_out_bal_acc", mean=loso["bal_acc"]))
    summ.append(dict(dataset=name, measure="leave_one_group_out_auc", mean=loso["auc"]))
    summ = pd.DataFrame(summ); summ.to_csv(f"{OUT}/{safe}_summary.csv", index=False)
    ft = pd.concat(fold_tabs)
    for p in ("random", "held-out"):
        t = ft[ft.protocol == p]
        print(f"  [{p}] train fraction {t.train_fraction.mean():.3f} (min {t.train_fraction.min():.3f}, max {t.train_fraction.max():.3f}); "
              f"majority rate of a test fold: mean {t.test_majority_rate.mean():.3f}, min {t.test_majority_rate.min():.3f}, max {t.test_majority_rate.max():.3f}; "
              f"test fold size {t.n_test.min()}-{t.n_test.max()}")
    return summ


# ---------------- ShanghaiTech ----------------
d = np.load(SH_FILE, allow_pickle=True)
names = d["names"].astype(str); X = d["scene"].astype(np.float64)
y = np.array([1 if str(l).lower().startswith("abn") else 0 for l in d["labels"]]); g = np.array([n.split("_")[0] for n in names])
assert X.shape[1] == 1536 and len(y) == 199 and len(set(g)) == 13 and y.sum() == 44, (X.shape, len(y), len(set(g)), y.sum())
s1 = audit("ShanghaiTech", X, y, g, names)
cnt = pd.crosstab(g, y); cnt.columns = ["normal", "abnormal"]; cnt.to_csv(f"{OUT}/shanghaitech_scene_counts.csv")
print("\nClips per scene:\n", cnt.T.to_string())

# ---------------- UCF-Crime ----------------
d = np.load(UCF_FILE, allow_pickle=True)
names = d["names"].astype(str); X = d["scene"].astype(np.float64)
y = np.array([0 if str(l).lower().startswith("normal") else 1 for l in d["labels"]])
Z = X[:, :768]; Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9); S = Z @ Z.T; np.fill_diagonal(S, 0)
_, g = connected_components(csr_matrix(S > 0.97), directed=False)
assert len(y) == 340 and y.sum() == 260 and len(set(g)) == 333, (len(y), y.sum(), len(set(g)))
s2 = audit("UCF-Crime", X, y, g, names)

pd.concat([s1, s2]).to_csv(f"{OUT}/audit_summary_all.csv", index=False)
print("\n\n================ SUMMARY ================")
print(pd.concat([s1, s2]).round(4).to_string(index=False))
print("Saved to", OUT)
