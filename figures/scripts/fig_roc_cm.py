# Final-model ROC curves and confusion matrices (Figure 3 of the paper).
# INPUT : the two files  shanghaitech_explanations.json  and  ucf_crime_explanations.json  from the Step 4b notebook output (folder step4b).
# Put both files next to this script (or edit IN_DIR). Runs on a laptop in seconds, no GPU needed.
# OUTPUT: fig_roc_cm.pdf  (+ fig_roc_cm_preview.png) and printed AUC / balanced accuracy / 95% bootstrap CI / confusion counts.
import json, os, logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score, balanced_accuracy_score, confusion_matrix

IN_DIR = os.environ.get("IN_DIR", ".")
plt.rcParams.update({"font.family": ["Liberation Serif", "Times New Roman", "DejaVu Serif"], "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})
IND = "#4338CA"; ORG = "#C2410C"

def load(tag):
    ex = json.load(open(os.path.join(IN_DIR, f"{tag}_explanations.json")))
    names = np.array([e["clip"] for e in ex]); s = np.array([e["score"] for e in ex], float)
    y = np.array([0 if str(e["truth"]).lower().startswith("normal") else 1 for e in ex])
    return names, y, s

def boot(y, s, groups, n=1000, seed=0):
    rng = np.random.RandomState(seed); u = np.unique(groups); idx_of = {g: np.where(groups == g)[0] for g in u}; a = []
    for _ in range(n):
        idx = np.concatenate([idx_of[g] for g in rng.choice(u, len(u))])
        if 0 < y[idx].sum() < len(idx): a.append(roc_auc_score(y[idx], s[idx]))
    return np.percentile(a, [2.5, 97.5])

fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.95), gridspec_kw=dict(wspace=0.55))
panels = [("shanghaitech", "ShanghaiTech (leave-one-scene-out)", ["Normal", "Abnormal"]), ("ucf_crime", "UCF-Crime subset (grouped CV)", ["Normal", "Anomaly"])]
for p, (tag, title, cls) in enumerate(panels):
    names, y, s = load(tag)
    groups = np.array([n.split("_")[0] for n in names]) if tag == "shanghaitech" else names   # scenes for ShanghaiTech; single clips for UCF (333 duplicate groups vs 340 clips)
    auc = roc_auc_score(y, s); lo, hi = boot(y, s, groups); pred = (s > 0).astype(int); ba = balanced_accuracy_score(y, pred); cm = confusion_matrix(y, pred)
    print(f"{tag}: n={len(y)} AUC {auc:.3f} [{lo:.3f}, {hi:.3f}]  balAcc {ba:.3f}  confusion [[TN FP],[FN TP]] = {cm.tolist()}")
    fpr, tpr, _ = roc_curve(y, s); ax = axs[2 * p]
    ax.plot(fpr, tpr, color=IND, lw=1.4); ax.plot([0, 1], [0, 1], "--", color="#9CA3AF", lw=0.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.set_aspect("equal")
    ax.text(0.97, 0.06, f"AUC = {auc:.3f}", ha="right", fontsize=7.5, bbox=dict(fc="white", ec="none", pad=1.5))
    ax.set_title(f"({'abcd'[2 * p]})", loc="left", fontsize=8); ax.spines[["top", "right"]].set_visible(False)
    ax = axs[2 * p + 1]; pct = cm / cm.sum(1, keepdims=True)
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2): ax.text(j, i, f"{cm[i, j]}\n({pct[i, j] * 100:.0f}%)", ha="center", va="center", fontsize=7.5, color="white" if pct[i, j] > 0.55 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(cls, fontsize=7); ax.set_yticks([0, 1]); ax.set_yticklabels(cls, fontsize=7, rotation=90, va="center")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"({'abcd'[2 * p + 1]})", loc="left", fontsize=8)
fig.canvas.draw()
for a, b, ttl in [(axs[0], axs[1], "ShanghaiTech (leave-one-scene-out)"), (axs[2], axs[3], "UCF-Crime subset (grouped five-fold CV)")]:
    x0 = a.get_position().x0; x1 = b.get_position().x1
    fig.text((x0 + x1) / 2, 1.0, ttl, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
fig.savefig("fig_roc_cm.pdf", bbox_inches="tight"); fig.savefig("fig_roc_cm_preview.png", dpi=200, bbox_inches="tight"); print("saved fig_roc_cm.pdf")
