"""
Recompute the pooled out-of-fold metrics and their intervals from the released score tables.

The check needs only the CSV files of the release (no video, no features, no GPU) and runs in seconds on a laptop.

    python scripts/verify_pooled_metrics.py --release ./release
    python scripts/verify_pooled_metrics.py --release ./release --paired oof_scores_variants.csv --new final --ref scene_only --dataset ucf

What it checks
  1. internal consistency of every oof_scores_<tag>.csv: score = scene part + object part + bias,
     alert = (score > 0), every clip is tested in exactly one outer fold, the outer folds never split a group;
  2. the pooled AUC, balanced accuracy, macro-F1 and false-alarm / miss rates at the threshold 0;
  3. the group-clustered bootstrap interval of the AUC (whole scenes / duplicate groups are resampled, 2.5 and 97.5 percentiles);
  4. against the headline values stored in expected_headline.json: the point estimates must agree to 5e-4 AUC,
     the intervals are compared to within 5e-3 and only reported (they depend on the bootstrap seed and on B);
  5. with --paired: the paired bootstrap difference in AUC between two score columns of a multi-column file
     (the same resamples are used for both columns), with the verdict rule of the paper (margin 0.010 AUC).

Exit status is 0 when every check passes and 1 otherwise.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

MARGIN = 0.010


def resamples(y, groups, B, seed=0):
    """Indices of B group-clustered bootstrap resamples (groups drawn with replacement, all their clips kept)."""
    ug = np.unique(groups)
    by = {g: np.where(groups == g)[0] for g in ug}
    rng = np.random.RandomState(seed)
    out = []
    while len(out) < B:
        ii = np.concatenate([by[g] for g in rng.choice(ug, len(ug))])
        if 0 < y[ii].sum() < len(ii):
            out.append(ii)
    return out


def verdict(lo, hi):
    if lo > 0:
        return "better"
    if hi < 0:
        return "worse"
    if lo > -MARGIN:
        return "retained (within margin)"
    return "inconclusive"


def check_table(tag, df, B, expected, problems):
    y = df["label"].to_numpy()
    s = df["score"].to_numpy(float)
    g = df["group"].astype(str).to_numpy()
    print(f"\n=== {tag}: {len(df)} clips, {len(np.unique(g))} groups, {int(y.sum())} anomalous ===")

    # 1. consistency
    d = np.abs(df["score_scene_part"] + df["score_object_part"] + df["score_bias"] - s).max()
    ok = d < 1e-4
    print(f"  score = scene + objects + bias: max difference {d:.2e}  {'OK' if ok else 'FAIL'}")
    problems += [] if ok else [f"{tag}: decomposition"]
    ok = bool(((s > 0).astype(int) == df["alert"].to_numpy()).all())
    print(f"  alert = (score > 0): {'OK' if ok else 'FAIL'}")
    problems += [] if ok else [f"{tag}: alert column"]
    per_group_folds = df.groupby("group")["outer_fold"].nunique().max()
    ok = per_group_folds == 1
    print(f"  no group is split across outer folds (max folds per group = {per_group_folds}): {'OK' if ok else 'FAIL'}")
    problems += [] if ok else [f"{tag}: groups split across folds"]

    # 2. point estimates
    auc = roc_auc_score(y, s)
    pred = (s > 0).astype(int)
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tp = int(((pred == 1) & (y == 1)).sum())
    print(f"  pooled AUC {auc:.4f} | balanced accuracy {balanced_accuracy_score(y, pred):.4f} | macro-F1 {f1_score(y, pred, average='macro'):.4f}")
    print(f"  at score 0: TP {tp}, FN {fn} (miss rate {fn / max(tp + fn, 1):.3f}), FP {fp}, TN {tn} (false-alarm rate {fp / max(fp + tn, 1):.3f})")

    # 3. clustered bootstrap
    boots = np.array([roc_auc_score(y[ii], s[ii]) for ii in resamples(y, g, B)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"  group-clustered bootstrap 95% interval of the AUC (B={B}): {lo:.4f} to {hi:.4f}")

    # 4. headline values
    exp = expected.get(tag)
    if exp:
        e_ok = abs(auc - exp["auc"]) <= 5e-4
        ci_close = abs(lo - exp["ci_low"]) <= 5e-3 and abs(hi - exp["ci_high"]) <= 5e-3
        print(f"  headline in the paper: AUC {exp['auc']:.4f}, interval {exp['ci_low']:.4f} to {exp['ci_high']:.4f}: "
              f"point estimate {'OK' if e_ok else 'FAIL'}, interval {'close' if ci_close else 'differs (bootstrap seed / B / resampling unit may differ; see docs/REPRODUCING.md)'}")
        problems += [] if e_ok else [f"{tag}: headline values"]


def paired(path, new, ref, dataset, B, problems):
    df = pd.read_csv(path)
    y = df["label"].to_numpy()
    g = df["group"].astype(str).to_numpy()
    rs = resamples(y, g, B)
    a, b = df[new].to_numpy(float), df[ref].to_numpy(float)
    diff = np.array([roc_auc_score(y[ii], a[ii]) - roc_auc_score(y[ii], b[ii]) for ii in rs])
    lo, hi = np.percentile(diff, [2.5, 97.5])
    print(f"\n=== paired ({dataset}): {new} minus {ref} ===")
    print(f"  AUC {roc_auc_score(y, a):.4f} vs {roc_auc_score(y, b):.4f}; difference {roc_auc_score(y, a) - roc_auc_score(y, b):+.4f}, "
          f"95% interval {lo:+.4f} to {hi:+.4f}, share of resamples with difference <= 0: {np.mean(diff <= 0):.3f}; verdict: {verdict(lo, hi)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", default="./release")
    ap.add_argument("--boot", type=int, default=2000, help="number of bootstrap resamples (default 2000)")
    ap.add_argument("--paired", help="CSV with columns label, group and one score column per variant (for example oof_scores_*.csv of Step 6b)")
    ap.add_argument("--new"); ap.add_argument("--ref"); ap.add_argument("--dataset", default="")
    args = ap.parse_args()

    exp_path = os.path.join(args.release, "expected_headline.json")
    expected = json.load(open(exp_path)) if os.path.isfile(exp_path) else {}
    problems = []
    found = False
    for tag in ["shanghaitech", "ucf_crime"]:
        p = os.path.join(args.release, f"oof_scores_{tag}.csv")
        if os.path.isfile(p):
            found = True
            check_table(tag, pd.read_csv(p), args.boot, expected, problems)
    if not found:
        sys.exit(f"no oof_scores_*.csv found in {args.release}")
    if args.paired:
        paired(args.paired, args.new, args.ref, args.dataset, args.boot, problems)
    print("\nALL CHECKS PASSED" if not problems else "\nFAILED: " + "; ".join(problems))
    sys.exit(0 if not problems else 1)


if __name__ == "__main__":
    main()
