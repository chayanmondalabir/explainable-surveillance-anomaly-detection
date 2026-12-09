"""Tests of the release tools on small synthetic data (no GPU, no video)."""
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))


def _oof(path, n_groups=12, per_group=4, seed=0):
    rng = np.random.RandomState(seed)
    rows = []
    for g in range(n_groups):
        for _ in range(per_group):
            y = int(rng.rand() < 0.3)
            sc, ob, b = rng.randn(), rng.randn(), rng.randn() * 0.1
            rows.append(dict(clip=f"c{len(rows)}", label=y, group=f"G{g}", outer_fold=g % 4, score=sc + ob + b,
                             alert=int(sc + ob + b > 0), score_scene_part=sc, score_object_part=ob, score_bias=b, n_crops=3, n_tracks=2))
    pd.DataFrame(rows).to_csv(path, index=False)


def test_verifier_passes_on_consistent_table(tmp_path):
    _oof(tmp_path / "oof_scores_shanghaitech.csv")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "verify_pooled_metrics.py"), "--release", str(tmp_path), "--boot", "50"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "ALL CHECKS PASSED" in r.stdout


def test_verifier_detects_broken_decomposition(tmp_path):
    p = tmp_path / "oof_scores_shanghaitech.csv"
    _oof(p)
    df = pd.read_csv(p)
    df.loc[0, "score"] += 1.0
    df.to_csv(p, index=False)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "verify_pooled_metrics.py"), "--release", str(tmp_path), "--boot", "50"],
                       capture_output=True, text=True)
    assert r.returncode == 1 and "decomposition" in r.stdout


def test_trim_locator_finds_exact_offset():
    from recover_trim_offsets import locate
    rng = np.random.RandomState(0)
    S = np.cumsum(rng.randn(400, 192), axis=0).astype(np.float32)
    S = (S - S.min()) / (S.max() - S.min())
    C = S[137:237] + 0.002 * rng.randn(100, 192).astype(np.float32)
    start, err, runner = locate(S, C)
    assert start == 137 and err < runner


def test_every_script_named_in_docs_exists():
    text = open(os.path.join(ROOT, "docs", "REPRODUCING.md"), encoding="utf-8").read()
    names = set(re.findall(r"`((?:step\w+|export_release_tables|verify_pooled_metrics)\.py)`", text))
    missing = sorted(n for n in names if not os.path.isfile(os.path.join(ROOT, "scripts", n)))
    assert not missing, f"scripts named in docs/REPRODUCING.md but absent from scripts/: {missing}"
