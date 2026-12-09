"""
Recover where each trimmed UCF-Crime clip lies inside its original (untrimmed) benchmark video.

The released clip list (release/clips_ucf_crime.csv) names the 340 clips by `<class>/<file>`. This tool locates every clip
inside the original UCF-Crime video it was cut from and writes the start and end frame, so that the subset can be
re-created from the public benchmark without redistributing any footage.

    python tools/recover_trim_offsets.py --clips-dir /path/to/our/trimmed/clips \
                                         --source-dir /path/to/UCF-Crime/original/videos \
                                         --out release/ucf_trim_offsets.csv

Directory layout assumed (both folders): <root>/<class>/<video>.mp4 (the class folder name is part of the clip identifier).

How it works
  * every frame of a video is reduced to a 16 x 12 grey-level thumbnail (a 192-number signature);
  * the source for a clip is the original video with the same file-name stem (for example `Abuse001_x264`);
    when no such file exists, all videos of the same class folder are tried;
  * the clip is slid along the source: the start frame is the position at which the signatures of the clip frames best
    match the signatures of the source frames (mean absolute difference); the end frame is start + clip length - 1;
  * the match error and the margin to the second-best position are reported, and a clip is marked `ok`, `ambiguous`
    (second-best position almost as good, as happens in static scenes) or `not_found`.

Output columns: clip, source_video, start_frame, end_frame, n_frames, fps, start_s, end_s, match_error, runner_up_error, status.
Frame numbers count from 0 in the source video; a clip keeps the frame rate of its source (30 fps in UCF-Crime).

Ambiguous or missing rows should be checked by eye; the file is meant to be committed after that check.
"""
import argparse
import csv
import glob
import os

import cv2
import numpy as np

EXT = (".mp4", ".mov", ".avi", ".mkv")
THUMB = (16, 12)


def signatures(path, cache_dir=None):
    """Return (signature matrix [n_frames, 192], fps) of a video; cached on disk when cache_dir is given."""
    key = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        key = os.path.join(cache_dir, path.replace(os.sep, "__").replace(":", "") + ".npz")
        if os.path.isfile(key):
            z = np.load(key)
            return z["sig"], float(z["fps"])
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    sig = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        sig.append(cv2.resize(g, THUMB, interpolation=cv2.INTER_AREA).astype(np.float32).ravel() / 255.0)
    cap.release()
    sig = np.stack(sig) if sig else np.zeros((0, THUMB[0] * THUMB[1]), np.float32)
    if key:
        np.savez_compressed(key, sig=sig, fps=fps)
    return sig, float(fps)


def locate(S, C, n_probe=40):
    """Best start position of clip signatures C inside source signatures S. Returns (start, error, runner_up_error)."""
    n, m = len(S), len(C)
    if m == 0 or n < m:
        return -1, np.inf, np.inf
    # fast first pass: first clip frame against every source frame
    d0 = np.abs(S[: n - m + 1] - C[0]).mean(1)
    cand = np.argsort(d0)[:12]
    probe = np.unique(np.linspace(0, m - 1, min(n_probe, m)).astype(int))
    errs = []
    for t in cand:
        errs.append((float(np.abs(S[t + probe] - C[probe]).mean()), int(t)))
    errs.sort()
    best = errs[0]
    runner = next((e for e in errs[1:] if abs(e[1] - best[1]) > 5), (np.inf, -1))
    # refine around the winner (+-3 frames) because neighbouring frames are very similar
    lo, hi = max(0, best[1] - 3), min(n - m, best[1] + 3)
    refined = min((float(np.abs(S[t + probe] - C[probe]).mean()), t) for t in range(lo, hi + 1))
    return refined[1], refined[0], runner[0]


def list_videos(root):
    out = {}
    for p in sorted(glob.glob(os.path.join(root, "*", "*"))):
        if p.lower().endswith(EXT):
            out.setdefault(os.path.basename(os.path.dirname(p)), []).append(p)
    return out


def stem_key(path):
    return os.path.splitext(os.path.basename(path))[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips-dir", required=True, help="folder with our trimmed clips: <class>/<file>")
    ap.add_argument("--source-dir", required=True, help="folder with the original UCF-Crime videos: <class>/<file>")
    ap.add_argument("--out", default="release/ucf_trim_offsets.csv")
    ap.add_argument("--cache-dir", default="./runs/trim_cache", help="where decoded signatures of source videos are cached")
    ap.add_argument("--ok-error", type=float, default=0.03, help="largest mean absolute grey-level difference (0..1) still called a match")
    ap.add_argument("--margin", type=float, default=1.25, help="runner-up error must exceed margin x best error, otherwise `ambiguous`")
    args = ap.parse_args()

    clips = list_videos(args.clips_dir)
    sources = list_videos(args.source_dir)
    rows = []
    for cls, paths in clips.items():
        pool = sources.get(cls, [])
        for p in paths:
            cid = f"{cls}/{os.path.basename(p)}"
            C, fps_c = signatures(p)
            stem = stem_key(p)
            same = [q for q in pool if stem_key(q) == stem or stem.startswith(stem_key(q))]
            tried = same if same else pool
            best = None
            for q in tried:
                S, fps_s = signatures(q, args.cache_dir)
                t, e, r = locate(S, C)
                if best is None or e < best["err"]:
                    best = dict(src=q, start=t, err=e, runner=r, fps=fps_s)
                if same and e <= args.ok_error:
                    break
            if best is None or best["start"] < 0 or best["err"] > args.ok_error:
                status = "not_found"
            elif best["runner"] < args.margin * max(best["err"], 1e-6):
                status = "ambiguous"
            else:
                status = "ok"
            m = len(C)
            row = dict(clip=cid, source_video=(f"{cls}/{os.path.basename(best['src'])}" if best else ""),
                       start_frame=best["start"] if best else -1, end_frame=(best["start"] + m - 1) if best else -1, n_frames=m,
                       fps=round(best["fps"], 3) if best else "", start_s=round(best["start"] / best["fps"], 2) if best else "",
                       end_s=round((best["start"] + m) / best["fps"], 2) if best else "",
                       match_error=round(best["err"], 5) if best else "", runner_up_error=round(best["runner"], 5) if best and np.isfinite(best["runner"]) else "",
                       status=status)
            rows.append(row)
            print(f"{cid:50s} {status:10s} start {row['start_frame']} err {row['match_error']}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    n_ok = sum(r["status"] == "ok" for r in rows)
    print(f"\n{n_ok} of {len(rows)} clips located unambiguously; written to {args.out}")


if __name__ == "__main__":
    main()
