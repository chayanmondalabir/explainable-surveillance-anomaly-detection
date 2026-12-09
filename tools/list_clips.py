"""
List the UCF-Crime videos found under $DATA_ROOT/UCF-Crime/UCF-Crime/<class>/ (class, label, frames, fps, size) as a CSV.

The subset of the paper has 340 clips (13 anomaly classes x 20 clips + 80 normal). Their identifiers are released in
release/clips_ucf_crime.csv; this tool lists what you have locally so that the two lists can be compared. The position of
every clip inside its original benchmark video is given by release/ucf_trim_offsets.csv
(see tools/recover_trim_offsets.py for how it was obtained).

    python tools/list_clips.py [--out clips_all.csv]
"""
import argparse
import csv
import glob
import os

import cv2

DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
ROOT = f"{DATA_ROOT}/UCF-Crime/UCF-Crime"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="clips_all.csv")
    args = ap.parse_args()
    if not os.path.isdir(ROOT):
        raise SystemExit(f"not found: {ROOT} (set DATA_ROOT)")
    rows = []
    for cls in sorted(d for d in os.listdir(ROOT) if os.path.isdir(os.path.join(ROOT, d))):
        for p in sorted(glob.glob(os.path.join(ROOT, cls, "*.mp4")) + glob.glob(os.path.join(ROOT, cls, "*.mov"))):
            cap = cv2.VideoCapture(p)
            rows.append({
                "class": cls,
                "label": 0 if cls.lower() == "normal" else 1,
                "file": os.path.relpath(p, ROOT),
                "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                "fps": round(cap.get(cv2.CAP_PROP_FPS) or 0, 2),
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            })
            cap.release()
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} clips -> {args.out}")


if __name__ == "__main__":
    main()
