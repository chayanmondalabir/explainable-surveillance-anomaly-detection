"""
Step 2 - Multi-object tracking (DeepSORT) on the Step-1 detections of UCF-Crime.

Reads $RUN_ROOT/step1/stage1_detections/ucfcrime_*.json, re-opens the original
video (DeepSORT's appearance embedder needs the pixels) and writes

    $RUN_ROOT/step2/stage2_tracks/ucfcrime_<class>_<clip>_tracks.json

with per-frame confirmed tracks [{track_id, bbox_ltwh}]. DeepSORT is used with
max_age = 30 frames, as in the paper.

Usage
-----
    python scripts/step2_track_ucf.py [--save-video]
"""
import argparse
import glob
import json
import os
from pathlib import Path

import cv2
from deep_sort_realtime.deepsort_tracker import DeepSort

RUN_ROOT = os.environ.get("RUN_ROOT", "./runs")
DET_DIR = f"{RUN_ROOT}/step1/stage1_detections"
OUT_DIR = f"{RUN_ROOT}/step2"
TRACKS_DIR = f"{OUT_DIR}/stage2_tracks"
PREFIXES_TO_TRACK = ("ucfcrime_",)


def xyxy_to_ltwh(b):
    x1, y1, x2, y2 = b
    return [x1, y1, x2 - x1, y2 - y1]


def track_one(json_path, save_video=False):
    with open(json_path) as f:
        rec = json.load(f)
    name, vpath = rec["save_name"], rec["source_video_path"]
    if not os.path.isfile(vpath):
        print(f"  [SKIP] original video not found: {vpath} (check DATA_ROOT)")
        return
    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        print(f"  [SKIP] could not reopen {vpath}")
        return

    writer = None
    if save_video:
        writer = cv2.VideoWriter(os.path.join(OUT_DIR, f"{name}_tracked.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), rec["fps"],
                                 (rec["width"], rec["height"]))

    tracker = DeepSort(max_age=30)
    lookup = {f["frame_index"]: f["detections"] for f in rec["frames"]}
    frames, ids, idx = [], set(), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ds_in = [(xyxy_to_ltwh(d["bbox_xyxy"]), d["confidence"], d["class_id"])
                 for d in lookup.get(idx, [])]
        tracks = tracker.update_tracks(ds_in, frame=frame)
        ft = []
        for t in tracks:
            if not t.is_confirmed():
                continue
            l, top, w, h = t.to_ltwh()
            ids.add(t.track_id)
            ft.append({"track_id": t.track_id,
                       "bbox_ltwh": [round(l, 1), round(top, 1), round(w, 1), round(h, 1)]})
            if writer is not None:
                cv2.rectangle(frame, (int(l), int(top)), (int(l + w), int(top + h)), (0, 255, 0), 2)
                cv2.putText(frame, f"ID {t.track_id}", (int(l), int(top) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        frames.append({"frame_index": idx, "tracks": ft})
        if writer is not None:
            writer.write(frame)
        idx += 1
    cap.release()
    if writer is not None:
        writer.release()

    out = {"save_name": name, "source_video_path": vpath, "fps": rec["fps"],
           "width": rec["width"], "height": rec["height"],
           "num_unique_tracks": len(ids), "frames": frames}
    with open(os.path.join(TRACKS_DIR, f"{name}_tracks.json"), "w") as f:
        json.dump(out, f)
    print(f"  [OK] {name}: {idx} frames, {len(ids)} tracks")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save-video", action="store_true", help="also write annotated tracked .mp4 files")
    args = ap.parse_args()
    os.makedirs(TRACKS_DIR, exist_ok=True)
    files = [j for j in sorted(glob.glob(os.path.join(DET_DIR, "*.json")))
             if Path(j).stem.startswith(PREFIXES_TO_TRACK)]
    print(f"{len(files)} detection files to track")
    for jp in files:
        track_one(jp, args.save_video)


if __name__ == "__main__":
    main()
