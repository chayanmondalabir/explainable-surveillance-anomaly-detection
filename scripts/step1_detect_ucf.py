"""
Step 1 - Object detection on UCF-Crime clips (YOLO11n, COCO weights, no fine-tuning).

Runs YOLO11n on every frame of every clip under $DATA_ROOT/UCF-Crime/UCF-Crime/<class>/
and stores all detections of the five classes of interest
(person, car, backpack, handbag, suitcase) as one JSON per clip:

    $RUN_ROOT/step1/stage1_detections/ucfcrime_<class>_<clip>.json

Each record holds: save_name, source_video_path, fps, width, height,
num_frames_processed and, per frame, [{bbox_xyxy, confidence, class_id}].
Step 2 (tracking) and Step 4a (feature extraction) reuse these files, so the
detector is never re-run.

Usage
-----
    export DATA_ROOT=/path/to/datasets      # contains UCF-Crime/UCF-Crime/<class>/*.mp4
    export RUN_ROOT=./runs
    python scripts/step1_detect_ucf.py [--save-video]

Note: the default detection threshold is the Ultralytics default (conf = 0.25).
"""
import argparse
import glob
import json
import os
from pathlib import Path

import cv2
from ultralytics import YOLO

DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
RUN_ROOT = os.environ.get("RUN_ROOT", "./runs")

UCF_CRIME_ROOT = f"{DATA_ROOT}/UCF-Crime/UCF-Crime"
OUT_DIR = f"{RUN_ROOT}/step1"
DET_DIR = f"{OUT_DIR}/stage1_detections"

CLASSES_OF_INTEREST = [0, 2, 24, 26, 28]  # person, car, backpack, handbag, suitcase (COCO ids)
MAX_FRAMES_SAFETY_CAP = 3000


def run_detection_on_video(model, video_path, save_name, save_video=False):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [SKIP] Could not open {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_in_file = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = None
    if save_video:
        writer = cv2.VideoWriter(os.path.join(OUT_DIR, f"{save_name}.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    frames, n_det, idx = [], 0, 0
    while idx < MAX_FRAMES_SAFETY_CAP:
        ok, frame = cap.read()
        if not ok:
            break
        res = model(frame, classes=CLASSES_OF_INTEREST, verbose=False)[0]
        dets = []
        for box in res.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            dets.append({
                "bbox_xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "confidence": round(float(box.conf[0]), 4),
                "class_id": int(box.cls[0]),
            })
        frames.append({"frame_index": idx, "detections": dets})
        n_det += len(dets)
        if writer is not None:
            writer.write(res.plot())
        idx += 1

    cap.release()
    if writer is not None:
        writer.release()

    record = {
        "save_name": save_name,
        "source_video_path": video_path,
        "fps": fps,
        "width": width,
        "height": height,
        "num_frames_processed": idx,
        "frames": frames,
    }
    with open(os.path.join(DET_DIR, f"{save_name}.json"), "w") as f:
        json.dump(record, f)

    note = f" (WARNING: {total_in_file} frames in file, truncated at {MAX_FRAMES_SAFETY_CAP})" \
        if total_in_file > MAX_FRAMES_SAFETY_CAP else ""
    print(f"  [OK] {save_name}: {idx} frames, {n_det} detections{note}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save-video", action="store_true", help="also write annotated .mp4 files")
    args = ap.parse_args()

    os.makedirs(DET_DIR, exist_ok=True)
    if not os.path.isdir(UCF_CRIME_ROOT):
        raise SystemExit(f"UCF-Crime folder not found: {UCF_CRIME_ROOT} (set DATA_ROOT)")

    model = YOLO("yolo11n.pt")
    classes = sorted(d for d in os.listdir(UCF_CRIME_ROOT)
                     if os.path.isdir(os.path.join(UCF_CRIME_ROOT, d)))
    print(f"Found {len(classes)} class folders: {classes}")
    for cls in classes:
        videos = sorted(glob.glob(os.path.join(UCF_CRIME_ROOT, cls, "*.mp4")) +
                        glob.glob(os.path.join(UCF_CRIME_ROOT, cls, "*.mov")))
        print(f"Class '{cls}': {len(videos)} videos")
        for v in videos:
            run_detection_on_video(model, v, f"ucfcrime_{cls}_{Path(v).stem}", args.save_video)


if __name__ == "__main__":
    main()
