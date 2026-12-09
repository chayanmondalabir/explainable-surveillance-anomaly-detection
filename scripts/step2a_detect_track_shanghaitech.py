# STEP 2a: run YOLOv11 + DeepSORT on the ShanghaiTech TEST clips (frame folders),
# saving JSON in the SAME format as your UCF-Crime Step 1 and Step 2 outputs.
# Notebook setup: GPU on, add the ShanghaiTech dataset as input, then:  !pip install ultralytics deep-sort-realtime
import os, glob, json, cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# ---------------- PATHS (each can be overridden with an environment variable of the same name) ----------------
SH_BASE = os.environ.get("SH_BASE", "./data/ShanghaiTech/SHANGHAI/SHANGHAI_Test")
SH_ANNOT = os.environ.get("SH_ANNOT", "./data/ShanghaiTech/SHANGHAI/SHANGHAI_Test/SHANGHAI_test.txt")
# --------------------
OUT_DET = os.environ.get("OUT_DET", "./runs/step2a/shanghaitech_detections")
OUT_TRK = os.environ.get("OUT_TRK", "./runs/step2a/shanghaitech_tracks")
os.makedirs(OUT_DET, exist_ok=True); os.makedirs(OUT_TRK, exist_ok=True)

CLASSES_OF_INTEREST = [0, 2, 24, 26, 28]      # person, car, backpack, handbag, suitcase (same as Stage 1)
IMG_EXTS = [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"]
model = YOLO("yolo11n.pt")

def frame_files(folder):
    for ext in IMG_EXTS:
        fs = sorted(glob.glob(os.path.join(folder, f"*{ext}")))
        if fs: return fs
    return []

clips = []
with open(SH_ANNOT) as f:
    for line in f:
        p = line.strip().split()
        if len(p) != 5: continue
        rel_fixed = p[0].split("/", 1)[1]            # drop the redundant leading "SHANGHAI_TEST/"
        clips.append({"name": os.path.basename(p[0]),
                      "folder": os.path.join(SH_BASE, rel_fixed),
                      "label": "abnormal" if int(p[2]) == 1 else "normal"})
print(f"{len(clips)} clips listed in the annotation file")

for ci, clip in enumerate(clips):
    det_path = os.path.join(OUT_DET, f"{clip['name']}.json")
    trk_path = os.path.join(OUT_TRK, f"{clip['name']}_tracks.json")
    if os.path.isfile(det_path) and os.path.isfile(trk_path):
        continue                                     # resume support
    files = frame_files(clip["folder"])
    if not files:
        print(f"  [SKIP] no frames in {clip['folder']}"); continue

    tracker = DeepSort(max_age=30)
    det_frames, trk_frames = [], []
    for idx, fp in enumerate(files):
        frame = cv2.imread(fp)
        if frame is None:
            det_frames.append({"frame_index": idx, "detections": []})
            trk_frames.append({"frame_index": idx, "tracks": []}); continue
        res = model(frame, classes=CLASSES_OF_INTEREST, verbose=False)[0]
        dets, ds_in = [], []
        for b in res.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            conf, cls = float(b.conf[0]), int(b.cls[0])
            dets.append({"bbox_xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                         "confidence": round(conf, 4), "class_id": cls})
            ds_in.append(([x1, y1, x2 - x1, y2 - y1], conf, cls))
        det_frames.append({"frame_index": idx, "detections": dets})

        trks = []
        for t in tracker.update_tracks(ds_in, frame=frame):
            if not t.is_confirmed(): continue
            l, top, w, h = t.to_ltwh()
            trks.append({"track_id": t.track_id,
                         "bbox_ltwh": [round(l, 1), round(top, 1), round(w, 1), round(h, 1)],
                         "det_class": t.get_det_class(),
                         "matched_this_frame": t.time_since_update == 0})
        trk_frames.append({"frame_index": idx, "tracks": trks})

    with open(det_path, "w") as f:
        json.dump({"save_name": clip["name"], "folder": clip["folder"], "label": clip["label"],
                   "num_frames": len(files), "frames": det_frames}, f)
    with open(trk_path, "w") as f:
        json.dump({"save_name": clip["name"], "folder": clip["folder"], "label": clip["label"],
                   "num_frames": len(files), "frames": trk_frames}, f)
    if (ci + 1) % 10 == 0:
        print(f"  done {ci + 1}/{len(clips)} clips")

print("Finished. Detections ->", OUT_DET, "| Tracks ->", OUT_TRK)
