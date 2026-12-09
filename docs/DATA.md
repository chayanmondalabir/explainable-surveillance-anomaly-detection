# Data

This repository releases **identifiers, labels, groups, splits and trim boundaries** that point to the original benchmarks. The 340 UCF-Crime clips used in the paper are offered as one zip file in the GitHub Release (link in the README) so that the experiments can be repeated exactly; ShanghaiTech is not redistributed.

## Downloads

| Data | Link |
|---|---|
| UCF-Crime subset (340 clips, 1.4 GB) | `https://github.com/chayanmondalabir/explainable-surveillance-anomaly-detection/releases/download/v1.0.0/UCF-340.zip` (GitHub Release asset) |
| ShanghaiTech Campus, test split | https://www.kaggle.com/datasets/nikanvasei/shanghaitech-campus-dataset-test |
| Original UCF-Crime | project page of Sultani et al. |

## ShanghaiTech Campus (test split)

* Source: Luo, Liu and Gao, *A Revisit of Sparse Coding Based Anomaly Detection in Stacked RNN Framework*, ICCV 2017, in the weakly supervised reorganisation of Zhong et al., CVPR 2019.
* Used: the 199-video test split (155 normal, 44 abnormal) from all 13 scenes; one video = one clip.
* Identifier: the video folder name, `<scene>_<video>` (for example `01_0014`); the scene label is the part before the underscore.
* Annotation file: `SHANGHAI_test.txt`, one line per video: `<relative path> <frames> <label> <anomaly start> <anomaly end>`.
* Released: `release/clips_shanghaitech.csv` (identifier, scene, label, outer fold, crop and track counts) and `release/shanghaitech_scene_counts.csv`.

## UCF-Crime subset (340 clips)

* Source: Sultani, Chen and Shah, *Real-World Anomaly Detection in Surveillance Videos*, CVPR 2018.
* The subset was selected and trimmed by hand from the public videos.

### Selection rule

| Part | Rule |
|---|---|
| Anomalous | 20 videos for each of the 13 crime classes: Abuse, Arrest, Arson, Assault, Burglary, Explosion, Fighting, RoadAccidents, Robbery, Shooting, Shoplifting, Stealing, Vandalism (260 clips). |
| Normal | 80 videos from the normal class. |
| Label | binary (normal / anomalous); the crime class is not used for training. |

### Trimming rule

* Anomalous videos were cut to the part in which the event takes place, plus about 2 to 3 seconds before and after it.
* Normal videos were shortened to a segment of ordinary activity.
* All clips are 320 x 240 pixels at 30 frames per second,.

### Identifiers and trim boundaries

The start and end frames of the manual cuts were not logged. The exact trimmed clips are therefore provided in the Release archive; the offsets file below is an optional extra.

* `release/clips_ucf_crime.csv`: the 340 clip identifiers (`<class>/<file>`), labels, class, duplicate group and outer fold.
* `release/ucf_trim_offsets.csv` (optional, only if present): for every clip, the original benchmark video (`source_video`), `start_frame`, `end_frame` (0-based, inclusive, in the source video), clip length and frame rate, start and end in seconds, and the match error of the locating procedure. It was produced with `tools/recover_trim_offsets.py`, which locates each clip inside the public original by comparing grey-level thumbnails of every frame; rows with `status` other than `ok` were checked by eye.
* With the originals and this file, the subset is re-created by cutting `[start_frame, end_frame]` from each `source_video` (for example frame by frame with OpenCV, or with `ffmpeg` and re-encoding).

### Near-duplicate groups

Two clips are linked when the cosine similarity of their L2-normalised mean ViT-B (ImageNet-21k) frame embeddings exceeds 0.97; a group is a connected component of this graph (single linkage). The 340 clips form 333 groups; seven pairs are linked, all in the normal class. Released: `release/near_duplicate_groups_ucf_crime.csv` (members of every group) and `release/near_duplicate_pairs_ucf_crime.csv` (the linked pairs with their cosine similarity). Groups are never split across folds.

### Scene labels

UCF-Crime has no scene or camera annotation. Duplicate groups are therefore the only grouping available; the paper discusses what this does and does not control (Sections 4.2 and 5.10).

## Layout expected by the scripts

```text
./data/
├── UCF-Crime/UCF-Crime/<class>/<clip>.mp4          # the 340 trimmed clips (see above)
└── ShanghaiTech/SHANGHAI/SHANGHAI_Test/
    ├── SHANGHAI_test.txt
    └── <scene>_<video>/<frame>.jpg                 # frames of every test video
```

`python tools/list_clips.py` lists the UCF-Crime clips found under `./data`.

## Licences of the data

Follow the terms of the dataset owners when you download and use UCF-Crime and ShanghaiTech. The UCF-Crime clips in the Release are provided for research reproduction only.
