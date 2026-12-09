# Reproducing the experiments

## Environment

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# put UCF-Crime and ShanghaiTech under ./data (layout in docs/DATA.md), or override single paths (UCF_ROOT, SH_BASE, ...)
export RUN_ROOT=./runs               # every step writes to $RUN_ROOT/<step>/
```

GPU steps were run on a free Kaggle notebook (NVIDIA Tesla T4, internet on, half-precision encoders); a single GPU step needs between a few minutes and about three hours. CPU steps were run on the same notebook or on a laptop. Each script starts with a header that states its purpose, inputs, run time and the environment variables that override its paths.

## Order of steps

| Step | Script | Hardware | Reads | Writes |
|---|---|---|---|---|
| 1 | `step1_detect_ucf.py` | GPU | UCF-Crime clips | `step1/stage1_detections/*.json` |
| 2 | `step2_track_ucf.py` | GPU or CPU | step 1, clips | `step2/stage2_tracks/*_tracks.json` |
| 2a | `step2a_detect_track_shanghaitech.py` | GPU | ShanghaiTech frames | `step2a/` detections and tracks |
| 2b | `step2b_scene_features_vitb.py` | GPU | clips, frames | `step2b_features/*_step2b.npz` (ViT-B scene features, used for the leakage audit and the UCF-Crime duplicate groups) |
| 2c | `step2c_protocol_audit.py` | CPU | 2b | matched, repeated leakage audit |
| 3c | `step3c_backbone_features.py` | GPU | clips, frames | `backbones/<encoder>/*_step2b.npz` (ViT-B, DINOv2, CLIP, MobileNetV2 scene and crop features) |
| 3d | `step3d_shortcut_probes_edits.py` | GPU | clips, frames | `step3d_clip_shortcut/*_perturbed.npz` (features of the edited frames; border statistics) |
| 3e | `step3e_robust_training.py` | CPU | 2b, 3c, 3d | edit-augmented training regimes R0, R1, R2 |
| 4a | `step4a_extract_parts.py` | GPU | 1, 2, 2a, 3c | `step4a/<tag>_parts.npz` (frame and crop embeddings, boxes, track ids) |
| 4b | `step4b_explain.py` | CPU | 4a, 3d, 2b | `step4b/<tag>_{models,attr,deletion_arrays}.npz`, `_deletion.csv`, `_explanations.json` (the final model) |
| 4c | `step4c_gradcam.py` | GPU | 4a, 4b | Grad-CAM focus, agreement and patch-deletion tests |
| 5a | `step5a_benchmark.py` | T4 / laptop | normal clips | per-stage latency JSON |
| 5b, 5c | `step5b_speed_accuracy.py`, `step5c_speed_accuracy_paired.py` | GPU | 4b models, ShanghaiTech | speed-accuracy trade-off, per-clip scores |
| 6a | `step6a_leakage_audit_repeated.py` | CPU | 2b, 3c | repeated, matched random versus grouped partitions |
| 6b | `step6b_paired_intervals.py` | CPU | 3c, 3d, 2b, 4b | paired intervals for every named comparison; `oof_scores_*.csv` of all variants |
| 6c-6f | `step6c_evidence_share.py`, `step6d_grouping_sensitivity.py`, `step6e_probe_analysis.py`, `step6f_deletion_coverage.py` | CPU | 2b, 3c, 3d, 4a, 4b | object share, grouping sensitivity, border probe, deletion coverage |
| 7a-7c | `step7a_e2e_edit_extract.py`, `step7b_e2e_edit_analysis.py`, `step7c_e2e_check.py` | GPU, CPU | clips, 3c, 4a | end-to-end edit test |
| 8 | `step8_streaming_latency.py` | GPU | ShanghaiTech, 4b | timed streaming run |
| 9a, 9b | `step9a_tracking_ablation_extract.py`, `step9b_tracking_ablation_analysis.py` | GPU, CPU | 1, 2a, 4a, 4b | does tracking matter? crop-set ablation |
| 10a, 10b | `step10a_patch_masking.py`, `step10b_patch_masking_analysis.py` | GPU, CPU | clips, 4a, 4b | pixel-level masking of one track |
| 11, 11b | `step11_ucf_source_analysis.py`, `step11b_shanghaitech_length_control.py` | CPU | 2b, 3c, 3d | length, size and metadata controls |
| 12, 12b | `step12_shanghaitech_compression_control.py`, `step12b_filesize_matched_pairs.py` | GPU, CPU | ShanghaiTech, 4a | compression control, file-size-matched pairs |
| 13 | `step13_mil_pooling_baselines.py` | CPU | 4a, 2b | temporal-pooling and multiple-instance heads on the same features |
| 14 | `step14_scene_sensitivity.py` | CPU | 3c, 3d, 5c | per-scene results, scene influence, score scales |
| 15 | `step15_rolling_window_evidence.py` | GPU | ShanghaiTech, 4b | rolling-window test of the evidence |
| export | `export_release_tables.py` | CPU | 2b, 4a, 4b (3d with `--refit`) | the files of `release/` |
| verify | `verify_pooled_metrics.py` | CPU | `release/` | recomputes the pooled metrics and intervals |

Steps 6 to 15 only need the outputs of earlier steps.

## Regenerating `release/`

```bash
PARTS_DIR=$RUN_ROOT/step4a MODELS_DIR=$RUN_ROOT/step4b VIT_FEAT_DIR=$RUN_ROOT/step2b_features \
  python scripts/export_release_tables.py --out release            # a few seconds
PERT_DIR=$RUN_ROOT/step3d_clip_shortcut \
  python scripts/export_release_tables.py --out release --refit    # also re-fits the final models (minutes)
python tools/recover_trim_offsets.py --clips-dir ./data/UCF-Crime/UCF-Crime \
  --source-dir /path/to/original/UCF-Crime --out release/ucf_trim_offsets.csv
python scripts/verify_pooled_metrics.py --release release
```

`--refit` re-trains the 13 + 5 final models and records, for every outer fold, the regularisation strength selected by the inner search and whether the re-trained weights equal the stored ones.

## Bootstrap and seeds

* Outer folds: `GroupKFold(13)` over scenes (ShanghaiTech); `StratifiedGroupKFold(5, shuffle=True, random_state=42)` over duplicate groups (UCF-Crime).
* Intervals: group-clustered bootstrap (scenes or duplicate groups drawn with replacement), 2.5 and 97.5 percentiles; seed 0. The number of resamples is set in each script (`N_BOOT`, `BOOT`) and by `--boot` in the verifier; intervals change in the third decimal with the number of resamples, point estimates do not.
* Non-determinism: half-precision GPU feature extraction can differ in the last digits between machines and library versions.

## Figures

```bash
cd figures/scripts
IN_DIR=$RUN_ROOT/step4b python fig_roc_cm.py          # ROC curves and confusion matrices
python fig_examples_compact.py; python fig_gradcam_compact.py
```

`build_pipeline_diagram.js` (pptxgenjs) draws the pipeline diagram.

## Logs

`results/logs/` holds the console output of the analysis steps for which a log was kept. They show every number reported in the paper for those steps, including the sanity checks (for example "recomputed score minus stored Step 4b score: max difference 0.00000").
