# Release files

All files in `release/` are produced by `scripts/export_release_tables.py` from the saved outputs of Steps 2b, 4a and 4b, and every file is listed with its SHA-256 checksum in `release/MANIFEST.json`. `<tag>` is `shanghaitech` or `ucf_crime`.

| File | One row per | Columns |
|---|---|---|
| `clips_<tag>.csv` | clip | `clip` (identifier), `dataset`, `label` (1 = anomalous), `label_name`, `video_class` (UCF-Crime class folder; empty for ShanghaiTech), `scene` (ShanghaiTech scene; empty for UCF-Crime), `group` (scene, or UCF-Crime duplicate group `Gnnnn`), `outer_fold`, `n_sampled_frames` (16), `n_crops` (confirmed-track crops used by the final model), `n_tracks` |
| `oof_scores_<tag>.csv` | clip | `clip`, `label`, `group`, `outer_fold`, `score` (out-of-fold logit of the final model), `alert` (`score > 0`), `score_scene_part`, `score_object_part`, `score_bias` (they add up to `score`), `n_crops`, `n_tracks` |
| `splits_outer_<tag>.csv` | (fold, clip) | `fold`, `clip`, `role` (`train` or `test`) |
| `splits_inner_<tag>.csv` | (outer fold, training clip) | `outer_fold`, `clip`, `inner_fold` (0 to 2; the grouped inner 3-fold assignment used to choose C; edited copies of a clip share the fold) |
| `inner_selection_<tag>.csv` | outer fold | `outer_fold`, `chosen_C`, `refit_equals_stored` (only when exported with `--refit`) |
| `deletion_trajectories_<tag>.csv` | (clip, ordering, fraction) | `clip`, `label`, `alert`, `ordering` (attribution (ours), box size, detector confidence, random, least important), `deleted_fraction` (0.1, 0.2, 0.3, 0.5), `confidence_drop` (logit units, in the direction of the predicted class); clips with at least two crops |
| `near_duplicate_groups_ucf_crime.csv` | UCF-Crime group | `group`, `size`, `members`, `labels` |
| `near_duplicate_pairs_ucf_crime.csv` | linked pair | `clip_a`, `clip_b`, `cosine_vit_b`, `group` |
| `shanghaitech_scene_counts.csv` | scene | `scene`, `clips`, `anomalous`, `normal` |
| `ucf_trim_offsets.csv` | UCF-Crime clip | `clip`, `source_video`, `start_frame`, `end_frame`, `n_frames`, `fps`, `start_s`, `end_s`, `match_error`, `runner_up_error`, `status` |
| `paired/oof_scores_<dataset>.csv`, `paired/paired_comparisons.csv` | clip / comparison | the score columns of every compared configuration and the paired intervals written by Step 6b (`clip`, `label`, `group`, one score column per configuration) |
| `models/model_coefficients_<tag>.npz` | outer fold | `mu`, `sd` (standardiser), `w`, `b` (weights and bias of the final model), `fold_of`, `names` |
| `expected_headline.json` | dataset | the pooled AUC and interval reported in the paper, used by the verifier |
| `MANIFEST.json` | file | size, SHA-256, row count, and the consistency checks that the exporter ran |

## How the pooled metrics follow from these files

* **Pooled AUC**: `roc_auc_score(label, score)` over all rows of `oof_scores_<tag>.csv`.
* **Clustered bootstrap interval**: resample the values of `group` with replacement (all clips of a drawn group are kept), recompute the AUC, take the 2.5 and 97.5 percentiles. ShanghaiTech groups are the 13 scenes; UCF-Crime groups are the 333 duplicate groups.
* **Paired intervals**: the same resamples are used for both score columns of a comparison; `scripts/verify_pooled_metrics.py --paired` does this for the multi-column files written by Step 6b.
* **Alerts and errors**: `alert = score > 0`; false alarms and misses follow from `alert` and `label`.
* **Explanation faithfulness**: the mean of `confidence_drop` over alerts for each `ordering` and fraction gives the deletion test; clips with fewer than two crops are excluded by construction.
* **Score decomposition**: for every clip, `score = score_scene_part + score_object_part + score_bias`; the coefficients in `models/` reproduce it from the clip features.
