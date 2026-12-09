# From paper to code

| Paper section | Question | Scripts | Output / log |
|---|---|---|---|
| 4.1, 4.2 | datasets, splits, duplicate groups | 2b, 6d, `export_release_tables.py` | `release/clips_*.csv`, `release/splits_*.csv`, `release/near_duplicate_*.csv` |
| 5.1 | random split versus held-out scenes | 2c, 6a | repeated-partition tables |
| 5.2 | backbone comparison, tracked-object crops | 3c, 6b | paired intervals (`paired_comparisons.csv`) |
| 5.3 | shortcut and robustness audit (edits, borders, probes) | 3d, 3e, 6e, 7a-7c | `results/logs/step7*.log` |
| 5.4 | final model performance | 4b, `export_release_tables.py` | `release/oof_scores_*.csv` |
| 5.5 | explanation quality, deletion test, object share | 4b, 6c, 6f | `release/deletion_trajectories_*.csv`, `results/logs/step4b_*.log`, `step6f_*.log` |
| 5.6 | Grad-CAM versus object attribution | 4c | Grad-CAM tables |
| 5.7 | speed and efficiency | 5a, 5b, 5c, 8 | latency JSON, speed-accuracy tables |
| 5.8 | does tracking matter? | 9a, 9b | crop-set ablation |
| 5.9 | pixel-level masking | 10a, 10b | masking tables |
| 5.10 | clip selection, length and storage controls | 11, 11b, 12, 12b | `results/logs/step11b_*.log`, `step12_*.log` |
| 5.11 | temporal-pooling and multiple-instance heads | 13 | `results/logs/step13_*.log` |
| 5.12 | per-scene results and sensitivity | 14 | `results/logs/step14_*.log` |
| 5.13 | rolling-window test of the evidence | 15 | `results/logs/step15_*.log` |

Section numbers follow the revised manuscript.
