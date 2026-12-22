# Supplementary tables and figures

Supplement to: *Explainable Surveillance Video Anomaly Detection Using Tracked-Object Evidence and Frozen CLIP Features with Leakage-Aware Evaluation* (IJIES).

The tables and figures below were moved out of the paper to keep it short. Numbers are identical to those of the manuscript version of December 2026. Each CSV file is the table as printed; intervals are 95% intervals as in the paper.

## Tables

| Supplement | Content | File |
|---|---|---|
| Table S1 | Effect of non-content edits on ShanghaiTech (share of changed predictions and AUC); last row: edit applied to the pixels before detection. | `tables/Table_S1.csv` |
| Table S2 | Grad-CAM compared with the removal-based attribution. | `tables/Table_S2.csv` |
| Table S3 | Per-stage latency, median (95th percentile) in ms, on 8 normal UCF-Crime clips; IoU column at stride 1. †Slow post-processing in the first run (22.8 ms), 12.1 ms when repeated. | `tables/Table_S3.csv` |
| Table S4 | Paired AUC differences between the configurations of Table 5 (k: frame stride). | `tables/Table_S4.csv` |
| Table S5 | Pixel-level masking of one track: fall of the confidence in logits (share of alerts with a changed verdict) and paired difference to a random track (95% CI). | `tables/Table_S5.csv` |
| Table S6 | Alternative heads on the same frozen CLIP features: AUC (H0) or paired difference to H0 (95% CI) with verdict [r] retained, [i] inconclusive, [w] worse. | `tables/Table_S6.csv` |
| Table S7 | Final model on ShanghaiTech by scene (threshold 0). n/a: only one class in the scene. | `tables/Table_S7.csv` |
| Table S8 | Sensitivity of the pooled ShanghaiTech AUC (BA: balanced accuracy; n/a: not applicable). | `tables/Table_S8.csv` |
| Table S9 | Operating point at threshold 0 of the configurations of Table 9 (FA: false alarms; M: misses). | `tables/Table_S9.csv` |

## Figures

| Supplement | Content | File |
|---|---|---|
| Figure S1 | ROC curves and confusion matrices of the final model at threshold : (a), (b) ShanghaiTech with unseen scenes; (c), (d) UCF-Crime with grouped cross-validation. | `figures/Figure_S1_roc_confusion.png` |
| Figure S2 | Grad-CAM of the highest-scoring true alarm on ShanghaiTech (top) and UCF-Crime (bottom). Warmer colours mean more evidence for the verdict; white boxes mark tracked objects. | `figures/Figure_S2_gradcam.png` |
| Figure S3 | AUC against real-time factor at 30 fps for both trackers and frame strides  (ShanghaiTech, T4). Bars: 95% CI; shaded: faster than real time. | `figures/Figure_S3_speed_accuracy.png` |

## Where these appear in the paper

Table S1 (edit effects), Table S2 (Grad-CAM comparison), Table S3 (per-stage latency), Table S4 (paired speed differences), Table S5 (pixel-level masking), Table S6 (alternative heads), Table S7 (per-scene results), Table S8 (pooled-AUC sensitivity), Table S9 (operating points), Figure S1 (ROC curves and confusion matrices), Figure S2 (Grad-CAM example), Figure S3 (AUC against real-time factor).

The code and the stored scores that regenerate these tables are described in `docs/RESULTS_MAP.md`.
