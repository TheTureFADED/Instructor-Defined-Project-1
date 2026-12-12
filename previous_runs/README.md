# Previous runs (earlier version of this project)

Copied from the earlier VisDrone_YOLO project (repo VisDrone_YOLO26). These runs were trained with an
earlier, AI-assisted training pipeline, but with the same settings as `BASE` in `train_config.py`
(SGD, lr0 0.01, 100 epochs, batch 16, nbs 64, seed 0, max_det 1000, Ultralytics 8.4.215, RTX 3080 Laptop GPU).
Environment difference: Python 3.12.7 / torch 2.14.1+cu126 (this repo: Python 3.14.7).

Reproducibility check: the new `00_yolo26s` reached val mAP50-95 0.231 (best epoch 68);
the previous `00_baseline` reached 0.232 (best epoch 68).

| Folder | Change vs. baseline | Use |
|---|---|---|
| `00_baseline` | none (yolo26s, 640 px) | reference for the reproducibility check |
| `01_imgsz_960` | imgsz 640 -> 960 | Part III controlled experiment |
| `10_960_scale09` | imgsz 960 + scale 0.5 -> 0.9 | Part IV improvement cycle |
| `20_yolo11s` | yolo11s instead of yolo26s | earlier Part V run (now re-trained as `02_yolo11s`) |

Each folder: `results.csv` (per-epoch curves), `args.yaml` (all settings), `val.json` / `test.json`
(final metrics incl. per-class mAP50-95). `model_stats.json`: parameters, GFLOPs, speed. `overall_table.md`: old summary table.

Each run folder also has `plots/`, copied unchanged from the original Ultralytics output: `results.png` (loss/metric curves), `confusion_matrix(_normalized).png` (val split), `BoxPR/F1/P/R_curve.png` and `labels.jpg` (label statistics). Weights and batch preview images are not included.
