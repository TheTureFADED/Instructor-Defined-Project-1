# Previous runs (earlier version of this project)

Copied from the earlier VisDrone_YOLO project (repo VisDrone_YOLO26). These runs were trained with an
earlier, AI-assisted training pipeline, with the settings of `BASE` in `train_config.py`
(SGD, lr0 0.01, 100 epochs, batch 16, nbs 64, seed 0, max_det 1000, Ultralytics 8.4.215, RTX 3080 Laptop GPU),
except that the two 960 px runs used batch 8 (see the table). With nbs 64 the weights are still updated once
per 64 images in both cases (gradients accumulated over 4 batches of 16 or 8 batches of 8).
Environment difference: Python 3.12.7 / torch 2.14.1+cu126 (this repo: Python 3.14.7).

Reproducibility check: the new `00_yolo26s` and the previous `00_baseline` have identical `results.csv`
files (every column except wall-clock time, all 100 epochs; best val mAP50-95 0.2314 at epoch 68),
and identical test mAP50-95 (0.1880). The same holds for `02_yolo11s` vs `20_yolo11s` (test 0.1856).

| Folder | Change vs. baseline | Use |
|---|---|---|
| `00_baseline` | none (yolo26s, 640 px, batch 16) | reference for the reproducibility check |
| `01_imgsz_960` | imgsz 640 -> 960, batch 16 -> 8 | Part III controlled experiment |
| `10_960_scale09` | as `01_imgsz_960` + scale 0.5 -> 0.9 | Part IV improvement cycle |
| `20_yolo11s` | yolo11s instead of yolo26s | earlier Part V run (now re-trained as `02_yolo11s`) |

Each folder: `results.csv` (per-epoch curves), `args.yaml` (all settings), `val.json` / `test.json`
(final metrics incl. per-class mAP50-95). `model_stats.json`: parameters and GFLOPs. `overall_table.md`: old summary table.

Each run folder also has `plots/`, copied unchanged from the original Ultralytics output: `results.png` (loss/metric curves), `confusion_matrix(_normalized).png` (val split), `BoxPR/F1/P/R_curve.png` and `labels.jpg` (label statistics). Batch preview images are not included. `weights/` (best.pt, last.pt) is used by `val_models.py` but is not in git (`*.pt` is ignored).
To retrain these runs, use `train.py` with the run name (settings come from `EXPERIMENTS` in `train_config.py`), see `run_queue.ps1`.
