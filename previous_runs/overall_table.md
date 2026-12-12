# All runs

| Run | Change vs baseline | val P | val R | val mAP50 | val mAP50-95 | Δ val (pts) | best ep | test mAP50 | test mAP50-95 | Δ test (pts) | train h |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 00_baseline | none (baseline) | 0.521 | 0.401 | 0.401 | **0.232** | +0.0 | 68/100 | 0.335 | 0.188 | +0.0 | 6.1 |
| 01_imgsz_960 | batch=8, imgsz=960 | 0.593 | 0.487 | 0.507 | **0.304** | +7.2 | 55/100 | 0.413 | 0.240 | +5.2 | 14.1 |
| 10_960_scale09 | batch=8, imgsz=960, scale=0.9 | 0.617 | 0.479 | 0.509 | **0.306** | +7.4 | 80/100 | 0.420 | 0.243 | +5.5 | 14.5 |
| 20_yolo11s | model=yolo11s.pt | 0.535 | 0.390 | 0.392 | **0.226** | -0.6 | 77/100 | 0.327 | 0.186 | -0.2 | 5.1 |

Inference at a different size than training (val only):

| Run | train imgsz | infer imgsz | val P | val R | val mAP50 | val mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| 01_imgsz_960 | 960 | 1280 | 0.616 | 0.522 | 0.544 | 0.332 |

Δ = difference in percentage points of mAP50-95 vs `00_baseline`. Test = VisDrone2019-DET test-dev, evaluated once per final model; all choices were made on val.
