import sys
from pathlib import Path
from ultralytics import YOLO
from train_config import BASE, RUNS, RESULTS, DATASETS, EXPERIMENTS

if __name__ == "__main__":
    cfg = BASE.copy()

    if len(sys.argv) > 1:
        cfg["model"] = sys.argv[1]
    if len(sys.argv) > 2:
        cfg["data"] = sys.argv[2]
    if len(sys.argv) > 3:
        cfg["epochs"] = int(sys.argv[3])

    model_weights = cfg.pop("model")

    model_tag = Path(model_weights).stem
    data_tag = Path(cfg["data"]).stem
    run_name = sys.argv[4] if len(sys.argv) > 4 else f"{model_tag}_{data_tag}"

    cfg.update(EXPERIMENTS.get(run_name, {}))   # e.g. 01_imgsz_960 -> imgsz=960, batch=8

    model = YOLO(model_weights)
    model.train(
        **cfg,
        project=str(RUNS),
        name=run_name,
    )
