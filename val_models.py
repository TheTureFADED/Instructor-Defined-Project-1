from pathlib import Path
import torch
from ultralytics import YOLO
import os
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
from train_config import BASE, RUNS, RESULTS, DATASETS, PREV, OLD_RUNS

# runs = ["yolo26n_run"]
runs = ["yolo26n_run", "00_yolo26s", "01_yolo26n", "02_yolo11s", "03_yolo26m",
        "01_imgsz_960", "10_960_scale09"]   # last two: old project (Part III/IV)
# runs = ["03_yolo26m"]

# weights = RUNS / runs / "weights" / "best.pt"


def finished_epochs(run_dir: Path) -> int:
    f = run_dir / "results.csv"
    if not f.exists():
        return 0
    with open(f) as fh:
        return max(sum(1 for _ in fh) - 1, 0)


def evaluate() -> dict:
    """Validate runs/<name>/weights/best.pt and save metrics to results/metrics/<name>_<split>.json.
    """

    for run in runs:

        weights = RUNS / run / "weights" / "best.pt"
        run_dir = RUNS / run
        if not weights.exists():              # old project run
            weights = OLD_RUNS / run / "weights" / "best.pt"
            run_dir = PREV / run
        model = YOLO(str(weights))
        args = model.ckpt["train_args"]
        # size = imgsz or args["imgsz"]
        tag = f"{run}_test" 
        r = model.val(data=args["data"], batch=args["batch"], split="test", imgsz=args["imgsz"],
                      max_det=args.get("max_det", 1000), project=str(RUNS), name=tag, exist_ok=True)
        out = {
            "name": run,
            # "split": split,
            "model": Path(str(args["model"])).name,
            "train_imgsz": args["imgsz"],
            # "imgsz": size,
            "precision": float(r.box.mp),
            "recall": float(r.box.mr),
            "mAP50": float(r.box.map50),
            "mAP50_95": float(r.box.map),
            "per_class_mAP50_95": {r.names[i]: float(v) for i, v in enumerate(r.box.maps)},
            "speed_ms": {k: round(v, 2) for k, v in r.speed.items()},
            "epochs_trained": finished_epochs(run_dir),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        }
        dest = RESULTS / "metrics" / f"{tag}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(out, indent=2))
        print(json.dumps({k: v for k, v in out.items() if k != "per_class_mAP50_95"}, indent=2))
        print(f"-> {dest}")
    return out

if __name__ == "__main__":
    evaluate()