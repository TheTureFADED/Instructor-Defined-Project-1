"""Build the result tables from results.csv (val curves) and results/metrics/*_test.json (test).

Writes results/tables/master.csv + .md, part4.csv + .md, per_class_test.csv + .md.
Usage:  python make_tables.py
"""
import json
import pandas as pd
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops
from train_config import RUNS, PREV, RESULTS

runs = ["01_yolo26n", "00_yolo26s", "03_yolo26m", "02_yolo11s", "01_imgsz_960", "10_960_scale09"]
TABLES = RESULTS / "tables"
TABLES.mkdir(parents=True, exist_ok=True)


def run_file(run, name):
    """New runs live in runs/, old ones (Part III/IV) in previous_runs/."""
    p = RUNS / run / name
    return p if p.exists() else PREV / run / name


def to_md(df):
    """DataFrame -> Markdown table (no extra package needed)."""
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def save(df, name):
    df.to_csv(TABLES / f"{name}.csv", index=False)
    (TABLES / f"{name}.md").write_text(to_md(df), encoding="utf-8")
    print(f"\n{name}:\n{df.to_string(index=False)}")


rows, curves, per_class = [], [], {}
for run in runs:
    d = pd.read_csv(run_file(run, "results.csv"))
    d.columns = d.columns.str.strip()
    best = d.loc[d["metrics/mAP50-95(B)"].idxmax()]          # best epoch row (val)
    last = d.iloc[-1]
    test = json.loads((RESULTS / "metrics" / f"{run}_test.json").read_text())

    model = YOLO(str(run_file(run, "weights/best.pt")))
    params = sum(p.numel() for p in model.model.parameters())   # unfused (as trained)
    model.fuse()
    params_f = sum(p.numel() for p in model.model.parameters()) # fused (inference)
    gflops_f = get_flops(model.model, imgsz=640)

    rows.append({
        "run": run, "model": test["model"], "imgsz": test["train_imgsz"],
        "params_M": round(params / 1e6, 2), "params_fused_M": round(params_f / 1e6, 2),
        "GFLOPs_fused@640": round(gflops_f, 1),
        "best_ep": int(best["epoch"]),
        "val_P": best["metrics/precision(B)"], "val_R": best["metrics/recall(B)"],
        "val_mAP50": best["metrics/mAP50(B)"], "val_mAP50-95": best["metrics/mAP50-95(B)"],
        "test_P": test["precision"], "test_R": test["recall"],
        "test_mAP50": test["mAP50"], "test_mAP50-95": test["mAP50_95"],
        "val_to_test": test["mAP50_95"] - best["metrics/mAP50-95(B)"],
        "infer_ms": test["speed_ms"]["inference"],
        "train_h": last["time"] / 3600,
    })
    curves.append({
        "run": run,
        "best_ep": int(best["epoch"]),
        "val_box_min_ep": int(d.loc[d["val/box_loss"].idxmin(), "epoch"]),
        "val_cls_min_ep": int(d.loc[d["val/cls_loss"].idxmin(), "epoch"]),
        "best_to_ep100": last["metrics/mAP50-95(B)"] - best["metrics/mAP50-95(B)"],
        "cls_gap_ep100": last["val/cls_loss"] - last["train/cls_loss"],
        "test_mAP50-95": test["mAP50_95"],
    })
    per_class[run] = test["per_class_mAP50_95"]

master = pd.DataFrame(rows).round(3)
save(master, "master")

part4 = pd.DataFrame(curves).round(3)
part4 = part4[part4["run"].isin(["01_imgsz_960", "10_960_scale09"])]
save(part4, "part4")

pc = pd.DataFrame(per_class).round(3).rename_axis("class").reset_index()
save(pc, "per_class_test")
