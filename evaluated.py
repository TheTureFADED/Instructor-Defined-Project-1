
""" 00_yolo26s
          
01_yolo26n
02_yolo11s
03_yolo26m """
from pathlib import Path
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
from train_config import BASE, RUNS, RESULTS, DATASETS, PREV

# runs = ["yolo26n_run"]
# runs = ["yolo26n_run", "00_yolo26s"] 
runs = ["00_yolo26s", "01_yolo26n", "02_yolo11s", "03_yolo26m", "01_imgsz_960", "10_960_scale09"]

# one figure per group: name -> runs
groups = {
    "compare_map": ["00_yolo26s", "01_yolo26n", "02_yolo11s", "03_yolo26m"],
    "compare_map_part3_4": ["00_yolo26s", "01_imgsz_960", "10_960_scale09"],
}


def csv_path(run):
    """New runs live in runs/, old ones (Part III/IV) in previous_runs/."""
    p = RUNS / run / "results.csv"
    return p if p.exists() else PREV / run / "results.csv"

# weights = RUNS / run / "weights" / "best.pt"
colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8e44ad", "#d63031"]
run_color = {run: colors[i % len(colors)] for i, run in enumerate(runs)}   # same color everywhere


FIG_DIR = RESULTS / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)



for run in runs:
    df = pd.read_csv(csv_path(run))

    
    df.columns = df.columns.str.strip()

    epochs = df["epoch"]
    last_epoch = epochs.max()

    fig, ax = plt.subplots(1, 3, figsize=(13, 4))

    
    ax[0].plot(epochs, df["train/box_loss"], color=colors[0], label="train")
    ax[0].plot(epochs, df["val/box_loss"], color=colors[1], label="val")
    best = df["val/box_loss"].idxmin()
    ax[0].plot(df["epoch"][best], df["val/box_loss"][best], "o", color=colors[1])
    ax[0].set_title("box loss (val min at epoch " + str(df["epoch"][best]) + ")")
    ax[0].set_xlabel("epoch")
    ax[0].legend()

   
    ax[1].plot(epochs, df["train/cls_loss"], color=colors[0], label="train")
    ax[1].plot(epochs, df["val/cls_loss"], color=colors[1], label="val")
    best = df["val/cls_loss"].idxmin()
    ax[1].plot(df["epoch"][best], df["val/cls_loss"][best], "o", color=colors[1])
    ax[1].set_title("cls loss (val min at epoch " + str(df["epoch"][best]) + ")")
    ax[1].set_xlabel("epoch")
    ax[1].legend()

    
    ax[2].plot(epochs, df["metrics/mAP50-95(B)"], color=colors[0])
    best = df["metrics/mAP50-95(B)"].idxmax()
    best_map = df["metrics/mAP50-95(B)"][best]
    ax[2].plot(df["epoch"][best], best_map, "o", color=colors[0])
    ax[2].set_title("val mAP50-95 (best " + str(round(best_map, 3)) + " at epoch " + str(df["epoch"][best]) + ")")
    ax[2].set_xlabel("epoch")

    
    for a in ax:
        a.axvspan(last_epoch - 10, last_epoch, color="lightgrey", alpha=0.4)
        a.grid(True, alpha=0.3)

    fig.suptitle(run + "  (grey = mosaic off, last 10 epochs)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{run}_loss.png", dpi=150)
    plt.close(fig)
    print("saved", FIG_DIR / f"{run}_loss.png")

for fig_name, group in groups.items():
    plt.figure(figsize=(8, 4.5))
    for run in group:
        df = pd.read_csv(csv_path(run))
        df.columns = df.columns.str.strip()
        plt.plot(df["epoch"], df["metrics/mAP50-95(B)"], color=run_color[run], label=run)
    plt.title("val mAP50-95 per epoch")
    plt.xlabel("epoch")
    plt.ylabel("mAP50-95")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{fig_name}.png", dpi=150)
    plt.close()
    print("saved", FIG_DIR / f"{fig_name}.png")
