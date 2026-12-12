
from pathlib import Path

REPO = Path(__file__).resolve().parents[0]
RUNS = REPO / "runs"          
RESULTS = REPO / "results"    
PREV = REPO / "previous_runs"                      # old project runs: csv/json/plots + weights/ (weights not in git)



DATASETS = REPO / "datasets"

EPOCHS = 100  

BASE = dict(
    model="yolo26n.pt",      
    data="VisDrone.yaml",    
    epochs=EPOCHS,
    imgsz=640,
    batch=16,
    nbs=64,                  
    optimizer="SGD",         
    lr0=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    cos_lr=False,
    close_mosaic=10,         
    patience=0,              
    max_det=1000,            
    seed=0,
    deterministic=True,
    workers=8,
    device=0
)

# settings that differ from BASE, per run name (runs not listed here use BASE unchanged)
EXPERIMENTS = {
    "01_imgsz_960":   dict(imgsz=960, batch=8),             # Part III: larger input size
    "10_960_scale09": dict(imgsz=960, batch=8, scale=0.9),  # Part IV: + stronger scale augmentation
}
