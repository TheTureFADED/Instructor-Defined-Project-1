
from pathlib import Path

REPO = Path(__file__).resolve().parents[0]
RUNS = REPO / "runs"          
RESULTS = REPO / "results"    
PREV = REPO / "previous_runs"                      # copied csv/json of the old project
OLD_RUNS = REPO.parents[1] / "VisDrone_YOLO" / "runs"  # old project weights (not in git)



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
