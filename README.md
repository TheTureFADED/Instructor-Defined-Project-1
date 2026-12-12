# Instructor-Defined-Project-1

## Environment setup (Windows, NVIDIA GPU)

Training needs a Python whose PyTorch is built with CUDA. With a CPU-only build, one epoch on
VisDrone takes about 34 minutes on the CPU instead of about 2-3 minutes on the GPU.

Tested on: Windows 11, NVIDIA GeForce RTX 3080 Laptop GPU (16 GB), Python 3.14,
torch 2.14 + CUDA 12.6, Ultralytics 8.4.215.

### 1. Create the virtual environment with the official Windows Python

```powershell
python3.14 -m venv .venv
```

If `python3.14` is not found, use the Python launcher instead: `py -3.14 -m venv .venv`.
Either form asks for a specific Python version, not just `python`. If several Pythons are
installed, `python` runs whichever comes first in PATH (check with `where.exe python`). An MSYS2
Python (`C:\msys64\...`) creates a venv with `bin\` instead of `Scripts\`, and CUDA builds of
PyTorch do not install on it.

### 2. Activate it

```powershell
.venv\Scripts\Activate.ps1
```

The prompt then starts with `(.venv)`. Activation only applies to the current terminal window.
If PowerShell says running scripts is disabled, allow it for this window only and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

In VS Code: `Ctrl+Shift+P` -> **Python: Select Interpreter** -> `.venv\Scripts\python.exe`.

### 3. Install PyTorch (CUDA build) first, then Ultralytics

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
python -m pip install ultralytics==8.4.215
```

The order matters: installing `ultralytics` first pulls in the default PyPI torch, which is
CPU-only on Windows. Ultralytics is pinned so that results are comparable between runs.

### 4. Check the GPU is used

```powershell
python -c "import torch, ultralytics; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), ultralytics.__version__)"
```

Expected: a torch version ending in `+cu126`, then `True` and the GPU name. When training starts,
the Ultralytics header must show `CUDA:0 (...)`, not `CPU`, and `GPU_mem` must be above `0G`.
Passing `device=0` to `train()` makes training stop with an error instead of silently falling back
to the CPU.

### 5. Leave the environment

```powershell
deactivate
```

## Reproduction

All commands run from the repository folder with the venv active (see Environment setup).
Every run uses `seed=0, deterministic=True`, so retraining gives the same `results.csv`
(all columns except time) and the same test metrics. Only inference times (ms) vary between
runs, depending on GPU load.

### 1. Dataset

`VisDrone.yaml` is built into Ultralytics. The first training run downloads VisDrone2019-DET
(train 6,471 / val 548 / test-dev 1,610 images) and converts the labels to YOLO format.
It is saved in the Ultralytics datasets folder; check where with `yolo settings`.

### 2. Train

The weights (`*.pt`) are not in git, so every model has to be trained first.
Each run is saved in `runs/<run name>/`; settings are `BASE` in `train_config.py`.

```powershell
python train.py yolo26s.pt VisDrone.yaml 100 00_yolo26s    # Part I baseline          ~6 h
python train.py yolo26n.pt VisDrone.yaml 100 01_yolo26n    # Part II capacity         ~4 h
python train.py yolo11s.pt VisDrone.yaml 100 02_yolo11s    # Part V YOLO11s           ~5 h
python train.py yolo26m.pt VisDrone.yaml 100 03_yolo26m    # Part II capacity         ~12.5 h
python train.py yolo26s.pt VisDrone.yaml 100 01_imgsz_960     # Part III imgsz 960      ~14 h
python train.py yolo26s.pt VisDrone.yaml 100 10_960_scale09   # Part IV + scale 0.9     ~14.5 h
```

`run_queue.ps1` runs the first four in a row. It expects the venv one folder up
(`..\.venv`); if your `.venv` is inside the repository, change `$py` at the top of the script
to `.venv\Scripts\python.exe`.

The last two runs get their extra settings (imgsz 960, batch 8, scale 0.9) from `EXPERIMENTS`
in `train_config.py`, by run name. Their original results are in `previous_runs/`;
`val_models.py` and `evaluated.py` use `previous_runs/<run>/weights/best.pt` when
`runs/<run>/` has no weights.

### 3. Evaluate on test-dev

```powershell
python val_models.py
```

Validates each run's `best.pt` on the test-dev split and writes
`results/metrics/<run>_test.json` (P, R, mAP50, mAP50-95, per class, speed) and the
confusion matrices in `runs/<run>_test/`.

### 4. Figures, tables, summary

```powershell
python evaluated.py         # loss and mAP curves  -> results/figures/
python make_tables.py       # master / Part IV / per-class tables -> results/tables/
python update_results.py    # run overview -> training_results.md
```

### 5. Analysis notebook

Open `Analysis.ipynb`, select the `.venv` kernel and **Run All**. It needs steps 3 and 4
first, because it shows the figures from `results/figures/` and reads `results/metrics/`.
