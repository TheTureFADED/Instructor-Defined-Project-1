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
