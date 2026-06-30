# AGENTS.md

## Cursor Cloud specific instructions

This is the official INRIA/GRAPHDECO **3D Gaussian Splatting** research codebase (Python/PyTorch + custom **CUDA** extensions). It is a set of CLI tools (`train.py`, `render.py`, `metrics.py`, `convert.py`, `full_eval.py`), not a web/server app. Setup notes from the README still apply; only the cloud-specific caveats are recorded here.

### Critical hardware caveat: no GPU on this VM
- The Cursor Cloud VM has **no NVIDIA GPU, no driver, and no `nvcc`**. The core pipeline is CUDA-only: `train.py`/`render.py` hardcode `device="cuda"` and `gaussian_renderer/__init__.py` imports `diff_gaussian_rasterization` at module top level.
- Consequently, on this VM you **cannot** build the CUDA extensions (`diff-gaussian-rasterization`, `simple-knn`, `fused-ssim`), and you **cannot** run training, rendering, or metrics. To do real work, move to a CUDA GPU machine and build the extensions with `conda run -n gaussian_splatting pip install submodules/diff-gaussian-rasterization submodules/simple-knn submodules/fused-ssim` (CUDA SDK must match PyTorch's CUDA version), then `python train.py -s <dataset>`.

### Python environment
- Managed by Miniconda (installed at `~/miniconda3`). Conda env name: **`gaussian_splatting`** (Python 3.7, **CPU-only** PyTorch 1.12.1). `conda init bash` has been run, so `conda activate gaussian_splatting` works in a fresh login shell; non-interactively use `~/miniconda3/bin/conda run -n gaussian_splatting <cmd>`.
- The env intentionally does **not** follow `environment.yml` verbatim: `environment.yml` pins `cudatoolkit=11.6` and pip-builds the CUDA submodules, which fails without `nvcc`/GPU. The update script installs only the CPU-runnable deps (`torch+cpu`, `torchvision+cpu`, `plyfile`, `tqdm`, `opencv-python`, `joblib`).

### Submodules
- `.gitmodules` lists submodules, but they are **not registered as gitlinks** in the tree, so `git submodule update --init` is a no-op. The update script clones the three CUDA-extension sources directly into `submodules/`. The large optional `SIBR_viewers` (C++/OpenGL viewer) is intentionally not cloned.

### What runs here (CPU) and how to verify
- Runnable on CPU: pure-numpy SfM I/O in `scene/colmap_loader.py`, helpers in `utils/`, and CPU torch ops. Importing the `scene` package or `train.py`/`render.py` fails because the package `__init__` / renderer pull in the unbuilt `simple_knn`/`diff_gaussian_rasterization` extensions — to exercise the data pipeline, import `scene/colmap_loader.py` as a standalone file (add the `scene/` dir to `sys.path`) rather than as `scene.colmap_loader`.
- There is **no test suite and no lint config** in this repo (no pytest/flake8/CI). "Verification" = importing libs and running the COLMAP reader on a dataset.
- Datasets are not committed. The INRIA T&T+DB COLMAP set is at `https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip`; its `*/sparse/0/*.bin` files are valid COLMAP models for the reader.
