# Repository Guidelines

## Project Structure & Module Organization
- `train.py` / `test.py`: entry points for training and evaluation (registration, fusion, or both).
- `model.py`, `Fusion.py`: core SuperFusion model and fusion pipeline.
- `modules/`: network blocks, losses, and CUDA/CuPy IRNN kernels (`IRNN_Forward_cuda.cu`, `IRNN_Backward_cuda.cu`).
- `utils/`: logging, saving, metrics, and segmentation evaluation helpers.
- `dataset/`: expected on-disk layout:
  - Train: `dataset/train/<MSRS|RoadScene>/{ir,vi}/...`
  - Test: `dataset/test/<MSRS|RoadScene>/{ir,vi,ir_warp,flow}/...`
- `checkpoint/`: pretrained weights (e.g., `MSRS.pth`, `RoadScene.pth`).
- `Figure/`: paper figures (not required at runtime).

## Build, Test, and Development Commands
This repo is script-driven (no `pyproject.toml` or package build). Use a Python virtualenv/conda env and install the versions listed in `README.md` (PyTorch, torchvision, kornia, OpenCV, Pillow) plus common deps used in code (`numpy`, `tqdm`, `natsort`) and a CUDA-matched `cupy` build for `modules/irnn.py`.

Examples:
- Registration test: `python test.py --mode=Reg --dataset_name=MSRS`
- Fusion test: `python test.py --mode=Fusion --dataset_name=RoadScene`
- Registration+Fusion: `python test.py --mode="Reg&Fusion" --dataset_name=MSRS` (quote `&` in shells)
- Train reg+fusion: `python train.py --dataroot=./dataset/train/MSRS --stage=RF --resume=./checkpoint/MSRS.pth`

## Coding Style & Naming Conventions
- Follow the style of the file you touch; avoid “drive-by” formatting changes.
- Prefer `snake_case` for functions/variables and `PascalCase` for classes.
- Add/modify CLI flags in `options.py` and document user-facing changes in `README.md`.

## Testing Guidelines
- “Tests” are runnable scripts rather than unit tests. Validate changes by running `test.py` for at least one dataset/mode you affected.
- If you change numerical behavior, include a short note in the PR (expected metric deltas or example outputs).

## Commit & Pull Request Guidelines
- Existing history uses short imperative messages (e.g., `Update README.md`); keep commits small and descriptive.
- PRs should include: what/why, exact run command(s), environment details (PyTorch/CUDA), and screenshots or sample fused images when outputs change.

## Data & Artifact Hygiene
- Do not commit full datasets or large generated outputs under `dataset/`, `results/`, or `logs/`; prefer reproducible download/prep steps.
