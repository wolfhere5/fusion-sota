# Repository Guidelines

## Project Structure & Module Organization
- `Fusion/` holds the fusion network, utilities, and pretrained weights (`Fusion/net`, `Fusion/utils.py`, `Fusion/weights/`).
- `Module/` contains registration/fusion models, losses, and custom layers (CUDA kernels in `IRNN_*.cu`).
- `dataset/` provides dataloaders plus dataset roots (`dataset/train/MSRS`, `dataset/test/MSRS`).
- `Tools/` includes logging, evaluation, and checkpoint helpers.
- Outputs land in `results/`, `logs/`, and `checkpoint/`.

## Build, Test, and Development Commands
This repo is script-driven (no build system).
- `python trainRegFusion.py`: train registration + fusion on MSRS; writes logs to `logs/` and checkpoints/results under `results/`.
- `python test.py --mode Fusion --dataset_name MSRS`: run evaluation/fusion; outputs images to `results/Fusion/`.
- Use CLI flags in each script to override paths (see the `argparse` blocks in `trainRegFusion.py` and `test.py`).

## Coding Style & Naming Conventions
- Python uses 4-space indentation.
- Naming: `snake_case` for functions/variables, `PascalCase` for classes (e.g., `BiRGenerator`).
- Add new runtime options via `argparse` in the owning script and follow existing default path patterns.
- No formatter or linter is enforced; match nearby style.

## Testing Guidelines
- There is no unit-test framework; validation is through `test.py`.
- If adding tests, prefer a `tests/` directory with `test_*.py` files and document how to run them.

## Commit & Pull Request Guidelines
- History uses short summaries (e.g., `init`, `Update README.md`); keep commit subjects concise and imperative.
- PRs should include a brief summary, key commands run, dataset used, and sample output images for fusion results.
- Avoid committing large datasets; link to external downloads instead.

## Data & Checkpoints
- Training data: download MSRS and place it under `dataset/train/MSRS`.
- Testing expects `dataset/test/MSRS` plus checkpoints at `checkpoint/RegFusion.pth` and fusion weights under `Fusion/weights/`.
