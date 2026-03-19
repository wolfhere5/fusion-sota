# Repository Guidelines

## Project Structure & Module Organization
- `modules/` holds the core architectures (fusion, registration, layers, losses).
- `utils/` contains logging, TensorBoard helpers, and image utilities.
- `dataset.py` defines data loaders; data lives under `dataset/train/<dataset>/` and `dataset/test/<dataset>/` with modality folders like `vi`, `ir`, `PET`, and `MRI`.
- Entry points are `train_Fu.py`, `train_Reg.py`, and `test.py`; `model.py` wires the full pipeline and `options.py` defines CLI flags.
- `C2RF/Framework.png` is the reference diagram used in docs.

## Build, Test, and Development Commands
This repository is script-driven; there is no build step.

- Train fusion:
  `python train_Fu.py --dataset=RoadScene`
- Train registration:
  `python train_Reg.py --dataset=RoadScene`
- Evaluate registration + fusion:
  `python test.py --dataset=RoadScene`

Swap `RoadScene` with `PET-MRI` as needed. Override data roots with `--train_dataroot` and `--test_dataroot` (see `options.py`). Training outputs go to `result/train/<dataset>/`, and test outputs go to `result/test/<dataset>/`.

## Coding Style & Naming Conventions
- Python, mostly 4-space indentation; keep the existing indentation in the file you touch (for example, `options.py` uses 2 spaces).
- Naming uses `snake_case` for functions/variables and `PascalCase` for classes.
- CLI flags follow snake_case; dataset names are case-sensitive (`RoadScene`, `PET-MRI`).
- No formatter or linter is configured, so avoid large-scale reformatting.

## Testing Guidelines
- There is no unit-test suite; `test.py` is the main validation path.
- `test.py` expects pretrained weights in `checkpoint/<dataset>/` and writes results to `result/test/<dataset>/` (`reg_cb`, `reg_vi`, `reg_fu`, `reg_flow`).
- TensorBoard logs from training are written to `logs/<dataset>/`.

## Commit & Pull Request Guidelines
- Git history uses short, imperative summaries (for example, "Update README.md"); keep commit messages concise and descriptive.
- PRs should describe what changed, which dataset/config was used, and include sample outputs or metrics when behavior changes.
- Avoid committing large artifacts such as datasets, checkpoints, or `result/` outputs unless explicitly requested.

## Environment & Configuration Tips
- Recommended versions: torch 1.10.2 + cu102, torchvision 0.8.2, kornia 0.5.2.
- Training and test scripts set `CUDA_VISIBLE_DEVICES` in-code; adjust or remove it for your machine.
- Pretrained weights belong under `checkpoint/<dataset>/` with filenames like `Encoder.pth`, `Decoder.pth`, `Fusion_layer.pth`, and `RegNet.pth`.
