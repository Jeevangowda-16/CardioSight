# Model Retraining Guide

## Scope

This repository provides inference and verification scripts, but complete training scripts and training datasets are not all present. No model should be retrained without approved datasets and a license review.

## Environment

- Windows with Python 3.10.
- ECG: TensorFlow 2.15.0, Keras 2.15.0, h5py 3.10.0, NumPy 1.26.2.
- PULSE/EchoNet/AI-CAC/CheXNet: PyTorch 2.10.0+cu128 and pipeline-specific dependencies in the existing verification reports.
- CUDA: required only for GPU training. CPU is possible but slow and must be measured.

Create isolated environments rather than modifying the repository.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Requirements vary by pipeline. Use the verification and standalone README files for exact packages.

## Local GPU

Use a dedicated 3.10 environment and pin the matching CUDA build. Confirm:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

VRAM requirements are not fully established for training. `UNKNOWN — REQUIRES VERIFICATION`.

## Per-model training status

### ECG

Training script: missing. Dataset/data archive: `model.zip` and `data.zip` contain inference/demo artifacts, but official training dataset identity and split are `UNKNOWN`. Do not infer training hyperparameters.

### CheXNet

Training script: missing. A checkpoint and demo image folders exist locally, but official ChestX-ray14 download/license and preprocessing/training split are only partly documented. Training hyperparameters are `UNKNOWN`.

### PULSE

The PULSE source implementation exists, but a complete project training script is missing. Official ACDC download/license and training split must be re-verified. The existing ensemble contains five `.pth` folds. Training hyperparameters are `UNKNOWN`.

### AI-CAC

Inference is implemented, but training script, official dataset, split, loss, optimizer, scheduler, and epochs are missing/`UNKNOWN`.

### EchoNet-Dynamic

Inference is implemented. The upstream training source is referenced but not included. Training videos and official dataset acquisition are external. Training hyperparameters are `UNKNOWN`.

## Required generic workflow

1. Acquire the official dataset through its authorized source.
2. Document license, SHA-256, split, preprocessing, and class balance.
3. Implement or recover the exact training script in a feature branch.
4. Save checkpoints with optimizer state and metadata.
5. Resume from a complete checkpoint; do not silently replace weights.
6. Evaluate on a held-out test set using task-appropriate metrics.
7. Export a strict-compatible weight file.
8. Run standalone inference and the backend smoke test.
9. Update all weight and model documentation with real hashes and performance.

## Export naming

Use descriptive names, for example:

- `ecg_<dataset>_<version>.h5`
- `chexnet_<dataset>_<version>.pth`
- `pulse_fold<0-4>_<dataset>_<version>.pth`
- `ai-cac_<dataset>_<version>.pth`
- `echonet-ef_<dataset>_<version>.pt`
- `echonet-lv_<dataset>_<version>.pt`

## Weight integration

Do not overwrite existing weights. Place the new file at the current path or update `MODEL_SPECS` and runner CLI arguments together. Run strict-load validation and artifact-shape checks. Update `MODEL_WEIGHTS.md` and `MODEL_ARCHITECTURE.md`.

## Colab and Kaggle

Mount an external licensed dataset and a private artifact destination. Keep credentials in notebook secrets. Do not commit notebooks containing outputs or token strings. Colab/Kaggle training commands are `UNKNOWN` until the corresponding training scripts are added.
