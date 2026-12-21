# PULSE cardiac MRI segmentation

This standalone runner performs full-volume, 4-class cardiac MRI segmentation with the five existing PULSE fold checkpoints. It uses the architecture and inference conventions in the local PULSE source; no weights or datasets are downloaded.

## Run

Use the isolated Python 3.10 environment created for this pipeline:

```powershell
$python = "$env:LOCALAPPDATA\CardioOraculum\pulse-venv\Scripts\python.exe"
& $python "C:\path\to\CARDIAC FINAL YEAR PROJECT\standalone_pipelines\pulse\infer.py" --dataset "C:\path\to\pulse\ACDC_Demo" --device auto
```

To limit dataset inference to explicit patients, add `--patient-ids patient101 patient106 patient113`. The verified run for this workspace used only those three patients.

For one complete NIfTI volume:

```powershell
& $python "C:\path\to\CARDIAC FINAL YEAR PROJECT\standalone_pipelines\pulse\infer.py" --input "C:\path\to\patient101_frame01.nii.gz" --device cpu
```

The default is the five-fold ensemble using `pulse\best_model.pth` and `best_model (1).pth` through `(4).pth`. `--weights` accepts either one checkpoint or all five, in fold order. Folds are loaded, inferred and released sequentially; each TTA view is forwarded with batch size 1. Dataset mode reads each selected patient's ED and ES frame indices from `Info.cfg` and processes the complete 3D NIfTI volume for each phase. A 4D `--input` follows the upstream inference code and uses its first frame.

Outputs are written under `outputs\predictions` as NIfTI label maps, `outputs\visualizations` as image/reference/prediction overlays, `outputs\metrics.csv` when reference masks are present, and `outputs\checkpoint_loads.csv` with fold timing and available peak GPU memory measurements. `--output-dir` changes the output root; `--device` accepts `auto`, `cpu`, or `cuda`.

## Verified preprocessing and outputs

- Read NIfTI voxel data without reorientation; preserve the input affine in the mask.
- For each short-axis slice, construct three channels from the previous, current, and next slices; duplicate the edge slice at volume boundaries.
- Z-score each channel slice independently with the upstream `1e-8` epsilon; resize with OpenCV linear interpolation to 256×256 by default.
- Run the PULSE DPT decoder, four-way horizontal/vertical flip TTA, average softmax probabilities across TTA and folds, argmax, resize labels to native in-plane resolution with nearest-neighbor interpolation, then retain the largest 3D connected component for each foreground class.
- Labels are `0=background`, `1=RV`, `2=myocardium`, `3=LV`. ACDC disease-group names (DCM, HCM, MINF, NOR, RV) are diagnostic metadata, not segmentation labels.

The original model constructor normally calls `AutoModel.from_pretrained`. For standalone inference the model is constructed from the verified DINOv2 configuration and the complete backbone tensors are loaded from each local checkpoint, avoiding a Hub request.

## Source reference

Original repository: [BRAIN-Lab-AI/PULSE](https://github.com/BRAIN-Lab-AI/PULSE). Relevant local implementation: `pulse\PULSE\pulse\infer.py`, `pulse\PULSE\pulse\pulse_seg.py`, and `pulse\PULSE\pulse\postprocess.py`.

Verified runtime: Python 3.10, PyTorch 2.10.0+cu128, torchvision 0.25.0+cu128, Transformers 5.8.1, NumPy 2.2.6, SciPy 1.15.3, nibabel 5.4.2, and opencv-python-headless 4.14.0.94 in the isolated PULSE environment. No model weights or datasets are fetched.
