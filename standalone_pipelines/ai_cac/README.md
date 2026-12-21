# AI-CAC coronary calcium segmentation

This standalone runner accepts a directory containing complete DICOM study folders. It selects a suitable non-contrast axial CT series, runs the local AI-CAC checkpoint slice-by-slice, writes a binary 3D mask, calculates the repository's Agatston score, and saves an overlay visualization.

## Run

Use the isolated inference environment:

```powershell
$python = "$env:LOCALAPPDATA\CardioOraculum\pulse-venv\Scripts\python.exe"
& $python "C:\path\to\CARDIAC FINAL YEAR PROJECT\standalone_pipelines\ai_cac\infer.py" --input-root "C:\path\to\CA CALCIUM\AI_CAC_Demo" --device auto
```

Default checkpoint: `CA CALCIUM\va_non_gated_ai_cac_model.pth`. `--checkpoint`, `--input-root`, `--output-dir`, and `--device` can be overridden. Use the study-root folder, not a single DICOM slice.

`outputs\series_selection.csv` records the selected or skipped series and study suitability; `outputs\scores.csv` contains the model outputs and scores; `outputs\masks` contains compressed binary mask volumes with axial positions and voxel spacing; `outputs\visualizations` contains CT/mask overlays.

## Preprocessing and model

The implementation follows the original [Raffi-Hagopian/AI-CAC](https://github.com/Raffi-Hagopian/AI-CAC) inference code: one series per study, sorted by axial `ImagePositionPatient`; raw pixels converted to HU with the first slice's rescale slope/intercept (verified consistent across the included demo series); identity zoom; center crop/pad of only the in-plane dimensions to 512×512; no intensity normalization; and slice-wise 2D SwinUNETR inference.

The original series selector requires non-empty study and series descriptions. The anonymized demo lacks both descriptors and has no `StudyInstanceUID` or `SeriesInstanceUID`; for UID-less files, the runner groups slices by `SeriesNumber`, `AcquisitionNumber`, `ImageType`, `KVP`, and `ConvolutionKernel`, then verifies series-level metadata consistency. A documented selection fallback is used only when a study has one unambiguous series and it independently passes CT, chest, non-contrast, axial-orientation, thickness, completeness, and spacing checks. A series with a non-empty `ContrastBolusAgent` is rejected. Study_6 is excluded because its value is `Anonymized` and `ContrastBolusStartTime` is present, so non-contrast status is ambiguous.

The checkpoint is loaded with `strict=True` into the original MONAI SwinUNETR configuration: 2D, one input channel, one output channel, feature size 96, and DataParallel-prefixed weights. Each slice is run with batch size 1. The source scoring logic thresholds the model logit at zero and computes an Agatston score from connected components, CT HU maxima, voxel spacing, and slice thickness.

## Interpretation and limitations

The binary mask and Agatston score are model outputs for research/testing only and are **not a confirmed clinical diagnosis**. Scores depend on the input series selection and DICOM metadata. The current demo report documents only the selected Study_1–Study_5 and Study_7 series; Study_6 is excluded for ambiguous contrast metadata.

Runtime packages used here: PyTorch 2.10.0+cu128, MONAI 1.4.0, einops 0.8.2, pydicom 2.4.4, NumPy 2.2.6, SciPy 1.15.3, pandas 2.2.3, and matplotlib 3.10.9 in the isolated inference environment. `einops` was installed only after approval and only in that isolated environment.

See [VERIFICATION_REPORT.md](./VERIFICATION_REPORT.md) for measured demo results and limitations. The verified run's outputs are under `outputs\verified_demo`.
