# Standalone CheXNet inference

This pipeline uses the local DenseNet121 checkpoint and the original
CheXNet-style ten-crop inference path. It returns 14 independent sigmoid
scores per image. Scores are not diagnoses and are not normalized to sum to 1.

## Run

From this directory:

```powershell
python infer.py --input "..\..\..\x-ray data\amostra-nih-chestxray14\CXR8_Balanced" `
  --checkpoint "..\..\..\x-ray data\densenet121_14cls.pth" `
  --output "outputs\chexnet_scores.csv" `
  --visualization "outputs\chexnet_first.png" --device auto
```

`--input` may be one complete PNG/JPEG/TIFF/BMP X-ray or a directory of such
images. The demo has repeated copies of images under different finding
folders; identical files are deduplicated by SHA-256 and one row is written per
unique image. All source paths are listed in the CSV.

## Original preprocessing

The reference implementation decodes each image with PIL and converts it to
RGB. It applies `Resize(256)`, `TenCrop(224)`, converts each crop to a tensor,
and normalizes RGB channels with means `[0.485, 0.456, 0.406]` and standard
deviations `[0.229, 0.224, 0.225]`. The model evaluates all ten crops and
averages their 14 sigmoid outputs.

The exact output order is Atelectasis, Cardiomegaly, Effusion, Infiltration,
Mass, Nodule, Pneumonia, Pneumothorax, Consolidation, Edema, Emphysema,
Fibrosis, Pleural_Thickening, Hernia. The demo's `No_Finding` folder is not a
fifteenth model output.

## Verification

See [`VERIFICATION_REPORT.md`](VERIFICATION_REPORT.md) for checkpoint
compatibility, actual demo inference results, and remaining limitations.
