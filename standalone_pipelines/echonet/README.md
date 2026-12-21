# EchoNet-Dynamic standalone inference

This runner uses the existing EF-regression and LV-segmentation checkpoints on complete AVI echocardiogram videos. By default it processes all videos indexed by `FileList.csv`, even when the AVI files are stored in nested folders.

## Run

```powershell
$python = "$env:LOCALAPPDATA\CardioOraculum\pulse-venv\Scripts\python.exe"
& $python "C:\path\to\CARDIAC FINAL YEAR PROJECT\standalone_pipelines\echonet\infer.py" `
  --input-root "C:\path\to\Echo_50_Demo" `
  --stats-root "C:\path\to\Echo_50_Demo" `
  --device auto `
  --batch-size 4 `
  --task both
```

The default checkpoints are `Echo_50_Demo\r2plus1d_18_32_2_pretrained.pt` and `Echo_50_Demo\deeplabv3_resnet50_random.pt`. Override them with `--ef-checkpoint` or `--segmentation-checkpoint`. A single complete `.avi` can be passed as `--input-root`; in that case, provide `--stats-root` pointing to a dataset with `FileList.csv` and its `TRAIN` videos. Available tasks are `both`, `ef`, and `segmentation`.

## Verified behavior

- The EF model is torchvision `r2plus1d_18` with a one-value regression head. The runner reads the frame count and period from the checkpoint and predicts every valid 32-frame clip sampled every 2 frames; it averages those predictions for a video-level EF estimate and also saves every clip score.
- The segmentation model is torchvision `deeplabv3_resnet50` with one output channel. It predicts the LV mask for every frame in the complete video using `logit > 0`.
- AVI frames are decoded with OpenCV, converted BGR-to-RGB, and arranged as `[3, frames, height, width]`. Inputs must be 112×112, matching the original EchoNet-Dynamic AVI preprocessing. Frames are normalized channel-wise in the original 0–255 scale.
- The checkpoint files do not contain the RGB mean and standard deviation. As in the original source, the runner computes them from 16-frame clips sampled every 2 frames from available `TRAIN` videos. The demo has 41 such videos; these subset-derived values are recorded in `outputs\normalization.json` and may differ from statistics computed over the complete EchoNet-Dynamic training dataset.
- Each checkpoint is strict-loaded independently. EF inference completes and releases its model before the segmentation checkpoint is loaded.

## Outputs

- `outputs\verified_demo\ef_predictions.csv`: per-video mean and standard deviation of clip EF predictions, clip count, and available reference EF.
- `outputs\verified_demo\ef_clip_predictions.csv`: prediction and starting frame for every sampled EF clip.
- `outputs\verified_demo\segmentation_masks\*.npz`: full-video binary LV masks and frame indices.
- `outputs\verified_demo\segmentation_summary.csv`: per-video mask and runtime summary.
- `outputs\verified_demo\visualizations\*_lv_mask.png`: sampled-frame LV overlays.
- `outputs\verified_demo\normalization.json`: exact subset statistics and sampling configuration used.

These are model outputs for research/testing, not a confirmed clinical diagnosis. See [VERIFICATION_REPORT.md](./VERIFICATION_REPORT.md) for measured results and limitations.
