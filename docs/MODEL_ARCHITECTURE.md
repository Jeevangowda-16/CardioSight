# Model Architecture

| Model | Status | Implementation | Existing weights |
|---|---|---|---|
| ECG six-condition classifier | Implemented/integrated standalone | `standalone_pipelines/ecg/infer.py` | `model.zip` external; license UNKNOWN |
| Legacy ECG TensorFlow service | Implemented but not the active standalone runner | `CardioSight/backend/app/ml/model_service.py` | HDF5 path unknown/not present |
| CheXNet/DenseNet121 | Implemented/integrated standalone | `standalone_pipelines/chexnet/infer.py` | `densenet121_14cls.pth` external; license UNKNOWN |
| PULSE cardiac MRI segmenter | Implemented/integrated standalone | `standalone_pipelines/pulse/infer.py` | Five `.pth` files external; source license UNKNOWN |
| AI-CAC SwinUNETR | Implemented/integrated standalone | `standalone_pipelines/ai_cac/infer.py` | `va_non_gated_ai_cac_model.pth` external; license UNKNOWN |
| EchoNet-Dynamic EF R(2+1)D | Implemented/integrated standalone | `standalone_pipelines/echonet/infer.py` | `.pt` external; license UNKNOWN |
| EchoNet-Dynamic LV DeepLabV3 | Implemented/integrated standalone | `standalone_pipelines/echonet/infer.py` | `.pt` external; license UNKNOWN |

## ECG

The standalone runner loads an archived Keras model at `model/model.hdf5` from `model.zip`. Input is `(4096, 12)` float32 with six independent outputs. Lead order and preprocessing are not inferred. Training architecture, dataset, loss, optimizer, epochs, and performance are `UNKNOWN — REQUIRES VERIFICATION`. The legacy service previously expected `(4096,12)` and five outputs after removing SB, but it is not used by the standalone runner.

## CheXNet

The runner constructs DenseNet121 and strict-loads a 14-label checkpoint. Input is RGB resized to 256 and ten 224 crops; output order is documented in `standalone_pipelines/chexnet/README.md`. Training hyperparameters are `UNKNOWN — REQUIRES VERIFICATION`.

## PULSE

PULSE is a 4-class short-axis MRI segmenter. Its five ensemble checkpoints use the local DINOv2/PULSE implementation. Input slices use previous/current/next channels, independent z-score normalization, 256x256 resize, four-way flip TTA, fold averaging, native-size nearest-neighbor resize, and 3D largest-component cleanup per foreground class. Training hyperparameters are `UNKNOWN — REQUIRES VERIFICATION`.

## AI-CAC

The architecture is MONAI 2D SwinUNETR with one input channel, one output channel, and feature size 96. Input is a complete axial non-contrast CT series in HU, slice-wise batched as one slice. Output is a binary 3D mask and Agatston-like repository score. Training hyperparameters are `UNKNOWN — REQUIRES VERIFICATION`.

## EchoNet-Dynamic

EF uses torchvision `r2plus1d_18` and a one-output regression head. Segmentation uses torchvision `deeplabv3_resnet50` with a one-output classifier. AVI inputs must be 112x112. Channel mean/std are computed from the available TRAIN subset. Training hyperparameters and full-dataset performance are `UNKNOWN — REQUIRES VERIFICATION`.
