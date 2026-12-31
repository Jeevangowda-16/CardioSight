# Model Weights

No weight file was staged or redistributed. Existing files remain outside or in ignored workspace locations because redistribution rights and third-party license terms are not fully documented. The Git LFS attribute configuration is ready for authorized additions.

## Inventory

| Model | File | Size bytes | SHA-256 | Framework | Location | Status |
|---|---|---:|---|---|---|---|
| ECG | `model.zip` | 335,888,884 | `fbecab655252a347ff8393205a2c38fb2a3ff212cb75a603b05227db79efe17f` | TensorFlow/Keras | Repository root | Existing archived checkpoint; origin/license UNKNOWN |
| CheXNet | `densenet121_14cls.pth` | 28,498,317 | `7fc1db485564ea3e9049f03d6cd9098c58bc3a78e9c1dc6853ccc78b718adbbf` | PyTorch | `../x-ray data/` | Existing pretrained/inference checkpoint; local-trained status UNKNOWN |
| PULSE fold 0 | `best_model.pth` | 373,328,358 | `5189c8140a65657ba0c2c61d21d68fda21db9a05dadc58e20bf2fb139249773c` | PyTorch | `../pulse/` | Existing ensemble checkpoint; status/license UNKNOWN |
| PULSE fold 1 | `best_model (1).pth` | 373,328,358 | `195ab5d875e6c2652298a3ec423ff317aa239f6da15d22160af89858700ee556` | PyTorch | `../pulse/` | Existing ensemble checkpoint; status/license UNKNOWN |
| PULSE fold 2 | `best_model (2).pth` | 373,328,358 | `a6d65bf00a92604aab35da00afa98dc20628768690982b798bd190186` | PyTorch | `../pulse/` | Existing ensemble checkpoint; status/license UNKNOWN |
| PULSE fold 3 | `best_model (3).pth` | 373,328,358 | `ea442fa68aa36a9464caff82ddb93a21e6353e8213526a92457c54e70f94f80b` | PyTorch | `../pulse/` | Existing ensemble checkpoint; status/license UNKNOWN |
| PULSE fold 4 | `best_model (4).pth` | 373,328,358 | `8d13140f6d2f79a9899436fb10a5dc39bf746c3374f40730f0f1cf3fdc69f038` | PyTorch | `../pulse/` | Existing ensemble checkpoint; status/license UNKNOWN |
| AI-CAC | `va_non_gated_ai_cac_model.pth` | 1,205,817,465 | `cfded8253e64b81b963a314cb5adc90d30a1f21574638366b80c783676c1733d` | PyTorch/MONAI | `../CA CALCIUM/` | Existing pretrained/inference checkpoint; license UNKNOWN |
| EchoNet EF | `r2plus1d_18_32_2_pretrained.pt` | 250,572,083 | `dd8f8ef7b5d10b4e7994006eb49fd0344f06e1e2d86671b610c9d8343bd0339f` | PyTorch/Torchvision | `../Echo_50_Demo/` | Existing checkpoint; license UNKNOWN |
| EchoNet LV | `deeplabv3_resnet50_random.pt` | 317,401,511 | `b32ea45b8200e11298ff4021166ff8d187204fb0c27a937bcdb4c518ffcbe1ed` | PyTorch/Torchvision | `../Echo_50_Demo/` | Existing checkpoint; license UNKNOWN |


## Loading

Use the standalone README and runner for each model. The CardioSight API validates all configured checkpoint paths before launching a job and does not download weights.

## Replacement

1. Retrain or export an architecture-compatible checkpoint.
2. Preserve the original filename or update `pipeline_runner.py` deliberately.
3. Verify strict loading and run the standalone smoke test.
4. Update this file with size and SHA-256.
5. Stage only with recorded redistribution authorization.

Do not overwrite an existing checkpoint. Keep the old file until a new checkpoint passes verification.
