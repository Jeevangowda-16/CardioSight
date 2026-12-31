# Dataset Guide

All datasets and model demo data are external or ignored. Never commit identifiable patient records or unlicensed downloads.

## ECG

- Demo archive: `data.zip`.
- Existing ECG run files: `ecg_demo/`.
- Official training dataset: `UNKNOWN — REQUIRES VERIFICATION`.
- Input format: headerless `(4096,12)` float CSV or HDF5 zip member `data/ecg_tracings.hdf5`.
- Units/lead order: must match the trained checkpoint; the repository notes conflicting lead-order documentation.

## CheXNet

- Demo X-rays: local `x-ray data/amostra-nih-chestxray14/CXR8_Balanced`.
- Official source: ChestX-ray14; official download URL/license must be verified.
- Input: 256 resize, ten 224 crops, ImageNet RGB normalization.

## PULSE

- Dataset: ACDC, official source/license and download instructions require verification.
- Frames: 256x256 processed slices and native 3D NIfTI output.
- Training split/augmentation: `UNKNOWN`.

## AI-CAC

- Demo ZIP archives exist under `CA CALCULUM/AI_CAC_Upload_Demos`.
- Official AI-CAC training dataset/source: `UNKNOWN — REQUIRES VERIFICATION`.
- Input: one complete DICOM study; at least 16 `.dcm` slices.

## EchoNet-Dynamic

- Local demo: `Echo_50_Demo`.
- Contains 50 indexed AVI videos and `FileList.csv`.
- Official EchoNet-Dynamic training dataset download/license: `UNKNOWN — REQUIRES VERIFICATION`.

## CardioGuide

Sources include DailyMed XML labels and PDF guidance. Public source URLs and individual license terms must be checked before redistribution. Generated evidence, embeddings, and FAISS index are ignored.
