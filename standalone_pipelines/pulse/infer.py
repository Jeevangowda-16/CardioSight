#!/usr/bin/env python3
"""Standalone PULSE cardiac MRI segmentation using the local five-fold weights."""

from __future__ import annotations

import argparse
import csv
import gc
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import cv2
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from transformers import Dinov2Config, Dinov2Model

ROOT = Path(__file__).resolve().parents[3]
UPSTREAM_PULSE = ROOT / "pulse" / "PULSE" / "pulse"
sys.path.insert(0, str(UPSTREAM_PULSE))

from pulse_seg import PULSESeg


DEFAULT_WEIGHTS = [
    ROOT / "pulse" / "best_model.pth",
    ROOT / "pulse" / "best_model (1).pth",
    ROOT / "pulse" / "best_model (2).pth",
    ROOT / "pulse" / "best_model (3).pth",
    ROOT / "pulse" / "best_model (4).pth",
]
DEFAULT_DATASET = ROOT / "pulse" / "ACDC_Demo"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
LABELS = {0: "Background", 1: "RV", 2: "Myocardium", 3: "LV"}


@dataclass
class VolumeJob:
    name: str
    image_path: Path
    ground_truth_path: Optional[Path]
    image: nib.Nifti1Image
    volume: np.ndarray
    probability_sum: np.ndarray


def _nifti_path(base: Path) -> Optional[Path]:
    for candidate in (base.with_suffix(".nii"), Path(str(base) + ".nii.gz")):
        if candidate.is_file():
            return candidate
    return None


def _parse_info(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            if ":" in line:
                key, value = line.split(":", 1)
                values[key.strip()] = value.strip()
    return values


def dataset_records(
    root: Path,
    patient_ids: Optional[Sequence[str]] = None,
) -> list[tuple[str, Path, Optional[Path]]]:
    records: list[tuple[str, Path, Optional[Path]]] = []
    if patient_ids:
        if len(set(patient_ids)) != len(patient_ids):
            raise ValueError("Patient IDs must be unique.")
        patients = []
        for patient_id in patient_ids:
            if Path(patient_id).name != patient_id:
                raise ValueError(f"Invalid patient ID: {patient_id}")
            matches = []
            direct = root / patient_id
            if direct.is_dir():
                matches.append(direct)
            for group in root.iterdir():
                candidate = group / patient_id
                if group.is_dir() and candidate.is_dir():
                    matches.append(candidate)
            if len(matches) != 1:
                raise FileNotFoundError(
                    f"Expected exactly one directory for requested patient {patient_id}; found {len(matches)}."
                )
            patients.extend(matches)
    else:
        patients = sorted(root.rglob("patient*"))
    for patient in patients:
        if not patient.is_dir():
            continue
        info_path = patient / "Info.cfg"
        if not info_path.is_file():
            continue
        info = _parse_info(info_path)
        for phase in ("ED", "ES"):
            if phase not in info:
                raise ValueError(f"{info_path} does not specify {phase}.")
            try:
                frame = int(info[phase])
            except ValueError as exc:
                raise ValueError(f"{info_path} has an invalid {phase} frame index.") from exc
            base = patient / f"{patient.name}_frame{frame:02d}"
            image_path = _nifti_path(base)
            ground_truth_path = _nifti_path(Path(str(base) + "_gt"))
            if image_path is None:
                raise FileNotFoundError(f"Missing {phase} NIfTI volume for {patient.name}: {base}")
            records.append((f"{patient.name}_{phase}", image_path, ground_truth_path))
    if not records:
        raise FileNotFoundError(f"No ACDC ED/ES volumes with Info.cfg were found under {root}.")
    return records


def _load_job(
    name: str,
    image_path: Path,
    ground_truth_path: Optional[Path],
    img_size: int,
) -> VolumeJob:
    image = nib.load(str(image_path))
    volume = image.get_fdata(dtype=np.float32)
    if volume.ndim == 4:
        volume = volume[..., 0]
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3D MRI volume (or 4D cine), got {volume.shape} at {image_path}.")
    if not np.isfinite(volume).all():
        raise ValueError(f"MRI volume contains non-finite values: {image_path}")
    height, width, slices = volume.shape
    if min(height, width, slices) < 1:
        raise ValueError(f"MRI volume has an empty axis: {image_path}")
    probability_sum = np.zeros((slices, 4, img_size, img_size), dtype=np.float32)
    return VolumeJob(name, image_path, ground_truth_path, image, volume, probability_sum)


def _make_model(img_size: int, device: torch.device) -> PULSESeg:
    # The checkpoint contains this entire backbone; constructing it from config avoids a Hub fetch.
    config = Dinov2Config(image_size=518, patch_size=14)
    backbone = Dinov2Model(config)
    return PULSESeg(img_size=img_size, backbone=backbone).to(device)


def _load_model(
    path: Path,
    img_size: int,
    device: torch.device,
    expected_fold: Optional[int],
) -> tuple[PULSESeg, dict]:
    if not path.is_file():
        raise FileNotFoundError(f"PULSE checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model"), dict):
        raise ValueError(f"Expected a checkpoint dictionary containing a model state: {path}")
    fold = checkpoint.get("fold")
    if expected_fold is not None and fold != expected_fold:
        raise ValueError(f"{path} reports fold {fold}; expected fold {expected_fold}.")
    model = _make_model(img_size, device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    metadata = {key: checkpoint.get(key) for key in ("fold", "epoch", "best_dice")}
    del checkpoint
    return model, metadata


def _slice_input(volume: np.ndarray, index: int, img_size: int, device: torch.device) -> torch.Tensor:
    last = volume.shape[2] - 1
    neighbors = (max(index - 1, 0), index, min(index + 1, last))
    resized = []
    for neighbor in neighbors:
        plane = np.ascontiguousarray(volume[..., neighbor])
        mean = float(plane.mean())
        std = float(plane.std())
        normalized = (plane - mean) / (std + 1e-8)
        resized.append(
            cv2.resize(normalized, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        )
    chw = np.stack(resized, axis=-1).transpose(2, 0, 1).copy()
    return torch.from_numpy(chw).float().unsqueeze(0).to(device)


@torch.inference_mode()
def _accumulate_fold(model: PULSESeg, jobs: Sequence[VolumeJob], img_size: int, device: torch.device) -> None:
    for job in jobs:
        for index in range(job.volume.shape[2]):
            center = _slice_input(job.volume, index, img_size, device)
            probability_sum = torch.zeros((4, img_size, img_size), device=device)
            for flip_h, flip_v in ((False, False), (True, False), (False, True), (True, True)):
                view = center
                if flip_h:
                    view = view.flip(-1)
                if flip_v:
                    view = view.flip(-2)
                output = model(view)
                logits = output[0] if isinstance(output, tuple) else output
                if logits.shape != (1, 4, img_size, img_size):
                    raise ValueError(f"Unexpected PULSE logits shape: {tuple(logits.shape)}")
                probabilities = F.softmax(logits[0], dim=0)
                if flip_h:
                    probabilities = probabilities.flip(-1)
                if flip_v:
                    probabilities = probabilities.flip(-2)
                probability_sum.add_(probabilities)
            job.probability_sum[index] += (probability_sum / 4).cpu().numpy()
        print(f"  completed {job.name}", flush=True)


def _largest_components(mask: np.ndarray) -> np.ndarray:
    output = np.zeros_like(mask)
    for label in (1, 2, 3):
        components, count = ndimage.label(mask == label)
        if count == 0:
            continue
        sizes = ndimage.sum(mask == label, components, range(1, count + 1))
        output[components == int(np.argmax(sizes)) + 1] = label
    return output


def _finalize(job: VolumeJob) -> np.ndarray:
    height, width, slices = job.volume.shape
    mask = np.empty((height, width, slices), dtype=np.uint8)
    for index in range(slices):
        small_mask = job.probability_sum[index].argmax(axis=0).astype(np.uint8)
        mask[..., index] = cv2.resize(
            small_mask, (width, height), interpolation=cv2.INTER_NEAREST
        )
    return _largest_components(mask)


def _save_mask(mask: np.ndarray, source: nib.Nifti1Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = source.header.copy()
    header.set_data_dtype(np.uint8)
    nib.save(nib.Nifti1Image(mask, source.affine, header), str(path))


def _load_ground_truth(path: Path, expected_shape: tuple[int, ...]) -> np.ndarray:
    ground_truth = nib.load(str(path)).get_fdata().astype(np.uint8)
    if ground_truth.ndim == 4:
        ground_truth = ground_truth[..., 0]
    if ground_truth.shape != expected_shape:
        raise ValueError(f"Ground-truth shape {ground_truth.shape} does not match {expected_shape}: {path}")
    labels = set(np.unique(ground_truth).tolist())
    if not labels.issubset({0, 1, 2, 3}):
        raise ValueError(f"Unexpected segmentation labels {sorted(labels)} in {path}")
    return ground_truth


def _dice(prediction: np.ndarray, ground_truth: np.ndarray, label: int) -> Optional[float]:
    pred = prediction == label
    target = ground_truth == label
    denominator = int(pred.sum()) + int(target.sum())
    if denominator == 0:
        return None
    return 2.0 * float(np.logical_and(pred, target).sum()) / denominator


def _save_visualization(
    job: VolumeJob,
    prediction: np.ndarray,
    ground_truth: Optional[np.ndarray],
    path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    path.parent.mkdir(parents=True, exist_ok=True)
    if ground_truth is not None:
        areas = (ground_truth > 0).sum(axis=(0, 1))
    else:
        areas = (prediction > 0).sum(axis=(0, 1))
    slice_index = int(np.argmax(areas))
    panels = 3 if ground_truth is not None else 2
    figure, axes = plt.subplots(1, panels, figsize=(5 * panels, 5), constrained_layout=True)
    axes = np.atleast_1d(axes)
    plane = job.volume[..., slice_index]
    low, high = np.percentile(plane, (1, 99))
    cmap = ListedColormap(["#00000000", "#00C8FF", "#FFD700", "#FF3B30"])
    axes[0].imshow(plane, cmap="gray", vmin=low, vmax=high)
    axes[0].set_title(f"{job.name}: MRI slice {slice_index}")
    axes[0].axis("off")
    panel_index = 1
    if ground_truth is not None:
        axes[panel_index].imshow(plane, cmap="gray", vmin=low, vmax=high)
        axes[panel_index].imshow(ground_truth[..., slice_index], cmap=cmap, vmin=0, vmax=3, alpha=0.5)
        axes[panel_index].set_title("ACDC reference labels")
        axes[panel_index].axis("off")
        panel_index += 1
    axes[panel_index].imshow(plane, cmap="gray", vmin=low, vmax=high)
    axes[panel_index].imshow(prediction[..., slice_index], cmap=cmap, vmin=0, vmax=3, alpha=0.5)
    axes[panel_index].set_title("PULSE prediction")
    axes[panel_index].axis("off")
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _write_metrics(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["volume", "rv_dice", "myocardium_dice", "lv_dice", "mean_foreground_dice"]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_checkpoint_metadata(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "checkpoint",
        "fold",
        "epoch",
        "best_dice",
        "checkpoint_load_seconds",
        "inference_seconds",
        "fold_total_seconds",
        "peak_gpu_allocated_mb",
        "peak_gpu_reserved_mb",
        "gpu_allocated_after_release_mb",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(
    records: Sequence[tuple[str, Path, Optional[Path]]],
    weights: Sequence[Path],
    output_dir: Path,
    img_size: int,
    device: torch.device,
) -> None:
    if not weights:
        raise ValueError("At least one PULSE checkpoint is required.")
    if len(weights) == 5:
        for expected_fold, weight_path in enumerate(weights):
            if not weight_path.is_file():
                raise FileNotFoundError(f"PULSE checkpoint not found: {weight_path}")
    elif len(weights) != 1:
        raise ValueError("Use either one checkpoint or the complete five-fold ensemble.")

    jobs = [_load_job(name, image, gt, img_size) for name, image, gt in records]
    metadata_rows = []
    run_started = time.perf_counter()
    for index, weight_path in enumerate(weights):
        expected_fold = index if len(weights) == 5 else None
        print(f"Loading checkpoint: {weight_path}")
        fold_started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        load_started = time.perf_counter()
        model, metadata = _load_model(weight_path, img_size, device, expected_fold)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        load_seconds = time.perf_counter() - load_started
        inference_started = time.perf_counter()
        _accumulate_fold(model, jobs, img_size, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        inference_seconds = time.perf_counter() - inference_started
        peak_allocated_mb = (
            torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            if device.type == "cuda"
            else None
        )
        peak_reserved_mb = (
            torch.cuda.max_memory_reserved(device) / (1024 * 1024)
            if device.type == "cuda"
            else None
        )
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
        released_mb = (
            torch.cuda.memory_allocated(device) / (1024 * 1024)
            if device.type == "cuda"
            else None
        )
        row = {
            "checkpoint": str(weight_path),
            **metadata,
            "checkpoint_load_seconds": round(load_seconds, 3),
            "inference_seconds": round(inference_seconds, 3),
            "fold_total_seconds": round(time.perf_counter() - fold_started, 3),
            "peak_gpu_allocated_mb": round(peak_allocated_mb, 2) if peak_allocated_mb is not None else None,
            "peak_gpu_reserved_mb": round(peak_reserved_mb, 2) if peak_reserved_mb is not None else None,
            "gpu_allocated_after_release_mb": round(released_mb, 2) if released_mb is not None else None,
        }
        metadata_rows.append(row)
        print(
            f"  fold {metadata.get('fold')} inference={inference_seconds:.1f}s "
            f"peak_gpu_allocated_mb={row['peak_gpu_allocated_mb']} "
            f"gpu_allocated_after_release_mb={row['gpu_allocated_after_release_mb']}",
            flush=True,
        )

    metrics_rows = []
    prediction_dir = output_dir / "predictions"
    visualization_dir = output_dir / "visualizations"
    for job in jobs:
        prediction = _finalize(job)
        output_path = prediction_dir / f"{job.name}_pred.nii.gz"
        _save_mask(prediction, job.image, output_path)
        print(f"Saved {output_path} (shape={prediction.shape})")

        ground_truth = None
        if job.ground_truth_path is not None:
            ground_truth = _load_ground_truth(job.ground_truth_path, prediction.shape)
            scores = {label: _dice(prediction, ground_truth, label) for label in (1, 2, 3)}
            valid_scores = [score for score in scores.values() if score is not None]
            row = {
                "volume": job.name,
                "rv_dice": scores[1],
                "myocardium_dice": scores[2],
                "lv_dice": scores[3],
                "mean_foreground_dice": (
                    sum(valid_scores) / len(valid_scores) if valid_scores else None
                ),
            }
            metrics_rows.append(row)
            print(
                f"  Dice RV={scores[1]} Myocardium={scores[2]} LV={scores[3]}"
            )

        _save_visualization(
            job,
            prediction,
            ground_truth,
            visualization_dir / f"{job.name}_comparison.png",
        )

    if metrics_rows:
        metrics_path = output_dir / "metrics.csv"
        _write_metrics(metrics_rows, metrics_path)
        print(f"Saved measured Dice scores: {metrics_path}")
    checkpoint_report = output_dir / "checkpoint_loads.csv"
    _write_checkpoint_metadata(metadata_rows, checkpoint_report)
    print(
        f"Completed {len(jobs)} volumes using {len(weights)} sequential fold(s) in "
        f"{time.perf_counter() - run_started:.1f}s."
    )


def _device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this PyTorch environment.")
    return torch.device(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone full-volume PULSE cardiac MRI segmentation.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Complete 3D MRI volume; 4D input follows upstream first-frame behavior.")
    source.add_argument("--dataset", type=Path, help="ACDC root; Info.cfg ED/ES frame volumes are inferred.")
    parser.add_argument("--patient-ids", nargs="+", help="Limit dataset mode to these exact patient IDs.")
    parser.add_argument("--ground-truth", type=Path, help="Optional segmentation NIfTI for --input evaluation.")
    parser.add_argument("--weights", type=Path, nargs="+", help="One checkpoint or all five checkpoints in fold order.")
    parser.add_argument("--output", type=Path, help="Output mask path for --input.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    if args.img_size < 14:
        parser.error("--img-size must be at least one DINOv2 patch (14 pixels).")
    if args.ground_truth and args.dataset:
        parser.error("--ground-truth is only valid with --input; dataset mode reads available *_gt.nii[.gz] files.")
    if args.output and args.dataset:
        parser.error("--output is only valid with --input; use --output-dir for dataset mode.")
    if args.patient_ids and not args.dataset:
        parser.error("--patient-ids requires --dataset.")

    weights = args.weights or DEFAULT_WEIGHTS
    device = _device(args.device)
    print(f"Device: {device}; checkpoints: {len(weights)}")

    if args.dataset:
        records = dataset_records(args.dataset, args.patient_ids)
        if args.patient_ids:
            print(f"Selected patients only: {', '.join(args.patient_ids)}")
    else:
        if not args.input.is_file():
            raise FileNotFoundError(f"Input MRI volume not found: {args.input}")
        records = [(args.input.name.removesuffix(".nii.gz").removesuffix(".nii"), args.input, args.ground_truth)]

    output_dir = args.output_dir
    if args.output:
        output_dir = args.output.parent
    run(records, weights, output_dir, args.img_size, device)
    if args.output and len(records) == 1:
        generated = output_dir / "predictions" / f"{records[0][0]}_pred.nii.gz"
        if generated != args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            generated.replace(args.output)
            print(f"Moved prediction to {args.output}")


if __name__ == "__main__":
    main()
