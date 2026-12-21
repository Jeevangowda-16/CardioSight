#!/usr/bin/env python3
"""Standalone EchoNet-Dynamic EF and full-video LV segmentation inference."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import cv2
import matplotlib
import numpy as np
import torch
import torchvision
from torch import nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT_ROOT = ROOT / "Echo_50_Demo"
DEFAULT_EF_CHECKPOINT = DEFAULT_INPUT_ROOT / "r2plus1d_18_32_2_pretrained.pt"
DEFAULT_SEGMENTATION_CHECKPOINT = DEFAULT_INPUT_ROOT / "deeplabv3_resnet50_random.pt"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
EXPECTED_FRAME_SIZE = (112, 112)
STATS_LENGTH = 16
STATS_PERIOD = 2
NORMALIZATION_SEED = 0


@dataclass
class VideoRecord:
    path: Path
    ef: Optional[float] = None
    split: Optional[str] = None
    expected_frames: Optional[int] = None
    expected_height: Optional[int] = None
    expected_width: Optional[int] = None
    fps: Optional[float] = None


def _read_records(input_root: Path) -> list[VideoRecord]:
    if input_root.is_file():
        if input_root.suffix.lower() != ".avi":
            raise ValueError(f"Expected a complete AVI video: {input_root}")
        return [VideoRecord(input_root)]
    if not input_root.is_dir():
        raise FileNotFoundError(f"EchoNet input path does not exist: {input_root}")

    video_paths = sorted(
        (path for path in input_root.rglob("*") if path.is_file() and path.suffix.lower() == ".avi"),
        key=lambda path: str(path).lower(),
    )
    if not video_paths:
        raise FileNotFoundError(f"No AVI videos found under {input_root}")
    path_by_stem: dict[str, Path] = {}
    for path in video_paths:
        key = path.stem.lower()
        if key in path_by_stem:
            raise ValueError(f"Multiple AVI files share the video ID {path.stem} under {input_root}")
        path_by_stem[key] = path

    file_list = input_root / "FileList.csv"
    if not file_list.is_file():
        return [VideoRecord(path) for path in video_paths]

    records = []
    with file_list.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            name = Path(row["FileName"]).stem
            path = path_by_stem.get(name.lower())
            if path is None:
                raise FileNotFoundError(
                    f"FileList.csv references {row['FileName']} but no matching AVI exists under {input_root}"
                )
            records.append(
                VideoRecord(
                    path=path,
                    ef=float(row["EF"]) if row.get("EF") not in (None, "") else None,
                    split=row.get("Split") or None,
                    expected_frames=(
                        int(row["NumberOfFrames"])
                        if row.get("NumberOfFrames") not in (None, "")
                        else None
                    ),
                    expected_height=(
                        int(row["FrameHeight"])
                        if row.get("FrameHeight") not in (None, "")
                        else None
                    ),
                    expected_width=(
                        int(row["FrameWidth"])
                        if row.get("FrameWidth") not in (None, "")
                        else None
                    ),
                    fps=float(row["FPS"]) if row.get("FPS") not in (None, "") else None,
                )
            )
    if not records:
        raise ValueError(f"No video records found in {file_list}")
    return records


def _load_video(path: Path) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"OpenCV could not open EchoNet video {path}")

    expected_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            if frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError(f"Unexpected decoded frame shape {frame.shape} in {path}")
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()

    if not frames:
        raise ValueError(f"No frames decoded from EchoNet video {path}")
    if expected_count > 0 and expected_count != len(frames):
        raise ValueError(
            f"Decoded {len(frames)} frames from {path}, but the AVI header reports {expected_count}"
        )
    if any(frame.shape != frames[0].shape for frame in frames):
        raise ValueError(f"Frame dimensions vary within EchoNet video {path}")

    return np.stack(frames, axis=0).transpose(3, 0, 1, 2)


def _validate_video(record: VideoRecord, video: np.ndarray) -> None:
    _, frame_count, height, width = video.shape
    if (height, width) != EXPECTED_FRAME_SIZE:
        raise ValueError(
            f"{record.path} has {height}x{width} frames; the verified EchoNet models expect 112x112."
        )
    if record.expected_frames is not None and record.expected_frames != frame_count:
        raise ValueError(
            f"{record.path} decoded to {frame_count} frames; FileList.csv reports {record.expected_frames}."
        )
    if record.expected_height is not None and record.expected_height != height:
        raise ValueError(f"Frame height mismatch for {record.path}")
    if record.expected_width is not None and record.expected_width != width:
        raise ValueError(f"Frame width mismatch for {record.path}")


def _compute_normalization(train_records: list[VideoRecord]) -> tuple[np.ndarray, np.ndarray]:
    if not train_records:
        raise ValueError(
            "EchoNet normalization requires FileList.csv records with Split=TRAIN. "
            "Use --stats-root to point at the demo dataset."
        )
    rng = np.random.RandomState(NORMALIZATION_SEED)
    sum_pixels = np.zeros(3, dtype=np.float64)
    sum_squared = np.zeros(3, dtype=np.float64)
    pixel_count = 0
    offsets = STATS_PERIOD * np.arange(STATS_LENGTH)

    for record in train_records:
        video = _load_video(record.path).astype(np.float32)
        _validate_video(record, video)
        _, frames, height, width = video.shape
        if frames < STATS_LENGTH * STATS_PERIOD:
            padding = STATS_LENGTH * STATS_PERIOD - frames
            video = np.concatenate(
                (video, np.zeros((3, padding, height, width), dtype=np.float32)),
                axis=1,
            )
            frames = video.shape[1]
        start_count = frames - offsets[-1]
        start = int(rng.choice(start_count))
        sample = video[:, start + offsets, :, :].astype(np.float64)
        sum_pixels += sample.sum(axis=(1, 2, 3))
        sum_squared += np.square(sample).sum(axis=(1, 2, 3))
        pixel_count += sample.shape[1] * height * width

    mean = sum_pixels / pixel_count
    variance = np.maximum(sum_squared / pixel_count - np.square(mean), 0.0)
    std = np.sqrt(variance)
    if np.any(std == 0):
        raise ValueError(f"Invalid zero-variance EchoNet normalization statistics: {std}")
    return mean.astype(np.float32), std.astype(np.float32)


def _safe_checkpoint_load(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"EchoNet checkpoint not found: {path}")
    numpy_core = getattr(np, "_core", None)
    if numpy_core is None:
        numpy_core = np.core
    safe_globals = [
        (numpy_core.multiarray.scalar, "numpy.core.multiarray.scalar"),
        np.dtype,
    ]
    for dtype_name in ("Float64DType", "Int64DType"):
        dtypes = getattr(np, "dtypes", None)
        if dtypes is not None and hasattr(dtypes, dtype_name):
            safe_globals.append(getattr(dtypes, dtype_name))
    with torch.serialization.safe_globals(safe_globals):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("state_dict"), dict):
        raise ValueError(f"EchoNet checkpoint has no state_dict: {path}")
    return checkpoint


def _load_model_state(
    model: nn.Module,
    state_dict: dict,
    device: torch.device,
) -> nn.Module:
    keys = list(state_dict)
    prefixed = bool(keys) and all(key.startswith("module.") for key in keys)
    if prefixed and device.type == "cuda":
        model = nn.DataParallel(model)
    elif prefixed:
        state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}
    elif device.type == "cuda":
        state_dict = {f"module.{key}": value for key, value in state_dict.items()}
        model = nn.DataParallel(model)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


def _load_ef_model(
    checkpoint_path: Path, device: torch.device
) -> tuple[nn.Module, int, int]:
    checkpoint = _safe_checkpoint_load(checkpoint_path)
    model = torchvision.models.video.r2plus1d_18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.fc.bias.data[0] = 55.6
    frames = int(checkpoint["frames"])
    period = int(checkpoint["period"])
    if frames < 1 or period < 1:
        raise ValueError("EchoNet EF checkpoint has invalid frame-count or period metadata.")
    model = _load_model_state(model, checkpoint["state_dict"], device)
    del checkpoint
    gc.collect()
    return model, frames, period


def _load_segmentation_model(checkpoint_path: Path, device: torch.device) -> tuple[nn.Module, dict]:
    checkpoint = _safe_checkpoint_load(checkpoint_path)
    model = torchvision.models.segmentation.deeplabv3_resnet50(
        weights=None,
        weights_backbone=None,
        aux_loss=False,
    )
    final_layer = model.classifier[-1]
    model.classifier[-1] = nn.Conv2d(
        final_layer.in_channels,
        1,
        kernel_size=final_layer.kernel_size,
    )
    metadata = {
        "epoch": int(checkpoint["epoch"]),
        "frames": int(checkpoint["frames"]),
        "period": int(checkpoint["period"]),
    }
    model = _load_model_state(model, checkpoint["state_dict"], device)
    del checkpoint
    gc.collect()
    return model, metadata


def _normalized_video(
    video: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    normalized = video.astype(np.float32)
    normalized -= mean.reshape(3, 1, 1, 1)
    normalized /= std.reshape(3, 1, 1, 1)
    return normalized


@torch.inference_mode()
def _predict_ef_clips(
    model: nn.Module,
    video: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    frames: int,
    period: int,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    normalized = _normalized_video(video, mean, std)
    channels, frame_count, height, width = normalized.shape
    if frame_count < frames * period:
        padding = frames * period - frame_count
        normalized = np.concatenate(
            (normalized, np.zeros((channels, padding, height, width), dtype=np.float32)),
            axis=1,
        )
        frame_count = normalized.shape[1]

    offsets = period * np.arange(frames)
    starts = np.arange(frame_count - offsets[-1])
    predictions = []
    for batch_start in range(0, len(starts), batch_size):
        batch_starts = starts[batch_start : batch_start + batch_size]
        clips = np.stack(
            [normalized[:, start + offsets, :, :] for start in batch_starts],
            axis=0,
        )
        outputs = model(torch.from_numpy(clips).to(device=device, dtype=torch.float32))
        if outputs.shape != (len(batch_starts), 1):
            raise ValueError(f"Unexpected EchoNet EF output shape: {tuple(outputs.shape)}")
        predictions.extend(outputs[:, 0].cpu().numpy().tolist())
    return starts, np.asarray(predictions, dtype=np.float32)


@torch.inference_mode()
def _predict_segmentation(
    model: nn.Module,
    video: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    normalized = _normalized_video(video, mean, std)
    frame_inputs = normalized.transpose(1, 0, 2, 3)
    masks = []
    for start in range(0, len(frame_inputs), batch_size):
        batch = torch.from_numpy(
            np.ascontiguousarray(frame_inputs[start : start + batch_size])
        ).to(device=device, dtype=torch.float32)
        output = model(batch)["out"]
        expected_shape = (
            len(batch),
            1,
            video.shape[2],
            video.shape[3],
        )
        if tuple(output.shape) != expected_shape:
            raise ValueError(f"Unexpected EchoNet segmentation output shape: {tuple(output.shape)}")
        masks.append((output[:, 0] > 0).to(torch.uint8).cpu().numpy())
    return np.concatenate(masks, axis=0)


def _write_csv(rows: list[dict], path: Path, fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _save_segmentation_visualization(
    video: np.ndarray,
    masks: np.ndarray,
    path: Path,
    title: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame_count = video.shape[1]
    indices = np.unique(
        np.linspace(0, frame_count - 1, min(6, frame_count), dtype=int)
    )
    figure, axes = plt.subplots(len(indices), 2, figsize=(8, 3 * len(indices)))
    axes = np.asarray(axes).reshape(len(indices), 2)
    for row, index in enumerate(indices):
        frame = video[:, index].transpose(1, 2, 0)
        axes[row, 0].imshow(frame)
        axes[row, 0].set_title(f"Frame {index}")
        overlay = frame.astype(np.float32)
        positive = masks[index].astype(bool)
        tint = np.asarray([255.0, 45.0, 45.0], dtype=np.float32)
        overlay[positive] = 0.45 * overlay[positive] + 0.55 * tint
        axes[row, 1].imshow(np.clip(overlay, 0, 255).astype(np.uint8))
        axes[row, 1].set_title(f"LV mask overlay ({int(positive.sum())} pixels)")
        axes[row, 0].axis("off")
        axes[row, 1].axis("off")
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def _run_ef(
    records: list[VideoRecord],
    mean: np.ndarray,
    std: np.ndarray,
    checkpoint_path: Path,
    output_dir: Path,
    device: torch.device,
    batch_size: int,
) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    model, frames, period = _load_ef_model(checkpoint_path, device)
    print(f"Loaded EF checkpoint strictly: frames={frames}, period={period}")
    summary_rows = []
    clip_rows = []

    for record in records:
        started = time.perf_counter()
        video = _load_video(record.path)
        _validate_video(record, video)
        starts, predictions = _predict_ef_clips(
            model, video, mean, std, frames, period, batch_size, device
        )
        elapsed = time.perf_counter() - started
        summary_rows.append(
            {
                "video": record.path.name,
                "frames": video.shape[1],
                "fps": record.fps,
                "clip_count": len(predictions),
                "predicted_ef_mean": float(predictions.mean()),
                "predicted_ef_std": float(predictions.std()),
                "reference_ef": record.ef,
                "processing_seconds": round(elapsed, 3),
            }
        )
        clip_rows.extend(
            {
                "video": record.path.name,
                "clip_index": int(index),
                "start_frame": int(start),
                "predicted_ef": float(prediction),
            }
            for index, (start, prediction) in enumerate(zip(starts, predictions))
        )
        print(
            f"EF {record.path.name}: frames={video.shape[1]} "
            f"clips={len(predictions)} mean={predictions.mean():.2f}"
        )
        del video, starts, predictions

    _write_csv(
        summary_rows,
        output_dir / "ef_predictions.csv",
        (
            "video",
            "frames",
            "fps",
            "clip_count",
            "predicted_ef_mean",
            "predicted_ef_std",
            "reference_ef",
            "processing_seconds",
        ),
    )
    _write_csv(
        clip_rows,
        output_dir / "ef_clip_predictions.csv",
        ("video", "clip_index", "start_frame", "predicted_ef"),
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        print(
            "EF peak CUDA memory: "
            f"allocated={torch.cuda.max_memory_allocated(device) / (1024 * 1024):.1f} MiB, "
            f"reserved={torch.cuda.max_memory_reserved(device) / (1024 * 1024):.1f} MiB"
        )
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _run_segmentation(
    records: list[VideoRecord],
    mean: np.ndarray,
    std: np.ndarray,
    checkpoint_path: Path,
    output_dir: Path,
    device: torch.device,
    batch_size: int,
) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    model, metadata = _load_segmentation_model(checkpoint_path, device)
    print(
        "Loaded segmentation checkpoint strictly: "
        f"epoch={metadata['epoch']}, training_frames={metadata['frames']}, "
        f"training_period={metadata['period']}"
    )
    summary_rows = []

    for record in records:
        started = time.perf_counter()
        video = _load_video(record.path)
        _validate_video(record, video)
        masks = _predict_segmentation(model, video, mean, std, batch_size, device)
        elapsed = time.perf_counter() - started
        mask_path = output_dir / "segmentation_masks" / f"{record.path.stem}.npz"
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            mask_path,
            mask=masks,
            frame_indices=np.arange(len(masks), dtype=np.int32),
            fps=np.float32(record.fps) if record.fps is not None else np.float32(0),
        )
        _save_segmentation_visualization(
            video,
            masks,
            output_dir / "visualizations" / f"{record.path.stem}_lv_mask.png",
            record.path.name,
        )
        summary_rows.append(
            {
                "video": record.path.name,
                "frames": len(masks),
                "mask_positive_pixels": int(masks.sum()),
                "mean_mask_pixels_per_frame": float(masks.sum(axis=(1, 2)).mean()),
                "processing_seconds": round(elapsed, 3),
                "mask_file": str(mask_path),
            }
        )
        print(
            f"Segmentation {record.path.name}: frames={len(masks)} "
            f"positive_pixels={int(masks.sum())} time={elapsed:.1f}s"
        )
        del video, masks
        gc.collect()

    _write_csv(
        summary_rows,
        output_dir / "segmentation_summary.csv",
        (
            "video",
            "frames",
            "mask_positive_pixels",
            "mean_mask_pixels_per_frame",
            "processing_seconds",
            "mask_file",
        ),
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        print(
            "Segmentation peak CUDA memory: "
            f"allocated={torch.cuda.max_memory_allocated(device) / (1024 * 1024):.1f} MiB, "
            f"reserved={torch.cuda.max_memory_reserved(device) / (1024 * 1024):.1f} MiB"
        )
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this PyTorch environment.")
    return torch.device(value)


def run(
    input_root: Path,
    stats_root: Optional[Path],
    ef_checkpoint: Path,
    segmentation_checkpoint: Path,
    output_dir: Path,
    device: torch.device,
    batch_size: int,
    task: str,
) -> None:
    records = _read_records(input_root)
    normalization_root = stats_root or (input_root if input_root.is_dir() else input_root.parent)
    normalization_records = _read_records(normalization_root)
    train_records = [
        record for record in normalization_records if (record.split or "").upper() == "TRAIN"
    ]
    mean, std = _compute_normalization(train_records)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "normalization.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "mean_rgb_0_255": mean.tolist(),
                "std_rgb_0_255": std.tolist(),
                "training_video_count": len(train_records),
                "sampling": {
                    "length": STATS_LENGTH,
                    "period": STATS_PERIOD,
                    "seed": NORMALIZATION_SEED,
                },
                "normalization_source": str(normalization_root),
            },
            file,
            indent=2,
        )
    print(
        f"Using {len(train_records)} TRAIN videos for RGB normalization; "
        f"mean={mean.tolist()} std={std.tolist()}"
    )
    print(f"Running {task} inference on {len(records)} complete videos using {device}.")

    if task in ("both", "ef"):
        _run_ef(
            records,
            mean,
            std,
            ef_checkpoint,
            output_dir,
            device,
            batch_size,
        )
    if task in ("both", "segmentation"):
        _run_segmentation(
            records,
            mean,
            std,
            segmentation_checkpoint,
            output_dir,
            device,
            batch_size,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run EchoNet-Dynamic EF and/or LV segmentation on complete AVI videos."
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument(
        "--stats-root",
        type=Path,
        default=None,
        help="Dataset root with FileList.csv TRAIN videos used for normalization.",
    )
    parser.add_argument("--ef-checkpoint", type=Path, default=DEFAULT_EF_CHECKPOINT)
    parser.add_argument(
        "--segmentation-checkpoint",
        type=Path,
        default=DEFAULT_SEGMENTATION_CHECKPOINT,
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--task",
        choices=("both", "ef", "segmentation"),
        default="both",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    run(
        args.input_root,
        args.stats_root,
        args.ef_checkpoint,
        args.segmentation_checkpoint,
        args.output_dir,
        _device(args.device),
        args.batch_size,
        args.task,
    )


if __name__ == "__main__":
    main()
