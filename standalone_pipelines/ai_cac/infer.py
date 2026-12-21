#!/usr/bin/env python3
"""Standalone AI-CAC full-study DICOM inference and Agatston scoring."""

from __future__ import annotations

import argparse
import csv
import gc
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import matplotlib
import numpy as np
import pydicom
import torch
from monai.networks.nets import SwinUNETR
from scipy import ndimage
from torch import nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT_ROOT = ROOT / "CA CALCIUM" / "AI_CAC_Demo"
DEFAULT_CHECKPOINT = ROOT / "CA CALCIUM" / "va_non_gated_ai_cac_model.pth"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
IMAGE_SIZE = (512, 512)
ZOOM_FACTORS = (1, 1, 1)
UPSTREAM_FILTER_TERMS = (
    "head", "brain", "skull", "sinus", "maxillofacial", "neck", "spine",
    "sternum", "bone", "abdomen", "abd", "adrenal", "liver", "kidney",
    "colon", "pelvis", "femoral", "leg", "extremity", "abscess", "needle",
    "drain", "circleofwillis", "tavr", "mip", "arterial", "venous", "delay",
    "runoff", "enhanced",
)


@dataclass
class DicomSlice:
    path: Path
    axial_position: float
    instance_number: int
    sop_instance_uid: str


@dataclass
class StudySeries:
    study_name: str
    study_dir: Path
    series_uid: str
    slices: list[DicomSlice]
    metadata: dict
    selection_method: str
    selection_reason: str
    metadata_warning_count: int


def _read_dicom(path: Path, stop_before_pixels: bool = False):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dataset = pydicom.dcmread(str(path), stop_before_pixels=stop_before_pixels)
        for name in ("StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID"):
            _value(dataset, name)
        if dataset.file_meta is not None:
            for name in ("MediaStorageSOPClassUID", "MediaStorageSOPInstanceUID"):
                _value(dataset.file_meta, name)
    invalid_uid_warnings = sum(
        "Invalid value for VR UI" in str(item.message) for item in caught
    )
    return dataset, invalid_uid_warnings


def _value(dataset, name: str):
    return getattr(dataset, name, None)


def _text(value) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _blank(value) -> bool:
    return _text(value).lower() in ("", "none")


def _orientation(dataset) -> Optional[tuple[int, ...]]:
    value = _value(dataset, "ImageOrientationPatient")
    if value is None:
        return None
    return tuple(int(float(item)) for item in value)


def _is_axial(dataset) -> bool:
    orientation = _orientation(dataset)
    return orientation is None or orientation == (1, 0, 0, 0, 1, 0)


def _has_contrast_agent(metadata: dict) -> bool:
    return not _blank(metadata["ContrastBolusAgent"])


def _is_upstream_candidate(metadata: dict, slice_count: int) -> bool:
    if metadata["Modality"] != "CT":
        return False
    thickness = metadata["SliceThickness"]
    if thickness is None or not 2.5 <= thickness <= 5.0 or slice_count <= 15:
        return False
    if metadata["ContrastBolusAgent"] not in (None, ""):
        return False
    if metadata["StudyDescription"] in (None, "") or metadata["SeriesDescription"] in (None, ""):
        return False
    if metadata["ImageOrientationPatient"] not in (None, (1, 0, 0, 0, 1, 0)):
        return False
    text_fields = " ".join(
        str(metadata.get(key) or "")
        for key in ("StudyDescription", "SeriesDescription", "BodyPartExamined")
    ).lower()
    if any(term in text_fields for term in UPSTREAM_FILTER_TERMS):
        return False
    if "a/p" in str(metadata.get("SeriesDescription") or "").lower().split():
        return False
    return True


def _fallback_candidate(metadata: dict, slice_count: int) -> bool:
    if metadata["Modality"] != "CT":
        return False
    thickness = metadata["SliceThickness"]
    if thickness is None or not 2.5 <= thickness <= 5.0 or slice_count <= 15:
        return False
    if metadata["BodyPartExamined"].strip().upper() != "CHEST":
        return False
    if metadata["ContrastBolusAgent"] not in (None, ""):
        return False
    if metadata["ImageOrientationPatient"] != (1, 0, 0, 0, 1, 0):
        return False
    if any(
        value not in (None, "", 0, 0.0, "0")
        for value in (
            metadata["ContrastBolusVolume"],
            metadata["ContrastFlowRate"],
            metadata["ContrastFlowDuration"],
            metadata["ContrastBolusStartTime"],
        )
    ):
        return False
    return (
        metadata["StudyDescription"] in (None, "")
        and metadata["SeriesDescription"] in (None, "")
    )


def _series_priority(metadata: dict) -> int:
    series = str(metadata.get("SeriesDescription") or "").lower()
    body = str(metadata.get("BodyPartExamined") or "").lower()
    if "calc" in series:
        return 0
    if "cacs" in series:
        return 1
    if "ca " in series:
        return 2
    if "cac" in series:
        return 3
    if "calcium" in body:
        return 4
    if "ca " in body:
        return 5
    if "heart" in body:
        return 6
    if "card" in series:
        return 7
    if "lung" in series:
        return 8
    if "chest" in body:
        return 9
    return 10


def _metadata(dataset) -> dict:
    orientation = _orientation(dataset)
    spacing = _value(dataset, "PixelSpacing")
    return {
        "Modality": _text(_value(dataset, "Modality")),
        "StudyDescription": _text(_value(dataset, "StudyDescription")) or None,
        "SeriesDescription": _text(_value(dataset, "SeriesDescription")) or None,
        "BodyPartExamined": _text(_value(dataset, "BodyPartExamined")),
        "ContrastBolusAgent": _text(_value(dataset, "ContrastBolusAgent")) or None,
        "ContrastBolusVolume": _value(dataset, "ContrastBolusVolume"),
        "ContrastBolusStartTime": _value(dataset, "ContrastBolusStartTime"),
        "ContrastFlowRate": _value(dataset, "ContrastFlowRate"),
        "ContrastFlowDuration": _value(dataset, "ContrastFlowDuration"),
        "SliceThickness": (
            float(_value(dataset, "SliceThickness"))
            if _value(dataset, "SliceThickness") is not None
            else None
        ),
        "ImageOrientationPatient": orientation,
        "Rows": int(_value(dataset, "Rows")),
        "Columns": int(_value(dataset, "Columns")),
        "PixelSpacing": tuple(float(v) for v in spacing),
        "RescaleSlope": float(_value(dataset, "RescaleSlope")),
        "RescaleIntercept": float(_value(dataset, "RescaleIntercept")),
        "SeriesNumber": _text(_value(dataset, "SeriesNumber")),
        "AcquisitionNumber": _text(_value(dataset, "AcquisitionNumber")),
        "KVP": _text(_value(dataset, "KVP")),
        "ImageType": _text(_value(dataset, "ImageType")),
        "ConvolutionKernel": _text(_value(dataset, "ConvolutionKernel")),
        "AcquisitionTime": _text(_value(dataset, "AcquisitionTime")),
    }


def _study_directories(input_root: Path) -> list[Path]:
    if not input_root.is_dir():
        raise FileNotFoundError(f"AI-CAC input directory does not exist: {input_root}")
    if any(input_root.glob("*.dcm")):
        return [input_root]
    return sorted(
        (path for path in input_root.iterdir() if path.is_dir()),
        key=lambda path: path.name,
    )


def _read_study_series(study_dir: Path) -> tuple[list[StudySeries], int]:
    paths = sorted(study_dir.rglob("*.dcm"))
    if not paths:
        return [], 0
    grouped: dict[str, list[tuple[Path, object]]] = {}
    warning_count = 0
    for path in paths:
        dataset, warnings_found = _read_dicom(path, stop_before_pixels=True)
        warning_count += warnings_found
        series_uid = _text(_value(dataset, "SeriesInstanceUID"))
        if not series_uid:
            metadata = _metadata(dataset)
            if not metadata["SeriesNumber"]:
                raise ValueError(
                    f"Missing SeriesInstanceUID and SeriesNumber in {path}; "
                    "cannot identify the DICOM series safely."
                )
            series_uid = (
                "missing-series-uid:"
                f"{metadata['SeriesNumber']}:{metadata['AcquisitionNumber']}:"
                f"{metadata['ImageType']}:{metadata['KVP']}:"
                f"{metadata['ConvolutionKernel']}"
            )
        grouped.setdefault(series_uid, []).append((path, dataset))

    candidates = []
    for series_uid, entries in grouped.items():
        first = entries[0][1]
        metadata = _metadata(first)
        slices = []
        for path, dataset in entries:
            current = _metadata(dataset)
            consistent_fields = (
                "Modality",
                "StudyDescription",
                "SeriesDescription",
                "BodyPartExamined",
                "ContrastBolusAgent",
                "ContrastBolusVolume",
                "ContrastBolusStartTime",
                "ContrastFlowRate",
                "ContrastFlowDuration",
                "SliceThickness",
                "ImageOrientationPatient",
                "Rows",
                "Columns",
                "PixelSpacing",
                "RescaleSlope",
                "RescaleIntercept",
                "SeriesNumber",
                "AcquisitionNumber",
                "KVP",
                "ImageType",
                "ConvolutionKernel",
            )
            if any(current[key] != metadata[key] for key in consistent_fields):
                raise ValueError(f"Inconsistent series metadata in {study_dir}")
            position = _value(dataset, "ImagePositionPatient")
            if position is None or len(position) < 3:
                raise ValueError(f"Missing ImagePositionPatient in {path}")
            instance_number = _value(dataset, "InstanceNumber")
            sop_uid = _text(_value(dataset, "SOPInstanceUID"))
            if instance_number is None or not sop_uid:
                raise ValueError(f"Missing instance/SOP identity in {path}")
            slices.append(DicomSlice(path, float(position[2]), int(instance_number), sop_uid))
        slices.sort(key=lambda item: item.axial_position)
        if len({item.sop_instance_uid for item in slices}) != len(slices):
            raise ValueError(f"Duplicate SOPInstanceUID values in {study_dir}")
        if len({item.axial_position for item in slices}) != len(slices):
            raise ValueError(f"Duplicate axial positions in {study_dir}")
        instance_numbers = sorted(item.instance_number for item in slices)
        if instance_numbers != list(range(1, len(slices) + 1)):
            raise ValueError(f"Non-contiguous InstanceNumber sequence in {study_dir}")
        gaps = np.diff([item.axial_position for item in slices])
        if len(gaps) and (
            np.any(gaps <= 0)
            or not np.allclose(gaps, np.median(gaps), rtol=0, atol=0.1)
        ):
            raise ValueError(f"Non-uniform axial positions in {study_dir}")
        candidates.append(
            StudySeries(
                study_dir.name,
                study_dir,
                series_uid,
                slices,
                metadata,
                "",
                "",
                warning_count,
            )
        )
    return candidates, warning_count


def _selection_row(series: StudySeries, status: str, reason: str) -> dict:
    meta = series.metadata
    row_fov = meta["Rows"] * meta["PixelSpacing"][0]
    col_fov = meta["Columns"] * meta["PixelSpacing"][1]
    return {
        "study": series.study_name,
        "status": status,
        "selection_method": series.selection_method,
        "reason": reason,
        "series_count": "",
        "slice_count": len(series.slices),
        "rows": meta["Rows"],
        "columns": meta["Columns"],
        "pixel_spacing_row_mm": meta["PixelSpacing"][0],
        "pixel_spacing_column_mm": meta["PixelSpacing"][1],
        "estimated_fov_row_mm": round(row_fov, 2),
        "estimated_fov_column_mm": round(col_fov, 2),
        "slice_thickness_mm": meta["SliceThickness"],
        "body_part": meta["BodyPartExamined"],
        "modality": meta["Modality"],
        "contrast_bolus_agent_present": not _blank(meta["ContrastBolusAgent"]),
        "axial_spacing_min_mm": (
            float(np.min(np.diff([item.axial_position for item in series.slices])))
            if len(series.slices) > 1
            else None
        ),
        "axial_spacing_max_mm": (
            float(np.max(np.diff([item.axial_position for item in series.slices])))
            if len(series.slices) > 1
            else None
        ),
        "dicom_invalid_uid_warning_count": series.metadata_warning_count,
    }


def select_studies(input_root: Path) -> tuple[list[StudySeries], list[dict]]:
    selected: list[StudySeries] = []
    selection_rows: list[dict] = []
    for study_dir in _study_directories(input_root):
        series_list, warning_count = _read_study_series(study_dir)
        if not series_list:
            selection_rows.append(
                {
                    "study": study_dir.name,
                    "status": "skipped",
                    "selection_method": "",
                    "reason": "No DICOM slices found.",
                    "series_count": 0,
                    "slice_count": 0,
                }
            )
            continue
        eligible = [
            series
            for series in series_list
            if _is_upstream_candidate(series.metadata, len(series.slices))
        ]
        if eligible:
            priority = min(_series_priority(item.metadata) for item in eligible)
            preferred = [
                item for item in eligible if _series_priority(item.metadata) == priority
            ]
            chosen = max(
                preferred,
                key=lambda item: item.metadata["AcquisitionTime"] or "0",
            )
            chosen.selection_method = "upstream metadata filter"
            chosen.selection_reason = "Passed original non-contrast axial CT series criteria."
            selected.append(chosen)
            row = _selection_row(chosen, "selected", chosen.selection_reason)
            row["series_count"] = len(series_list)
            selection_rows.append(row)
            continue

        if len(series_list) == 1 and _fallback_candidate(
            series_list[0].metadata, len(series_list[0].slices)
        ):
            chosen = series_list[0]
            chosen.selection_method = "unique-series fallback"
            chosen.selection_reason = (
                "Only one series; core CT/chest/non-contrast/axial criteria pass, "
                "but StudyDescription and SeriesDescription are absent."
            )
            selected.append(chosen)
            row = _selection_row(chosen, "selected", chosen.selection_reason)
            row["series_count"] = 1
            selection_rows.append(row)
            continue

        reason = "No series passed the upstream selection criteria."
        if any(_has_contrast_agent(series.metadata) for series in series_list):
            reason = (
                "Non-empty ContrastBolusAgent metadata; non-contrast status is ambiguous "
                "and the upstream filter rejects this series."
            )
        for series in series_list:
            row = _selection_row(series, "skipped", reason)
            row["series_count"] = len(series_list)
            row["dicom_invalid_uid_warning_count"] = warning_count
            selection_rows.append(row)
    return selected, selection_rows


def _center_crop_or_pad(array: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    target_height, target_width = target_shape
    source_height, source_width = array.shape[:2]
    copy_height = min(source_height, target_height)
    copy_width = min(source_width, target_width)
    source_y = max((source_height - target_height) // 2, 0)
    source_x = max((source_width - target_width) // 2, 0)
    target_y = max((target_height - source_height) // 2, 0)
    target_x = max((target_width - source_width) // 2, 0)
    output = np.zeros((target_height, target_width, *array.shape[2:]), dtype=float)
    output[
        target_y : target_y + copy_height,
        target_x : target_x + copy_width,
        ...,
    ] = array[
        source_y : source_y + copy_height,
        source_x : source_x + copy_width,
        ...,
    ]
    return output


def _load_hu_volume(series: StudySeries) -> tuple[np.ndarray, tuple[float, float, float], int]:
    pixel_slices = []
    warning_count = 0
    for item in series.slices:
        dataset, warnings_found = _read_dicom(item.path)
        warning_count += warnings_found
        pixels = dataset.pixel_array
        if pixels.shape != (series.metadata["Rows"], series.metadata["Columns"]):
            raise ValueError(f"Unexpected pixel dimensions in {item.path}: {pixels.shape}")
        pixel_slices.append(pixels)

    image = np.stack(pixel_slices, axis=2).astype(np.int16)
    slope = float(series.metadata["RescaleSlope"])
    intercept = float(series.metadata["RescaleIntercept"])
    if slope != 1:
        image = (slope * image.astype(np.float64)).astype(np.int16)
    image += np.int16(intercept)
    image = ndimage.zoom(image, ZOOM_FACTORS)
    image = _center_crop_or_pad(image, IMAGE_SIZE)
    voxel_spacing = (
        float(series.metadata["PixelSpacing"][0]),
        float(series.metadata["PixelSpacing"][1]),
        float(series.metadata["SliceThickness"]),
    )
    return image, voxel_spacing, warning_count


def _make_model(device: torch.device, checkpoint_path: Path) -> nn.DataParallel:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"AI-CAC checkpoint not found: {checkpoint_path}")
    model = SwinUNETR(
        spatial_dims=2,
        img_size=IMAGE_SIZE,
        in_channels=1,
        out_channels=1,
        feature_size=96,
        use_checkpoint=True,
        drop_rate=0.2,
    )
    parallel_model = nn.DataParallel(model)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(
        checkpoint.get("model_state_dict"), dict
    ):
        raise ValueError("AI-CAC checkpoint must contain model_state_dict.")
    parallel_model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    del checkpoint
    gc.collect()
    parallel_model.to(device)
    parallel_model.eval()
    return parallel_model


@torch.inference_mode()
def _predict_logits(model: nn.Module, hu_volume: np.ndarray, device: torch.device) -> np.ndarray:
    rows, columns, slices = hu_volume.shape
    logits_volume = np.empty((rows, columns, slices), dtype=np.float32)
    for index in range(slices):
        slice_tensor = (
            torch.from_numpy(np.ascontiguousarray(hu_volume[..., index]))
            .to(device=device, dtype=torch.float32)
            .unsqueeze(0)
            .unsqueeze(0)
        )
        logits = model(slice_tensor)
        if logits.shape != (1, 1, rows, columns):
            raise ValueError(f"Unexpected AI-CAC logits shape: {tuple(logits.shape)}")
        logits_volume[..., index] = logits[0, 0].cpu().numpy()
    return logits_volume


def _agatston_score(
    hu_volume: np.ndarray,
    mask: np.ndarray,
    voxel_spacing: tuple[float, float, float],
) -> int:
    if not np.any(mask):
        return 0
    voxel_volume = voxel_spacing[0] * voxel_spacing[1] * voxel_spacing[2] / 3.0
    labeled, count = ndimage.label(mask > 0)
    score = 0
    for component_id in range(1, count + 1):
        component = labeled == component_id
        pixel_count = int(component.sum())
        if pixel_count <= 1:
            continue
        maximum_hu = float(hu_volume[component].max())
        if 130 <= maximum_hu < 200:
            density_factor = 1
        elif 200 <= maximum_hu < 300:
            density_factor = 2
        elif 300 <= maximum_hu < 400:
            density_factor = 3
        elif maximum_hu >= 400:
            density_factor = 4
        else:
            density_factor = 0
        score += round(pixel_count * voxel_volume * density_factor)
    return int(score)


def _save_visualization(
    study_name: str,
    hu_volume: np.ndarray,
    mask: np.ndarray,
    axial_positions: np.ndarray,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    positive = np.flatnonzero(mask.any(axis=(0, 1)))
    if len(positive):
        chosen = np.unique(
            np.linspace(0, len(positive) - 1, min(6, len(positive)), dtype=int)
        )
        slice_indices = positive[chosen]
    else:
        slice_indices = np.linspace(
            0, hu_volume.shape[2] - 1, min(6, hu_volume.shape[2]), dtype=int
        )
    columns = 3
    rows = int(np.ceil(len(slice_indices) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(5 * columns, 5 * rows))
    axes = np.atleast_1d(axes).ravel()
    overlay = ListedColormap(["#00000000", "#FF2D2D"])
    for axis, index in zip(axes, slice_indices):
        axis.imshow(hu_volume[..., index], cmap="gray", vmin=-1000, vmax=400)
        axis.imshow(mask[..., index], cmap=overlay, vmin=0, vmax=1, alpha=0.55)
        axis.set_title(
            f"Slice {index} | z={axial_positions[index]:.1f} mm | "
            f"positive={int(mask[..., index].sum())}"
        )
        axis.axis("off")
    for axis in axes[len(slice_indices) :]:
        axis.axis("off")
    figure.suptitle(f"{study_name}: AI-CAC mask overlay")
    figure.tight_layout()
    figure.savefig(output_path, dpi=140)
    plt.close(figure)


def _write_csv(rows: list[dict], path: Path, fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this PyTorch environment.")
    return torch.device(value)


def run(input_root: Path, checkpoint_path: Path, output_dir: Path, device: torch.device) -> None:
    selected, selection_rows = select_studies(input_root)
    selection_fields = [
        "study", "status", "selection_method", "reason", "series_count", "slice_count",
        "rows", "columns", "pixel_spacing_row_mm", "pixel_spacing_column_mm",
        "estimated_fov_row_mm", "estimated_fov_column_mm", "slice_thickness_mm",
        "body_part", "modality", "contrast_bolus_agent_present",
        "axial_spacing_min_mm", "axial_spacing_max_mm", "dicom_invalid_uid_warning_count",
    ]
    _write_csv(selection_rows, output_dir / "series_selection.csv", selection_fields)
    if not selected:
        raise RuntimeError(
            f"No suitable AI-CAC series selected. See {output_dir / 'series_selection.csv'}."
        )
    print(
        f"Selected {len(selected)} complete study series; skipped "
        f"{len(selection_rows) - len(selected)} study/series entries."
    )

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    model = _make_model(device, checkpoint_path)
    result_rows = []
    for series in selected:
        study_started = time.perf_counter()
        hu_volume, voxel_spacing, decode_warnings = _load_hu_volume(series)
        logits = _predict_logits(model, hu_volume, device)
        mask = (logits > 0).astype(np.uint8)
        score = _agatston_score(hu_volume, mask, voxel_spacing)
        positions = np.asarray([item.axial_position for item in series.slices], dtype=np.float32)
        mask_path = output_dir / "masks" / f"{series.study_name}_mask.npz"
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            mask_path,
            mask=mask,
            axial_positions_mm=positions,
            voxel_spacing_mm=np.asarray(voxel_spacing, dtype=np.float32),
        )
        _save_visualization(
            series.study_name,
            hu_volume,
            mask,
            positions,
            output_dir / "visualizations" / f"{series.study_name}_overlay.png",
        )
        elapsed = time.perf_counter() - study_started
        result_rows.append(
            {
                "study": series.study_name,
                "series_slices": len(series.slices),
                "volume_shape": "x".join(str(size) for size in hu_volume.shape),
                "voxel_spacing_mm": "x".join(f"{size:g}" for size in voxel_spacing),
                "hu_min": int(hu_volume.min()),
                "hu_max": int(hu_volume.max()),
                "predicted_mask_voxels": int(mask.sum()),
                "agatston_score": score,
                "seconds": round(elapsed, 3),
                "dicom_invalid_uid_warning_count": (
                    series.metadata_warning_count + decode_warnings
                ),
                "interpretation": "Model output only; not a confirmed clinical diagnosis.",
            }
        )
        print(
            f"{series.study_name}: slices={len(series.slices)} "
            f"score={score} mask_voxels={int(mask.sum())} time={elapsed:.1f}s"
        )
        del hu_volume, logits, mask
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    score_fields = [
        "study", "series_slices", "volume_shape", "voxel_spacing_mm", "hu_min",
        "hu_max", "predicted_mask_voxels", "agatston_score", "seconds",
        "dicom_invalid_uid_warning_count", "interpretation",
    ]
    _write_csv(result_rows, output_dir / "scores.csv", score_fields)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_allocated = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        peak_reserved = torch.cuda.max_memory_reserved(device) / (1024 * 1024)
        print(
            f"Peak CUDA memory: allocated={peak_allocated:.1f} MiB, "
            f"reserved={peak_reserved:.1f} MiB"
        )
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Standalone AI-CAC inference for complete non-gated chest CT study folders."
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    run(args.input_root, args.checkpoint, args.output_dir, _device(args.device))


if __name__ == "__main__":
    main()
