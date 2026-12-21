from __future__ import annotations

import argparse
import csv
import shutil
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Generator

import numpy as np


MODEL_CLASSES = ("1dAVb", "RBBB", "LBBB", "SB", "AF", "ST")
EXPECTED_INPUT_SHAPE = (4096, 12)
ROOT = Path(__file__).resolve().parents[2]


@contextmanager
def materialize_archive_member(
    archive_path: Path, member_name: str
) -> Generator[Path, None, None]:
    if not zipfile.is_zipfile(archive_path):
        yield archive_path
        return

    with zipfile.ZipFile(archive_path) as archive:
        try:
            member = archive.getinfo(member_name)
        except KeyError as exc:
            raise FileNotFoundError(
                f"{archive_path} does not contain {member_name!r}"
            ) from exc

        with tempfile.TemporaryDirectory(prefix="ecg-inference-") as temp_dir:
            extracted_path = Path(temp_dir) / Path(member_name).name
            with archive.open(member) as source, extracted_path.open("wb") as target:
                shutil.copyfileobj(source, target)
            yield extracted_path


def load_model(checkpoint_path: Path):
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is required to load the Keras ECG checkpoint. "
            "No packages were installed."
        ) from exc

    with materialize_archive_member(checkpoint_path, "model/model.hdf5") as model_path:
        model = tf.keras.models.load_model(str(model_path), compile=False)

    input_shape = tuple(model.input_shape[1:])
    output_shape = tuple(model.output_shape[1:])
    if input_shape != EXPECTED_INPUT_SHAPE:
        raise ValueError(
            f"Checkpoint input shape {input_shape} does not match "
            f"{EXPECTED_INPUT_SHAPE}"
        )
    if output_shape != (len(MODEL_CLASSES),):
        raise ValueError(
            f"Checkpoint output shape {output_shape} does not match "
            f"{len(MODEL_CLASSES)} documented classes"
        )
    return model


def validate_batch(batch: np.ndarray, start_index: int) -> np.ndarray:
    if batch.ndim != 3 or tuple(batch.shape[1:]) != EXPECTED_INPUT_SHAPE:
        raise ValueError(
            f"Input batch must have shape (N, 4096, 12); got {batch.shape}"
        )
    batch = np.asarray(batch, dtype=np.float32)
    if not np.isfinite(batch).all():
        raise ValueError(
            f"ECG input contains NaN or infinity near record {start_index}"
        )
    zero_records = np.flatnonzero(np.all(batch == 0, axis=(1, 2)))
    if zero_records.size:
        record_numbers = ", ".join(
            str(start_index + int(offset)) for offset in zero_records
        )
        raise ValueError(
            "ECG input is entirely zero for record(s) "
            f"{record_numbers}; upload a real 4096x12 ECG signal, not a blank placeholder"
        )
    return batch


def predict_batch(model, batch: np.ndarray) -> np.ndarray:
    scores = np.asarray(model.predict(batch, verbose=0))
    expected_shape = (batch.shape[0], len(MODEL_CLASSES))
    if scores.shape != expected_shape:
        raise ValueError(
            f"Model returned shape {scores.shape}; expected {expected_shape}"
        )
    if not np.isfinite(scores).all():
        raise ValueError("Model returned NaN or infinite scores")
    if ((scores < 0) | (scores > 1)).any():
        raise ValueError("Sigmoid model returned scores outside [0, 1]")
    return scores


def predict_hdf5(
    model,
    hdf5_path: Path,
    dataset_key: str,
    output_csv: Path,
    batch_size: int,
    visualization_path: Path | None,
) -> int:
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError(
            "h5py is required to read ECG HDF5 input. No packages were installed."
        ) from exc

    first_signal = None
    first_scores = None
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(hdf5_path, "r") as source:
        if dataset_key not in source:
            raise KeyError(f"HDF5 dataset {dataset_key!r} was not found")
        dataset = source[dataset_key]
        if dataset.ndim != 3 or tuple(dataset.shape[1:]) != EXPECTED_INPUT_SHAPE:
            raise ValueError(
                f"HDF5 dataset must have shape (N, 4096, 12); got {dataset.shape}"
            )
        if dataset.shape[0] == 0:
            raise ValueError("HDF5 dataset contains no ECG records")

        with output_csv.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.writer(output_file)
            writer.writerow(("record_index", *MODEL_CLASSES))
            for start in range(0, dataset.shape[0], batch_size):
                batch = validate_batch(
                    np.asarray(dataset[start : start + batch_size]),
                    start,
                )
                scores = predict_batch(model, batch)
                writer.writerows(
                    (start + offset, *row.tolist())
                    for offset, row in enumerate(scores)
                )
                if first_signal is None:
                    first_signal = batch[0].copy()
                    first_scores = scores[0].copy()

    if visualization_path is not None:
        save_visualization(first_signal, first_scores, visualization_path)
    return int(dataset.shape[0])


def predict_csv(
    model,
    csv_path: Path,
    output_csv: Path,
    visualization_path: Path | None,
) -> int:
    try:
        signal = np.loadtxt(csv_path, delimiter=",", dtype=np.float32)
    except ValueError as exc:
        raise ValueError(
            "CSV must be numeric, headerless, and already model-ready"
        ) from exc
    if signal.shape != EXPECTED_INPUT_SHAPE:
        raise ValueError(
            f"CSV must have shape {EXPECTED_INPUT_SHAPE}; got {signal.shape}"
        )
    batch = validate_batch(signal[np.newaxis, ...], 0)
    scores = predict_batch(model, batch)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(("record_index", *MODEL_CLASSES))
        writer.writerow((0, *scores[0].tolist()))
    if visualization_path is not None:
        save_visualization(batch[0], scores[0], visualization_path)
    return 1


def save_visualization(
    signal: np.ndarray | None,
    scores: np.ndarray | None,
    output_path: Path,
) -> None:
    if signal is None or scores is None:
        raise ValueError("No inference result is available to visualize")
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required to create the requested visualization"
        ) from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    time_seconds = np.arange(signal.shape[0]) / 400.0
    figure, axes = plt.subplots(5, 3, figsize=(15, 11))
    for channel, axis in enumerate(axes.flat[:12]):
        axis.plot(time_seconds, signal[:, channel], linewidth=0.55)
        axis.set_title(f"Input channel {channel + 1}")
        axis.set_xlabel("Seconds (400 Hz, as documented)")
        axis.grid(alpha=0.2)
    for axis in axes.flat[12:]:
        axis.axis("off")
    figure.suptitle("ECG input waveform channels")
    figure.tight_layout()
    waveform_path = output_path.with_name(
        f"{output_path.stem}_waveform{output_path.suffix}"
    )
    figure.savefig(waveform_path, dpi=140)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 4))
    axis.bar(MODEL_CLASSES, scores)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Sigmoid score")
    axis.set_title("Six-condition model scores (not a diagnosis)")
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_path, dpi=140)
    plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the archived six-condition, 12-lead ECG classifier."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "data.zip",
        help="HDF5/ZIP dataset or one model-ready 4096x12 CSV.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "model.zip",
        help="Keras checkpoint file or model.zip containing model/model.hdf5.",
    )
    parser.add_argument(
        "--dataset-key",
        default="tracings",
        help="Dataset name in HDF5 input (default: tracings).",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/ecg_scores.csv"),
        help="CSV file for all six output scores.",
    )
    parser.add_argument(
        "--visualization",
        type=Path,
        default=None,
        help="Optional score-chart PNG; a waveform PNG is saved alongside it.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not args.input.is_file():
        parser.error(f"Input file does not exist: {args.input}")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint file does not exist: {args.checkpoint}")

    try:
        model = load_model(args.checkpoint)
        with materialize_archive_member(
            args.input, "data/ecg_tracings.hdf5"
        ) as input_path:
            if input_path.suffix.lower() == ".csv":
                record_count = predict_csv(
                    model,
                    input_path,
                    args.output,
                    args.visualization,
                )
            else:
                record_count = predict_hdf5(
                    model,
                    input_path,
                    args.dataset_key,
                    args.output,
                    args.batch_size,
                    args.visualization,
                )
    except (OSError, RuntimeError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))

    print(f"Inferred {record_count} ECG record(s). Scores saved to {args.output}")


if __name__ == "__main__":
    main()
