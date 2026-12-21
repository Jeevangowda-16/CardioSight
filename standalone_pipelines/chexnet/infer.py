from __future__ import annotations

import argparse
import csv
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms


CLASS_NAMES = (
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
)
SUPPORTED_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = ROOT.parent / "x-ray data" / "densenet121_14cls.pth"
DEFAULT_INPUT = ROOT.parent / "x-ray data" / "amostra-nih-chestxray14" / "CXR8_Balanced"


class CheXNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.densenet121 = models.densenet121(weights=None)
        input_features = self.densenet121.classifier.in_features
        self.densenet121.classifier = nn.Sequential(
            nn.Linear(input_features, len(CLASS_NAMES)),
            nn.Sigmoid(),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.densenet121(image)


def build_transform():
    normalize = transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )
    to_tensor = transforms.ToTensor()
    return transforms.Compose(
        (
            transforms.Resize(256),
            transforms.TenCrop(224),
            transforms.Lambda(
                lambda crops: torch.stack(
                    [normalize(to_tensor(crop)) for crop in crops]
                )
            ),
        )
    )


def load_model(checkpoint_path: Path, device: torch.device) -> CheXNet:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
    try:
        state_dict = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
    except TypeError as exc:
        raise RuntimeError(
            "This pipeline requires a PyTorch version supporting "
            "torch.load(weights_only=True); unsafe pickle loading is disabled."
        ) from exc
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("Checkpoint is not a non-empty state dictionary")
    if not all(torch.is_tensor(value) for value in state_dict.values()):
        raise ValueError("Checkpoint contains non-tensor state entries")

    model = CheXNet()
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_image_groups(input_path: Path) -> list[tuple[str, list[Path]]]:
    if input_path.is_file():
        if input_path.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ValueError(f"Unsupported image extension: {input_path.suffix}")
        return [(file_sha256(input_path), [input_path])]
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input image or directory not found: {input_path}")

    image_paths = sorted(
        path
        for path in input_path.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )
    if not image_paths:
        raise ValueError(f"No supported chest X-ray images found in {input_path}")

    groups: dict[str, list[Path]] = {}
    for path in image_paths:
        groups.setdefault(file_sha256(path), []).append(path)
    return list(groups.items())


def predict_image(
    model: CheXNet,
    image_path: Path,
    image_transform,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    try:
        with Image.open(image_path) as source:
            image = source.convert("RGB")
            image.load()
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"Unable to decode chest X-ray {image_path}: {exc}") from exc

    crops = image_transform(image).to(device)
    started = time.perf_counter()
    with torch.inference_mode():
        crop_scores = model(crops)
    elapsed = time.perf_counter() - started

    expected_shape = (10, len(CLASS_NAMES))
    if tuple(crop_scores.shape) != expected_shape:
        raise ValueError(
            f"Model returned {tuple(crop_scores.shape)} for ten crops; "
            f"expected {expected_shape}"
        )
    if not torch.isfinite(crop_scores).all():
        raise ValueError(f"Model returned non-finite scores for {image_path}")
    if ((crop_scores < 0) | (crop_scores > 1)).any():
        raise ValueError(f"Model returned scores outside [0, 1] for {image_path}")

    return crop_scores.mean(dim=0).cpu().numpy(), elapsed


def save_visualization(
    image_path: Path,
    scores: np.ndarray,
    output_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    with Image.open(image_path) as source:
        image = source.convert("RGB")
    order = np.argsort(scores)
    figure, (image_axis, score_axis) = plt.subplots(
        1, 2, figsize=(15, 8), gridspec_kw={"width_ratios": (1.15, 1)}
    )
    image_axis.imshow(image, cmap="gray")
    image_axis.set_title(image_path.name)
    image_axis.axis("off")

    score_axis.barh(
        [CLASS_NAMES[index] for index in order],
        scores[order],
        color="#4678a8",
    )
    score_axis.set_xlim(0, 1)
    score_axis.set_xlabel("Mean ten-crop sigmoid score")
    score_axis.set_title("CheXNet outputs (not a diagnosis)")
    score_axis.grid(axis="x", alpha=0.2)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run original ten-crop CheXNet inference on chest X-ray images."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/chexnet_scores.csv"),
    )
    parser.add_argument(
        "--visualization",
        type=Path,
        default=Path("outputs/chexnet_first.png"),
        help="Visualization path for the first unique image.",
    )
    parser.add_argument(
        "--no-visualization",
        action="store_true",
        help="Skip generating the first-image visualization.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available")
    device = torch.device(
        "cuda" if args.device == "cuda" or (
            args.device == "auto" and torch.cuda.is_available()
        ) else "cpu"
    )

    try:
        model = load_model(args.checkpoint, device)
        image_transform = build_transform()
        image_groups = collect_image_groups(args.input)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        visualization_path = None if args.no_visualization else args.visualization

        with args.output.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.writer(output_file)
            writer.writerow(("image", "source_paths", "inference_seconds", *CLASS_NAMES))
            for index, (_, paths) in enumerate(image_groups):
                scores, elapsed = predict_image(
                    model,
                    paths[0],
                    image_transform,
                    device,
                )
                source_paths = ";".join(
                    str(path.relative_to(args.input))
                    if args.input.is_dir()
                    else path.name
                    for path in paths
                )
                writer.writerow(
                    (paths[0].name, source_paths, f"{elapsed:.6f}", *scores.tolist())
                )
                if index == 0 and visualization_path is not None:
                    save_visualization(paths[0], scores, visualization_path)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    print(
        f"Inferred {len(image_groups)} unique image(s) on {device}. "
        f"Scores saved to {args.output}"
    )


if __name__ == "__main__":
    main()
