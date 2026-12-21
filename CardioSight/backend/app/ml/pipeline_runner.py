import asyncio
import csv
import json
import logging
import math
import mimetypes
import os
import shutil
import stat
import subprocess
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote

from sqlalchemy.exc import SQLAlchemyError

from app.core.config import settings
from app.database.db import SessionLocal
from app.models import InferenceJob


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[4]
WORKSPACE_ROOT = PROJECT_ROOT.parent
PIPELINE_ROOT = PROJECT_ROOT / "standalone_pipelines"
STORAGE_ROOT = Path(__file__).resolve().parents[2] / "storage" / "inference_jobs"
MAX_UPLOAD_BYTES = 1024 * 1024 * 1024
MAX_ARCHIVE_BYTES = 2 * 1024 * 1024 * 1024
MAX_ARCHIVE_FILES = 5000

ECG_CLASSES = ("1dAVb", "RBBB", "LBBB", "SB", "AF", "ST")
CHEXNET_CLASSES = (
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


@dataclass(frozen=True)
class ModelSpec:
    key: str
    title: str
    python_path: Path
    runner_path: Path
    checkpoints: tuple[Path, ...]
    allowed_suffixes: tuple[str, ...]
    input_name: str
    max_upload_bytes: int
    timeout_seconds: int


MODEL_SPECS = {
    "ecg": ModelSpec(
        key="ecg",
        title="ECG six-condition classifier",
        python_path=settings.ECG_PYTHON_PATH,
        runner_path=PIPELINE_ROOT / "ecg" / "infer.py",
        checkpoints=(PROJECT_ROOT / "model.zip",),
        allowed_suffixes=(".csv",),
        input_name="input.csv",
        max_upload_bytes=64 * 1024 * 1024,
        timeout_seconds=600,
    ),
    "chexnet": ModelSpec(
        key="chexnet",
        title="CheXNet chest X-ray classifier",
        python_path=settings.TORCH_PYTHON_PATH,
        runner_path=PIPELINE_ROOT / "chexnet" / "infer.py",
        checkpoints=(WORKSPACE_ROOT / "x-ray data" / "densenet121_14cls.pth",),
        allowed_suffixes=(".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"),
        input_name="input",
        max_upload_bytes=128 * 1024 * 1024,
        timeout_seconds=900,
    ),
    "pulse": ModelSpec(
        key="pulse",
        title="PULSE cardiac MRI segmentation",
        python_path=settings.TORCH_PYTHON_PATH,
        runner_path=PIPELINE_ROOT / "pulse" / "infer.py",
        checkpoints=tuple(
            WORKSPACE_ROOT / "pulse" / name
            for name in (
                "best_model.pth",
                "best_model (1).pth",
                "best_model (2).pth",
                "best_model (3).pth",
                "best_model (4).pth",
            )
        ),
        allowed_suffixes=(".nii", ".nii.gz"),
        input_name="input",
        max_upload_bytes=512 * 1024 * 1024,
        timeout_seconds=1800,
    ),
    "ai-cac": ModelSpec(
        key="ai-cac",
        title="AI-CAC coronary calcium segmentation",
        python_path=settings.TORCH_PYTHON_PATH,
        runner_path=PIPELINE_ROOT / "ai_cac" / "infer.py",
        checkpoints=(WORKSPACE_ROOT / "CA CALCIUM" / "va_non_gated_ai_cac_model.pth",),
        allowed_suffixes=(".zip",),
        input_name="study.zip",
        max_upload_bytes=MAX_UPLOAD_BYTES,
        timeout_seconds=3600,
    ),
    "echonet": ModelSpec(
        key="echonet",
        title="EchoNet-Dynamic echocardiogram analysis",
        python_path=settings.TORCH_PYTHON_PATH,
        runner_path=PIPELINE_ROOT / "echonet" / "infer.py",
        checkpoints=(
            WORKSPACE_ROOT / "Echo_50_Demo" / "r2plus1d_18_32_2_pretrained.pt",
            WORKSPACE_ROOT / "Echo_50_Demo" / "deeplabv3_resnet50_random.pt",
        ),
        allowed_suffixes=(".avi",),
        input_name="input.avi",
        max_upload_bytes=256 * 1024 * 1024,
        timeout_seconds=3600,
    ),
}


class PipelineError(RuntimeError):
    pass


def model_spec(model_key: str) -> ModelSpec:
    spec = MODEL_SPECS.get(model_key)
    if spec is None:
        raise KeyError(model_key)
    return spec


def validate_runtime(model_key: str) -> ModelSpec:
    spec = model_spec(model_key)
    missing = [
        path
        for path in (spec.python_path, spec.runner_path, *spec.checkpoints)
        if not path.is_file()
    ]
    if missing:
        missing_list = ", ".join(str(path) for path in missing)
        raise PipelineError(f"{spec.title} is not configured; missing: {missing_list}")
    return spec


def canonical_input_name(spec: ModelSpec, filename: str) -> str:
    lowered = filename.casefold()
    suffix = next(
        (suffix for suffix in spec.allowed_suffixes if lowered.endswith(suffix)),
        None,
    )
    if suffix is None:
        extensions = ", ".join(spec.allowed_suffixes)
        raise ValueError(f"{spec.title} accepts these file types: {extensions}.")
    if spec.key == "chexnet":
        return f"input{suffix}"
    if spec.key == "pulse":
        return f"input{suffix}"
    return spec.input_name


def validate_archive(path: Path, destination: Path) -> int:
    if not zipfile.is_zipfile(path):
        raise ValueError("Upload a ZIP archive containing one complete DICOM study.")
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    extracted_bytes = 0
    dicom_count = 0
    dicom_roots: set[str] = set()
    root_level_dicoms = False
    seen_paths: set[str] = set()

    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if len(members) > MAX_ARCHIVE_FILES:
            raise ValueError("The DICOM archive contains too many entries.")
        if sum(member.file_size for member in members) > MAX_ARCHIVE_BYTES:
            raise ValueError("The uncompressed DICOM archive exceeds the size limit.")

        for member in members:
            raw_name = member.filename.replace("\\", "/")
            relative = PurePosixPath(raw_name)
            if (
                not raw_name
                or relative.is_absolute()
                or ".." in relative.parts
                or (relative.parts and ":" in relative.parts[0])
            ):
                raise ValueError("The ZIP archive contains an unsafe file path.")
            if not relative.parts:
                continue
            normalized_name = relative.as_posix().rstrip("/")
            if normalized_name in seen_paths:
                raise ValueError("The ZIP archive contains duplicate paths.")
            seen_paths.add(normalized_name)
            mode = member.external_attr >> 16
            file_type = stat.S_IFMT(mode)
            if file_type and file_type not in {stat.S_IFREG, stat.S_IFDIR}:
                raise ValueError("The ZIP archive contains an unsupported file type.")

            target = (destination / "Study_1").joinpath(*relative.parts).resolve()
            if os.path.commonpath((str(root), str(target))) != str(root):
                raise ValueError("The ZIP archive contains a file outside its study folder.")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue

            target.parent.mkdir(parents=True, exist_ok=True)
            if target.suffix.casefold() == ".dcm":
                dicom_count += 1
                if len(relative.parts) == 1:
                    root_level_dicoms = True
                else:
                    dicom_roots.add(relative.parts[0].casefold())
            with archive.open(member) as source, target.open("wb") as output:
                while True:
                    chunk = source.read(1024 * 1024)
                    if not chunk:
                        break
                    extracted_bytes += len(chunk)
                    if extracted_bytes > MAX_ARCHIVE_BYTES:
                        raise ValueError("The uncompressed DICOM archive exceeds the size limit.")
                    output.write(chunk)

    if dicom_count < 16:
        raise ValueError(
            "The archive must contain at least 16 DICOM slices from a complete series."
        )
    if root_level_dicoms and dicom_roots:
        raise ValueError("The archive mixes root-level slices with multiple folder trees.")
    if len(dicom_roots) > 1:
        raise ValueError("Upload a ZIP containing one DICOM study, not multiple study folders.")
    return dicom_count


def _job_directories(job_id: str) -> tuple[Path, Path, Path]:
    job_root = (STORAGE_ROOT / job_id).resolve()
    input_dir = job_root / "input"
    output_dir = job_root / "output"
    if os.path.commonpath((str(STORAGE_ROOT.resolve()), str(job_root))) != str(
        STORAGE_ROOT.resolve()
    ):
        raise ValueError("Invalid inference job identifier.")
    return job_root, input_dir, output_dir


def _build_command(spec: ModelSpec, input_dir: Path, output_dir: Path) -> list[str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if spec.key == "ecg":
        return [
            str(spec.python_path),
            str(spec.runner_path),
            "--input",
            str(input_dir / spec.input_name),
            "--checkpoint",
            str(spec.checkpoints[0]),
            "--output",
            str(output_dir / "scores.csv"),
            "--visualization",
            str(output_dir / "visualization.png"),
        ]
    if spec.key == "chexnet":
        input_path = next(input_dir.glob("input.*"), None)
        if input_path is None:
            raise PipelineError("The uploaded chest X-ray file is missing.")
        return [
            str(spec.python_path),
            str(spec.runner_path),
            "--input",
            str(input_path),
            "--checkpoint",
            str(spec.checkpoints[0]),
            "--output",
            str(output_dir / "scores.csv"),
            "--visualization",
            str(output_dir / "visualization.png"),
            "--device",
            "auto",
        ]
    if spec.key == "pulse":
        input_path = next(input_dir.glob("input.nii*"), None)
        if input_path is None:
            raise PipelineError("The uploaded cardiac MRI volume is missing.")
        return [
            str(spec.python_path),
            str(spec.runner_path),
            "--input",
            str(input_path),
            "--weights",
            *(str(path) for path in spec.checkpoints),
            "--output-dir",
            str(output_dir),
            "--device",
            "auto",
        ]
    if spec.key == "ai-cac":
        return [
            str(spec.python_path),
            str(spec.runner_path),
            "--input-root",
            str(input_dir),
            "--checkpoint",
            str(spec.checkpoints[0]),
            "--output-dir",
            str(output_dir),
            "--device",
            "auto",
        ]
    video_path = input_dir / spec.input_name
    return [
        str(spec.python_path),
        str(spec.runner_path),
        "--input-root",
        str(video_path),
        "--stats-root",
        str(WORKSPACE_ROOT / "Echo_50_Demo"),
        "--ef-checkpoint",
        str(spec.checkpoints[0]),
        "--segmentation-checkpoint",
        str(spec.checkpoints[1]),
        "--output-dir",
        str(output_dir),
        "--device",
        "auto",
        "--batch-size",
        "1",
        "--task",
        "both",
    ]


def _read_csv(path: Path) -> list[dict[str, str]]:
    try:
        with path.open(newline="", encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
    except (OSError, csv.Error, UnicodeError) as error:
        raise PipelineError(f"Could not read the generated results file {path.name}.") from error
    if not rows:
        raise PipelineError(f"The runner produced no rows in {path.name}.")
    return rows


def _number(row: dict[str, str], key: str) -> float:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError) as error:
        raise PipelineError(f"The runner returned an invalid {key} value.") from error
    if not math.isfinite(value):
        raise PipelineError(f"The runner returned a non-finite {key} value.")
    return value


def _check_artifacts(
    job_id: str,
    output_dir: Path,
    candidates: list[tuple[str, str]],
) -> list[dict[str, str]]:
    artifacts = []
    output_root = output_dir.resolve()
    for relative_path, label in candidates:
        relative = PurePosixPath(relative_path.replace("\\", "/"))
        if (
            relative.is_absolute()
            or not relative.parts
            or ".." in relative.parts
            or (":" in relative.parts[0])
        ):
            raise PipelineError(f"The runner returned an unsafe output path: {relative_path}.")
        path = output_dir.joinpath(*relative.parts).resolve()
        if (
            os.path.commonpath((str(output_root), str(path))) != str(output_root)
            or not path.is_file()
        ):
            raise PipelineError(f"The runner did not create its expected output: {relative_path}.")
        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if path.name.endswith(".nii.gz"):
            media_type = "application/gzip"
        elif path.suffix.casefold() == ".npz":
            media_type = "application/zip"
        artifacts.append(
            {
                "path": relative.as_posix(),
                "label": label,
                "media_type": media_type,
                "url": (
                    f"/inference/jobs/{job_id}/artifacts/"
                    f"{quote(relative.as_posix(), safe='/')}"
                ),
            }
        )
    return artifacts


def _parse_results(model_key: str, job_id: str, output_dir: Path) -> dict[str, Any]:
    if model_key == "ecg":
        rows = _read_csv(output_dir / "scores.csv")
        if len(rows) != 1:
            raise PipelineError("ECG upload must produce exactly one exam-level result.")
        scores = [_number(rows[0], label) for label in ECG_CLASSES]
        if any(value < 0 or value > 1 for value in scores):
            raise PipelineError("The ECG runner returned a score outside [0, 1].")
        outputs = [
            {"label": label, "value": score, "unit": "score"}
            for label, score in zip(ECG_CLASSES, scores)
        ]
        artifacts = _check_artifacts(
            job_id,
            output_dir,
            [
                ("scores.csv", "Six-condition scores"),
                ("visualization.png", "ECG model scores"),
                ("visualization_waveform.png", "Input waveform"),
            ],
        )
        return {
            "summary": "Six exam-level sigmoid scores from the pretrained ECG runner.",
            "outputs": outputs,
            "labels": list(ECG_CLASSES),
            "artifacts": artifacts,
        }

    if model_key == "chexnet":
        rows = _read_csv(output_dir / "scores.csv")
        if len(rows) != 1:
            raise PipelineError("Chest X-ray upload must produce exactly one image result.")
        scores = [_number(rows[0], label) for label in CHEXNET_CLASSES]
        if any(value < 0 or value > 1 for value in scores):
            raise PipelineError("CheXNet returned a score outside [0, 1].")
        artifacts = _check_artifacts(
            job_id,
            output_dir,
            [("scores.csv", "All 14 class scores"), ("visualization.png", "X-ray and scores")],
        )
        return {
            "summary": "Fourteen independent multi-label sigmoid scores; scores are not normalized.",
            "outputs": [
                {"label": label, "value": score, "unit": "score"}
                for label, score in zip(CHEXNET_CLASSES, scores)
            ],
            "labels": list(CHEXNET_CLASSES),
            "artifacts": artifacts,
        }

    if model_key == "pulse":
        artifacts = _check_artifacts(
            job_id,
            output_dir,
            [
                ("predictions/input_pred.nii.gz", "Full-volume label map"),
                ("visualizations/input_comparison.png", "MRI segmentation overlay"),
                ("checkpoint_loads.csv", "Five-fold checkpoint load report"),
            ],
        )
        return {
            "summary": "Five-fold full-volume cardiac MRI segmentation.",
            "outputs": [],
            "labels": [
                {"value": 0, "label": "Background"},
                {"value": 1, "label": "Right ventricle"},
                {"value": 2, "label": "Myocardium"},
                {"value": 3, "label": "Left ventricle"},
            ],
            "artifacts": artifacts,
        }

    if model_key == "ai-cac":
        rows = _read_csv(output_dir / "scores.csv")
        if len(rows) != 1:
            raise PipelineError("The DICOM study must resolve to one selected series.")
        score = _number(rows[0], "agatston_score")
        mask_voxels = _number(rows[0], "predicted_mask_voxels")
        study = rows[0].get("study") or "Study_1"
        artifacts = _check_artifacts(
            job_id,
            output_dir,
            [
                ("scores.csv", "AI-CAC model score"),
                ("series_selection.csv", "Selected DICOM series"),
                (f"masks/{study}_mask.npz", "3D calcium segmentation mask"),
                (f"visualizations/{study}_overlay.png", "CT segmentation overlay"),
            ],
        )
        return {
            "summary": rows[0].get(
                "interpretation",
                "Model output only; not a confirmed clinical diagnosis.",
            ),
            "outputs": [
                {"label": "Agatston-style model score", "value": score, "unit": "score"},
                {"label": "Predicted mask voxels", "value": int(mask_voxels), "unit": "voxels"},
            ],
            "labels": ["Background", "Predicted calcium mask"],
            "artifacts": artifacts,
        }

    ef_rows = _read_csv(output_dir / "ef_predictions.csv")
    if len(ef_rows) != 1:
        raise PipelineError("The echocardiogram upload must produce one video-level EF result.")
    segmentation_rows = _read_csv(output_dir / "segmentation_summary.csv")
    ef_mean = _number(ef_rows[0], "predicted_ef_mean")
    ef_std = _number(ef_rows[0], "predicted_ef_std")
    frames = int(_number(ef_rows[0], "frames"))
    clips = int(_number(ef_rows[0], "clip_count"))
    artifacts = _check_artifacts(
        job_id,
        output_dir,
        [
            ("ef_predictions.csv", "Video-level EF result"),
            ("ef_clip_predictions.csv", "Temporal clip EF scores"),
            ("segmentation_summary.csv", "LV mask summary"),
            ("segmentation_masks/input.npz", "Full-video LV masks"),
            ("visualizations/input_lv_mask.png", "LV segmentation overlay"),
        ],
    )
    return {
        "summary": "EF regression and LV segmentation processed the complete video.",
        "outputs": [
            {"label": "Predicted EF (mean across clips)", "value": ef_mean, "unit": "%"},
            {"label": "Predicted EF standard deviation", "value": ef_std, "unit": "percentage points"},
            {"label": "Video frames processed", "value": frames, "unit": "frames"},
            {"label": "EF clips processed", "value": clips, "unit": "clips"},
            {
                "label": "LV segmentation records",
                "value": len(segmentation_rows),
                "unit": "videos",
            },
        ],
        "labels": ["Background", "Left ventricle"],
        "artifacts": artifacts,
    }


def _read_log_tail(path: Path, max_bytes: int = 12000) -> str:
    if not path.is_file():
        return ""
    with path.open("rb") as file:
        file.seek(0, os.SEEK_END)
        size = file.tell()
        file.seek(max(0, size - max_bytes))
        return file.read().decode("utf-8", errors="replace").strip()


async def _run_command(
    spec: ModelSpec,
    command: list[str],
    log_path: Path,
) -> None:
    environment = os.environ.copy()
    environment["HF_HUB_OFFLINE"] = "1"
    environment["TRANSFORMERS_OFFLINE"] = "1"
    environment["HF_HUB_DISABLE_TELEMETRY"] = "1"
    try:
        with log_path.open("wb") as log_file:
            process = await asyncio.create_subprocess_exec(
                *command,
                cwd=str(spec.runner_path.parent),
                env=environment,
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )
            try:
                return_code = await asyncio.wait_for(
                    process.wait(),
                    timeout=spec.timeout_seconds,
                )
            except asyncio.TimeoutError as error:
                process.kill()
                await process.wait()
                raise PipelineError(
                    f"{spec.title} exceeded its {spec.timeout_seconds}-second timeout."
                ) from error
            except asyncio.CancelledError:
                process.kill()
                await process.wait()
                raise
    except NotImplementedError as error:
        raise PipelineError(
            f"{spec.title} requires a Windows event loop that supports subprocesses. "
            "Restart the backend without Uvicorn auto-reload or multiple workers."
        ) from error
    except OSError as error:
        raise PipelineError(f"Could not start {spec.title}: {error}") from error

    if return_code != 0:
        detail = _read_log_tail(log_path)
        if detail:
            detail = detail[-1800:]
            raise PipelineError(f"{spec.title} failed (exit code {return_code}):\n{detail}")
        raise PipelineError(f"{spec.title} failed with exit code {return_code}.")


def _set_job_state(
    job_id: str,
    status: str,
    *,
    result: dict[str, Any] | None = None,
    error_message: str | None = None,
) -> None:
    with SessionLocal() as db:
        job = db.query(InferenceJob).filter(InferenceJob.id == job_id).first()
        if job is None:
            raise LookupError(f"Inference job {job_id} no longer exists.")
        now = datetime.now(timezone.utc)
        job.status = status
        if status == "running":
            job.started_at = now
        if status in {"completed", "failed"}:
            job.completed_at = now
        if result is not None:
            job.result_json = json.dumps(result, ensure_ascii=False)
        job.error_message = error_message
        db.commit()


async def process_job(job_id: str, semaphore: asyncio.Semaphore) -> None:
    job_root, input_dir, output_dir = _job_directories(job_id)
    log_path = job_root / "runner.log"
    try:
        async with semaphore:
            with SessionLocal() as db:
                job = db.query(InferenceJob).filter(InferenceJob.id == job_id).first()
                if job is None:
                    raise LookupError(f"Inference job {job_id} no longer exists.")
                spec = validate_runtime(job.model_key)
                model_key = job.model_key
            _set_job_state(job_id, "running")
            command = _build_command(spec, input_dir, output_dir)
            await _run_command(spec, command, log_path)
            result = _parse_results(model_key, job_id, output_dir)
            _set_job_state(job_id, "completed", result=result)
    except PipelineError as error:
        LOGGER.error("Inference job %s failed: %s", job_id, error)
        _set_job_state(job_id, "failed", error_message=str(error))
    except (KeyError, LookupError, OSError, SQLAlchemyError, ValueError) as error:
        LOGGER.exception("Inference job %s failed unexpectedly.", job_id)
        _set_job_state(
            job_id,
            "failed",
            error_message=f"Inference could not complete: {error}",
        )
    finally:
        try:
            shutil.rmtree(input_dir)
        except FileNotFoundError:
            pass
        except OSError as error:
            LOGGER.error("Could not remove input files for inference job %s: %s", job_id, error)


def recover_interrupted_jobs() -> int:
    with SessionLocal() as db:
        jobs = (
            db.query(InferenceJob)
            .filter(InferenceJob.status.in_(("queued", "running")))
            .all()
        )
        now = datetime.now(timezone.utc)
        for job in jobs:
            job.status = "failed"
            job.error_message = "The backend restarted before this inference completed."
            job.completed_at = now
        db.commit()
        return len(jobs)
