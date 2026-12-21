import asyncio
import json
import logging
import mimetypes
import os
import shutil
import zipfile
from pathlib import Path, PurePosixPath
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.auth.dependencies import get_current_doctor
from app.database.db import get_db
from app.ml.pipeline_runner import (
    STORAGE_ROOT,
    PipelineError,
    _job_directories,
    canonical_input_name,
    process_job,
    validate_archive,
    validate_runtime,
)
from app.models import InferenceJob, User
from app.schemas.inference import InferenceArtifact, InferenceJobResponse


LOGGER = logging.getLogger(__name__)
router = APIRouter(prefix="/api/inference", tags=["Model inference"])
MAX_ACTIVE_JOBS = 3


def _serialize_job(job: InferenceJob) -> InferenceJobResponse:
    result = json.loads(job.result_json) if job.result_json else None
    artifacts = [
        InferenceArtifact.model_validate(item)
        for item in (result or {}).get("artifacts", [])
    ]
    return InferenceJobResponse(
        id=job.id,
        model_key=job.model_key,
        status=job.status,
        patient_reference=job.patient_reference,
        input_name=job.input_name,
        result=result,
        artifacts=artifacts,
        error_message=job.error_message,
        created_at=job.created_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
    )


def _owned_job(job_id: str, doctor_id: int, db: Session) -> InferenceJob:
    job = (
        db.query(InferenceJob)
        .filter(InferenceJob.id == job_id, InferenceJob.doctor_id == doctor_id)
        .first()
    )
    if job is None:
        raise HTTPException(status_code=404, detail="Inference job not found.")
    return job


async def _save_upload(upload: UploadFile, path: Path, max_bytes: int) -> int:
    total_bytes = 0
    with path.open("wb") as destination:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                raise ValueError(
                    f"The uploaded file exceeds the {max_bytes // (1024 * 1024)} MiB limit."
                )
            destination.write(chunk)
    if total_bytes == 0:
        raise ValueError("The uploaded file is empty.")
    return total_bytes


def _remove_job_directory(job_root: Path) -> None:
    root = STORAGE_ROOT.resolve()
    resolved = job_root.resolve()
    if os.path.commonpath((str(root), str(resolved))) != str(root):
        raise ValueError("Refusing to remove a path outside inference storage.")
    if resolved.exists():
        shutil.rmtree(resolved)


@router.post(
    "/{model_key}",
    response_model=InferenceJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def submit_inference(
    model_key: str,
    request: Request,
    file: UploadFile = File(...),
    patient_reference: str | None = Form(None),
    current_user: User = Depends(get_current_doctor),
    db: Session = Depends(get_db),
) -> InferenceJobResponse:
    try:
        spec = validate_runtime(model_key)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="Unknown inference model.") from error
    except PipelineError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    try:
        input_name = canonical_input_name(spec, file.filename or "")
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    if patient_reference is not None:
        patient_reference = patient_reference.strip() or None
        if patient_reference is not None and len(patient_reference) > 120:
            raise HTTPException(
                status_code=422,
                detail="Patient reference must be 120 characters or fewer.",
            )

    active_jobs = (
        db.query(InferenceJob)
        .filter(InferenceJob.status.in_(("queued", "running")))
        .count()
    )
    if active_jobs >= MAX_ACTIVE_JOBS:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="The inference queue is full. Try again when a job completes.",
        )

    job_id = str(uuid4())
    job_root, input_dir, _ = _job_directories(job_id)
    input_dir.mkdir(parents=True, exist_ok=False)
    source_path = input_dir / input_name
    try:
        await _save_upload(file, source_path, spec.max_upload_bytes)
        if model_key == "ai-cac":
            await asyncio.to_thread(validate_archive, source_path, input_dir)
    except asyncio.CancelledError:
        _remove_job_directory(job_root)
        raise
    except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as error:
        _remove_job_directory(job_root)
        raise HTTPException(status_code=422, detail=str(error)) from error

    job = InferenceJob(
        id=job_id,
        doctor_id=current_user.id,
        model_key=model_key,
        status="queued",
        patient_reference=patient_reference,
        input_name=input_name,
    )
    try:
        db.add(job)
        db.commit()
        db.refresh(job)
    except SQLAlchemyError:
        db.rollback()
        _remove_job_directory(job_root)
        raise

    task = asyncio.create_task(
        process_job(job_id, request.app.state.inference_semaphore),
        name=f"inference-{job_id}",
    )
    request.app.state.inference_tasks.add(task)

    def finish_task(completed_task: asyncio.Task) -> None:
        request.app.state.inference_tasks.discard(completed_task)
        if completed_task.cancelled():
            return
        error = completed_task.exception()
        if error is not None:
            LOGGER.error(
                "Uncaught inference job task error for %s",
                job_id,
                exc_info=(type(error), error, error.__traceback__),
            )

    task.add_done_callback(finish_task)
    return _serialize_job(job)


@router.get("/jobs", response_model=list[InferenceJobResponse])
def list_inference_jobs(
    limit: int = Query(default=50, ge=1, le=100),
    current_user: User = Depends(get_current_doctor),
    db: Session = Depends(get_db),
) -> list[InferenceJobResponse]:
    jobs = (
        db.query(InferenceJob)
        .filter(InferenceJob.doctor_id == current_user.id)
        .order_by(InferenceJob.created_at.desc())
        .limit(limit)
        .all()
    )
    return [_serialize_job(job) for job in jobs]


@router.get("/jobs/{job_id}", response_model=InferenceJobResponse)
def get_inference_job(
    job_id: str,
    current_user: User = Depends(get_current_doctor),
    db: Session = Depends(get_db),
) -> InferenceJobResponse:
    return _serialize_job(_owned_job(job_id, current_user.id, db))


@router.get("/jobs/{job_id}/artifacts/{artifact_path:path}")
def get_inference_artifact(
    job_id: str,
    artifact_path: str,
    current_user: User = Depends(get_current_doctor),
    db: Session = Depends(get_db),
) -> FileResponse:
    job = _owned_job(job_id, current_user.id, db)
    if job.status != "completed" or not job.result_json:
        raise HTTPException(status_code=409, detail="Job outputs are not ready.")

    relative = PurePosixPath(artifact_path.replace("\\", "/"))
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or (relative.parts and ":" in relative.parts[0])
    ):
        raise HTTPException(status_code=404, detail="Artifact not found.")
    result = json.loads(job.result_json)
    allowed_paths = {
        item["path"]
        for item in result.get("artifacts", [])
        if isinstance(item, dict) and isinstance(item.get("path"), str)
    }
    normalized_path = relative.as_posix()
    if normalized_path not in allowed_paths:
        raise HTTPException(status_code=404, detail="Artifact not found.")

    job_root, _, output_dir = _job_directories(job_id)
    del job_root
    output_root = output_dir.resolve()
    path = output_dir.joinpath(*relative.parts).resolve()
    if (
        os.path.commonpath((str(output_root), str(path))) != str(output_root)
        or not path.is_file()
    ):
        raise HTTPException(status_code=404, detail="Artifact not found.")
    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    if path.name.endswith(".nii.gz"):
        media_type = "application/gzip"
    elif path.suffix.casefold() == ".npz":
        media_type = "application/zip"
    return FileResponse(path, media_type=media_type)
