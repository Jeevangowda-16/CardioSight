from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict


class InferenceArtifact(BaseModel):
    path: str
    label: str
    media_type: str
    url: str


class InferenceJobResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    id: str
    model_key: str
    status: Literal["queued", "running", "completed", "failed"]
    patient_reference: str | None
    input_name: str
    result: dict[str, Any] | None
    artifacts: list[InferenceArtifact]
    error_message: str | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
