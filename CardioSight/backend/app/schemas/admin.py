from datetime import datetime
from typing import Annotated, Optional

from pydantic import BaseModel, EmailStr, Field, StringConstraints

NonEmptyText = Annotated[
    str, StringConstraints(min_length=1, max_length=160, strip_whitespace=True)
]


class PatientRecordCreate(BaseModel):
    hospital_id: int = Field(gt=0)
    record_number: Annotated[
        str, StringConstraints(min_length=1, max_length=80, strip_whitespace=True)
    ]
    full_name: NonEmptyText
    contact_email: Optional[EmailStr] = None
    contact_phone: Optional[str] = Field(default=None, max_length=40)
    age: Optional[int] = Field(default=None, ge=0, le=130)
    gender: Optional[str] = Field(default=None, max_length=40)

    model_config = {"extra": "forbid"}


class PatientRecordSummary(BaseModel):
    id: int
    hospital_id: int
    record_number: str
    full_name: str
    contact_email: Optional[str]
    contact_phone: Optional[str]
    age: Optional[int]
    gender: Optional[str]
    linked_to_account: bool
    registration_code_expires_at: Optional[datetime]
    created_at: datetime


class PatientRecordIssued(PatientRecordSummary):
    registration_code: str


class DoctorProvisionRequest(BaseModel):
    full_name: NonEmptyText
    email: EmailStr
    phone: Optional[str] = Field(default=None, max_length=40)
    specialization: NonEmptyText
    medical_registration_number: Optional[str] = Field(default=None, max_length=120)
    experience_years: int = Field(ge=0, le=80)
    hospital_id: int = Field(gt=0)

    model_config = {"extra": "forbid"}


class DoctorAdminSummary(BaseModel):
    user_id: int
    full_name: str
    email: str
    phone: Optional[str]
    specialization: str
    medical_registration_number: Optional[str]
    experience_years: Optional[int]
    hospital_id: int
    is_active: bool
    setup_pending: bool
    created_at: datetime


class DoctorProvisioned(DoctorAdminSummary):
    setup_url: str
    setup_expires_at: datetime


class DoctorSetupLink(BaseModel):
    setup_url: str
    expires_at: datetime


class DoctorStatusUpdate(BaseModel):
    is_active: bool

    model_config = {"extra": "forbid"}
