from datetime import datetime
from typing import Annotated, Optional

from pydantic import BaseModel, EmailStr, Field, StringConstraints, field_validator

from app.models.user import UserRole

Password = Annotated[str, Field(min_length=12, max_length=72)]


class UserLogin(BaseModel):
    email: EmailStr
    password: Annotated[str, Field(min_length=1, max_length=72)]

    @field_validator("password")
    @classmethod
    def limit_password_bytes(cls, value: str) -> str:
        if len(value.encode("utf-8")) > 72:
            raise ValueError("Password must not exceed 72 UTF-8 bytes.")
        return value


class PatientRegister(BaseModel):
    email: EmailStr
    password: Password
    registration_code: Annotated[
        str, StringConstraints(min_length=32, max_length=128, strip_whitespace=True)
    ]
    phone: Optional[str] = None

    @field_validator("password")
    @classmethod
    def limit_password_bytes(cls, value: str) -> str:
        if len(value.encode("utf-8")) > 72:
            raise ValueError("Password must not exceed 72 UTF-8 bytes.")
        return value

    model_config = {"extra": "forbid"}


class DoctorSetupRequest(BaseModel):
    setup_token: Annotated[
        str, StringConstraints(min_length=32, max_length=128, strip_whitespace=True)
    ]
    new_password: Password

    @field_validator("new_password")
    @classmethod
    def limit_password_bytes(cls, value: str) -> str:
        if len(value.encode("utf-8")) > 72:
            raise ValueError("Password must not exceed 72 UTF-8 bytes.")
        return value


class Token(BaseModel):
    access_token: str
    token_type: str
    role: UserRole
    user_id: int
    full_name: str


class UserResponse(BaseModel):
    id: int
    full_name: str
    email: EmailStr
    role: UserRole
    is_active: bool
    phone: Optional[str] = None
    created_at: datetime

    model_config = {"from_attributes": True}


class DoctorProfileResponse(BaseModel):
    id: int
    specialization: str
    medical_registration_number: Optional[str]
    experience_years: Optional[int]
    working_days: Optional[str]
    profile_description: Optional[str]
    hospital_id: int

    model_config = {"from_attributes": True}


class PatientProfileResponse(BaseModel):
    id: int
    age: Optional[int]
    gender: Optional[str]

    model_config = {"from_attributes": True}


class UserWithProfileResponse(UserResponse):
    doctor_profile: Optional[DoctorProfileResponse] = None
    patient_profile: Optional[PatientProfileResponse] = None
