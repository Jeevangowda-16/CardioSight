from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, Field, field_validator, model_validator

SUPPORTED_PRESCRIPTION_DRUGS = (
    "Amiodarone",
    "Amlodipine",
    "Apixaban",
    "Aspirin",
    "Atorvastatin",
    "Clopidogrel",
    "Dabigatran",
    "Digoxin",
    "Lisinopril",
    "Rivaroxaban",
    "Rosuvastatin",
    "Sacubitril-Valsartan",
    "Simvastatin",
    "Spironolactone",
    "Warfarin",
)


class PrescriptionMedicationCreate(BaseModel):
    drug_name: str
    dose: Annotated[str, Field(min_length=1, max_length=120)]
    frequency: Annotated[str, Field(min_length=1, max_length=120)]
    duration: Annotated[str, Field(min_length=1, max_length=120)]
    instructions: Annotated[str | None, Field(max_length=1000)] = None

    @field_validator("drug_name")
    @classmethod
    def validate_supported_drug(cls, value: str) -> str:
        normalized = value.strip().casefold()
        for drug_name in SUPPORTED_PRESCRIPTION_DRUGS:
            if normalized == drug_name.casefold():
                return drug_name
        raise ValueError("Drug must have a supported CardioGuide label.")

    @field_validator("dose", "frequency", "duration")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("This field must not be empty.")
        return normalized

    @field_validator("instructions")
    @classmethod
    def strip_instructions(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None

    model_config = {"extra": "forbid"}


class PrescriptionPatientContext(BaseModel):
    age: Annotated[int | None, Field(ge=0, le=130)] = None
    known_allergies: Annotated[str | None, Field(max_length=500)] = None
    current_medicines: Annotated[str | None, Field(max_length=500)] = None
    medical_conditions: Annotated[str | None, Field(max_length=500)] = None

    @field_validator(
        "known_allergies",
        "current_medicines",
        "medical_conditions",
    )
    @classmethod
    def strip_optional_context(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None

    model_config = {"extra": "forbid"}


class PrescriptionCreate(BaseModel):
    medications: Annotated[
        list[PrescriptionMedicationCreate],
        Field(min_length=1, max_length=len(SUPPORTED_PRESCRIPTION_DRUGS)),
    ]
    notes: Annotated[str | None, Field(max_length=2000)] = None
    patient_context: PrescriptionPatientContext = Field(
        default_factory=PrescriptionPatientContext
    )

    @model_validator(mode="after")
    def validate_unique_drugs(self) -> "PrescriptionCreate":
        names = [medication.drug_name.casefold() for medication in self.medications]
        if len(names) != len(set(names)):
            raise ValueError("Each supported drug can be prescribed only once.")
        return self

    model_config = {"extra": "forbid"}


class PrescriptionMedicationResponse(BaseModel):
    id: int
    drug_name: str
    dose: str
    frequency: str
    duration: str
    instructions: str | None

    model_config = {"from_attributes": True}


class PrescriptionResponse(BaseModel):
    id: int
    appointment_id: int
    doctor_id: int
    patient_id: int
    notes: str | None
    created_at: datetime
    medications: list[PrescriptionMedicationResponse]

    model_config = {"from_attributes": True}
