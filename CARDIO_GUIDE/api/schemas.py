"""HTTP request, response, and error models."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from api.config import MAX_QUESTION_LENGTH


class APIModel(BaseModel):
    model_config = ConfigDict(extra="allow")


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=1,
        max_length=MAX_QUESTION_LENGTH,
        description="A cardiac nutrition, lifestyle, or medication-information question.",
    )

    @field_validator("question")
    @classmethod
    def strip_and_validate_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question must not be empty or whitespace.")
        return value


SAFETY_LABEL_DRUGS = (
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


class SafetyInstructionsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    drug_names: list[str] = Field(min_length=1, max_length=len(SAFETY_LABEL_DRUGS))

    @field_validator("drug_names")
    @classmethod
    def validate_supported_drugs(cls, values: list[str]) -> list[str]:
        supported = {name.casefold(): name for name in SAFETY_LABEL_DRUGS}
        normalized = []
        for value in values:
            drug_name = supported.get(value.strip().casefold())
            if drug_name is None:
                raise ValueError("Drug must have a supported CardioGuide label.")
            normalized.append(drug_name)
        return normalized

    @model_validator(mode="after")
    def validate_unique_drugs(self) -> "SafetyInstructionsRequest":
        if len({name.casefold() for name in self.drug_names}) != len(self.drug_names):
            raise ValueError("Each drug may be included only once.")
        return self


class Citation(APIModel):
    evidence_id: str
    citation: str


class Claim(APIModel):
    text: str
    evidence_ids: list[str]
    type: Literal["direct", "interpretation", "uncertain"]
    citations: list[Citation]


class EvidenceReference(APIModel):
    evidence_id: str
    unified_chunk_id: str
    source_type: str | None = None
    source_document_name: str | None = None
    source_section: str | None = None
    page_numbers: list[Any] | None = None
    set_id: str | None = None
    source_url: str | None = None
    citation: str
    text: str
    evidence_assessment: str


class EvidenceStatus(APIModel):
    supporting_evidence_ids: list[str]
    qualifying_evidence_ids: list[str]
    potentially_conflicting_evidence_ids: list[str]
    related_evidence_ids: list[str]
    not_directly_answering_evidence_ids: list[str]
    unassessed_evidence_ids: list[str]
    assessment_is_model_generated_not_clinically_validated: Literal[True]


class AnswerResponse(APIModel):
    question: str
    answer: str
    claims: list[Claim]
    evidence_references: list[EvidenceReference]
    evidence_status: EvidenceStatus
    retrieval_diagnostics: dict[str, Any]
    safety_flags: list[dict[str, Any]]
    insufficient_evidence: bool
    llm: dict[str, Any]
    timestamp_utc: str
    answer_mode: str
    clinical_validation: Literal[False]


class ErrorDetail(BaseModel):
    code: str
    message: str


class APIErrorResponse(BaseModel):
    error: ErrorDetail
    fallback_result: AnswerResponse | None = None


class ProviderHealth(BaseModel):
    status: str
    provider: str | None = None
    model: str | None = None
    credentials_configured: bool


class HealthComponents(BaseModel):
    answer_engine: bool
    retrieval_pipeline: bool
    query_encoder_loaded: bool
    reranker_loaded: bool


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    answer_engine_available: bool
    provider: ProviderHealth
    components: HealthComponents
