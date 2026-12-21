"""HTTP routes for CardioGuide."""

import logging
from typing import Any

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from api.config import APISettings
from api.dependencies import provider_health
from api.schemas import (
    AskRequest,
    APIErrorResponse,
    AnswerResponse,
    ErrorDetail,
    HealthComponents,
    HealthResponse,
    SafetyInstructionsRequest,
)

LOGGER = logging.getLogger(__name__)
router = APIRouter()


def _normalize_drug_name(value: object) -> str:
    return "".join(character for character in str(value).casefold() if character.isalnum())


def _label_section_priority(value: object) -> int:
    section = str(value or "").casefold()
    if "patient counseling" in section or "patient information" in section:
        return 4
    if "warning" in section or "precaution" in section:
        return 3
    if "interaction" in section:
        return 2
    if "contraindication" in section or "adverse reaction" in section:
        return 1
    return 0


def error_response(
    status_code: int,
    code: str,
    message: str,
    fallback_result: dict[str, Any] | None = None,
) -> JSONResponse:
    content = APIErrorResponse(
        error=ErrorDetail(code=code, message=message),
        fallback_result=fallback_result,
    )
    return JSONResponse(status_code=status_code, content=content.model_dump(mode="json"))


@router.get("/")
async def root(request: Request) -> dict[str, str]:
    settings: APISettings = request.app.state.settings
    return {"name": "CardioGuide API", "version": settings.version}


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> JSONResponse | HealthResponse:
    settings: APISettings = request.app.state.settings
    engine = request.app.state.answer_engine
    components = request.app.state.component_status
    pipeline_ready = bool(components["answer_engine"] and components["retrieval_pipeline"])
    result = HealthResponse(
        status="ok" if pipeline_ready else "degraded",
        version=settings.version,
        answer_engine_available=bool(components["answer_engine"]),
        provider=provider_health(engine),
        components=HealthComponents(**components),
    )
    if not pipeline_ready:
        return JSONResponse(status_code=503, content=result.model_dump(mode="json"))
    return result


@router.post(
    "/ask",
    response_model=AnswerResponse | APIErrorResponse,
    responses={
        502: {"model": APIErrorResponse, "description": "Provider or answer validation failure."},
        503: {"model": APIErrorResponse, "description": "Answer/retrieval pipeline unavailable."},
        504: {"model": APIErrorResponse, "description": "Provider request timed out."},
    },
)
async def ask(
    request: Request,
    body: AskRequest,
) -> AnswerResponse | APIErrorResponse | JSONResponse:
    engine = request.app.state.answer_engine
    components = request.app.state.component_status
    settings: APISettings = request.app.state.settings
    if len(body.question) > settings.max_question_length:
        return error_response(
            422,
            "question_too_long",
            f"Question must be at most {settings.max_question_length} characters.",
        )
    if engine is None or not components["answer_engine"] or not components["retrieval_pipeline"]:
        return error_response(
            503,
            "answer_engine_unavailable",
            "The answer and retrieval pipeline is unavailable. Check /health and server logs.",
        )

    def run_answer() -> dict[str, Any]:
        with request.app.state.answer_lock:
            return engine.answer(body.question)

    try:
        result = await run_in_threadpool(run_answer)
    except (FileNotFoundError, OSError, RuntimeError) as error:
        LOGGER.error("Answer/retrieval processing unavailable (type=%s).", type(error).__name__)
        return error_response(
            503,
            "retrieval_unavailable",
            "The retrieval pipeline could not complete this request.",
        )
    except Exception as error:
        LOGGER.error("Answer processing failed (type=%s).", type(error).__name__)
        return error_response(
            500,
            "answer_processing_failed",
            "The answer engine could not complete this request.",
        )

    try:
        response = AnswerResponse.model_validate(result)
    except (ValidationError, TypeError, ValueError) as error:
        LOGGER.error("Answer engine returned invalid output (type=%s).", type(error).__name__)
        return error_response(
            502,
            "invalid_answer_output",
            "The answer engine returned output that did not match the structured response contract.",
        )

    if response.llm.get("status") == "failed":
        error_text = str(response.llm.get("error", "")).casefold()
        if "timed out" in error_text or "timeout" in error_text:
            return error_response(
                504,
                "provider_timeout",
                "The configured answer provider timed out. A retrieval-only result is included.",
                response.model_dump(mode="json"),
            )
        return error_response(
            502,
            "provider_failure",
            "The configured answer provider failed or returned invalid output. A retrieval-only result is included.",
            response.model_dump(mode="json"),
        )
    return response


@router.post("/safety-instructions", response_model=None)
async def safety_instructions(
    request: Request,
    body: SafetyInstructionsRequest,
) -> dict[str, Any] | JSONResponse:
    engine = request.app.state.answer_engine
    components = request.app.state.component_status
    retriever = getattr(engine, "retriever", None)
    if (
        engine is None
        or not components["retrieval_pipeline"]
        or not isinstance(getattr(retriever, "mapping", None), list)
        or not isinstance(getattr(retriever, "evidence", None), list)
        or not callable(
            getattr(getattr(retriever, "bm25", None), "search", None)
        )
    ):
        return error_response(
            503,
            "retrieval_unavailable",
            "The local label retrieval pipeline is unavailable.",
        )

    def retrieve_labels() -> list[dict[str, Any]]:
        results = []
        mapping = retriever.mapping
        evidence_rows = retriever.evidence
        bm25 = retriever.bm25
        with request.app.state.answer_lock:
            for drug_name in body.drug_names:
                query = (
                    f"{drug_name} DailyMed patient counseling information "
                    "warnings precautions symptoms when to call doctor "
                    "important safety"
                )
                if _normalize_drug_name(drug_name) == "warfarin":
                    query += (
                        " consistent vitamin K intake balanced diet avoid "
                        "drastic dietary changes"
                    )
                label_hits = []
                for row, score in bm25.search(query, len(evidence_rows)):
                    if not 0 <= row < min(len(mapping), len(evidence_rows)):
                        raise ValueError("BM25 returned an invalid evidence row.")
                    metadata = mapping[row]
                    raw_names = metadata.get("generic_drug_names") or []
                    if isinstance(raw_names, str):
                        raw_names = [raw_names]
                    if (
                        metadata.get("source_type") == "drug_label"
                        and _normalize_drug_name(drug_name)
                        in {_normalize_drug_name(name) for name in raw_names}
                    ):
                        label_hits.append(
                            (
                                _label_section_priority(metadata.get("source_section")),
                                float(score),
                                {
                                    "citation": metadata.get("source_document_name")
                                    or "DailyMed drug label",
                                    "source_section": metadata.get("source_section"),
                                    "source_url": metadata.get("source_url"),
                                    "page_numbers": metadata.get("page_numbers"),
                                    "label_status": metadata.get("label_status"),
                                    "status_uncertainty": metadata.get("status_uncertainty"),
                                    "text": evidence_rows[row].get("text", ""),
                                },
                            )
                        )
                evidence = (
                    [max(label_hits, key=lambda hit: (hit[0], hit[1]))[2]]
                    if label_hits
                    else []
                )
                results.append({"drug_name": drug_name, "evidence": evidence})
        return results

    try:
        items = await run_in_threadpool(retrieve_labels)
    except (FileNotFoundError, OSError, RuntimeError) as error:
        LOGGER.error("Label retrieval unavailable (type=%s).", type(error).__name__)
        return error_response(
            503,
            "retrieval_unavailable",
            "CardioGuide could not retrieve the requested label evidence.",
        )
    except Exception as error:
        LOGGER.error("Label retrieval failed (type=%s).", type(error).__name__)
        return error_response(
            500,
            "retrieval_failed",
            "CardioGuide could not complete label retrieval.",
        )

    return {
        "items": items,
        "retrieval_only": True,
        "llm_used": False,
        "clinical_validation": False,
    }
