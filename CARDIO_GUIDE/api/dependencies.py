"""Shared answer engine lifecycle and health inspection helpers."""

import logging
import os
import threading
from typing import Any

from answer_engine import (
    AnswerEngine,
    RetrievalConfig,
    Stage7Retriever,
    load_query_encoder,
)

LOGGER = logging.getLogger(__name__)


def build_answer_engine() -> AnswerEngine:
    """Load and validate Stage 7 artifacts once; models load on first query."""
    retriever = Stage7Retriever(RetrievalConfig(device="cpu"))
    return AnswerEngine(retriever=retriever)


def initialize_runtime_state(app: Any) -> None:
    app.state.answer_engine = None
    app.state.answer_lock = threading.RLock()
    app.state.startup_error_code = None
    app.state.component_status = {
        "answer_engine": False,
        "retrieval_pipeline": False,
        "query_encoder_loaded": False,
        "reranker_loaded": False,
    }


def load_runtime_engine(app: Any, engine_factory: Any) -> None:
    try:
        engine = engine_factory()
        status = inspect_engine(engine)
        app.state.answer_engine = engine
        app.state.component_status = status
        if not status["answer_engine"] or not status["retrieval_pipeline"]:
            app.state.startup_error_code = "retrieval_pipeline_unavailable"
            LOGGER.error("Answer engine initialized with unavailable retrieval components.")
    except Exception as error:
        app.state.answer_engine = None
        app.state.startup_error_code = type(error).__name__
        LOGGER.error(
            "Answer engine initialization failed (type=%s).",
            type(error).__name__,
        )


def inspect_engine(engine: Any) -> dict[str, bool]:
    retriever = getattr(engine, "retriever", None)
    index = getattr(retriever, "index", None)
    mapping = getattr(retriever, "mapping", None)
    evidence = getattr(retriever, "evidence", None)
    try:
        retrieval_available = (
            index is not None
            and int(index.ntotal) > 0
            and isinstance(mapping, list)
            and isinstance(evidence, list)
            and len(mapping) == int(index.ntotal)
            and len(evidence) == int(index.ntotal)
        )
    except (AttributeError, TypeError, ValueError):
        retrieval_available = False
    return {
        "answer_engine": callable(getattr(engine, "answer", None)),
        "retrieval_pipeline": retrieval_available,
        "query_encoder_loaded": bool(load_query_encoder.cache_info().currsize),
        "reranker_loaded": getattr(retriever, "reranker", None) is not None,
    }


def provider_health(engine: Any | None) -> dict[str, Any]:
    openai_configured = bool(os.getenv("OPENAI_API_KEY", "").strip())
    anthropic_configured = bool(os.getenv("ANTHROPIC_API_KEY", "").strip())
    google_configured = bool(os.getenv("GOOGLE_API_KEY", "").strip())
    configured = openai_configured or anthropic_configured or google_configured
    provider = getattr(engine, "provider", None) if engine is not None else None
    if provider is not None:
        return {
            "status": "configured",
            "provider": getattr(provider, "provider_name", "configured"),
            "model": getattr(provider, "model_name", None),
            "credentials_configured": configured,
        }
    if engine is not None and getattr(engine, "provider_configuration_error", None):
        return {
            "status": "configuration_error",
            "provider": None,
            "model": None,
            "credentials_configured": configured,
        }
    return {
        "status": "retrieval_only",
        "provider": None,
        "model": None,
        "credentials_configured": configured,
    }
