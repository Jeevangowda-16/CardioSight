"""CardioGuide FastAPI application."""

import logging
from contextlib import asynccontextmanager
from typing import Any, Callable

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from api.config import APISettings, configure_logging
from api.dependencies import (
    build_answer_engine,
    initialize_runtime_state,
    load_runtime_engine,
)
from api.routes import router

LOGGER = logging.getLogger(__name__)


def create_app(
    engine_factory: Callable[[], Any] = build_answer_engine,
) -> FastAPI:
    settings = APISettings.from_environment()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        initialize_runtime_state(app)
        await run_in_threadpool(load_runtime_engine, app, engine_factory)
        yield
        app.state.answer_engine = None

    application = FastAPI(
        title="CardioGuide API",
        description=(
            "Evidence-grounded cardiac nutrition, lifestyle, and medication "
            "information. Not a diagnostic or clinically validated system."
        ),
        version=settings.version,
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url="/redoc" if settings.docs_enabled else None,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Accept", "Content-Type"],
    )
    application.state.settings = settings
    application.include_router(router)
    return application


app = create_app()
