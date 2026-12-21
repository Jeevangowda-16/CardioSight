"""Environment-backed, non-secret API settings."""

import logging
import os
from dataclasses import dataclass


VERSION = "0.1.0"
DEFAULT_MAX_QUESTION_LENGTH = 2000
MAX_QUESTION_LENGTH = 20_000


def _read_int(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError as error:
        raise ValueError(f"{name} must be an integer.") from error
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}.")
    return value


@dataclass(frozen=True)
class APISettings:
    version: str
    log_level: int
    max_question_length: int
    docs_enabled: bool
    cors_allowed_origins: tuple[str, ...]

    @classmethod
    def from_environment(cls) -> "APISettings":
        log_name = os.getenv("CARDIOGUIDE_API_LOG_LEVEL", "INFO").upper()
        log_level = getattr(logging, log_name, None)
        if not isinstance(log_level, int):
            raise ValueError("CARDIOGUIDE_API_LOG_LEVEL is invalid.")
        docs_value = os.getenv("CARDIOGUIDE_API_DOCS_ENABLED", "true").casefold()
        if docs_value not in {"true", "false", "1", "0", "yes", "no"}:
            raise ValueError("CARDIOGUIDE_API_DOCS_ENABLED must be a boolean.")
        origins_value = os.getenv(
            "CARDIOGUIDE_API_ALLOWED_ORIGINS",
            "http://127.0.0.1:5173,http://localhost:5173",
        )
        cors_allowed_origins = tuple(
            origin.strip().rstrip("/")
            for origin in origins_value.split(",")
            if origin.strip()
        )
        if not cors_allowed_origins:
            raise ValueError("CARDIOGUIDE_API_ALLOWED_ORIGINS must include at least one origin.")
        return cls(
            version=VERSION,
            log_level=log_level,
            max_question_length=_read_int(
                "CARDIOGUIDE_API_MAX_QUESTION_LENGTH",
                DEFAULT_MAX_QUESTION_LENGTH,
                1,
                20_000,
            ),
            docs_enabled=docs_value in {"true", "1", "yes"},
            cors_allowed_origins=cors_allowed_origins,
        )


def configure_logging(level: int) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
