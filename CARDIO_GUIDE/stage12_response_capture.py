"""UTF-8 response capture for local CardioGuide API verification."""

import json
import os
from pathlib import Path
from typing import Any

from dotenv import dotenv_values


SECRET_ENV_NAMES = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GROQ_API_KEY",
    "GOOGLE_API_KEY",
    "CARDIOGUIDE_API_KEY",
)
SENSITIVE_BODY_FIELDS = {
    "access_token",
    "anthropic_api_key",
    "api_key",
    "authorization",
    "client_secret",
    "groq_api_key",
    "google_api_key",
    "headers",
    "openai_api_key",
    "refresh_token",
    "request_headers",
    "response_headers",
    "secret",
    "secret_key",
}


def _assert_no_sensitive_fields(value: Any) -> None:
    if isinstance(value, dict):
        for key, nested_value in value.items():
            normalized_key = str(key).casefold().replace("-", "_")
            if normalized_key in SENSITIVE_BODY_FIELDS:
                raise ValueError("Response capture withheld a sensitive field.")
            _assert_no_sensitive_fields(nested_value)
    elif isinstance(value, list):
        for nested_value in value:
            _assert_no_sensitive_fields(nested_value)


def _configured_secrets() -> list[str]:
    root_values = dotenv_values(Path(__file__).resolve().parent / ".env")
    values = []
    for name in SECRET_ENV_NAMES:
        for value in (os.environ.get(name), root_values.get(name)):
            if value and value.strip():
                values.append(value.strip())
    return values


def capture_json_response(
    http_status: int,
    response_body: dict[str, Any],
    output_path: str | Path,
) -> None:
    """Write status and parsed response JSON as UTF-8, excluding secrets and headers."""
    if not 100 <= http_status <= 599:
        raise ValueError("HTTP status must be between 100 and 599.")
    if not isinstance(response_body, dict):
        raise TypeError("Response body must be a JSON object.")

    _assert_no_sensitive_fields(response_body)
    envelope = {"http_status": http_status, "response": response_body}
    encoded = json.dumps(
        envelope,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    ).encode("utf-8")

    if any(secret.encode("utf-8") in encoded for secret in _configured_secrets()):
        raise ValueError("Response capture withheld content matching a configured secret.")

    Path(output_path).write_bytes(encoded + b"\n")
