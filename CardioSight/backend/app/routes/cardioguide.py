import ipaddress
import json
import logging
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from pydantic import BaseModel, Field, field_validator

from app.auth.dependencies import get_current_user
from app.core.config import settings
from app.models import User, UserRole


LOGGER = logging.getLogger(__name__)
router = APIRouter(prefix="/api/cardioguide", tags=["CardioGuide"])
MAX_QUESTION_LENGTH = 2000
UPSTREAM_TIMEOUT_SECONDS = 90


class CardioGuideAskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        question = value.strip()
        if not question:
            raise ValueError("Question must not be empty or whitespace.")
        return question


def _local_service_url(path: str) -> str:
    parsed = urlsplit(settings.CARDIOGUIDE_API_BASE_URL)
    try:
        parsed.port
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="CardioGuide has an invalid local service address.",
        ) from error
    if (
        parsed.scheme != "http"
        or parsed.hostname is None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="CardioGuide must be configured as a local HTTP service.",
        )
    hostname = parsed.hostname.casefold()
    is_loopback = hostname == "localhost"
    if not is_loopback:
        try:
            is_loopback = ipaddress.ip_address(hostname).is_loopback
        except ValueError:
            is_loopback = False
    if not is_loopback:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="CardioGuide must be bound to the local machine.",
        )
    return f"{settings.CARDIOGUIDE_API_BASE_URL.rstrip('/')}{path}"


def _proxy_request(path: str, payload: dict | None = None) -> Response:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = Request(_local_service_url(path), data=data, headers=headers)
    try:
        with urlopen(request, timeout=UPSTREAM_TIMEOUT_SECONDS) as upstream:
            content = upstream.read()
            content_type = upstream.headers.get_content_type()
            return Response(
                content=content,
                status_code=upstream.status,
                media_type=content_type,
            )
    except HTTPError as error:
        content = error.read()
        content_type = error.headers.get_content_type() if error.headers else "application/json"
        return Response(
            content=content,
            status_code=error.code,
            media_type=content_type,
        )
    except TimeoutError as error:
        LOGGER.warning("CardioGuide request timed out.")
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="CardioGuide did not respond before the request timed out.",
        ) from error
    except URLError as error:
        if isinstance(error.reason, TimeoutError):
            LOGGER.warning("CardioGuide request timed out.")
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="CardioGuide did not respond before the request timed out.",
            ) from error
        LOGGER.warning("CardioGuide local service is unavailable: %s", error.reason)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="CardioGuide is unavailable. Start the local CardioGuide service.",
        ) from error


def _require_patient(user: User) -> None:
    if user.role != UserRole.PATIENT:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="CardioGuide is available to patients only.",
        )


@router.get("/health")
async def cardioguide_health(
    current_user: User = Depends(get_current_user),
) -> Response:
    _require_patient(current_user)
    return await run_in_threadpool(_proxy_request, "/health")


@router.post("/ask")
async def ask_cardioguide(
    body: CardioGuideAskRequest,
    current_user: User = Depends(get_current_user),
) -> Response:
    _require_patient(current_user)
    return await run_in_threadpool(
        _proxy_request,
        "/ask",
        {"question": body.question},
    )
