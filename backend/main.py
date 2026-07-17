"""Authenticated FastAPI service for bounded live affect inference."""

from __future__ import annotations

import hmac
import logging
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from config import (
    API_AUTH_TOKEN,
    API_CORS_ORIGINS,
    FEATURE_LABELS,
    FEATURE_NAMES,
    MAX_AUDIO_BASE64_CHARS,
    MAX_FRAME_BASE64_CHARS,
    MAX_REQUEST_BODY_BYTES,
    STATE_COLORS,
    STATE_DESCRIPTIONS,
    STATE_NAMES,
)
from inference_service import InferenceBusyError, InferenceService, NoFaceError

logger = logging.getLogger(__name__)
service: Optional[InferenceService] = None


class RequestBodyLimitMiddleware:
    """Enforce the byte limit while ASGI receives the body, before JSON parsing."""

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers", []))
        content_length = headers.get(b"content-length")
        if content_length:
            try:
                if int(content_length) > self.max_bytes:
                    await self._reject(send)
                    return
            except ValueError:
                await self._reject(send)
                return

        consumed = 0

        async def limited_receive() -> Message:
            nonlocal consumed
            message = await receive()
            if message["type"] == "http.request":
                consumed += len(message.get("body", b""))
                if consumed > self.max_bytes:
                    raise _BodyTooLarge
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _BodyTooLarge:
            await self._reject(send)

    @staticmethod
    async def _reject(send: Send) -> None:
        body = b'{"detail":"Request body too large"}'
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


class _BodyTooLarge(Exception):
    pass


def require_bearer(authorization: Optional[str] = Header(default=None)) -> None:
    authorization = authorization or ""
    scheme, _, token = authorization.partition(" ")
    accepted = (
        scheme.lower() == "bearer"
        and bool(API_AUTH_TOKEN)
        and hmac.compare_digest(token, API_AUTH_TOKEN)
    )
    if not accepted:
        raise HTTPException(
            status_code=401,
            detail="Invalid bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )


@asynccontextmanager
async def lifespan(_: FastAPI):
    global service
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    if len(API_AUTH_TOKEN) < 32:
        raise RuntimeError("API_AUTH_TOKEN must contain at least 32 characters")
    service = InferenceService()
    logger.info("Inference service ready")
    try:
        yield
    finally:
        if service is not None:
            service.close()
        service = None


app = FastAPI(
    title="EmotionCompass Affect API",
    version="2.0.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=lifespan,
)
app.add_middleware(RequestBodyLimitMiddleware, max_bytes=MAX_REQUEST_BODY_BYTES)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(API_CORS_ORIGINS),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)


class ProcessFrameRequest(BaseModel):
    session_id: uuid.UUID
    frame_base64: str = Field(min_length=1, max_length=MAX_FRAME_BASE64_CHARS)
    audio_base64: Optional[str] = Field(default=None, max_length=MAX_AUDIO_BASE64_CHARS)


class ProcessFrameResponse(BaseModel):
    session_id: str
    features: Dict[str, float]
    probabilities: Dict[str, float]
    raw_state: str
    raw_confidence: float
    smoothed_state: str
    smoothed_confidence: float
    state_color: str
    cooldown_active: bool
    window_size: int
    insight: Optional[str]
    recommendation: Optional[str]
    face_detected: bool


def _service() -> InferenceService:
    if service is None:
        raise HTTPException(status_code=503, detail="Service is not ready")
    return service


@app.get("/api/health")
def health() -> Dict[str, str]:
    if service is None:
        raise HTTPException(status_code=503, detail="Not ready")
    return {"status": "ready"}


@app.post(
    "/api/process-frame",
    response_model=ProcessFrameResponse,
    dependencies=[Depends(require_bearer)],
)
async def process_frame(payload: ProcessFrameRequest) -> Dict[str, Any]:
    try:
        return await run_in_threadpool(
            _service().process_frame,
            str(payload.session_id),
            payload.frame_base64,
            payload.audio_base64,
        )
    except NoFaceError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except InferenceBusyError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail="Inference failed") from exc


@app.get("/api/analytics", dependencies=[Depends(require_bearer)])
def analytics(
    session_id: uuid.UUID = Query(...),
) -> Dict[str, Any]:
    snapshot = _service().analytics.snapshot(str(session_id))
    snapshot["state_colors"] = STATE_COLORS
    snapshot["state_descriptions"] = STATE_DESCRIPTIONS
    snapshot["feature_labels"] = FEATURE_LABELS
    snapshot["feature_names"] = list(FEATURE_NAMES)
    snapshot["state_names"] = list(STATE_NAMES)
    return snapshot


@app.get("/api/meta", dependencies=[Depends(require_bearer)])
def meta() -> Dict[str, Any]:
    return {
        "feature_names": list(FEATURE_NAMES),
        "feature_labels": FEATURE_LABELS,
        "state_names": list(STATE_NAMES),
        "state_colors": STATE_COLORS,
        "state_descriptions": STATE_DESCRIPTIONS,
        "model": {
            "trained_at_utc": _service().metadata["trained_at_utc"],
            "test_metrics": _service().metadata["test_metrics"],
        },
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
