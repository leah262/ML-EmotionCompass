"""FastAPI server for live multimodal social-state inference."""

from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from analytics import AnalyticsStore
from config import FEATURE_NAMES, STATE_COLORS, STATE_NAMES
from inference_service import InferenceService

logger = logging.getLogger(__name__)

service: Optional[InferenceService] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global service
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    service = InferenceService()
    logger.info("Inference service ready.")
    yield
    if service:
        service.close()


app = FastAPI(
    title="Multimodal Social Understanding API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ProcessFrameRequest(BaseModel):
    session_id: Optional[str] = None
    frame_base64: str = Field(..., description="Base64-encoded JPEG/PNG webcam frame")
    audio_base64: Optional[str] = Field(None, description="Optional base64 WAV audio chunk")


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
    recommendation: Optional[str] = None
    errors: List[str]
    face_detected: bool


@app.get("/api/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/api/process-frame", response_model=ProcessFrameResponse)
def process_frame(payload: ProcessFrameRequest) -> Dict[str, Any]:
    if service is None:
        raise HTTPException(status_code=503, detail="Inference service not initialized")

    session_id = payload.session_id or str(uuid.uuid4())
    try:
        result = service.process_frame(session_id, payload.frame_base64, payload.audio_base64)
        return result
    except Exception as exc:
        logger.exception("process-frame failed")
        detail = str(exc).strip() or repr(exc) or type(exc).__name__
        raise HTTPException(status_code=500, detail=detail) from exc


@app.get("/api/analytics")
def analytics(session_id: Optional[str] = None) -> Dict[str, Any]:
    if service is None:
        raise HTTPException(status_code=503, detail="Inference service not initialized")

    snapshot = service.analytics.snapshot()
    if session_id:
        snapshot["recent_events"] = [
            e for e in snapshot["recent_events"] if e.get("session_id") == session_id
        ]
    snapshot["state_colors"] = STATE_COLORS
    snapshot["feature_names"] = list(FEATURE_NAMES)
    snapshot["state_names"] = list(STATE_NAMES)
    return snapshot


@app.get("/api/meta")
def meta() -> Dict[str, Any]:
    return {
        "feature_names": list(FEATURE_NAMES),
        "state_names": list(STATE_NAMES),
        "state_colors": STATE_COLORS,
    }


if __name__ == "__main__":
    import uvicorn

    # reload=False avoids extra process + stalls while heavy deps import
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
