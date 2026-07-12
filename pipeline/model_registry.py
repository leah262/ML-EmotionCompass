"""Lazy-loaded model registry (load once per pipeline run)."""

from __future__ import annotations

import logging
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pipeline.config import (
    DEFAULT_AUDIO_MODEL,
    DEFAULT_SENTIMENT_MODEL,
    DEFAULT_WHISPER_MODEL,
)

logger = logging.getLogger(__name__)

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
FACE_LANDMARKER_PATH = Path(__file__).resolve().parent.parent / "backend" / "models" / "face_landmarker.task"


def _ensure_face_landmarker_model() -> Path:
    FACE_LANDMARKER_PATH.parent.mkdir(parents=True, exist_ok=True)
    if FACE_LANDMARKER_PATH.exists() and FACE_LANDMARKER_PATH.stat().st_size > 0:
        return FACE_LANDMARKER_PATH
    logger.info("Downloading MediaPipe face landmarker model...")
    urllib.request.urlretrieve(FACE_LANDMARKER_URL, FACE_LANDMARKER_PATH)
    return FACE_LANDMARKER_PATH


@dataclass
class ModelRegistry:
    whisper_model_name: str = DEFAULT_WHISPER_MODEL
    audio_model_name: str = DEFAULT_AUDIO_MODEL
    sentiment_model_name: str = DEFAULT_SENTIMENT_MODEL
    device: int = -1

    _face_mesh: Any = field(default=None, init=False, repr=False)
    _whisper: Any = field(default=None, init=False, repr=False)
    _audio_pipe: Any = field(default=None, init=False, repr=False)
    _sentiment_pipe: Any = field(default=None, init=False, repr=False)

    def face_mesh(self) -> Any:
        if self._face_mesh is None:
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core import base_options as mp_base

            model_path = _ensure_face_landmarker_model()
            options = vision.FaceLandmarkerOptions(
                base_options=mp_base.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            self._face_mesh = vision.FaceLandmarker.create_from_options(options)
        return self._face_mesh

    def whisper(self) -> Any:
        if self._whisper is None:
            import whisper

            logger.info("Loading Whisper model: %s", self.whisper_model_name)
            self._whisper = whisper.load_model(self.whisper_model_name)
        return self._whisper

    def audio_pipe(self) -> Any:
        if self._audio_pipe is None:
            from transformers import pipeline

            logger.info("Loading audio emotion model: %s", self.audio_model_name)
            self._audio_pipe = pipeline(
                "audio-classification",
                model=self.audio_model_name,
                device=self.device,
            )
        return self._audio_pipe

    def sentiment_pipe(self) -> Any:
        if self._sentiment_pipe is None:
            from transformers import pipeline

            logger.info("Loading sentiment model: %s", self.sentiment_model_name)
            self._sentiment_pipe = pipeline(
                "sentiment-analysis",
                model=self.sentiment_model_name,
                top_k=None,
                device=self.device,
            )
        return self._sentiment_pipe

    def close(self) -> None:
        if self._face_mesh is not None:
            self._face_mesh.close()
            self._face_mesh = None
