"""Lazy-loaded model registry (load once per pipeline run)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from pipeline.config import (
    DEFAULT_AUDIO_MODEL,
    DEFAULT_SENTIMENT_MODEL,
    DEFAULT_WHISPER_MODEL,
)

logger = logging.getLogger(__name__)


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
            import mediapipe as mp

            self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
            )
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
