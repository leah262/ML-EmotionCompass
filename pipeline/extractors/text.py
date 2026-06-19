"""Text modality: Whisper transcription + RoBERTa sentiment."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from pipeline.config import DEFAULT_AUDIO_SR
from pipeline.model_registry import ModelRegistry
from pipeline.utils import neutral_sentiment

logger = logging.getLogger(__name__)


class TextExtractor:
    def __init__(self, models: ModelRegistry, sample_rate: int = DEFAULT_AUDIO_SR) -> None:
        self.models = models
        self.sample_rate = sample_rate

    def extract(self, video_path: Path, waveform: np.ndarray) -> List[List[Dict[str, Any]]]:
        text = self._transcribe(video_path, waveform)
        if not text.strip():
            return neutral_sentiment()

        try:
            return self.models.sentiment_pipe(text)
        except Exception as exc:
            logger.warning("Sentiment failed (%s); using neutral fallback.", exc)
            return neutral_sentiment()

    def _transcribe(self, video_path: Path, waveform: np.ndarray) -> str:
        if waveform.size == 0 or np.max(np.abs(waveform)) < 1e-4:
            return ""

        try:
            model = self.models.whisper()
            result = model.transcribe(waveform, fp16=False, language=None, task="transcribe")
            return str(result.get("text", "")).strip()
        except Exception as exc:
            logger.warning("Whisper failed on %s (%s).", video_path.name, exc)
            return ""
