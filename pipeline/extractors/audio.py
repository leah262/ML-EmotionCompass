"""Audio modality: waveform extraction + HuggingFace emotion classification."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from pipeline.config import DEFAULT_AUDIO_CHUNK_SEC, DEFAULT_AUDIO_SR
from pipeline.model_registry import ModelRegistry
from pipeline.utils import average_hf_scores

logger = logging.getLogger(__name__)


class AudioExtractor:
    def __init__(
        self,
        models: ModelRegistry,
        chunk_sec: float = DEFAULT_AUDIO_CHUNK_SEC,
        sample_rate: int = DEFAULT_AUDIO_SR,
    ) -> None:
        self.models = models
        self.chunk_sec = chunk_sec
        self.sample_rate = sample_rate

    def extract_waveform(self, video_path: Path) -> np.ndarray:
        try:
            from moviepy.editor import VideoFileClip
        except ImportError as exc:
            raise ImportError(
                "moviepy is required for audio extraction. Install with: pip install moviepy"
            ) from exc

        clip = VideoFileClip(str(video_path))
        if clip.audio is None:
            clip.close()
            return np.zeros(self.sample_rate, dtype=np.float32)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            clip.audio.write_audiofile(
                tmp_path,
                fps=self.sample_rate,
                nbytes=2,
                codec="pcm_s16le",
                verbose=False,
                logger=None,
            )
            clip.close()
            import librosa

            waveform, _ = librosa.load(tmp_path, sr=self.sample_rate, mono=True)
            return waveform.astype(np.float32)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def extract(self, waveform: np.ndarray) -> List[Dict[str, Any]]:
        if waveform.size == 0 or np.max(np.abs(waveform)) < 1e-4:
            return [{"label": "neutral", "score": 1.0}]

        chunk_len = int(self.sample_rate * self.chunk_sec)
        pipe = self.models.audio_pipe()
        chunk_scores: List[List[Dict[str, Any]]] = []

        for start in range(0, len(waveform), chunk_len):
            chunk = waveform[start : start + chunk_len]
            if chunk.size < self.sample_rate // 2:
                continue
            try:
                chunk_scores.append(pipe(chunk.tolist(), sampling_rate=self.sample_rate))
            except Exception as exc:
                logger.debug("Audio chunk failed: %s", exc)

        if not chunk_scores:
            return [{"label": "neutral", "score": 1.0}]
        return average_hf_scores(chunk_scores)
