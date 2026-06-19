"""Lazy-loaded perception models for batch and live inference."""

from __future__ import annotations

import base64
import logging
import os
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

from config import (
    DEFAULT_AUDIO_MODEL,
    DEFAULT_AUDIO_SR,
    DEFAULT_SENTIMENT_MODEL,
    DEFAULT_WHISPER_MODEL,
)

logger = logging.getLogger(__name__)

AUDIO_STRESS_ALIASES = {
    "stress", "stressed", "anxious", "anxiety",
    "angry", "anger", "fear", "fearful", "disgust",
}


@dataclass
class ModelRegistry:
    whisper_model_name: str = DEFAULT_WHISPER_MODEL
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

            self._whisper = whisper.load_model(self.whisper_model_name)
        return self._whisper

    def audio_pipe(self) -> Any:
        if self._audio_pipe is None:
            from transformers import pipeline

            self._audio_pipe = pipeline(
                "audio-classification",
                model=DEFAULT_AUDIO_MODEL,
                device=self.device,
            )
        return self._audio_pipe

    def sentiment_pipe(self) -> Any:
        if self._sentiment_pipe is None:
            from transformers import pipeline

            self._sentiment_pipe = pipeline(
                "sentiment-analysis",
                model=DEFAULT_SENTIMENT_MODEL,
                top_k=None,
                device=self.device,
            )
        return self._sentiment_pipe

    def close(self) -> None:
        if self._face_mesh is not None:
            self._face_mesh.close()


def decode_frame(frame_base64: str) -> np.ndarray:
    if "," in frame_base64:
        frame_base64 = frame_base64.split(",", 1)[1]
    data = base64.b64decode(frame_base64)
    arr = np.frombuffer(data, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Could not decode image frame")
    return frame


def analyze_face(frame_bgr: np.ndarray) -> Dict[str, Any]:
    from deepface import DeepFace

    try:
        result = DeepFace.analyze(
            frame_bgr,
            actions=["emotion"],
            enforce_detection=False,
            silent=True,
        )
        if isinstance(result, list):
            return result[0] if result else _neutral_deepface()
        return result
    except Exception as exc:
        logger.debug("DeepFace failed: %s", exc)
        return _neutral_deepface()


def analyze_gaze(frame_bgr: np.ndarray, registry: ModelRegistry) -> Any:
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return registry.face_mesh().process(frame_rgb)


def _neutral_deepface() -> Dict[str, Any]:
    return {
        "dominant_emotion": "neutral",
        "emotion": {
            "angry": 0.0, "disgust": 0.0, "fear": 0.0,
            "happy": 0.0, "sad": 0.0, "surprise": 0.0, "neutral": 100.0,
        },
    }


def neutral_sentiment() -> List[List[Dict[str, Any]]]:
    return [[
        {"label": "LABEL_1", "score": 1.0},
        {"label": "LABEL_0", "score": 0.0},
        {"label": "LABEL_2", "score": 0.0},
    ]]


def neutral_audio() -> List[Dict[str, Any]]:
    return [{"label": "neutral", "score": 1.0}]


def normalize_audio_for_stress(audio_output: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for entry in audio_output:
        label = str(entry.get("label", "")).strip().lower()
        score = float(entry.get("score", 0.0))
        if label in AUDIO_STRESS_ALIASES:
            normalized.append({"label": "stress", "score": score})
        else:
            normalized.append({"label": label, "score": score})
    return normalized


def average_hf_scores(all_scores: Sequence[Sequence[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    totals: Dict[str, float] = {}
    for score_list in all_scores:
        for entry in score_list:
            label = str(entry["label"])
            totals[label] = totals.get(label, 0.0) + float(entry["score"])
    n = float(len(all_scores))
    averaged = [{"label": k, "score": v / n} for k, v in totals.items()]
    averaged.sort(key=lambda d: d["score"], reverse=True)
    return averaged


def decode_audio_wav(audio_base64: Optional[str], sample_rate: int = DEFAULT_AUDIO_SR) -> np.ndarray:
    if not audio_base64:
        return np.zeros(sample_rate, dtype=np.float32)
    if "," in audio_base64:
        audio_base64 = audio_base64.split(",", 1)[1]
    data = base64.b64decode(audio_base64)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        import librosa

        waveform, _ = librosa.load(tmp_path, sr=sample_rate, mono=True)
        return waveform.astype(np.float32)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def analyze_audio(waveform: np.ndarray, registry: ModelRegistry) -> List[Dict[str, Any]]:
    if waveform.size == 0 or np.max(np.abs(waveform)) < 1e-4:
        return neutral_audio()

    pipe = registry.audio_pipe()
    try:
        scores = pipe(waveform.tolist(), sampling_rate=DEFAULT_AUDIO_SR)
        return normalize_audio_for_stress(scores)
    except Exception as exc:
        logger.debug("Audio classification failed: %s", exc)
        return neutral_audio()


def analyze_sentiment(waveform: np.ndarray, registry: ModelRegistry) -> List[List[Dict[str, Any]]]:
    if waveform.size == 0 or np.max(np.abs(waveform)) < 1e-4:
        return neutral_sentiment()
    try:
        model = registry.whisper()
        result = model.transcribe(waveform, fp16=False, language=None, task="transcribe")
        text = str(result.get("text", "")).strip()
        if not text:
            return neutral_sentiment()
        return registry.sentiment_pipe(text)
    except Exception as exc:
        logger.debug("Sentiment pipeline failed: %s", exc)
        return neutral_sentiment()
