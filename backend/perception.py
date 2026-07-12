"""Lazy-loaded perception models for batch and live inference."""

from __future__ import annotations

import base64
import logging
import os
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

from config import (
    BASE_DIR,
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

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
FACE_LANDMARKER_PATH = BASE_DIR / "models" / "face_landmarker.task"


@dataclass
class _LandmarkList:
    landmark: Sequence[Any]


@dataclass
class FaceMeshCompatResult:
    """Landmarks + optional blendshapes for eye contact and expression cues."""

    multi_face_landmarks: Optional[List[_LandmarkList]]
    blendshapes: Dict[str, float] = field(default_factory=dict)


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
    device: int = -1
    _face_mesh: Any = field(default=None, init=False, repr=False)
    _whisper: Any = field(default=None, init=False, repr=False)
    _audio_pipe: Any = field(default=None, init=False, repr=False)
    _sentiment_pipe: Any = field(default=None, init=False, repr=False)

    def face_mesh(self) -> Any:
        """MediaPipe Tasks FaceLandmarker (solutions API removed in recent MP)."""
        if self._face_mesh is None:
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core import base_options as mp_base

            model_path = _ensure_face_landmarker_model()
            options = vision.FaceLandmarkerOptions(
                base_options=mp_base.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=False,
            )
            self._face_mesh = vision.FaceLandmarker.create_from_options(options)
        return self._face_mesh

    def whisper(self) -> Any:
        if self._whisper is None:
            import whisper

            self._whisper = whisper.load_model(self.whisper_model_name)
        return self._whisper

    def audio_pipe(self) -> Any:
        if self._audio_pipe is False:
            raise RuntimeError("Audio classifier unavailable")
        if self._audio_pipe is None:
            try:
                from transformers import pipeline

                self._audio_pipe = pipeline(
                    "audio-classification",
                    model=DEFAULT_AUDIO_MODEL,
                    device=self.device,
                )
            except Exception as exc:
                # Mark broken so live/batch don't retry HF SSL downloads forever.
                self._audio_pipe = False
                logger.warning("Audio classifier load failed: %s", exc)
                raise
        return self._audio_pipe

    def sentiment_pipe(self) -> Any:
        if self._sentiment_pipe is False:
            raise RuntimeError("Sentiment classifier unavailable")
        if self._sentiment_pipe is None:
            try:
                from transformers import pipeline

                self._sentiment_pipe = pipeline(
                    "sentiment-analysis",
                    model=DEFAULT_SENTIMENT_MODEL,
                    top_k=None,
                    device=self.device,
                )
            except Exception as exc:
                self._sentiment_pipe = False
                logger.warning("Sentiment classifier load failed: %s", exc)
                raise
        return self._sentiment_pipe

    def close(self) -> None:
        if self._face_mesh is not None:
            self._face_mesh.close()
            self._face_mesh = None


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
            detector_backend="opencv",
            silent=True,
        )
        if isinstance(result, list):
            face = result[0] if result else _neutral_deepface()
        else:
            face = result
        # Normalize emotion scores to 0..100 style dict for feature_builder.
        emotions = dict(face.get("emotion") or {})
        face = {**face, "emotion": _normalize_emotion_dict(emotions)}
        return face
    except Exception as exc:
        logger.warning("DeepFace failed: %s", exc or type(exc).__name__)
        return _neutral_deepface()


def _normalize_emotion_dict(emotions: Dict[str, Any]) -> Dict[str, float]:
    """Accept DeepFace scores in either 0..1 or 0..100 and return 0..100."""
    if not emotions:
        return {
            "angry": 0.0, "disgust": 0.0, "fear": 0.0,
            "happy": 0.0, "sad": 0.0, "surprise": 0.0, "neutral": 100.0,
        }
    values = {k: float(v) for k, v in emotions.items()}
    total = sum(max(0.0, v) for v in values.values()) or 1.0
    # If values look like probabilities (sum ~1), convert to percent.
    if total <= 1.5:
        return {k: max(0.0, v) / total * 100.0 for k, v in values.items()}
    # Already percent-like — re-normalize to sum 100 for safety.
    return {k: max(0.0, v) / total * 100.0 for k, v in values.items()}


def analyze_gaze(frame_bgr: np.ndarray, registry: ModelRegistry) -> FaceMeshCompatResult:
    import mediapipe as mp

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=np.ascontiguousarray(frame_rgb),
    )
    detection = registry.face_mesh().detect(mp_image)
    if not detection.face_landmarks:
        return FaceMeshCompatResult(multi_face_landmarks=None, blendshapes={})

    blendshapes: Dict[str, float] = {}
    if detection.face_blendshapes:
        for cat in detection.face_blendshapes[0]:
            blendshapes[str(cat.category_name)] = float(cat.score)

    return FaceMeshCompatResult(
        multi_face_landmarks=[_LandmarkList(landmark=detection.face_landmarks[0])],
        blendshapes=blendshapes,
    )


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
    """Decode browser audio (wav/webm/ogg). Returns silence on failure."""
    silence = np.zeros(sample_rate, dtype=np.float32)
    if not audio_base64:
        return silence

    suffix = ".wav"
    payload = audio_base64
    if "," in audio_base64:
        header, payload = audio_base64.split(",", 1)
        header_l = header.lower()
        if "webm" in header_l:
            suffix = ".webm"
        elif "ogg" in header_l:
            suffix = ".ogg"
        elif "mpeg" in header_l or "mp3" in header_l:
            suffix = ".mp3"
        elif "wav" in header_l:
            suffix = ".wav"

    tmp_path = None
    try:
        data = base64.b64decode(payload)
        if not data:
            return silence
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name

        import librosa

        waveform, _ = librosa.load(tmp_path, sr=sample_rate, mono=True)
        if waveform.size == 0:
            return silence
        return waveform.astype(np.float32)
    except Exception as exc:
        logger.debug("Audio decode failed (%s): %s", suffix, exc or type(exc).__name__)
        return silence
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def analyze_audio_energy(waveform: np.ndarray) -> List[Dict[str, Any]]:
    """Fast mic-energy stress — no HuggingFace models."""
    if waveform.size == 0 or np.max(np.abs(waveform)) < 1e-4:
        return neutral_audio()
    rms = float(np.sqrt(np.mean(np.square(waveform.astype(np.float32)))))
    energy_stress = float(min(1.0, max(0.0, (rms - 0.008) / 0.07)))
    if energy_stress < 0.03:
        return neutral_audio()
    return [
        {"label": "stress", "score": energy_stress},
        {"label": "neutral", "score": 1.0 - energy_stress},
    ]


def analyze_audio(waveform: np.ndarray, registry: ModelRegistry) -> List[Dict[str, Any]]:
    if waveform.size == 0 or np.max(np.abs(waveform)) < 1e-4:
        return neutral_audio()

    energy = analyze_audio_energy(waveform)
    energy_stress = next((float(e["score"]) for e in energy if e.get("label") == "stress"), 0.0)

    model_stress = 0.0
    try:
        pipe = registry.audio_pipe()
        scores = pipe(waveform.tolist(), sampling_rate=DEFAULT_AUDIO_SR)
        normalized = normalize_audio_for_stress(scores)
        model_stress = max(
            (float(e["score"]) for e in normalized if e.get("label") == "stress"),
            default=0.0,
        )
    except Exception as exc:
        logger.debug("Audio classification failed: %s", exc)

    combined = float(min(1.0, max(0.0, max(model_stress, energy_stress * 0.95))))
    if combined < 0.03:
        return neutral_audio()
    return [
        {"label": "stress", "score": combined},
        {"label": "neutral", "score": 1.0 - combined},
    ]


def analyze_sentiment(waveform: np.ndarray, registry: ModelRegistry) -> List[List[Dict[str, Any]]]:
    if waveform.size == 0 or np.max(np.abs(waveform)) < 1e-4:
        return neutral_sentiment()
    try:
        model = registry.whisper()
        result = model.transcribe(waveform, fp16=False, language=None, task="transcribe")
        text = str(result.get("text", "")).strip()
        if not text or len(text) < 2:
            return neutral_sentiment()
        return registry.sentiment_pipe(text)
    except Exception as exc:
        logger.debug("Sentiment pipeline failed: %s", exc)
        return neutral_sentiment()
