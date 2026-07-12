"""Live and batch inference orchestration."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from analytics import AnalyticsStore
from config import (
    DEFAULT_AUDIO_SR,
    FEATURE_NAMES,
    LIVE_FAST_MODE,
    LIVE_SKIP_DEEPFACE,
    MODEL_PATH,
    SOFTMAX_TEMPERATURE,
    STATE_COLORS,
    STATE_NAMES,
)
from feature_builder import feature_builder, features_to_dict
from model import SocialUnderstandingModel
from perception import (
    ModelRegistry,
    analyze_audio,
    analyze_audio_energy,
    analyze_face,
    analyze_gaze,
    analyze_sentiment,
    decode_audio_wav,
    decode_frame,
    neutral_audio,
    neutral_sentiment,
)
from recommendations import RecommendationRegistry
from sliding_window import SmootherRegistry, SmoothingResult

logger = logging.getLogger(__name__)


class InferenceService:
    def __init__(self, model_path: Path = MODEL_PATH, device: str = "cpu") -> None:
        self.device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
        self.registry = ModelRegistry(device=0 if self.device.type == "cuda" else -1)
        self.model = SocialUnderstandingModel()
        self.model.to(self.device)
        self.model.eval()
        self._load_weights(model_path)
        self.smoothers = SmootherRegistry()
        self.recommendations = RecommendationRegistry()
        self.analytics = AnalyticsStore()
        self._audio_buffer: Dict[str, np.ndarray] = {}
        self._frame_lock = threading.Lock()
        # Warm MediaPipe once at startup so the first webcam frame doesn't stall.
        try:
            self.registry.face_mesh()
            logger.info("MediaPipe FaceLandmarker ready.")
        except Exception as exc:
            logger.warning("MediaPipe preload failed (gaze will retry later): %s", exc)

    def _load_weights(self, model_path: Path) -> None:
        if model_path.exists():
            state_dict = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            logger.info("Loaded model weights from %s", model_path)
        else:
            logger.warning("Model weights not found at %s — using random initialization.", model_path)

    @torch.no_grad()
    def predict_vector(self, features: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        x = torch.from_numpy(features.astype(np.float32)).unsqueeze(0).to(self.device)
        logits = self.model(x)
        probs = torch.softmax(logits / SOFTMAX_TEMPERATURE, dim=1).squeeze(0)
        conf, idx = torch.max(probs, dim=0)
        probabilities = {STATE_NAMES[i]: float(probs[i]) for i in range(len(STATE_NAMES))}
        return STATE_NAMES[int(idx)], float(conf), probabilities

    def process_frame(
        self,
        session_id: str,
        frame_base64: str,
        audio_base64: Optional[str] = None,
    ) -> Dict[str, Any]:
        # Serialize frames so MediaPipe / audio never run stacked on CPU.
        with self._frame_lock:
            return self._process_frame_unlocked(session_id, frame_base64, audio_base64)

    def _process_frame_unlocked(
        self,
        session_id: str,
        frame_base64: str,
        audio_base64: Optional[str] = None,
    ) -> Dict[str, Any]:
        errors: list[str] = []

        try:
            frame = decode_frame(frame_base64)
        except Exception as exc:
            return self._error_response(session_id, f"Invalid frame: {exc}")

        # Gaze / blendshapes first (fast). DeepFace is optional — it often stalls live CPU.
        try:
            mediapipe_out = analyze_gaze(frame, self.registry)
        except Exception as exc:
            logger.warning("Gaze failed: %s", exc)
            from perception import FaceMeshCompatResult

            mediapipe_out = FaceMeshCompatResult(multi_face_landmarks=None, blendshapes={})
            errors.append("Face tracker unavailable.")

        face_detected = bool(getattr(mediapipe_out, "multi_face_landmarks", None))
        if not face_detected:
            errors.append("No face detected — hold still and face the camera.")

        if LIVE_SKIP_DEEPFACE:
            deepface_out = {
                "dominant_emotion": "neutral",
                "emotion": {
                    "angry": 0.0, "disgust": 0.0, "fear": 0.0,
                    "happy": 0.0, "sad": 0.0, "surprise": 0.0, "neutral": 100.0,
                },
            }
        else:
            deepface_out = analyze_face(frame)

        waveform = decode_audio_wav(audio_base64)
        if np.max(np.abs(waveform)) >= 1e-3:
            if session_id not in self._audio_buffer:
                self._audio_buffer[session_id] = waveform
            else:
                self._audio_buffer[session_id] = np.concatenate(
                    [self._audio_buffer[session_id], waveform]
                )[-DEFAULT_AUDIO_SR * 8 :]

        buffered = self._audio_buffer.get(session_id, np.zeros(0, dtype=np.float32))
        if buffered.size >= int(DEFAULT_AUDIO_SR * 0.2):
            clip = buffered[-DEFAULT_AUDIO_SR * 3 :]
            if LIVE_FAST_MODE:
                # Energy only — never load Whisper / wav2vec on the live path.
                audio_out = analyze_audio_energy(clip)
                roberta_out = neutral_sentiment()
            else:
                audio_out = analyze_audio(clip, self.registry)
                roberta_out = (
                    analyze_sentiment(buffered, self.registry)
                    if buffered.size >= DEFAULT_AUDIO_SR
                    else neutral_sentiment()
                )
        else:
            audio_out = neutral_audio()
            roberta_out = neutral_sentiment()

        features = feature_builder(deepface_out, mediapipe_out, audio_out, roberta_out)
        raw_state, confidence, probabilities = self.predict_vector(features)

        if not face_detected:
            confidence = min(confidence, 0.25)
            uniform = 1.0 / len(STATE_NAMES)
            probabilities = {s: uniform for s in STATE_NAMES}
            probabilities[raw_state] = max(uniform, confidence)

        smoothing: SmoothingResult = self.smoothers.get(session_id).update(
            raw_state,
            confidence,
            probabilities=probabilities,
        )

        tracker = self.recommendations.get(session_id)
        new_tip = tracker.update(smoothing.smoothed_state, smoothing.smoothed_confidence)
        recommendation = new_tip or tracker.active_tip

        feature_dict = features_to_dict(features)
        self.analytics.record(
            session_id=session_id,
            features=feature_dict,
            raw_state=raw_state,
            smoothed_state=smoothing.smoothed_state,
            confidence=smoothing.smoothed_confidence,
            insight=smoothing.insight or recommendation,
        )

        return {
            "session_id": session_id,
            "features": feature_dict,
            "probabilities": probabilities,
            "raw_state": raw_state,
            "raw_confidence": confidence,
            "smoothed_state": smoothing.smoothed_state,
            "smoothed_confidence": smoothing.smoothed_confidence,
            "state_color": STATE_COLORS.get(smoothing.smoothed_state, "#64748b"),
            "cooldown_active": smoothing.cooldown_active,
            "window_size": smoothing.window_size,
            "insight": smoothing.insight,
            "recommendation": recommendation,
            "errors": errors,
            "face_detected": face_detected,
        }

    def _error_response(self, session_id: str, message: str) -> Dict[str, Any]:
        return {
            "session_id": session_id,
            "features": {name: 0.0 for name in FEATURE_NAMES},
            "probabilities": {s: 0.25 for s in STATE_NAMES},
            "raw_state": "Engaged",
            "raw_confidence": 0.0,
            "smoothed_state": self.smoothers.get(session_id).current_state or "Engaged",
            "smoothed_confidence": 0.0,
            "state_color": STATE_COLORS.get("Engaged", "#22c55e"),
            "cooldown_active": False,
            "window_size": 0,
            "insight": None,
            "recommendation": None,
            "errors": [message],
            "face_detected": False,
        }

    def close(self) -> None:
        self.registry.close()
