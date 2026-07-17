"""Validated model loading and bounded live inference orchestration."""

from __future__ import annotations

import hashlib
import hmac
import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

from analytics import AnalyticsStore
from config import (
    DEFAULT_AUDIO_SR,
    FEATURE_NAMES,
    INFERENCE_QUEUE_TIMEOUT_SECONDS,
    MAX_SESSIONS,
    MODEL_PATH,
    SESSION_TTL_SECONDS,
    STATE_COLORS,
    STATE_NAMES,
)
from feature_builder import feature_builder, features_to_dict
from model import AffectClassifier
from perception import (
    ModelRegistry,
    analyze_audio_energy,
    analyze_gaze,
    decode_audio_wav,
    decode_frame,
)
from recommendations import RecommendationTracker
from sliding_window import SessionSmoother

logger = logging.getLogger(__name__)


class InferenceBusyError(RuntimeError):
    """Raised when bounded inference capacity is unavailable."""


class NoFaceError(ValueError):
    """Raised when an observation cannot produce valid facial features."""


@dataclass
class SessionContext:
    smoother: SessionSmoother = field(default_factory=SessionSmoother)
    recommendations: RecommendationTracker = field(default_factory=RecommendationTracker)
    audio: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    # Resting-face baseline so ordinary webcam tension is not always Uncomfortable.
    feature_baseline: Optional[np.ndarray] = None
    baseline_frames: int = 0
    touched_at: float = field(default_factory=time.monotonic)


class SessionStore:
    """TTL/LRU store that bounds all user-controlled session state."""

    def __init__(self, max_sessions: int, ttl_seconds: float) -> None:
        self.max_sessions = max_sessions
        self.ttl_seconds = ttl_seconds
        self._items: OrderedDict[str, SessionContext] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, session_id: str) -> SessionContext:
        now = time.monotonic()
        with self._lock:
            expired = [
                key
                for key, value in self._items.items()
                if now - value.touched_at > self.ttl_seconds
            ]
            for key in expired:
                self._items.pop(key, None)
            context = self._items.pop(session_id, None)
            if context is None:
                while len(self._items) >= self.max_sessions:
                    self._items.popitem(last=False)
                context = SessionContext()
            context.touched_at = now
            self._items[session_id] = context
            return context


class InferenceService:
    """Coordinate one verified model, one perception worker, and bounded sessions."""

    def __init__(self, model_path: Path = MODEL_PATH, device: str = "cpu") -> None:
        self.device = torch.device(
            device if device == "cuda" and torch.cuda.is_available() else "cpu"
        )
        self.registry = ModelRegistry()
        self.model = AffectClassifier().to(self.device)
        self.feature_mean = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
        self.feature_scale = np.ones(len(FEATURE_NAMES), dtype=np.float32)
        self.softmax_temperature = 1.0
        self.class_priors = np.full(len(STATE_NAMES), 1.0 / len(STATE_NAMES), dtype=np.float32)
        self.prior_correction_tau = 0.35
        self.metadata = self._load_weights(model_path)
        self.model.eval()
        self.sessions = SessionStore(MAX_SESSIONS, SESSION_TTL_SECONDS)
        self.analytics = AnalyticsStore()
        self._capacity = threading.BoundedSemaphore(value=1)
        # Required perception assets are part of readiness, not a silent fallback.
        self.registry.face_mesh()

    def _load_weights(self, model_path: Path) -> dict[str, Any]:
        digest_path = model_path.with_suffix(".pth.sha256")
        if not model_path.is_file() or not digest_path.is_file():
            raise FileNotFoundError(
                "Validated model checkpoint and digest are required before startup"
            )
        expected = digest_path.read_text(encoding="ascii").strip().lower()
        actual = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if len(expected) != 64 or not hmac.compare_digest(expected, actual):
            raise ValueError("Checkpoint SHA-256 verification failed")

        checkpoint = torch.load(
            model_path,
            map_location=self.device,
            weights_only=True,
        )
        metadata = checkpoint.get("metadata") or {}
        if metadata.get("schema_version") != 2:
            raise ValueError("Unsupported checkpoint schema")
        if metadata.get("data_kind") != "authentic_ravdess_proxy":
            raise ValueError("Checkpoint provenance is not accepted")
        if tuple(metadata.get("feature_names", ())) != FEATURE_NAMES:
            raise ValueError("Checkpoint feature schema mismatch")
        if tuple(metadata.get("state_names", ())) != STATE_NAMES:
            raise ValueError("Checkpoint class schema mismatch")

        mean = np.asarray(metadata.get("feature_mean"), dtype=np.float32)
        scale = np.asarray(metadata.get("feature_scale"), dtype=np.float32)
        if mean.shape != (len(FEATURE_NAMES),) or scale.shape != mean.shape:
            raise ValueError("Checkpoint normalization schema mismatch")
        if not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Checkpoint normalization values are invalid")
        temperature = float(metadata.get("softmax_temperature", 0.0))
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("Checkpoint calibration temperature is invalid")
        self.feature_mean = mean
        self.feature_scale = scale
        self.softmax_temperature = temperature
        # Persisted priors describe the development set seen by the checkpoint.
        # They support a mild logit correction without requiring runtime data.
        priors = np.asarray(
            metadata.get("class_priors", [0.25, 0.25, 0.25, 0.25]),
            dtype=np.float32,
        )
        if priors.shape != (len(STATE_NAMES),) or not np.isfinite(priors).all() or (priors <= 0).any():
            priors = np.full(len(STATE_NAMES), 1.0 / len(STATE_NAMES), dtype=np.float32)
        self.class_priors = priors / float(priors.sum())
        self.prior_correction_tau = float(metadata.get("prior_correction_tau", 0.35))
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        logger.info("Loaded verified checkpoint %s", model_path)
        return metadata

    @staticmethod
    def _adapt_live_features(
        features: np.ndarray,
        context: SessionContext,
        *,
        baseline_needed: int = 4,
    ) -> np.ndarray:
        """Subtract resting-face tension so a neutral webcam face maps toward Bored."""
        # Never mutate the raw feature vector because it is useful for debugging
        # extraction problems and may be reused by the caller.
        adapted = features.astype(np.float32).copy()
        if context.feature_baseline is None:
            # The first observation initializes the per-person baseline. A
            # baseline is session-local and expires with the SessionContext.
            context.feature_baseline = adapted.copy()
            context.baseline_frames = 1
            return adapted

        if context.baseline_frames < baseline_needed:
            # Build a simple cumulative mean over the first frames. This is more
            # stable than treating one camera frame as the person's resting face.
            context.baseline_frames += 1
            alpha = 1.0 / context.baseline_frames
            context.feature_baseline = (
                (1.0 - alpha) * context.feature_baseline + alpha * adapted
            )
            return adapted

        baseline = context.feature_baseline
        name_to_index = {name: index for index, name in enumerate(FEATURE_NAMES)}
        # Only damp stable "resting" muscle noise; keep smile / eye-widen absolute enough
        # that deliberate expressions still clear the decision boundary.
        for name, strength in (
            ("negative_affect", 1.0),
            ("facial_tension", 1.0),
            ("brow_raise", 0.55),
            ("jaw_open", 0.45),
            ("smile", 0.35),
        ):
            index = name_to_index[name]
            adapted[index] = float(
                np.clip(adapted[index] - strength * baseline[index], 0.0, 1.0)
            )
        return adapted

    @staticmethod
    def _apply_expression_cues(
        probabilities: np.ndarray,
        features: np.ndarray,
    ) -> np.ndarray:
        """Light feature-aware nudge so clear cues are not swallowed by Uncomfortable."""
        name_to_index = {name: index for index, name in enumerate(FEATURE_NAMES)}
        smile = float(features[name_to_index["smile"]])
        eye_widen = float(features[name_to_index["eye_widen"]])
        brow_raise = float(features[name_to_index["brow_raise"]])
        jaw_open = float(features[name_to_index["jaw_open"]])
        negative = float(features[name_to_index["negative_affect"]])
        tension = float(features[name_to_index["facial_tension"]])
        vocal = float(features[name_to_index["vocal_activity"]])

        boost = np.zeros(len(STATE_NAMES), dtype=np.float32)
        # Index order is defined by STATE_NAMES:
        # Bored, Engaged, Uncomfortable, Interested.
        # These small boosts help explicit live cues survive dataset-prior bias;
        # they complement rather than replace the trained MLP probabilities.
        if smile >= 0.22 and smile >= negative + 0.08:
            boost[1] += 0.28 + 0.35 * smile
        if eye_widen >= 0.04 or (brow_raise >= 0.18 and jaw_open >= 0.10):
            boost[3] += 0.22 + 0.8 * eye_widen
        if vocal <= 0.06 and smile <= 0.18 and negative <= 0.07 and tension <= 0.18:
            boost[0] += 0.24
        if negative >= 0.14 or tension >= 0.28:
            boost[2] += 0.12

        mixed = probabilities.astype(np.float32) + boost
        # Renormalization is required because the API contract exposes a proper
        # probability distribution whose values sum to one.
        mixed = np.clip(mixed, 1e-6, None)
        mixed /= float(mixed.sum())
        return mixed

    @torch.inference_mode()
    def predict_vector(
        self,
        features: np.ndarray,
    ) -> tuple[str, float, Dict[str, float]]:
        # Apply exactly the normalization statistics fitted on development
        # actors; using live-batch statistics would create train/serve skew.
        standardized = (features.astype(np.float32) - self.feature_mean) / self.feature_scale
        tensor = torch.from_numpy(standardized).unsqueeze(0).to(self.device)
        logits = self.model(tensor).squeeze(0) / self.softmax_temperature
        # Subtracting log priors reduces majority-class pull from Uncomfortable.
        # Tau is intentionally below one to avoid over-correcting rare classes.
        if self.prior_correction_tau > 0:
            prior = torch.from_numpy(self.class_priors).to(self.device)
            logits = logits - self.prior_correction_tau * torch.log(prior)
        probabilities_tensor = torch.softmax(logits, dim=0)
        probabilities = probabilities_tensor.cpu().numpy().astype(np.float32)
        probabilities = self._apply_expression_cues(probabilities, features)
        index = int(np.argmax(probabilities))
        confidence = float(probabilities[index])
        probability_map = {
            state: float(probabilities[position])
            for position, state in enumerate(STATE_NAMES)
        }
        return STATE_NAMES[index], confidence, probability_map

    def process_frame(
        self,
        session_id: str,
        frame_base64: str,
        audio_base64: Optional[str] = None,
    ) -> Dict[str, Any]:
        # MediaPipe and the MLP are CPU-bound shared resources. A bounded
        # semaphore prevents unlimited request queues under concurrent clients.
        if not self._capacity.acquire(timeout=INFERENCE_QUEUE_TIMEOUT_SECONDS):
            raise InferenceBusyError("Inference capacity is busy")
        try:
            return self._process_frame(session_id, frame_base64, audio_base64)
        finally:
            self._capacity.release()

    def _process_frame(
        self,
        session_id: str,
        frame_base64: str,
        audio_base64: Optional[str],
    ) -> Dict[str, Any]:
        # Decode functions enforce byte, pixel, codec, channel, and duration
        # limits before any expensive perception work starts.
        frame = decode_frame(frame_base64)
        face = analyze_gaze(frame, self.registry)
        if not face.multi_face_landmarks:
            raise NoFaceError("No face detected")

        context = self.sessions.get(session_id)
        waveform = decode_audio_wav(audio_base64)
        if waveform.size:
            # Retain only the serving contract's 3.5-second rolling window.
            context.audio = np.concatenate((context.audio, waveform))[
                -int(DEFAULT_AUDIO_SR * 3.5) :
            ]
        audio_features = analyze_audio_energy(context.audio)
        raw_features = feature_builder(face, audio_features)
        # Adapt only live facial baselines; the MLP still receives the same
        # ordered 13-dimensional contract used during training.
        features = self._adapt_live_features(raw_features, context)
        raw_state, confidence, probabilities = self.predict_vector(features)
        # The smoother consumes the complete distribution, not only argmax, so
        # small probability changes can accumulate without display flicker.
        smoothing = context.smoother.update(
            raw_state,
            confidence,
            probabilities=probabilities,
        )
        tip_confidence = max(
            float(smoothing.smoothed_confidence),
            float(confidence) * 0.9,
        )
        # Recommendations use a slightly more permissive confidence signal than
        # the display meter, but still require a stable repeated state.
        new_tip = context.recommendations.update(
            smoothing.smoothed_state,
            tip_confidence,
        )
        recommendation = new_tip or context.recommendations.active_tip
        feature_dict = features_to_dict(features)
        # Analytics stores only derived values in a bounded session history;
        # raw image and audio bytes are never retained.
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
            "state_color": STATE_COLORS[smoothing.smoothed_state],
            "cooldown_active": smoothing.cooldown_active,
            "window_size": smoothing.window_size,
            "insight": smoothing.insight,
            "recommendation": recommendation,
            "face_detected": True,
        }

    def close(self) -> None:
        self.registry.close()
