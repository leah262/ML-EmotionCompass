"""Fuse raw multimodal model outputs into a fixed (6,) feature vector."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Union

import numpy as np

from config import FEATURE_DIM, FEATURE_NAMES

_STRESS_LABELS = {"stress", "anxious", "anxiety", "stressed"}
LEFT_PUPIL_IDX = 468
RIGHT_PUPIL_IDX = 473
_MAX_GAZE_DEVIATION = 0.06
_TRIGGER_STRESS_MIN = 0.50
_TRIGGER_EYE_CONTACT_MAX = 0.40


def _clamp01(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def _extract_face_emotions(deepface_output: Union[Dict[str, Any], List[Dict[str, Any]]]) -> tuple[float, float]:
    face = deepface_output[0] if isinstance(deepface_output, list) else deepface_output
    emotions = face.get("emotion", {})
    happy = _clamp01(float(emotions.get("happy", 0.0)) / 100.0)
    sad = _clamp01(float(emotions.get("sad", 0.0)) / 100.0)
    return happy, sad


def _extract_eye_contact(mediapipe_output: Any) -> float:
    if not getattr(mediapipe_output, "multi_face_landmarks", None):
        return 0.0
    face = mediapipe_output.multi_face_landmarks[0].landmark
    mean_pupil_x = (face[LEFT_PUPIL_IDX].x + face[RIGHT_PUPIL_IDX].x) / 2.0
    deviation = abs(mean_pupil_x - 0.5)
    return _clamp01(1.0 - deviation / _MAX_GAZE_DEVIATION)


def _extract_audio_stress(audio_output: Sequence[Dict[str, Any]]) -> float:
    stress = 0.0
    for entry in audio_output:
        label = str(entry.get("label", "")).strip().lower()
        if label in _STRESS_LABELS:
            stress += float(entry.get("score", 0.0))
    return _clamp01(stress)


def _extract_negative_sentiment(roberta_output: Sequence[Sequence[Dict[str, Any]]]) -> float:
    if not roberta_output:
        return 0.0
    for entry in roberta_output[0]:
        if str(entry.get("label", "")).upper() == "LABEL_0":
            return _clamp01(float(entry.get("score", 0.0)))
    return 0.0


def _context_trigger(audio_stress: float, eye_contact: float) -> float:
    fired = audio_stress >= _TRIGGER_STRESS_MIN and eye_contact <= _TRIGGER_EYE_CONTACT_MAX
    return 1.0 if fired else 0.0


def feature_builder(
    deepface_output: Union[Dict[str, Any], List[Dict[str, Any]]],
    mediapipe_output: Any,
    audio_output: Sequence[Dict[str, Any]],
    roberta_output: Sequence[Sequence[Dict[str, Any]]],
) -> np.ndarray:
    happy, sad = _extract_face_emotions(deepface_output)
    eye_contact = _extract_eye_contact(mediapipe_output)
    audio_stress = _extract_audio_stress(audio_output)
    neg_sentiment = _extract_negative_sentiment(roberta_output)
    context_trigger = _context_trigger(audio_stress, eye_contact)

    features = np.array(
        [happy, sad, eye_contact, audio_stress, neg_sentiment, context_trigger],
        dtype=np.float32,
    )
    assert features.shape == (FEATURE_DIM,)
    return features


def features_to_dict(features: np.ndarray) -> Dict[str, float]:
    return {name: float(features[i]) for i, name in enumerate(FEATURE_NAMES)}
