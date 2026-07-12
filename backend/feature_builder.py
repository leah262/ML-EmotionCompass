"""Fuse raw multimodal model outputs into a fixed (6,) feature vector."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Union

import numpy as np

from config import FEATURE_DIM, FEATURE_NAMES

_STRESS_LABELS = {"stress", "anxious", "anxiety", "stressed"}
LEFT_PUPIL_IDX = 468
RIGHT_PUPIL_IDX = 473
LEFT_EYE_OUTER_IDX = 33
RIGHT_EYE_OUTER_IDX = 263
_MAX_GAZE_DEVIATION = 0.18
_TRIGGER_STRESS_MIN = 0.45
_TRIGGER_EYE_CONTACT_MAX = 0.45


def _clamp01(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def _emotion_score(emotions: Dict[str, Any], key: str) -> float:
    """Read one emotion; supports 0..1 or 0..100 inputs."""
    raw = float(emotions.get(key, 0.0) or 0.0)
    if raw < 0.0:
        return 0.0
    if raw <= 1.0:
        return _clamp01(raw)
    return _clamp01(raw / 100.0)


def _blend_avg(blendshapes: Dict[str, float], names: Sequence[str]) -> float:
    vals = [float(blendshapes[n]) for n in names if n in blendshapes]
    if not vals:
        return 0.0
    return _clamp01(sum(vals) / len(vals))


def _face_tension(blendshapes: Dict[str, float]) -> float:
    """Discomfort / tension from face muscles (works without a mic)."""
    if not blendshapes:
        return 0.0
    cues = (
        _blend_avg(blendshapes, ("browDownLeft", "browDownRight")),
        _blend_avg(blendshapes, ("eyeSquintLeft", "eyeSquintRight")),
        _blend_avg(blendshapes, ("mouthPressLeft", "mouthPressRight")),
        _blend_avg(blendshapes, ("noseSneerLeft", "noseSneerRight")),
        _blend_avg(blendshapes, ("mouthFrownLeft", "mouthFrownRight")),
        float(blendshapes.get("jawOpen", 0.0)) * 0.35,
    )
    # Emphasize the strongest tension cues.
    ranked = sorted(cues, reverse=True)
    score = 0.5 * ranked[0] + 0.3 * ranked[1] + 0.2 * ranked[2]
    return _clamp01(score * 1.35)


def _extract_face_emotions(
    deepface_output: Union[Dict[str, Any], List[Dict[str, Any]]],
    mediapipe_output: Any = None,
) -> tuple[float, float]:
    face = deepface_output[0] if isinstance(deepface_output, list) else deepface_output
    emotions = face.get("emotion", {}) if isinstance(face, dict) else {}
    happy_df = _emotion_score(emotions, "happy")
    sad_df = _emotion_score(emotions, "sad")
    fear_df = _emotion_score(emotions, "fear")
    angry_df = _emotion_score(emotions, "angry")

    blendshapes = getattr(mediapipe_output, "blendshapes", None) or {}
    smile_mp = _blend_avg(blendshapes, ("mouthSmileLeft", "mouthSmileRight"))
    frown_mp = _blend_avg(blendshapes, ("mouthFrownLeft", "mouthFrownRight"))
    brow_mp = _blend_avg(blendshapes, ("browDownLeft", "browDownRight"))

    happy = _clamp01(max(happy_df, smile_mp))
    # Include fear/anger as sadness-adjacent negative affect for Uncomfortable.
    sad = _clamp01(max(sad_df, frown_mp, brow_mp * 0.75, fear_df * 0.6, angry_df * 0.45))
    return happy, sad


def _extract_eye_contact(mediapipe_output: Any) -> float:
    if not getattr(mediapipe_output, "multi_face_landmarks", None):
        return 0.0
    face = mediapipe_output.multi_face_landmarks[0].landmark
    n = len(face)

    if n > max(LEFT_PUPIL_IDX, RIGHT_PUPIL_IDX):
        mean_x = (face[LEFT_PUPIL_IDX].x + face[RIGHT_PUPIL_IDX].x) / 2.0
    elif n > max(LEFT_EYE_OUTER_IDX, RIGHT_EYE_OUTER_IDX):
        mean_x = (face[LEFT_EYE_OUTER_IDX].x + face[RIGHT_EYE_OUTER_IDX].x) / 2.0
    elif n > 1:
        mean_x = float(face[1].x)
    else:
        return 0.0

    deviation = abs(mean_x - 0.5)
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
        label = str(entry.get("label", "")).upper()
        # cardiffnlp: LABEL_0=negative; some pipelines use "NEGATIVE"
        if label in {"LABEL_0", "NEGATIVE", "NEG"}:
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
    happy, sad = _extract_face_emotions(deepface_output, mediapipe_output)
    eye_contact = _extract_eye_contact(mediapipe_output)

    blendshapes = getattr(mediapipe_output, "blendshapes", None) or {}
    face_stress = _face_tension(blendshapes)
    # Face tension stands in when mic/models can't fill stress/tone yet.
    audio_stress = _clamp01(max(_extract_audio_stress(audio_output), face_stress * 0.9))
    neg_from_text = _extract_negative_sentiment(roberta_output)
    neg_from_face = _clamp01(0.65 * sad + 0.55 * face_stress)
    neg_sentiment = _clamp01(max(neg_from_text, neg_from_face))
    context_trigger = _context_trigger(audio_stress, eye_contact)

    features = np.array(
        [happy, sad, eye_contact, audio_stress, neg_sentiment, context_trigger],
        dtype=np.float32,
    )
    assert features.shape == (FEATURE_DIM,)
    return features


def features_to_dict(features: np.ndarray) -> Dict[str, float]:
    return {name: float(features[i]) for i, name in enumerate(FEATURE_NAMES)}
