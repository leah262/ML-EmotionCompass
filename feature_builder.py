"""
Phase 1 - Feature Builder (Data Contract core)
==============================================

The Feature Builder is the bridge between the four edge models and the PyTorch
classifier of Phase 2. It consumes the *raw* outputs of:

    * DeepFace.analyze()                       (facial emotion)
    * MediaPipe Face Mesh                      (gaze / eye-contact)
    * HuggingFace audio-emotion pipeline       (vocal stress)
    * cardiffnlp/twitter-roberta sentiment     (text negativity)

and produces a single fixed-size feature vector of shape ``(6,)`` (np.float32):

    index  feature           range   meaning
    -----  ----------------  ------  --------------------------------------
      0    happy             0..1    DeepFace happy   / 100
      1    sad               0..1    DeepFace sad     / 100
      2    eye_contact       0..1    1.0 = looking at camera, 0.0 = away
      3    audio_stress      0..1    vocal stress / anxiety probability
      4    neg_sentiment     0..1    RoBERTa LABEL_0 (negative) probability
      5    context_trigger   {0,1}   high stress + low eye-contact heuristic

The output ordering is the fixed "data contract": the Phase 2 model is trained
against exactly this layout, so it must never change silently.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Union

import numpy as np


# ---------------------------------------------------------------------------
# Configuration constants (kept in one place so the contract is explicit).
# ---------------------------------------------------------------------------
FEATURE_NAMES: tuple[str, ...] = (
    "happy", "sad", "eye_contact", "audio_stress", "neg_sentiment", "context_trigger",
)
FEATURE_DIM: int = len(FEATURE_NAMES)  # -> 6

# Labels that count as "stress" in the audio classifier output.
_STRESS_LABELS = {"stress", "anxious", "anxiety", "stressed"}

# MediaPipe landmark indices used to derive eye-contact (must match the mock).
LEFT_PUPIL_IDX = 468
RIGHT_PUPIL_IDX = 473

# Max horizontal pupil deviation (normalized) that still counts as some
# eye-contact. Beyond this, eye_contact saturates to 0.0.
_MAX_GAZE_DEVIATION = 0.06

# Context-Trigger heuristic thresholds.
_TRIGGER_STRESS_MIN = 0.50
_TRIGGER_EYE_CONTACT_MAX = 0.40


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------
def _clamp01(value: float) -> float:
    """Clamp a float into the inclusive [0.0, 1.0] range."""
    return float(min(1.0, max(0.0, value)))


# ---------------------------------------------------------------------------
# Per-modality extractors
# ---------------------------------------------------------------------------
def _extract_face_emotions(deepface_output: Union[Dict[str, Any], List[Dict[str, Any]]]) -> tuple[float, float]:
    """
    Pull normalized (0..1) 'happy' and 'sad' from a DeepFace result.

    Accepts either a single face dict or the list form that real DeepFace
    (>= 0.0.79) returns; in the list case the first detected face is used.
    """
    face = deepface_output[0] if isinstance(deepface_output, list) else deepface_output
    emotions = face.get("emotion", {})
    happy = _clamp01(float(emotions.get("happy", 0.0)) / 100.0)
    sad = _clamp01(float(emotions.get("sad", 0.0)) / 100.0)
    return happy, sad


def _extract_eye_contact(mediapipe_output: Any) -> float:
    """
    Derive an eye-contact score (0..1) from a MediaPipe Face Mesh result.

    Strategy: average the two pupils' X positions and measure deviation from
    the face center (0.5). Small deviation -> strong eye-contact; large
    deviation -> looking away. The score is ``1 - deviation / MAX``.
    """
    face = mediapipe_output.multi_face_landmarks[0].landmark
    mean_pupil_x = (face[LEFT_PUPIL_IDX].x + face[RIGHT_PUPIL_IDX].x) / 2.0
    deviation = abs(mean_pupil_x - 0.5)
    return _clamp01(1.0 - deviation / _MAX_GAZE_DEVIATION)


def _extract_audio_stress(audio_output: Sequence[Dict[str, Any]]) -> float:
    """
    Loop the HuggingFace audio-classification list and return the stress score.

    Sums every label that belongs to ``_STRESS_LABELS`` (so models that split
    'stress' and 'anxious' are handled), clamped to [0, 1].
    """
    stress = 0.0
    for entry in audio_output:
        label = str(entry.get("label", "")).strip().lower()
        if label in _STRESS_LABELS:
            stress += float(entry.get("score", 0.0))
    return _clamp01(stress)


def _extract_negative_sentiment(roberta_output: Sequence[Sequence[Dict[str, Any]]]) -> float:
    """
    Loop the nested RoBERTa output and return the 'LABEL_0' (negative) score.

    The pipeline (return_all_scores=True) yields ``[[{...}, {...}, {...}]]``;
    we read the first input's score list.
    """
    if not roberta_output:
        return 0.0
    score_list = roberta_output[0]
    for entry in score_list:
        if str(entry.get("label", "")).upper() == "LABEL_0":
            return _clamp01(float(entry.get("score", 0.0)))
    return 0.0


def _context_trigger(audio_stress: float, eye_contact: float) -> float:
    """
    Hand-crafted 'Context Trigger' helper feature.

    Fires (1.0) when vocal stress is high AND eye-contact is low - a strong
    social signal of discomfort that no single modality captures alone.
    """
    fired = audio_stress >= _TRIGGER_STRESS_MIN and eye_contact <= _TRIGGER_EYE_CONTACT_MAX
    return 1.0 if fired else 0.0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def feature_builder(
    deepface_output: Union[Dict[str, Any], List[Dict[str, Any]]],
    mediapipe_output: Any,
    audio_output: Sequence[Dict[str, Any]],
    roberta_output: Sequence[Sequence[Dict[str, Any]]],
) -> np.ndarray:
    """
    Fuse the four raw model outputs into one fixed ``(6,)`` float32 vector.

    Parameters
    ----------
    deepface_output : dict | list[dict]
        Output of ``DeepFace.analyze(...)``.
    mediapipe_output : object
        Output of ``FaceMesh.process(...)`` (exposes ``.multi_face_landmarks``).
    audio_output : list[dict]
        Output of a HuggingFace audio-classification pipeline.
    roberta_output : list[list[dict]]
        Output of the RoBERTa sentiment pipeline (``return_all_scores=True``).

    Returns
    -------
    np.ndarray
        Shape ``(6,)``, dtype ``np.float32``, ordered per ``FEATURE_NAMES``.
    """
    happy, sad = _extract_face_emotions(deepface_output)
    eye_contact = _extract_eye_contact(mediapipe_output)
    audio_stress = _extract_audio_stress(audio_output)
    neg_sentiment = _extract_negative_sentiment(roberta_output)
    context_trigger = _context_trigger(audio_stress, eye_contact)

    features = np.array(
        [happy, sad, eye_contact, audio_stress, neg_sentiment, context_trigger],
        dtype=np.float32,
    )
    # Defensive guarantee on the data contract.
    assert features.shape == (FEATURE_DIM,), f"expected ({FEATURE_DIM},), got {features.shape}"
    return features


# ---------------------------------------------------------------------------
# Example: raw mock outputs -> feature vector -> batched PyTorch tensor
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import torch

    from mock_models import (
        get_mock_deepface_output,
        get_mock_mediapipe_output,
        get_mock_huggingface_audio_emotion,
        get_mock_roberta_sentiment,
    )

    scenario = "uncomfortable"

    # 1) Pull raw outputs from the four mock edge models.
    deepface_out = get_mock_deepface_output(scenario)
    mediapipe_out = get_mock_mediapipe_output(scenario)
    audio_out = get_mock_huggingface_audio_emotion(scenario)
    roberta_out = get_mock_roberta_sentiment(scenario)

    # 2) Build the fixed feature vector.
    features = feature_builder(deepface_out, mediapipe_out, audio_out, roberta_out)

    print(f"scenario           : {scenario}")
    print(f"feature names      : {FEATURE_NAMES}")
    print(f"feature vector     : {features}")
    print(f"shape / dtype      : {features.shape} / {features.dtype}")

    # 3) Convert to a PyTorch tensor and add a batch dimension -> (1, 6).
    tensor = torch.from_numpy(features)          # shape (6,), shares dtype float32
    batched = tensor.unsqueeze(0)                # shape (1, 6) -> ready for nn.Module
    print(f"\ntensor shape       : {tensor.shape}")
    print(f"batched shape      : {batched.shape}  (ready to feed the network)")
    print(f"batched tensor     : {batched}")
