"""
Phase 1 - Feature Builder (Mock / Synthetic data layer)
=======================================================

This module simulates the *raw outputs* of four pre-trained models used by a
Multimodal Social Understanding AI system. The goal of Phase 1 is to build and
test the downstream Feature Builder pipeline WITHOUT loading the heavy physical
models. The mock outputs match the exact data structures returned by the real
libraries so that the integration in Phase 2 is a drop-in replacement.

Simulated models
----------------
1. DeepFace.analyze()                      -> get_mock_deepface_output()
2. MediaPipe Face Mesh                     -> get_mock_mediapipe_output()
3. HuggingFace audio emotion (wav2vec2)    -> get_mock_huggingface_audio_emotion()
4. cardiffnlp/twitter-roberta sentiment    -> get_mock_roberta_sentiment()

Design notes
------------
* Outputs are NOT pure random noise. Each supported scenario has a hand-tuned
  "profile" so the four modalities correlate logically (e.g. an "uncomfortable"
  person looks sad/neutral, averts gaze, sounds stressed, and writes negative
  text). A small amount of deterministic jitter is added on top so repeated
  calls look realistic but stay reproducible per-scenario.

Supported scenarios: "bored", "uncomfortable", "engaged", "interested",
and a fallback "neutral".
"""

from __future__ import annotations

import random
from typing import Dict, List, Any


# ---------------------------------------------------------------------------
# Scenario configuration
# ---------------------------------------------------------------------------
# For every scenario we store the "intent" of each modality. The mock builders
# below translate this intent into the concrete structures of each library.

SUPPORTED_SCENARIOS = [
    "bored", "uncomfortable", "engaged", "interested",
    "excited", "anxious", "defensive", "neutral",
]

# DeepFace emotion weights (relative, will be normalized to sum to 100).
_DEEPFACE_PROFILES: Dict[str, Dict[str, float]] = {
    "bored":         {"neutral": 60, "sad": 20, "disgust": 8, "angry": 5, "happy": 3, "surprise": 2, "fear": 2},
    "uncomfortable": {"sad": 35, "fear": 22, "neutral": 20, "disgust": 12, "angry": 7, "surprise": 3, "happy": 1},
    "engaged":       {"happy": 45, "neutral": 30, "surprise": 15, "sad": 4, "angry": 3, "fear": 2, "disgust": 1},
    "interested":    {"surprise": 38, "happy": 30, "neutral": 22, "fear": 5, "sad": 3, "angry": 1, "disgust": 1},
    "excited":       {"happy": 78, "surprise": 13, "neutral": 5, "sad": 1, "angry": 1, "fear": 1, "disgust": 1},
    "anxious":       {"sad": 38, "fear": 32, "neutral": 12, "happy": 8, "angry": 6, "disgust": 2, "surprise": 2},
    "defensive":     {"angry": 35, "disgust": 20, "sad": 18, "neutral": 15, "happy": 8, "fear": 2, "surprise": 2},
    "neutral":       {"neutral": 70, "happy": 10, "sad": 8, "surprise": 5, "angry": 3, "fear": 2, "disgust": 2},
}

# MediaPipe gaze/mouth intent.
#   gaze_offset : how far the pupils are shifted from eye-center (0.0 = looking
#                 straight at camera, ~0.05+ = looking away).
#   mouth_open  : vertical distance between upper and lower lip (normalized).
_MEDIAPIPE_PROFILES: Dict[str, Dict[str, float]] = {
    "bored":         {"gaze_offset": 0.045, "mouth_open": 0.010},
    "uncomfortable": {"gaze_offset": 0.060, "mouth_open": 0.012},
    "engaged":       {"gaze_offset": 0.008, "mouth_open": 0.040},
    "interested":    {"gaze_offset": 0.005, "mouth_open": 0.030},
    "excited":       {"gaze_offset": 0.012, "mouth_open": 0.050},
    "anxious":       {"gaze_offset": 0.037, "mouth_open": 0.018},
    "defensive":     {"gaze_offset": 0.044, "mouth_open": 0.012},
    "neutral":       {"gaze_offset": 0.015, "mouth_open": 0.015},
}

# HuggingFace audio-emotion weights (relative, normalized to sum to 1.0).
_AUDIO_PROFILES: Dict[str, Dict[str, float]] = {
    "bored":         {"calm": 50, "neutral": 35, "stress": 10, "angry": 5},
    "uncomfortable": {"stress": 55, "angry": 20, "neutral": 18, "calm": 7},
    "engaged":       {"calm": 30, "neutral": 45, "stress": 18, "angry": 7},
    "interested":    {"neutral": 40, "calm": 40, "stress": 15, "angry": 5},
    "excited":       {"stress": 48, "neutral": 25, "calm": 22, "angry": 5},
    "anxious":       {"stress": 82, "neutral": 10, "angry": 5, "calm": 3},
    "defensive":     {"stress": 66, "angry": 18, "neutral": 10, "calm": 6},
    "neutral":       {"neutral": 60, "calm": 30, "stress": 7, "angry": 3},
}

# RoBERTa sentiment weights (relative, normalized to sum to 1.0).
# LABEL_0 = Negative, LABEL_1 = Neutral, LABEL_2 = Positive.
_ROBERTA_PROFILES: Dict[str, Dict[str, float]] = {
    "bored":         {"LABEL_0": 45, "LABEL_1": 45, "LABEL_2": 10},
    "uncomfortable": {"LABEL_0": 70, "LABEL_1": 22, "LABEL_2": 8},
    "engaged":       {"LABEL_0": 8,  "LABEL_1": 27, "LABEL_2": 65},
    "interested":    {"LABEL_0": 10, "LABEL_1": 30, "LABEL_2": 60},
    "excited":       {"LABEL_0": 10, "LABEL_1": 15, "LABEL_2": 75},
    "anxious":       {"LABEL_0": 62, "LABEL_1": 28, "LABEL_2": 10},
    "defensive":     {"LABEL_0": 72, "LABEL_1": 20, "LABEL_2": 8},
    "neutral":       {"LABEL_0": 20, "LABEL_1": 60, "LABEL_2": 20},
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _normalize_scenario(scenario: str) -> str:
    """Validate the scenario and fall back to 'neutral' if unknown."""
    if not isinstance(scenario, str):
        return "neutral"
    key = scenario.strip().lower()
    # Allow a couple of friendly aliases.
    aliases = {"stress": "anxious", "stressed": "anxious", "anxiety": "anxious",
               "happy": "excited"}
    key = aliases.get(key, key)
    return key if key in _DEEPFACE_PROFILES else "neutral"


def _rng(scenario: str, salt: str) -> random.Random:
    """Return a reproducible RNG seeded per (scenario, modality)."""
    return random.Random(hash((scenario, salt)) & 0xFFFFFFFF)


def _jitter_and_normalize(weights: Dict[str, float],
                          rng: random.Random,
                          total: float,
                          noise: float = 0.12) -> Dict[str, float]:
    """
    Add multiplicative noise to relative weights then rescale so the values
    sum exactly to ``total`` (100 for DeepFace percentages, 1.0 for softmax
    style score distributions).
    """
    noisy = {k: max(v * (1.0 + rng.uniform(-noise, noise)), 0.0)
             for k, v in weights.items()}
    s = sum(noisy.values()) or 1.0
    return {k: (v / s) * total for k, v in noisy.items()}


# ---------------------------------------------------------------------------
# 1. DeepFace.analyze() mock
# ---------------------------------------------------------------------------
def get_mock_deepface_output(scenario: str = "neutral") -> Dict[str, Any]:
    """
    Simulate a single result from ``DeepFace.analyze(img, actions=['emotion'])``.

    Real DeepFace (>= 0.0.79) returns a *list* of such dicts (one per detected
    face); here we return one face dict, which is the element the caller usually
    iterates over.

    Returns
    -------
    dict with keys:
        "dominant_emotion" : str
        "emotion"          : dict of 7 emotions, floats 0..100 summing to 100
        "region"           : {"x", "y", "w", "h"} ints
    """
    key = _normalize_scenario(scenario)
    rng = _rng(key, "deepface")

    emotion = _jitter_and_normalize(_DEEPFACE_PROFILES[key], rng, total=100.0)
    # Keep the canonical DeepFace key order.
    ordered_keys = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
    emotion = {k: round(emotion[k], 6) for k in ordered_keys}

    dominant_emotion = max(emotion, key=emotion.get)

    # Plausible bounding box for a face inside a ~640x480 frame.
    region = {
        "x": rng.randint(120, 260),
        "y": rng.randint(80, 180),
        "w": rng.randint(150, 220),
        "h": rng.randint(150, 220),
    }

    return {
        "dominant_emotion": dominant_emotion,
        "emotion": emotion,
        "region": region,
    }


# ---------------------------------------------------------------------------
# 2. MediaPipe Face Mesh mock
# ---------------------------------------------------------------------------
# Landmark indices we are mocking (MediaPipe Face Mesh w/ refine_landmarks=True
# exposes iris points 468-477; the 468 base mesh defines the lips):
#   468 -> LEFT iris  / pupil center
#   473 -> RIGHT iris / pupil center
#    13 -> UPPER inner lip
#    14 -> LOWER inner lip
LEFT_PUPIL_IDX = 468
RIGHT_PUPIL_IDX = 473
UPPER_LIP_IDX = 13
LOWER_LIP_IDX = 14
_NUM_LANDMARKS = 478  # 468 base mesh + 10 iris refine points


class MockLandmark:
    """Mimics a single ``mediapipe`` NormalizedLandmark (x, y, z in [0, 1])."""

    __slots__ = ("x", "y", "z")

    def __init__(self, x: float, y: float, z: float):
        self.x = x
        self.y = y
        self.z = z

    def __repr__(self) -> str:
        return f"Landmark(x={self.x:.4f}, y={self.y:.4f}, z={self.z:.4f})"


class MockNormalizedLandmarkList:
    """Mimics ``face_landmarks`` which exposes a ``.landmark`` sequence."""

    __slots__ = ("landmark",)

    def __init__(self, landmarks: List[MockLandmark]):
        self.landmark = landmarks


class MockFaceMeshResults:
    """
    Mimics the object returned by ``FaceMesh.process(image)``.

    Access pattern mirrors the real API::

        results.multi_face_landmarks[0].landmark[INDEX].x
    """

    __slots__ = ("multi_face_landmarks",)

    def __init__(self, face_landmark_list: MockNormalizedLandmarkList):
        self.multi_face_landmarks = [face_landmark_list]


def get_mock_mediapipe_output(scenario: str = "neutral") -> MockFaceMeshResults:
    """
    Simulate ``FaceMesh.process()`` results for one face.

    A full list of ``_NUM_LANDMARKS`` landmarks is generated so the structure
    is faithful, but only the four "interesting" indices (pupils + lips) carry
    scenario-specific signal. The rest are placed on a neutral face template
    with light jitter so calculations over the mesh do not crash.

    Use the helper :func:`extract_mediapipe_features` to turn this raw object
    into gaze / mouth-opening numbers.
    """
    key = _normalize_scenario(scenario)
    rng = _rng(key, "mediapipe")
    profile = _MEDIAPIPE_PROFILES[key]

    # Generic placeholder landmarks (centered face, small noise).
    landmarks = [
        MockLandmark(
            x=round(0.5 + rng.uniform(-0.15, 0.15), 4),
            y=round(0.5 + rng.uniform(-0.20, 0.20), 4),
            z=round(rng.uniform(-0.05, 0.05), 4),
        )
        for _ in range(_NUM_LANDMARKS)
    ]

    # --- Gaze: shift both pupils horizontally by the scenario gaze_offset. ---
    # Eye centers (approx, normalized): left eye ~0.38, right eye ~0.62 on X.
    gaze = profile["gaze_offset"] + rng.uniform(-0.004, 0.004)
    landmarks[LEFT_PUPIL_IDX] = MockLandmark(
        x=round(0.38 + gaze, 4), y=round(0.42 + rng.uniform(-0.003, 0.003), 4),
        z=round(rng.uniform(-0.02, 0.0), 4),
    )
    landmarks[RIGHT_PUPIL_IDX] = MockLandmark(
        x=round(0.62 + gaze, 4), y=round(0.42 + rng.uniform(-0.003, 0.003), 4),
        z=round(rng.uniform(-0.02, 0.0), 4),
    )

    # --- Mouth: place upper/lower lip around y~0.72 separated by mouth_open. ---
    mouth_open = max(profile["mouth_open"] + rng.uniform(-0.002, 0.002), 0.0)
    mouth_center_y = 0.72
    landmarks[UPPER_LIP_IDX] = MockLandmark(
        x=round(0.5 + rng.uniform(-0.002, 0.002), 4),
        y=round(mouth_center_y - mouth_open / 2, 4),
        z=round(rng.uniform(-0.02, 0.0), 4),
    )
    landmarks[LOWER_LIP_IDX] = MockLandmark(
        x=round(0.5 + rng.uniform(-0.002, 0.002), 4),
        y=round(mouth_center_y + mouth_open / 2, 4),
        z=round(rng.uniform(-0.02, 0.0), 4),
    )

    return MockFaceMeshResults(MockNormalizedLandmarkList(landmarks))


def extract_mediapipe_features(results: MockFaceMeshResults) -> Dict[str, float]:
    """
    Convenience extractor: turn the raw mesh into interpretable numbers.

    Returns
    -------
    dict with:
        "gaze_center_x"      : mean pupil X (0.5 ~ centered)
        "gaze_deviation"     : |mean pupil X - 0.5| (higher = looking away)
        "mouth_open_distance": vertical lip gap (normalized)
    """
    face = results.multi_face_landmarks[0].landmark
    left, right = face[LEFT_PUPIL_IDX], face[RIGHT_PUPIL_IDX]
    upper, lower = face[UPPER_LIP_IDX], face[LOWER_LIP_IDX]

    gaze_center_x = (left.x + right.x) / 2.0
    return {
        "gaze_center_x": round(gaze_center_x, 4),
        "gaze_deviation": round(abs(gaze_center_x - 0.5), 4),
        "mouth_open_distance": round(abs(lower.y - upper.y), 4),
    }


# ---------------------------------------------------------------------------
# 3. HuggingFace audio emotion mock (wav2vec2-style classification pipeline)
# ---------------------------------------------------------------------------
def get_mock_huggingface_audio_emotion(scenario: str = "neutral") -> List[Dict[str, Any]]:
    """
    Simulate a HuggingFace ``audio-classification`` pipeline output, e.g.
    ``pipe(audio_array)`` for a wav2vec2 speech-emotion model.

    Returns
    -------
    list of dicts, sorted by descending score (just like the real pipeline)::

        [{"label": "stress", "score": 0.55}, {"label": "angry", "score": 0.20}, ...]

    Scores are floats in [0, 1] summing to ~1.0.
    """
    key = _normalize_scenario(scenario)
    rng = _rng(key, "audio")

    scores = _jitter_and_normalize(_AUDIO_PROFILES[key], rng, total=1.0)
    results = [{"label": label, "score": round(score, 6)}
               for label, score in scores.items()]
    results.sort(key=lambda d: d["score"], reverse=True)
    return results


# ---------------------------------------------------------------------------
# 4. cardiffnlp/twitter-roberta-base-sentiment mock
# ---------------------------------------------------------------------------
def get_mock_roberta_sentiment(scenario: str = "neutral") -> List[List[Dict[str, Any]]]:
    """
    Simulate the ``cardiffnlp/twitter-roberta-base-sentiment`` pipeline called
    with ``return_all_scores=True`` (a.k.a. ``top_k=None``).

    Returns
    -------
    list containing ONE list of dicts (one entry per input text)::

        [[{"label": "LABEL_0", "score": 0.70},   # Negative
          {"label": "LABEL_1", "score": 0.22},   # Neutral
          {"label": "LABEL_2", "score": 0.08}]]  # Positive

    Scores are floats in [0, 1] summing to ~1.0 and ordered LABEL_0..LABEL_2,
    matching the model's id2label ordering.
    """
    key = _normalize_scenario(scenario)
    rng = _rng(key, "roberta")

    scores = _jitter_and_normalize(_ROBERTA_PROFILES[key], rng, total=1.0)
    ordered = ["LABEL_0", "LABEL_1", "LABEL_2"]
    single_input = [{"label": lbl, "score": round(scores[lbl], 6)} for lbl in ordered]
    return [single_input]


# ---------------------------------------------------------------------------
# Example usage / smoke test
# ---------------------------------------------------------------------------
def _demo(scenario: str) -> None:
    """Print correlated outputs of all four mock models for one scenario."""
    print("=" * 70)
    print(f"SCENARIO: {scenario!r}  ->  resolved: {_normalize_scenario(scenario)!r}")
    print("=" * 70)

    # 1) DeepFace (face emotion)
    face = get_mock_deepface_output(scenario)
    print("\n[DeepFace] dominant_emotion:", face["dominant_emotion"])
    print("[DeepFace] emotion:", {k: round(v, 1) for k, v in face["emotion"].items()})
    print("[DeepFace] region:", face["region"])

    # 2) MediaPipe (gaze + mouth)
    mesh = get_mock_mediapipe_output(scenario)
    feats = extract_mediapipe_features(mesh)
    looking_away = "AWAY" if feats["gaze_deviation"] > 0.03 else "AT CAMERA"
    print("\n[MediaPipe] features:", feats, "->", looking_away)

    # 3) HuggingFace audio emotion
    audio = get_mock_huggingface_audio_emotion(scenario)
    print("\n[Audio] top label:", audio[0]["label"])
    print("[Audio] full:", [(d["label"], round(d["score"], 2)) for d in audio])

    # 4) RoBERTa sentiment
    sentiment = get_mock_roberta_sentiment(scenario)[0]
    label_map = {"LABEL_0": "Negative", "LABEL_1": "Neutral", "LABEL_2": "Positive"}
    top = max(sentiment, key=lambda d: d["score"])
    print("\n[RoBERTa] dominant sentiment:", label_map[top["label"]])
    print("[RoBERTa] full:",
          [(label_map[d["label"]], round(d["score"], 2)) for d in sentiment])
    print()


if __name__ == "__main__":
    # Demonstrates that the four modalities tell a consistent story per scenario.
    for sc in ["uncomfortable", "engaged", "bored", "interested"]:
        _demo(sc)
