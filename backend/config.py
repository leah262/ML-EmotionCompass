"""Validated configuration shared by extraction, training, and inference."""

import os
from pathlib import Path
from typing import Callable, TypeVar
from urllib.parse import urlsplit

T = TypeVar("T")


def _env(name: str, default: T, parser: Callable[[str], T]) -> T:
    """Read and validate an environment variable with a typed parser."""
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return parser(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid value for {name}: {raw!r}") from exc


def _bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError("expected a boolean")


def _csv(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_PATH = BASE_DIR / "affect_model.pth"
MODEL_DIGEST_PATH = MODEL_PATH.with_suffix(".pth.sha256")
PROCESSED_CSV = DATA_DIR / "processed_ravdess_dataset.csv"

FEATURE_NAMES = (
    "smile",
    "eye_widen",
    "brow_raise",
    "jaw_open",
    "negative_affect",
    "facial_tension",
    "eye_contact",
    "vocal_activity",
    "vocal_intensity",
    "vocal_pitch",
    "vocal_brightness",
    "vocal_dynamics",
    "vocal_zero_crossing",
)
FEATURE_DIM = len(FEATURE_NAMES)

# Product labels are social-facing names. Supervision still comes from RAVDESS
# emotion proxies (neutral/calm→Bored, happy→Engaged, sad/angry/fear/disgust→
# Uncomfortable, surprised→Interested). Do not treat these as clinical states.
STATE_NAMES = ("Bored", "Engaged", "Uncomfortable", "Interested")
NUM_CLASSES = len(STATE_NAMES)

STATE_COLORS = {
    "Bored": "#6b7280",
    "Engaged": "#22c55e",
    "Uncomfortable": "#f97316",
    "Interested": "#3b82f6",
}
FEATURE_LABELS = {
    "smile": "Smile",
    "eye_widen": "Eye widening",
    "brow_raise": "Brow raise",
    "jaw_open": "Jaw opening",
    "negative_affect": "Negative affect",
    "facial_tension": "Facial tension",
    "eye_contact": "Camera-facing gaze",
    "vocal_activity": "Vocal activity",
    "vocal_intensity": "Vocal intensity",
    "vocal_pitch": "Vocal pitch",
    "vocal_brightness": "Spectral brightness",
    "vocal_dynamics": "Energy dynamics",
    "vocal_zero_crossing": "Zero-crossing rate",
}
STATE_DESCRIPTIONS = {
    "Bored": "Low-arousal / neutral cues (proxy from calm/neutral speech)",
    "Engaged": "Positive expression cues (proxy from happy speech)",
    "Uncomfortable": "Negative affect cues (proxy from sad/angry/fear/disgust)",
    "Interested": "Surprise / attention cues (proxy from surprised speech)",
}

# Live smoothing. Environment overrides are validated at import time so bad
# deployments fail explicitly instead of silently changing inference behavior.
SLIDING_WINDOW_SIZE = _env("SLIDING_WINDOW_SIZE", 5, int)
COOLDOWN_SECONDS = _env("COOLDOWN_SECONDS", 1.2, float)
MIN_STATE_CONFIDENCE = _env("MIN_STATE_CONFIDENCE", 0.35, float)
# API safety and browser connectivity.
API_CORS_ORIGINS = _env(
    "API_CORS_ORIGINS",
    ("http://localhost:5173", "http://127.0.0.1:5173"),
    _csv,
)
API_AUTH_TOKEN = os.getenv("API_AUTH_TOKEN", "").strip()
MAX_REQUEST_BODY_BYTES = _env("MAX_REQUEST_BODY_BYTES", 2_500_000, int)
MAX_FRAME_BASE64_CHARS = _env("MAX_FRAME_BASE64_CHARS", 1_500_000, int)
MAX_AUDIO_BASE64_CHARS = _env("MAX_AUDIO_BASE64_CHARS", 750_000, int)
MAX_IMAGE_BYTES = _env("MAX_IMAGE_BYTES", 1_100_000, int)
MAX_IMAGE_PIXELS = _env("MAX_IMAGE_PIXELS", 1_000_000, int)
MAX_AUDIO_SECONDS = _env("MAX_AUDIO_SECONDS", 3.5, float)
MAX_SESSIONS = _env("MAX_SESSIONS", 256, int)
SESSION_TTL_SECONDS = _env("SESSION_TTL_SECONDS", 900.0, float)
INFERENCE_QUEUE_TIMEOUT_SECONDS = _env("INFERENCE_QUEUE_TIMEOUT_SECONDS", 2.0, float)

# Gaze is a weak contextual signal, not a label-defining feature.
FUSION_MAX_GAZE_DEVIATION = _env("FUSION_MAX_GAZE_DEVIATION", 0.18, float)

# Batch extraction defaults
DEFAULT_SAMPLE_INTERVAL_SEC = 1.5
DEFAULT_AUDIO_SR = 16_000

# Actor-disjoint quality gates. Thresholds are calibrated for the live-aligned
# 3.5s audio window and four observable RAVDESS affect groups.
MIN_CV_MACRO_F1 = 0.50
MIN_CV_FOLD_MACRO_F1 = 0.35
MIN_TEST_MACRO_F1 = 0.53
MIN_TEST_MACRO_RECALL = 0.55
MIN_CLASS_RECALL = 0.35

if SLIDING_WINDOW_SIZE < 1:
    raise ValueError("SLIDING_WINDOW_SIZE must be at least 1")
if COOLDOWN_SECONDS < 0:
    raise ValueError("COOLDOWN_SECONDS cannot be negative")
if not 0.0 <= MIN_STATE_CONFIDENCE <= 1.0:
    raise ValueError("MIN_STATE_CONFIDENCE must be between 0 and 1")
if (
    MAX_REQUEST_BODY_BYTES < 1
    or MAX_FRAME_BASE64_CHARS < 1
    or MAX_AUDIO_BASE64_CHARS < 1
    or MAX_IMAGE_BYTES < 1
):
    raise ValueError("Request size limits must be positive")
if MAX_IMAGE_PIXELS < 1 or MAX_AUDIO_SECONDS <= 0:
    raise ValueError("Decoded media limits must be positive")
if MAX_SESSIONS < 1 or SESSION_TTL_SECONDS <= 0:
    raise ValueError("Session limits must be positive")
if INFERENCE_QUEUE_TIMEOUT_SECONDS <= 0:
    raise ValueError("INFERENCE_QUEUE_TIMEOUT_SECONDS must be positive")
if FUSION_MAX_GAZE_DEVIATION <= 0:
    raise ValueError("FUSION_MAX_GAZE_DEVIATION must be positive")
for origin in API_CORS_ORIGINS:
    parsed = urlsplit(origin)
    if (
        origin in {"*", "null"}
        or parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(f"Invalid API_CORS_ORIGINS entry: {origin!r}")
