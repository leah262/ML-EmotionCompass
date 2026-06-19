"""Shared configuration for the multimodal social understanding system."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_PATH = BASE_DIR / "social_model.pth"
PROCESSED_CSV = DATA_DIR / "processed_social_dataset.csv"

FEATURE_NAMES = (
    "happy",
    "sad",
    "eye_contact",
    "audio_stress",
    "neg_sentiment",
    "context_trigger",
)
FEATURE_DIM = len(FEATURE_NAMES)

STATE_NAMES = ("Bored", "Engaged", "Uncomfortable", "Interested")
NUM_CLASSES = len(STATE_NAMES)

STATE_COLORS = {
    "Engaged": "#22c55e",
    "Interested": "#3b82f6",
    "Bored": "#6b7280",
    "Uncomfortable": "#f97316",
}

# Sliding window + cooldown (Page 10 architecture)
SLIDING_WINDOW_SIZE = 12
COOLDOWN_SECONDS = 4.0
MIN_STATE_CONFIDENCE = 0.45

# Batch extraction defaults
DEFAULT_SAMPLE_INTERVAL_SEC = 1.5
DEFAULT_AUDIO_CHUNK_SEC = 5.0
DEFAULT_AUDIO_SR = 16_000
DEFAULT_WHISPER_MODEL = "base"
DEFAULT_AUDIO_MODEL = "harshit345/xlsr-wav2vec2-speech-emotion-recognition"
DEFAULT_SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment"
