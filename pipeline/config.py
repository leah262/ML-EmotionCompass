"""Pipeline constants and output schema."""

from feature_builder import FEATURE_NAMES

DEFAULT_SAMPLE_INTERVAL_SEC = 1.5
DEFAULT_AUDIO_CHUNK_SEC = 5.0
DEFAULT_AUDIO_SR = 16_000
DEFAULT_WHISPER_MODEL = "base"
DEFAULT_AUDIO_MODEL = "harshit345/xlsr-wav2vec2-speech-emotion-recognition"
DEFAULT_SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment"

AUDIO_STRESS_ALIASES = {
    "stress", "stressed", "anxious", "anxiety",
    "angry", "anger", "fear", "fearful", "disgust",
}

OUTPUT_COLUMNS = [
    "clip_id",
    "video_path",
    *FEATURE_NAMES,
    "social_state",
    "boredom",
    "engagement",
    "confusion",
    "frustration",
    "frames_sampled",
    "status",
]
