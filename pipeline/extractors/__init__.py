"""Vision modality: DeepFace + MediaPipe."""

from pipeline.extractors.vision import VisionExtractor, fallback_mediapipe_result

__all__ = ["VisionExtractor", "fallback_mediapipe_result"]
