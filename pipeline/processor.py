"""Fuse all modality extractors into one feature vector per video."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

import numpy as np

from feature_builder import feature_builder
from pipeline.extractors.audio import AudioExtractor
from pipeline.extractors.text import TextExtractor
from pipeline.extractors.vision import VisionExtractor
from pipeline.model_registry import ModelRegistry
from pipeline.utils import normalize_audio_for_stress


@dataclass
class VideoProcessor:
    models: ModelRegistry
    sample_interval_sec: float
    vision: VisionExtractor = field(init=False)
    audio: AudioExtractor = field(init=False)
    text: TextExtractor = field(init=False)

    def __post_init__(self) -> None:
        self.vision = VisionExtractor(self.models, self.sample_interval_sec)
        self.audio = AudioExtractor(self.models)
        self.text = TextExtractor(self.models)

    def process(self, video_path: Path) -> Tuple[np.ndarray, int]:
        deepface_frames, mediapipe_frames, n_frames = self.vision.extract(video_path)
        deepface_agg = self.vision.aggregate_deepface(deepface_frames)
        mediapipe_agg = self.vision.aggregate_mediapipe(mediapipe_frames)

        waveform = self.audio.extract_waveform(video_path)
        audio_out = normalize_audio_for_stress(self.audio.extract(waveform))
        roberta_out = self.text.extract(video_path, waveform)

        features = feature_builder(deepface_agg, mediapipe_agg, audio_out, roberta_out)
        return features, n_frames
