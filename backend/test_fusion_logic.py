"""Boundary and malformed-input tests for multimodal feature fusion."""

from types import SimpleNamespace
import unittest

import numpy as np

from config import FEATURE_DIM, FEATURE_NAMES
from feature_builder import _clamp01, feature_builder, features_to_dict
from perception import analyze_audio_energy


def _face_result(x: float = 0.5, **blendshapes: float) -> SimpleNamespace:
    landmarks = [SimpleNamespace(x=0.5) for _ in range(474)]
    landmarks[468].x = x
    landmarks[473].x = x
    return SimpleNamespace(
        multi_face_landmarks=[SimpleNamespace(landmark=landmarks)],
        blendshapes=blendshapes,
    )


class FusionLogicTests(unittest.TestCase):
    """Verify fusion normalization and calibrated trigger boundaries."""

    def test_non_finite_values_cannot_escape_normalized_range(self) -> None:
        self.assertEqual(_clamp01(float("nan")), 0.0)
        self.assertEqual(_clamp01(float("inf")), 0.0)

    def test_feature_vector_has_stable_shape_and_range(self) -> None:
        features = feature_builder(
            _face_result(
                mouthSmileLeft=0.8,
                mouthSmileRight=0.6,
                eyeWideLeft=0.2,
                eyeWideRight=0.2,
            ),
            [
                {"label": "vocal_activity", "score": 0.4},
                {"label": "vocal_intensity", "score": 0.2},
            ],
        )
        self.assertEqual(features.shape, (FEATURE_DIM,))
        self.assertTrue(np.isfinite(features).all())
        self.assertTrue(((features >= 0.0) & (features <= 1.0)).all())
        mapped = features_to_dict(features)
        self.assertEqual(tuple(mapped), FEATURE_NAMES)
        self.assertAlmostEqual(mapped["smile"], 0.7)

    def test_smile_and_surprise_muscles_are_independent(self) -> None:
        smile = feature_builder(
            _face_result(mouthSmileLeft=1.0, mouthSmileRight=1.0),
            [],
        )
        surprise = feature_builder(
            _face_result(
                eyeWideLeft=1.0,
                eyeWideRight=1.0,
                browInnerUp=1.0,
                jawOpen=1.0,
            ),
            [],
        )
        smile_map = features_to_dict(smile)
        surprise_map = features_to_dict(surprise)
        self.assertGreater(smile_map["smile"], smile_map["eye_widen"])
        self.assertGreater(surprise_map["eye_widen"], surprise_map["smile"])
        self.assertEqual(surprise_map["brow_raise"], 1.0)
        self.assertEqual(surprise_map["jaw_open"], 1.0)

    def test_pcm_prosody_features_are_bounded_and_detect_pitch(self) -> None:
        sample_rate = 16_000
        time = np.arange(sample_rate, dtype=np.float32) / sample_rate
        waveform = 0.2 * np.sin(2 * np.pi * 200.0 * time)
        scores = {
            str(entry["label"]): float(entry["score"])
            for entry in analyze_audio_energy(waveform)
        }
        self.assertTrue(all(0.0 <= score <= 1.0 for score in scores.values()))
        expected_pitch = (200.0 - 70.0) / 330.0
        self.assertAlmostEqual(scores["vocal_pitch"], expected_pitch, delta=0.04)


if __name__ == "__main__":
    unittest.main()
