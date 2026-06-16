"""
End-to-end pipeline integration test
=====================================

Wires together every component built so far and verifies the full flow:

    mock edge models (Phase 1)
        -> feature_builder()         (Phase 1 data contract, (6,) vector)
            -> SocialUnderstandingModel  (Phase 2 trained weights)
                -> predicted social state + confidence

Run with:  python test_pipeline.py   (or: py test_pipeline.py)
"""

from __future__ import annotations

from typing import Dict, Set

import numpy as np
import torch

from mock_models import (
    get_mock_deepface_output,
    get_mock_mediapipe_output,
    get_mock_huggingface_audio_emotion,
    get_mock_roberta_sentiment,
)
from feature_builder import feature_builder, FEATURE_NAMES
from train import SocialUnderstandingModel, STATE_NAMES, MODEL_PATH, DEVICE


# Scenarios to exercise the system with.
SCENARIOS = ["engaged", "bored", "uncomfortable", "excited"]

# Which predicted states "logically align" with each input scenario. A scenario
# is considered a SUCCESS if the model lands on any state in its accepted set
# (related social states form a family, e.g. excited ~ engaged ~ interested).
_ACCEPTED_PREDICTIONS: Dict[str, Set[str]] = {
    "engaged":       {"Engaged", "Interested", "Excited"},
    "bored":         {"Bored"},
    "uncomfortable": {"Uncomfortable", "Anxious", "Defensive"},
    "excited":       {"Excited", "Engaged", "Interested"},
}


def load_trained_model(path: str = MODEL_PATH) -> SocialUnderstandingModel:
    """Instantiate the 6->7 model and load saved weights in eval mode."""
    model = SocialUnderstandingModel(input_dim=6, num_classes=7)
    state_dict = torch.load(path, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model


@torch.no_grad()
def infer(model: SocialUnderstandingModel, features: np.ndarray) -> tuple[str, float]:
    """Forward-pass a single (6,) vector and return (state_name, confidence%)."""
    x = torch.from_numpy(features.astype(np.float32)).unsqueeze(0).to(DEVICE)  # (1, 6)
    probs = torch.softmax(model(x), dim=1).squeeze(0)                          # (7,)
    conf, idx = torch.max(probs, dim=0)
    return STATE_NAMES[int(idx)], float(conf) * 100.0


def run_scenario(model: SocialUnderstandingModel, scenario: str) -> bool:
    """Run the full pipeline for one scenario and print a formatted summary."""
    # a) Raw outputs from the four mock edge models.
    deepface_out = get_mock_deepface_output(scenario)
    mediapipe_out = get_mock_mediapipe_output(scenario)
    audio_out = get_mock_huggingface_audio_emotion(scenario)
    roberta_out = get_mock_roberta_sentiment(scenario)

    # b) Consolidate into the (6,) feature vector.
    features = feature_builder(deepface_out, mediapipe_out, audio_out, roberta_out)

    # c) Show the feature vector for manual verification.
    feature_str = ", ".join(f"{n}={v:.3f}" for n, v in zip(FEATURE_NAMES, features))

    # d) Model prediction.
    prediction, confidence = infer(model, features)

    # e) Alignment check + formatted summary.
    accepted = _ACCEPTED_PREDICTIONS.get(scenario, set())
    status = "[SUCCESS]" if prediction in accepted else "[FAILED]"

    print("-" * 68)
    print(f"  Scenario (input)   : {scenario}")
    print(f"  Feature vector     : [{feature_str}]")
    print(f"  Model prediction   : {prediction}")
    print(f"  Confidence         : {confidence:.2f}%")
    print(f"  Aligns with input  : {sorted(accepted)}")
    print(f"  Result             : {status}")
    return prediction in accepted


def main() -> None:
    print("=" * 68)
    print("  FULL PIPELINE INTEGRATION TEST")
    print("  mock models -> feature_builder -> SocialUnderstandingModel")
    print("=" * 68)

    model = load_trained_model()
    print(f"Loaded model from '{MODEL_PATH}' on {DEVICE} (eval mode)\n")

    passed = 0
    for scenario in SCENARIOS:
        if run_scenario(model, scenario):
            passed += 1

    print("=" * 68)
    print(f"  SUMMARY: {passed}/{len(SCENARIOS)} scenarios passed")
    print("=" * 68)


if __name__ == "__main__":
    main()
