"""Generate synthetic training CSV when DAiSEE videos are unavailable."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from config import FEATURE_NAMES, PROCESSED_CSV, STATE_NAMES
from feature_builder import _context_trigger

# Means: happy, sad, eye_contact, audio_stress, neg_sentiment
# Include face-only Uncomfortable variants (live webcam often lacks clean audio).
PROFILES = {
    "Bored":         (0.10, 0.22, 0.18, 0.12, 0.28),
    "Engaged":       (0.32, 0.08, 0.88, 0.12, 0.10),
    "Uncomfortable": (0.06, 0.48, 0.22, 0.70, 0.62),
    "Interested":    (0.62, 0.06, 0.90, 0.20, 0.08),
}

ENGAGED_NEUTRAL_MEANS = (0.12, 0.10, 0.86, 0.10, 0.08)
# Tension face + averted gaze without needing loud audio
UNCOMFORTABLE_FACE = (0.05, 0.42, 0.28, 0.55, 0.48)
UNCOMFORTABLE_MILD = (0.08, 0.35, 0.38, 0.48, 0.42)

NOISE_STD = 0.07


def _sample_from_means(means: tuple[float, ...], rng: np.random.Generator) -> np.ndarray:
    sampled = np.clip(rng.normal(means, NOISE_STD), 0.0, 1.0).astype(np.float32)
    happy, sad, eye_contact, audio_stress, neg_sentiment = (float(v) for v in sampled)
    context_trigger = _context_trigger(audio_stress, eye_contact)
    return np.array(
        [happy, sad, eye_contact, audio_stress, neg_sentiment, context_trigger],
        dtype=np.float32,
    )


def _sample_vector(state: str, rng: np.random.Generator) -> np.ndarray:
    if state == "Engaged" and rng.random() < 0.45:
        return _sample_from_means(ENGAGED_NEUTRAL_MEANS, rng)
    if state == "Uncomfortable":
        pick = rng.random()
        if pick < 0.40:
            return _sample_from_means(UNCOMFORTABLE_FACE, rng)
        if pick < 0.70:
            return _sample_from_means(UNCOMFORTABLE_MILD, rng)
    return _sample_from_means(PROFILES[state], rng)


def generate(output: Path = PROCESSED_CSV, samples_per_class: int = 500) -> Path:
    rng = np.random.default_rng(42)
    rows = []
    for state in STATE_NAMES:
        for i in range(samples_per_class):
            vec = _sample_vector(state, rng)
            row = {name: float(vec[j]) for j, name in enumerate(FEATURE_NAMES)}
            row.update(
                {
                    "clip_id": f"synthetic_{state}_{i}",
                    "video_path": "",
                    "social_state": state,
                    "boredom": 0,
                    "engagement": 0,
                    "confusion": 0,
                    "frustration": 0,
                    "frames_sampled": 0,
                    "status": "ok",
                }
            )
            rows.append(row)

    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Wrote {len(rows)} synthetic rows to {output}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=PROCESSED_CSV)
    parser.add_argument("--per-class", type=int, default=500)
    args = parser.parse_args()
    generate(args.output, samples_per_class=args.per_class)
