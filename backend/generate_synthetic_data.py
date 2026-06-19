"""Generate synthetic training CSV when DAiSEE videos are unavailable."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from config import FEATURE_NAMES, PROCESSED_CSV, STATE_NAMES

PROFILES = {
    "Engaged":       [0.75, 0.08, 0.88, 0.18, 0.12, 0.0],
    "Interested":    [0.62, 0.10, 0.82, 0.26, 0.20, 0.0],
    "Bored":         [0.15, 0.38, 0.28, 0.20, 0.50, 0.0],
    "Uncomfortable": [0.10, 0.55, 0.25, 0.62, 0.66, 1.0],
}


def generate(output: Path = PROCESSED_CSV, samples_per_class: int = 200) -> Path:
    rng = np.random.default_rng(42)
    rows = []
    for state in STATE_NAMES:
        profile = PROFILES[state]
        for i in range(samples_per_class):
            vec = np.clip(rng.normal(profile, 0.07), 0.0, 1.0)
            vec[5] = 1.0 if vec[5] >= 0.5 else 0.0
            row = {name: float(vec[j]) for j, name in enumerate(FEATURE_NAMES)}
            row.update({
                "clip_id": f"synthetic_{state}_{i}",
                "video_path": "",
                "social_state": state,
                "boredom": 0, "engagement": 0, "confusion": 0, "frustration": 0,
                "frames_sampled": 0,
                "status": "ok",
            })
            rows.append(row)

    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Wrote {len(rows)} synthetic rows to {output}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=PROCESSED_CSV)
    args = parser.parse_args()
    generate(args.output)
