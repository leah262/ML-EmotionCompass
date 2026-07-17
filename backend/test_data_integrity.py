"""Regression tests for authentic-data and leakage validation."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from config import FEATURE_NAMES
from train import load_training_frame


class DataIntegrityTests(unittest.TestCase):
    """Verify that training accepts traceable data and rejects unsafe inputs."""

    def _write_dataset(self, root: Path, *, synthetic: bool = False) -> Path:
        rows = []
        states = ("Bored", "Engaged", "Uncomfortable", "Interested")
        for actor in range(1, 8):
            split = "test" if actor >= 6 else "development"
            for state_index, state in enumerate(states):
                media = root / f"clip-{actor}-{state_index}.mp4"
                media.write_bytes(b"source-media")
                clip_id = f"{'synthetic_' if synthetic else ''}clip-{actor}-{state_index}"
                rows.append(
                    {
                        "observation_id": f"{clip_id}:f1",
                        "clip_id": clip_id,
                        "video_path": str(media),
                        "audio_path": "",
                        "actor": actor,
                        "split": split,
                        "affect_state": state,
                        "status": "ok",
                        **{
                            name: (actor + state_index + feature_index) / 30
                            for feature_index, name in enumerate(FEATURE_NAMES)
                        },
                    }
                )
        csv_path = root / "features.csv"
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        return csv_path

    def test_accepts_traceable_group_split_data(self) -> None:
        with TemporaryDirectory() as directory:
            frame = load_training_frame(self._write_dataset(Path(directory)))
            self.assertEqual(len(frame), 28)

    def test_rejects_synthetic_rows(self) -> None:
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Synthetic or generated"):
                load_training_frame(self._write_dataset(Path(directory), synthetic=True))

    def test_rejects_actor_leakage(self) -> None:
        with TemporaryDirectory() as directory:
            csv_path = self._write_dataset(Path(directory))
            frame = pd.read_csv(csv_path)
            frame.loc[frame["split"].eq("test"), "actor"] = 1
            frame.to_csv(csv_path, index=False)
            with self.assertRaisesRegex(ValueError, "leakage"):
                load_training_frame(csv_path)


if __name__ == "__main__":
    unittest.main()
