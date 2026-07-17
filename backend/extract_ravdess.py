"""Extract frame-level, live-aligned observations from RAVDESS AV clips."""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import cv2
import numpy as np

from config import DEFAULT_AUDIO_SR, FEATURE_NAMES, MAX_AUDIO_SECONDS, PROCESSED_CSV
from feature_builder import feature_builder
from perception import ModelRegistry, analyze_audio_energy, analyze_gaze
from ravdess import RavdessSample, build_audio_twin_index, discover_media, twin_from_index

logger = logging.getLogger(__name__)
cv2.setNumThreads(1)
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = REPO_ROOT / "DB"
FRAMES_PER_CLIP = 6

OUTPUT_COLUMNS = [
    "observation_id",
    "clip_id",
    "audio_path",
    "video_path",
    "actor",
    "emotion",
    "emotion_name",
    "intensity",
    "split",
    *FEATURE_NAMES,
    "affect_state",
    "frame_index",
    "status",
]


def load_waveform(path: Path) -> np.ndarray:
    import librosa

    waveform, _ = librosa.load(str(path), sr=DEFAULT_AUDIO_SR, mono=True)
    max_samples = int(DEFAULT_AUDIO_SR * MAX_AUDIO_SECONDS)
    return waveform.astype(np.float32)[-max_samples:]


def _sample_indices(cap: cv2.VideoCapture, count: int) -> list[int]:
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        return []
    # Avoid title/settling frames while covering the acted expression.
    start = int(frame_count * 0.15)
    stop = max(start, int(frame_count * 0.85) - 1)
    return np.linspace(start, stop, min(count, frame_count), dtype=int).tolist()


def process_sample(
    sample: RavdessSample,
    audio_index: dict[str, Path],
    registry: ModelRegistry,
    frames_per_clip: int = FRAMES_PER_CLIP,
) -> list[Dict[str, Any]]:
    """Create independent frame observations using the exact live feature code."""
    audio_path = twin_from_index(sample, audio_index)
    if audio_path is None:
        raise FileNotFoundError(f"No speech WAV twin for {sample.clip_id}")
    audio_features = analyze_audio_energy(load_waveform(audio_path))

    cap = cv2.VideoCapture(str(sample.path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {sample.path}")

    rows: list[Dict[str, Any]] = []
    try:
        for frame_index in _sample_indices(cap, frames_per_clip):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
            if not ok:
                continue
            face = analyze_gaze(frame, registry)
            if not face.multi_face_landmarks:
                continue
            features = feature_builder(face, audio_features)
            rows.append(
                {
                    "observation_id": f"{sample.clip_id}:f{frame_index}",
                    "clip_id": sample.clip_id,
                    "audio_path": str(audio_path.resolve()),
                    "video_path": str(sample.path.resolve()),
                    "actor": sample.actor,
                    "emotion": sample.emotion,
                    "emotion_name": sample.emotion_name,
                    "intensity": sample.intensity,
                    "split": sample.split,
                    **{
                        name: float(features[index])
                        for index, name in enumerate(FEATURE_NAMES)
                    },
                    "affect_state": sample.affect_state,
                    "frame_index": frame_index,
                    "status": "ok",
                }
            )
    finally:
        cap.release()
    return rows


def _write_rows(path: Path, rows: Iterable[Dict[str, Any]], append: bool) -> None:
    mode = "a" if append else "w"
    with path.open(mode, newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        if not append:
            writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in OUTPUT_COLUMNS})


def run_extraction(
    db_roots: list[Path],
    output_csv: Path = PROCESSED_CSV,
    *,
    max_samples: Optional[int] = None,
    resume: bool = False,
    frames_per_clip: int = FRAMES_PER_CLIP,
    audio_roots: Optional[list[Path]] = None,
) -> int:
    """Extract AV speech clips and return the number of successful observations."""
    samples = discover_media(db_roots, speech_only=True, av_only=True)
    if max_samples is not None:
        samples = samples[:max_samples]
    if not samples:
        raise FileNotFoundError(f"No RAVDESS AV speech clips under {db_roots}")

    completed: set[str] = set()
    if resume and output_csv.is_file():
        import pandas as pd

        completed = set(
            pd.read_csv(output_csv, usecols=["clip_id"])["clip_id"].astype(str)
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    append = resume and output_csv.is_file() and output_csv.stat().st_size > 0
    if not append:
        _write_rows(output_csv, (), append=False)

    audio_index = build_audio_twin_index(audio_roots or db_roots)
    registry = ModelRegistry()
    written = 0
    try:
        for number, sample in enumerate(samples, 1):
            if sample.clip_id in completed:
                continue
            logger.info("[%d/%d] %s", number, len(samples), sample.clip_id)
            try:
                rows = process_sample(
                    sample,
                    audio_index,
                    registry,
                    frames_per_clip=frames_per_clip,
                )
            except Exception:
                logger.exception("Extraction failed for %s", sample.clip_id)
                continue
            if rows:
                _write_rows(output_csv, rows, append=True)
                written += len(rows)
    finally:
        registry.close()
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, action="append", default=None)
    parser.add_argument("--audio-root", type=Path, action="append", default=None)
    parser.add_argument("--output", type=Path, default=PROCESSED_CSV)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--frames-per-clip", type=int, default=FRAMES_PER_CLIP)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.frames_per_clip < 1:
        parser.error("--frames-per-clip must be positive")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    roots = args.db or [DEFAULT_DB]
    written = run_extraction(
        roots,
        args.output,
        max_samples=args.max_samples,
        resume=args.resume,
        frames_per_clip=args.frames_per_clip,
        audio_roots=args.audio_root,
    )
    logger.info("Wrote %d observations to %s", written, args.output)


if __name__ == "__main__":
    main()
