"""Dataset loop: iterate clips, write CSV, support resume."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np
import pandas as pd

from feature_builder import FEATURE_NAMES
from pipeline.config import DEFAULT_SAMPLE_INTERVAL_SEC, DEFAULT_WHISPER_MODEL, OUTPUT_COLUMNS
from pipeline.labels import map_daisee_to_social_state, normalize_labels_df
from pipeline.model_registry import ModelRegistry
from pipeline.processor import VideoProcessor
from pipeline.video_io import find_video_path

logger = logging.getLogger(__name__)


def load_processed_clip_ids(output_path: Path) -> Set[str]:
    if not output_path.exists():
        return set()
    done = pd.read_csv(output_path, usecols=["clip_id"], dtype=str)
    return set(done["clip_id"].astype(str))


def append_row(output_path: Path, row: Dict[str, Any], write_header: bool) -> None:
    with output_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=OUTPUT_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in OUTPUT_COLUMNS})


def _base_record(row: pd.Series, clip_id: str, video_path: Optional[Path]) -> Dict[str, Any]:
    return {
        "clip_id": clip_id,
        "video_path": str(video_path) if video_path else "",
        "boredom": int(row["boredom"]),
        "engagement": int(row["engagement"]),
        "confusion": int(row["confusion"]),
        "frustration": int(row["frustration"]),
        "social_state": map_daisee_to_social_state(
            int(row["boredom"]),
            int(row["engagement"]),
            int(row["confusion"]),
            int(row["frustration"]),
        ),
    }


def _failed_record(base: Dict[str, Any], status: str, frames: int = 0) -> Dict[str, Any]:
    return {
        **base,
        **{name: np.nan for name in FEATURE_NAMES},
        "frames_sampled": frames,
        "status": status,
    }


def build_dataset(
    labels_df: pd.DataFrame,
    video_root: Path,
    output_path: Path,
    *,
    max_videos: Optional[int] = None,
    sample_interval_sec: float = DEFAULT_SAMPLE_INTERVAL_SEC,
    resume: bool = False,
    device: int = -1,
    whisper_model: str = DEFAULT_WHISPER_MODEL,
) -> pd.DataFrame:
    labels_df = normalize_labels_df(labels_df)
    if max_videos is not None:
        labels_df = labels_df.head(max_videos)

    done_ids = load_processed_clip_ids(output_path) if resume else set()
    if resume and done_ids:
        logger.info("Resuming: skipping %d clips already in %s", len(done_ids), output_path)

    write_header = not output_path.exists() or output_path.stat().st_size == 0
    if not resume and output_path.exists():
        output_path.unlink()

    registry = ModelRegistry(whisper_model_name=whisper_model, device=device)
    processor = VideoProcessor(registry, sample_interval_sec)
    processed_rows: List[Dict[str, Any]] = []

    try:
        for _, row in labels_df.iterrows():
            clip_id = str(row["clip_id"])
            if clip_id in done_ids:
                continue

            video_path = find_video_path(video_root, clip_id)
            base = _base_record(row, clip_id, video_path)

            if video_path is None:
                logger.warning("[%s] video not found under %s", clip_id, video_root)
                record = _failed_record(base, "missing_video")
                append_row(output_path, record, write_header)
                write_header = False
                continue

            logger.info(
                "Processing %s (%d/%d): %s",
                clip_id,
                len(processed_rows) + len(done_ids) + 1,
                len(labels_df),
                video_path.name,
            )

            try:
                features, n_frames = processor.process(video_path)
                record = {
                    **base,
                    **{name: float(features[idx]) for idx, name in enumerate(FEATURE_NAMES)},
                    "frames_sampled": n_frames,
                    "status": "ok" if n_frames > 0 else "no_face",
                }
            except Exception as exc:
                logger.exception("Failed on %s: %s", clip_id, exc)
                record = _failed_record(base, f"error:{type(exc).__name__}")

            append_row(output_path, record, write_header)
            write_header = False
            processed_rows.append(record)
    finally:
        registry.close()

    if output_path.exists():
        return pd.read_csv(output_path)
    return pd.DataFrame(columns=OUTPUT_COLUMNS)
