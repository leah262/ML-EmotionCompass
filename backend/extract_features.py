"""
Batch feature extraction from DAiSEE (or any) video directory.

Usage:
    python extract_features.py --labels-csv path/to/TrainLabels.csv --video-root path/to/videos
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import cv2
import numpy as np
import pandas as pd

from config import (
    DEFAULT_SAMPLE_INTERVAL_SEC,
    FEATURE_NAMES,
    PROCESSED_CSV,
    STATE_NAMES,
)
from feature_builder import feature_builder
from perception import (
    ModelRegistry,
    analyze_audio,
    analyze_face,
    analyze_gaze,
    analyze_sentiment,
    normalize_audio_for_stress,
    neutral_audio,
    neutral_sentiment,
)

logger = logging.getLogger(__name__)

OUTPUT_COLUMNS = [
    "clip_id", "video_path", *FEATURE_NAMES, "social_state",
    "boredom", "engagement", "confusion", "frustration", "frames_sampled", "status",
]


def normalize_labels_df(df: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    for col in df.columns:
        key = col.strip().lower().replace(" ", "_")
        if key in {"clipid", "clip_id", "video_id", "videoid"}:
            rename[col] = "clip_id"
        elif key in {"boredom", "engagement", "confusion", "frustration"}:
            rename[col] = key
    out = df.rename(columns=rename)
    required = {"clip_id", "boredom", "engagement", "confusion", "frustration"}
    if missing := required - set(out.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    out["clip_id"] = out["clip_id"].astype(str).str.strip()
    return out


def map_daisee_label(boredom: int, engagement: int, confusion: int, frustration: int) -> str:
    if engagement >= 3 and boredom <= 1:
        return "Interested"
    if engagement >= max(boredom, confusion, frustration):
        return "Engaged"
    if boredom >= max(engagement, confusion, frustration):
        return "Bored"
    if confusion >= 2 or frustration >= 2:
        return "Uncomfortable"
    return "Engaged"


def find_video_path(video_root: Path, clip_id: str) -> Optional[Path]:
    for path in (
        video_root / f"{clip_id}.mp4",
        video_root / clip_id / f"{clip_id}.mp4",
        video_root / f"{clip_id}.avi",
    ):
        if path.is_file():
            return path
    for path in video_root.rglob("*.mp4"):
        if path.stem.lower() == clip_id.lower():
            return path
    return None


def extract_waveform_from_video(video_path: Path, sample_rate: int = 16_000) -> np.ndarray:
    import os
    import tempfile

    try:
        from moviepy.editor import VideoFileClip
    except ImportError:
        return np.zeros(sample_rate, dtype=np.float32)

    clip = VideoFileClip(str(video_path))
    if clip.audio is None:
        clip.close()
        return np.zeros(sample_rate, dtype=np.float32)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        clip.audio.write_audiofile(tmp_path, fps=sample_rate, verbose=False, logger=None)
        clip.close()
        import librosa

        waveform, _ = librosa.load(tmp_path, sr=sample_rate, mono=True)
        return waveform.astype(np.float32)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def process_video(video_path: Path, registry: ModelRegistry, sample_interval: float) -> tuple[np.ndarray, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(int(fps * sample_interval), 1)
    deepface_frames: List[Dict[str, Any]] = []
    mediapipe_frames: List[Any] = []
    idx = sampled = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            deepface_frames.append(analyze_face(frame))
            mp_out = analyze_gaze(frame, registry)
            if mp_out.multi_face_landmarks:
                mediapipe_frames.append(mp_out)
            sampled += 1
        idx += 1
    cap.release()

    keys = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
    if deepface_frames:
        avg = {k: float(np.mean([f["emotion"].get(k, 0.0) for f in deepface_frames])) for k in keys}
        deepface_agg = {"emotion": avg}
    else:
        deepface_agg = {"emotion": {k: (100.0 if k == "neutral" else 0.0) for k in keys}}

    if mediapipe_frames:
        from feature_builder import LEFT_PUPIL_IDX, RIGHT_PUPIL_IDX

        def dev(r: Any) -> float:
            face = r.multi_face_landmarks[0].landmark
            return abs((face[LEFT_PUPIL_IDX].x + face[RIGHT_PUPIL_IDX].x) / 2 - 0.5)

        mediapipe_agg = min(mediapipe_frames, key=dev)
    else:
        class Empty:
            multi_face_landmarks = []

        mediapipe_agg = Empty()

    waveform = extract_waveform_from_video(video_path)
    audio_out = analyze_audio(waveform, registry) if waveform.size else neutral_audio()
    roberta_out = analyze_sentiment(waveform, registry) if waveform.size >= 16_000 else neutral_sentiment()
    features = feature_builder(deepface_agg, mediapipe_agg, normalize_audio_for_stress(audio_out), roberta_out)
    return features, sampled


def append_row(path: Path, row: Dict[str, Any], write_header: bool) -> None:
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=OUTPUT_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in OUTPUT_COLUMNS})


def run_extraction(
    labels_csv: Path,
    video_root: Path,
    output_csv: Path,
    *,
    max_videos: Optional[int] = None,
    sample_interval: float = DEFAULT_SAMPLE_INTERVAL_SEC,
    resume: bool = False,
) -> pd.DataFrame:
    labels_df = normalize_labels_df(pd.read_csv(labels_csv))
    if max_videos:
        labels_df = labels_df.head(max_videos)

    done: Set[str] = set()
    if resume and output_csv.exists():
        done = set(pd.read_csv(output_csv, usecols=["clip_id"])["clip_id"].astype(str))

    if not resume and output_csv.exists():
        output_csv.unlink()
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not output_csv.exists() or output_csv.stat().st_size == 0

    registry = ModelRegistry()
    try:
        for _, row in labels_df.iterrows():
            clip_id = str(row["clip_id"])
            if clip_id in done:
                continue
            video_path = find_video_path(video_root, clip_id)
            base = {
                "clip_id": clip_id,
                "video_path": str(video_path or ""),
                "social_state": map_daisee_label(
                    int(row["boredom"]), int(row["engagement"]),
                    int(row["confusion"]), int(row["frustration"]),
                ),
                "boredom": int(row["boredom"]),
                "engagement": int(row["engagement"]),
                "confusion": int(row["confusion"]),
                "frustration": int(row["frustration"]),
            }
            if video_path is None:
                record = {**base, **{n: np.nan for n in FEATURE_NAMES}, "frames_sampled": 0, "status": "missing_video"}
                append_row(output_csv, record, write_header)
                write_header = False
                continue

            logger.info("Processing %s", clip_id)
            try:
                features, n_frames = process_video(video_path, registry, sample_interval)
                record = {
                    **base,
                    **{name: float(features[i]) for i, name in enumerate(FEATURE_NAMES)},
                    "frames_sampled": n_frames,
                    "status": "ok" if n_frames else "no_face",
                }
            except Exception as exc:
                logger.exception("Failed %s: %s", clip_id, exc)
                record = {**base, **{n: np.nan for n in FEATURE_NAMES}, "frames_sampled": 0, "status": f"error:{type(exc).__name__}"}

            append_row(output_csv, record, write_header)
            write_header = False
    finally:
        registry.close()

    return pd.read_csv(output_csv) if output_csv.exists() else pd.DataFrame()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels-csv", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=PROCESSED_CSV)
    parser.add_argument("--max-videos", type=int, default=None)
    parser.add_argument("--sample-interval", type=float, default=DEFAULT_SAMPLE_INTERVAL_SEC)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    if not args.labels_csv.is_file() or not args.video_root.is_dir():
        sys.exit("Invalid labels CSV or video root path.")

    result = run_extraction(
        args.labels_csv, args.video_root, args.output,
        max_videos=args.max_videos, sample_interval=args.sample_interval, resume=args.resume,
    )
    ok = (result["status"] == "ok").sum() if len(result) else 0
    logger.info("Done: %d rows (%d ok) -> %s", len(result), ok, args.output)


if __name__ == "__main__":
    main()
