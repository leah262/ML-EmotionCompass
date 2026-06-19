"""
CLI entry point for the DAiSEE feature-extraction pipeline.

Usage
-----
    python build_daisee_dataset.py \\
        --labels-csv path/to/TrainLabels.csv \\
        --video-root path/to/DAiSEE/DataSet/Train \\
        --output processed_social_dataset.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
import warnings
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from feature_builder import FEATURE_NAMES
from pipeline.config import DEFAULT_SAMPLE_INTERVAL_SEC, DEFAULT_WHISPER_MODEL
from pipeline.dataset_builder import build_dataset
from train import STATE_NAMES

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

logger = logging.getLogger(__name__)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build DAiSEE multimodal feature dataset.")
    parser.add_argument("--labels-csv", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("processed_social_dataset.csv"))
    parser.add_argument("--max-videos", type=int, default=None)
    parser.add_argument("--sample-interval", type=float, default=DEFAULT_SAMPLE_INTERVAL_SEC)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--whisper-model", default=DEFAULT_WHISPER_MODEL,
                        choices=["tiny", "base", "small", "medium"])
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    if not args.labels_csv.is_file():
        sys.exit(f"Labels CSV not found: {args.labels_csv}")
    if not args.video_root.is_dir():
        sys.exit(f"Video root not found: {args.video_root}")

    labels_df = pd.read_csv(args.labels_csv)
    hf_device = 0 if args.device == "cuda" else -1

    logger.info("Target social states: %s", STATE_NAMES)
    logger.info("Feature contract   : %s", FEATURE_NAMES)

    result = build_dataset(
        labels_df,
        args.video_root,
        args.output,
        max_videos=args.max_videos,
        sample_interval_sec=args.sample_interval,
        resume=args.resume,
        device=hf_device,
        whisper_model=args.whisper_model,
    )

    ok = (result["status"] == "ok").sum() if "status" in result.columns else 0
    logger.info("Finished. %d rows written to %s (%d ok).", len(result), args.output, ok)
    if ok:
        preview = result[result["status"] == "ok"].head()
        print("\nSample rows:")
        print(preview[["clip_id", *FEATURE_NAMES, "social_state", "status"]].to_string(index=False))


if __name__ == "__main__":
    main()
