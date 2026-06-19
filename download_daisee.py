"""
Download the full DAiSEE dataset from Kaggle (videos + labels).

Usage
-----
    pip install kagglehub
    kagglehub.login()   # first time only — or set KAGGLE_API_TOKEN

    python download_daisee.py

This downloads ~15 GB. Files are cached under your kagglehub cache folder.
"""

from __future__ import annotations

from pathlib import Path

import kagglehub

DATASET = "olgaparfenova/daisee"


def main() -> None:
    print(f"Downloading {DATASET} (this may take a while)...")
    path = kagglehub.dataset_download(DATASET)
    root = Path(path)

    print("\nPath to dataset files:", path)
    print("\nUse these paths with build_daisee_dataset.py:")
    for split in ("Train", "Test", "Validation"):
        video_root = root / "DAiSEE" / "DataSet" / split
        labels_csv = root / "DAiSEE" / "Labels" / f"{split}Labels.csv"
        print(f"  {split:12} videos : {video_root}")
        print(f"  {split:12} labels : {labels_csv}")


if __name__ == "__main__":
    main()
