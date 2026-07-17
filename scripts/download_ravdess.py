"""
Download RAVDESS (audio-visual emotional speech and song) via kagglehub.

Usage:
    pip install kagglehub
    kagglehub.login()   # first time only — or set KAGGLE_USERNAME / KAGGLE_KEY

    python scripts/download_ravdess.py

    If Kaggle SSL/auth fails, falls back to the local ./DB folder (same RAVDESS speech WAVs).
"""

from __future__ import annotations

import os
from pathlib import Path

# Keep downloads rooted at the repository, regardless of the current working directory.
ROOT = Path(__file__).resolve().parents[1]

try:
    import certifi

    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
except ImportError:
    pass

DATASET = "thbdh5765/audio-visual-database-of-emotional-speech-and-song"
LOCAL_DB = ROOT / "DB"


def _summarize(root: Path, label: str) -> Path:
    print(f"\n[{label}] Path to dataset files: {root}")
    print("Top-level contents:")
    for child in sorted(root.iterdir()):
        kind = "dir" if child.is_dir() else "file"
        print(f"  [{kind}] {child.name}")
    wavs = list(root.rglob("*.wav"))
    videos = list(root.rglob("*.mp4")) + list(root.rglob("*.avi"))
    print(f"Found {len(wavs)} wav files, {len(videos)} video files")
    return root


def main() -> None:
    print(f"Downloading {DATASET} (may take a while)...")
    try:
        import kagglehub

        path = Path(kagglehub.dataset_download(DATASET))
        _summarize(path, "kagglehub")
        return
    except Exception as exc:
        print(f"\nKaggle download failed ({type(exc).__name__}: {exc})")
        if LOCAL_DB.is_dir():
            print("Falling back to local DB/ (RAVDESS speech already present).")
            _summarize(LOCAL_DB, "local-DB")
            return
        raise SystemExit(
            "No local DB/ found. Fix Kaggle credentials/SSL and retry."
        ) from exc


if __name__ == "__main__":
    main()
