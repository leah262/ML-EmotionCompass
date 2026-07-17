"""Download the pinned MediaPipe face model with size and digest verification."""

from __future__ import annotations

import hashlib
import hmac
import os
import urllib.request
from pathlib import Path

from perception import FACE_LANDMARKER_PATH, FACE_LANDMARKER_SHA256

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
MAX_DOWNLOAD_BYTES = 5_000_000


def main() -> None:
    if FACE_LANDMARKER_PATH.is_file():
        digest = hashlib.sha256(FACE_LANDMARKER_PATH.read_bytes()).hexdigest()
        if hmac.compare_digest(digest, FACE_LANDMARKER_SHA256):
            print(f"Verified existing model: {FACE_LANDMARKER_PATH}")
            return

    FACE_LANDMARKER_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = FACE_LANDMARKER_PATH.with_suffix(".task.tmp")
    request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "EmotionCompass/2"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response, temporary.open(
            "wb"
        ) as output:
            total = 0
            while chunk := response.read(64 * 1024):
                total += len(chunk)
                if total > MAX_DOWNLOAD_BYTES:
                    raise ValueError("MediaPipe model download exceeded size limit")
                output.write(chunk)
        digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
        if not hmac.compare_digest(digest, FACE_LANDMARKER_SHA256):
            raise ValueError("MediaPipe model download checksum mismatch")
        os.replace(temporary, FACE_LANDMARKER_PATH)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Downloaded verified model: {FACE_LANDMARKER_PATH}")


if __name__ == "__main__":
    main()
