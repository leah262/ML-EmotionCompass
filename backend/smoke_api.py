"""One-shot authenticated API smoke test using bounded RAVDESS media."""

from __future__ import annotations

import base64
import io
import os
import uuid
import wave
from pathlib import Path

import cv2
import librosa
import numpy as np
from fastapi.testclient import TestClient

TOKEN = "smoke-test-token-0123456789abcdef0123456789ab"
os.environ["API_AUTH_TOKEN"] = TOKEN

import main  # noqa: E402


def _frame_data_url(video_path: Path) -> str:
    capture = cv2.VideoCapture(str(video_path))
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"Could not read frame from {video_path}")
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    payload = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{payload}"


def _audio_data_url(audio_path: Path, *, seconds: float = 3.5, sample_rate: int = 16_000) -> str:
    waveform, _ = librosa.load(str(audio_path), sr=sample_rate, mono=True)
    waveform = waveform[-int(sample_rate * seconds) :]
    pcm = np.clip(waveform * 32767.0, -32768, 32767).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
    payload = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:audio/wav;base64,{payload}"


def main_smoke() -> None:
    root = Path(__file__).resolve().parents[1]
    video = root / "DB/Video_Speech_Actor_01/Actor_01/01-01-01-01-01-01-01.mp4"
    audio = root / "DB/Audio_Speech_Actors_01-24/Actor_01/03-01-01-01-01-01-01.wav"
    headers = {"Authorization": f"Bearer {TOKEN}"}

    with TestClient(main.app) as client:
        health = client.get("/api/health")
        health.raise_for_status()

        meta = client.get("/api/meta", headers=headers)
        meta.raise_for_status()
        meta_body = meta.json()
        assert meta_body["state_names"] == [
            "Bored",
            "Engaged",
            "Uncomfortable",
            "Interested",
        ]

        session_id = str(uuid.uuid4())
        response = client.post(
            "/api/process-frame",
            headers=headers,
            json={
                "session_id": session_id,
                "frame_base64": _frame_data_url(video),
                "audio_base64": _audio_data_url(audio),
            },
        )
        response.raise_for_status()
        body = response.json()
        assert body["smoothed_state"] in meta_body["state_names"]

        analytics = client.get(
            "/api/analytics",
            headers=headers,
            params={"session_id": session_id},
        )
        analytics.raise_for_status()
        assert analytics.json()["total_frames"] >= 1

    print(
        "SMOKE_OK",
        body["smoothed_state"],
        round(float(body["smoothed_confidence"]), 3),
    )


if __name__ == "__main__":
    main_smoke()
