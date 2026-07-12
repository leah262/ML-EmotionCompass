"""DeepFace emotions + MediaPipe gaze aggregated over sampled frames."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np

from pipeline.model_registry import ModelRegistry

logger = logging.getLogger(__name__)


class VisionExtractor:
    def __init__(self, models: ModelRegistry, sample_interval_sec: float) -> None:
        self.models = models
        self.sample_interval_sec = sample_interval_sec

    def extract(self, video_path: Path) -> Tuple[List[Dict[str, Any]], List[Any], int]:
        from deepface import DeepFace

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_step = max(int(fps * self.sample_interval_sec), 1)

        deepface_frames: List[Dict[str, Any]] = []
        mediapipe_frames: List[Any] = []
        frame_idx = 0
        sampled = 0
        mesh = self.models.face_mesh()

        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if frame_idx % frame_step != 0:
                frame_idx += 1
                continue

            import mediapipe as mp

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(frame_rgb),
            )
            detection = mesh.detect(mp_image)
            if detection.face_landmarks:
                class _LandmarkList:
                    def __init__(self, landmark: Any) -> None:
                        self.landmark = landmark

                class _Result:
                    def __init__(self, face: Any) -> None:
                        self.multi_face_landmarks = [face]

                mediapipe_frames.append(_Result(_LandmarkList(detection.face_landmarks[0])))

            try:
                face_result = DeepFace.analyze(
                    frame_bgr,
                    actions=["emotion"],
                    enforce_detection=False,
                    silent=True,
                )
                if isinstance(face_result, list):
                    if face_result:
                        deepface_frames.append(face_result[0])
                else:
                    deepface_frames.append(face_result)
            except Exception as exc:
                logger.debug("DeepFace skipped frame %d: %s", frame_idx, exc)

            sampled += 1
            frame_idx += 1

        cap.release()
        return deepface_frames, mediapipe_frames, sampled

    @staticmethod
    def aggregate_deepface(frames: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not frames:
            return {
                "emotion": {
                    "happy": 0.0, "sad": 0.0, "neutral": 100.0,
                    "angry": 0.0, "fear": 0.0, "disgust": 0.0, "surprise": 0.0,
                },
                "dominant_emotion": "neutral",
            }

        keys = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
        avg = {
            k: float(np.mean([f.get("emotion", {}).get(k, 0.0) for f in frames]))
            for k in keys
        }
        return {"emotion": avg, "dominant_emotion": max(avg, key=avg.get)}

    @staticmethod
    def aggregate_mediapipe(frames: Sequence[Any]) -> Any:
        if not frames:
            return fallback_mediapipe_result(eye_contact_score=0.0)

        from feature_builder import LEFT_PUPIL_IDX, RIGHT_PUPIL_IDX

        def deviation(result: Any) -> float:
            face = result.multi_face_landmarks[0].landmark
            mean_x = (face[LEFT_PUPIL_IDX].x + face[RIGHT_PUPIL_IDX].x) / 2.0
            return abs(mean_x - 0.5)

        return min(frames, key=deviation)


def fallback_mediapipe_result(eye_contact_score: float) -> Any:
    """Minimal FaceMesh-like result when no face was detected."""
    from feature_builder import LEFT_PUPIL_IDX, RIGHT_PUPIL_IDX, _MAX_GAZE_DEVIATION

    class _Landmark:
        __slots__ = ("x", "y", "z")

        def __init__(self, x: float, y: float, z: float = 0.0) -> None:
            self.x, self.y, self.z = x, y, z

    class _LandmarkList:
        def __init__(self, landmarks: List[_Landmark]) -> None:
            self.landmark = landmarks

    class _Result:
        def __init__(self, face: _LandmarkList) -> None:
            self.multi_face_landmarks = [face]

    deviation = max(0.0, 1.0 - eye_contact_score) * _MAX_GAZE_DEVIATION
    mean_x = 0.5 + deviation
    landmarks = [_Landmark(0.0, 0.0) for _ in range(max(RIGHT_PUPIL_IDX, LEFT_PUPIL_IDX) + 1)]
    landmarks[LEFT_PUPIL_IDX] = _Landmark(mean_x - 0.12, 0.42)
    landmarks[RIGHT_PUPIL_IDX] = _Landmark(mean_x + 0.12, 0.42)
    return _Result(_LandmarkList(landmarks))
