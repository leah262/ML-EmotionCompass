"""Video path resolution for nested DAiSEE folder layouts."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional


def find_video_path(video_root: Path, clip_id: str) -> Optional[Path]:
    """Resolve a clip id to a local ``.mp4`` / ``.avi`` file."""
    candidates = (
        video_root / f"{clip_id}.mp4",
        video_root / f"{clip_id}.avi",
        video_root / clip_id / f"{clip_id}.mp4",
        video_root / clip_id / f"{clip_id}.avi",
    )
    for path in candidates:
        if path.is_file():
            return path

    matches: List[Path] = []
    for ext in ("*.mp4", "*.avi", "*.MP4", "*.AVI"):
        matches.extend(video_root.rglob(ext))

    clip_lower = clip_id.lower()
    for path in matches:
        if path.stem.lower() == clip_lower:
            return path
    for path in matches:
        if clip_lower in path.name.lower():
            return path
    return None
