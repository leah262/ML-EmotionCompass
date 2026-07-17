"""RAVDESS filename parsing, honest affect grouping, and actor holdout policy."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, List, Optional

# Four social-facing labels used by the product UI. They are still trained as
# RAVDESS emotion proxies (acted speech), not as ground-truth boredom/engagement.
EMOTION_TO_STATE = {
    1: "Bored",          # neutral
    2: "Bored",          # calm
    3: "Engaged",        # happy
    4: "Uncomfortable",  # sad
    5: "Uncomfortable",  # angry
    6: "Uncomfortable",  # fearful
    7: "Uncomfortable",  # disgust
    8: "Interested",     # surprised
}

EMOTION_NAMES = {
    1: "neutral",
    2: "calm",
    3: "happy",
    4: "sad",
    5: "angry",
    6: "fearful",
    7: "disgust",
    8: "surprised",
}

# Actors 23–24 are touched exactly once after model selection. All remaining
# actors enter StratifiedGroupKFold, where actor is the indivisible group.
DEVELOPMENT_ACTORS = set(range(1, 23))
TEST_ACTORS = {23, 24}


@dataclass(frozen=True)
class RavdessSample:
    path: Path
    modality: int          # 01=full-AV, 02=video-only, 03=audio-only
    channel: int           # 01=speech, 02=song
    emotion: int
    intensity: int
    statement: int
    repetition: int
    actor: int
    affect_state: str
    emotion_name: str
    split: str             # development / test

    @property
    def clip_id(self) -> str:
        return self.path.stem


def parse_ravdess_stem(stem: str) -> Optional[tuple[int, int, int, int, int, int, int]]:
    parts = stem.split("-")
    if len(parts) != 7:
        return None
    try:
        return tuple(int(p) for p in parts)  # type: ignore[return-value]
    except ValueError:
        return None


def actor_split(actor: int) -> Optional[str]:
    if actor in DEVELOPMENT_ACTORS:
        return "development"
    if actor in TEST_ACTORS:
        return "test"
    return None


def parse_sample(path: Path) -> Optional[RavdessSample]:
    parsed = parse_ravdess_stem(path.stem)
    if parsed is None:
        return None
    modality, channel, emotion, intensity, statement, repetition, actor = parsed
    state = EMOTION_TO_STATE.get(emotion)
    split = actor_split(actor)
    if state is None or split is None:
        return None
    return RavdessSample(
        path=path,
        modality=modality,
        channel=channel,
        emotion=emotion,
        intensity=intensity,
        statement=statement,
        repetition=repetition,
        actor=actor,
        affect_state=state,
        emotion_name=EMOTION_NAMES.get(emotion, "unknown"),
        split=split,
    )


def discover_media(
    roots: Iterable[Path],
    *,
    speech_only: bool = True,
    av_only: bool = False,
    extensions: tuple[str, ...] = (".wav", ".mp4", ".avi"),
) -> List[RavdessSample]:
    """Scan roots for RAVDESS media; prefer unique clip_id (video over wav if both).

    av_only=True keeps modality 01 (full AV) — best match for live webcam training.
    """
    by_id: dict[str, RavdessSample] = {}
    for root in roots:
        if not root or not Path(root).exists():
            continue
        root = Path(root)
        for ext in extensions:
            for path in root.rglob(f"*{ext}"):
                sample = parse_sample(path)
                if sample is None:
                    continue
                if speech_only and sample.channel != 1:
                    continue
                if av_only and sample.modality != 1:
                    continue
                existing = by_id.get(sample.clip_id)
                if existing is None:
                    by_id[sample.clip_id] = sample
                    continue
                # Prefer video over audio for the same clip id
                if sample.path.suffix.lower() in {".mp4", ".avi"} and existing.path.suffix.lower() == ".wav":
                    by_id[sample.clip_id] = sample

    return sorted(by_id.values(), key=lambda s: (s.actor, s.clip_id))


def speech_audio_twin(video_sample: RavdessSample, audio_roots: Iterable[Path]) -> Optional[Path]:
    """Map an AV video clip to its matching RAVDESS speech .wav (modality 03)."""
    parts = video_sample.path.stem.split("-")
    if len(parts) != 7:
        return None
    parts[0] = "03"
    wav_name = "-".join(parts) + ".wav"
    for root in audio_roots:
        root = Path(root)
        if not root.exists():
            continue
        direct = root / f"Actor_{video_sample.actor:02d}" / wav_name
        if direct.is_file():
            return direct
        hit = next(root.rglob(wav_name), None)
        if hit is not None:
            return hit
    return None


def build_audio_twin_index(audio_roots: Iterable[Path]) -> dict[str, Path]:
    """Map modality-03 wav stem -> path for fast twin lookup."""
    index: dict[str, Path] = {}
    for root in audio_roots:
        root = Path(root)
        if not root.exists():
            continue
        for path in root.rglob("*.wav"):
            index[path.stem] = path
    return index


def twin_from_index(video_sample: RavdessSample, index: dict[str, Path]) -> Optional[Path]:
    parts = video_sample.path.stem.split("-")
    if len(parts) != 7:
        return None
    parts[0] = "03"
    return index.get("-".join(parts))


def iter_by_split(samples: List[RavdessSample]) -> Iterator[tuple[str, List[RavdessSample]]]:
    for name in ("development", "test"):
        yield name, [s for s in samples if s.split == name]
