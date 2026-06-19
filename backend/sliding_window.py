"""Sliding window + cooldown smoothing for stable live state predictions."""

from __future__ import annotations

import time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

from config import COOLDOWN_SECONDS, MIN_STATE_CONFIDENCE, SLIDING_WINDOW_SIZE, STATE_NAMES


@dataclass
class SmoothingResult:
    raw_state: str
    raw_confidence: float
    smoothed_state: str
    smoothed_confidence: float
    cooldown_active: bool
    window_size: int
    insight: Optional[str] = None


@dataclass
class SessionSmoother:
    window_size: int = SLIDING_WINDOW_SIZE
    cooldown_seconds: float = COOLDOWN_SECONDS
    min_confidence: float = MIN_STATE_CONFIDENCE

    predictions: Deque[Tuple[str, float]] = field(default_factory=deque)
    current_state: str = "Engaged"
    last_change_ts: float = field(default_factory=time.time)
    cooldown_active: bool = False

    def __post_init__(self) -> None:
        self.predictions = deque(maxlen=self.window_size)

    def update(self, raw_state: str, confidence: float) -> SmoothingResult:
        self.predictions.append((raw_state, confidence))
        insight: Optional[str] = None

        if confidence < self.min_confidence:
            return SmoothingResult(
                raw_state=raw_state,
                raw_confidence=confidence,
                smoothed_state=self.current_state,
                smoothed_confidence=confidence,
                cooldown_active=self.cooldown_active,
                window_size=len(self.predictions),
                insight="Low confidence reading — holding previous state.",
            )

        counts = Counter(state for state, _ in self.predictions)
        candidate, votes = counts.most_common(1)[0]
        vote_ratio = votes / max(len(self.predictions), 1)

        now = time.time()
        elapsed = now - self.last_change_ts
        self.cooldown_active = elapsed < self.cooldown_seconds

        if candidate != self.current_state:
            if self.cooldown_active:
                insight = (
                    f"State change to {candidate} suppressed during cooldown "
                    f"({self.cooldown_seconds - elapsed:.1f}s remaining)."
                )
            elif vote_ratio >= 0.6 and len(self.predictions) >= max(3, self.window_size // 3):
                previous = self.current_state
                self.current_state = candidate
                self.last_change_ts = now
                self.cooldown_active = True
                insight = self._build_transition_insight(previous, candidate)
            else:
                insight = f"Candidate state {candidate} not yet stable ({vote_ratio:.0%} window agreement)."

        avg_conf = sum(c for s, c in self.predictions if s == self.current_state)
        avg_conf /= max(sum(1 for s, _ in self.predictions if s == self.current_state), 1)

        return SmoothingResult(
            raw_state=raw_state,
            raw_confidence=confidence,
            smoothed_state=self.current_state,
            smoothed_confidence=float(avg_conf),
            cooldown_active=self.cooldown_active,
            window_size=len(self.predictions),
            insight=insight,
        )

    @staticmethod
    def _build_transition_insight(previous: str, current: str) -> str:
        recommendations = {
            ("Bored", "Engaged"): "Attention recovered — good moment to continue the topic.",
            ("Engaged", "Bored"): "Engagement dropping — consider changing pace or asking a question.",
            ("Engaged", "Uncomfortable"): "Signs of discomfort detected — check in with the participant.",
            ("Uncomfortable", "Engaged"): "Participant appears more comfortable now.",
            ("Bored", "Uncomfortable"): "Flat affect with stress signals — offer a short break.",
            ("Interested", "Bored"): "Curiosity fading — simplify or add interaction.",
        }
        return recommendations.get(
            (previous, current),
            f"Social state shifted from {previous} to {current}.",
        )


class SmootherRegistry:
    def __init__(self) -> None:
        self._sessions: Dict[str, SessionSmoother] = {}

    def get(self, session_id: str) -> SessionSmoother:
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionSmoother()
        return self._sessions[session_id]
