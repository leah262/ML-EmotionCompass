"""Responsive live-state smoothing with calibrated confidence."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from config import (
    COOLDOWN_SECONDS,
    MIN_STATE_CONFIDENCE,
    SLIDING_WINDOW_SIZE,
    STATE_NAMES,
)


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
    """
    Smooths flicker without freezing on the first label.

    Uses a short probability EMA + light cooldown so the UI can still
    follow real changes within a couple of frames.
    """

    window_size: int = SLIDING_WINDOW_SIZE
    cooldown_seconds: float = COOLDOWN_SECONDS
    min_confidence: float = MIN_STATE_CONFIDENCE
    ema_alpha: float = 0.45  # higher = react faster to new frames

    predictions: Deque[Tuple[str, float]] = field(default_factory=deque)
    current_state: Optional[str] = None
    last_change_ts: float = 0.0
    cooldown_active: bool = False
    _prob_ema: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _pending_state: Optional[str] = field(default=None, init=False, repr=False)
    _pending_count: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        self.predictions = deque(maxlen=self.window_size)

    def update(
        self,
        raw_state: str,
        confidence: float,
        probabilities: Optional[Dict[str, float]] = None,
    ) -> SmoothingResult:
        self.predictions.append((raw_state, confidence))
        insight: Optional[str] = None

        prob_vec = self._as_vector(probabilities, raw_state, confidence)
        if self._prob_ema is None:
            self._prob_ema = prob_vec
        else:
            a = self.ema_alpha
            self._prob_ema = a * prob_vec + (1.0 - a) * self._prob_ema

        # Softmax-style confidence from the smoothed distribution (never raw 100%).
        ema_conf = float(np.max(self._prob_ema))
        candidate = STATE_NAMES[int(np.argmax(self._prob_ema))]
        # Honest display confidence: peak * how clear the winner is vs runner-up.
        ordered = np.sort(self._prob_ema)[::-1]
        margin = float(ordered[0] - ordered[1]) if len(ordered) > 1 else float(ordered[0])
        display_conf = float(np.clip(0.55 * ordered[0] + 0.45 * margin, 0.05, 0.92))

        now = time.time()
        if self.current_state is None:
            # Bootstrap from first usable reading (don't default-stick on Engaged).
            if confidence >= self.min_confidence * 0.8 or len(self.predictions) >= 2:
                self.current_state = candidate
                self.last_change_ts = now
            else:
                self.current_state = candidate
            return SmoothingResult(
                raw_state=raw_state,
                raw_confidence=confidence,
                smoothed_state=self.current_state,
                smoothed_confidence=display_conf,
                cooldown_active=False,
                window_size=len(self.predictions),
                insight=None,
            )

        elapsed = now - self.last_change_ts
        self.cooldown_active = elapsed < self.cooldown_seconds

        if candidate != self.current_state:
            if candidate == self._pending_state:
                self._pending_count += 1
            else:
                self._pending_state = candidate
                self._pending_count = 1

            # Need 2 agreeing frames OR a strong lead to switch (and respect short cooldown).
            strong_lead = margin >= 0.12 and ema_conf >= self.min_confidence
            confirmed = self._pending_count >= 2 or strong_lead

            if self.cooldown_active and not strong_lead:
                insight = None  # keep UI quiet during brief cooldown
            elif confirmed:
                previous = self.current_state
                self.current_state = candidate
                self.last_change_ts = now
                self.cooldown_active = True
                self._pending_state = None
                self._pending_count = 0
                insight = self._build_transition_insight(previous, candidate)
        else:
            self._pending_state = None
            self._pending_count = 0

        return SmoothingResult(
            raw_state=raw_state,
            raw_confidence=confidence,
            smoothed_state=self.current_state or candidate,
            smoothed_confidence=display_conf,
            cooldown_active=self.cooldown_active,
            window_size=len(self.predictions),
            insight=insight,
        )

    @staticmethod
    def _as_vector(
        probabilities: Optional[Dict[str, float]],
        raw_state: str,
        confidence: float,
    ) -> np.ndarray:
        vec = np.zeros(len(STATE_NAMES), dtype=np.float64)
        if probabilities:
            for i, name in enumerate(STATE_NAMES):
                vec[i] = float(probabilities.get(name, 0.0))
            s = float(vec.sum())
            if s > 1e-8:
                return vec / s
        # Fallback one-hot softened by confidence
        idx = STATE_NAMES.index(raw_state) if raw_state in STATE_NAMES else 0
        conf = float(np.clip(confidence, 0.05, 0.95))
        vec[:] = (1.0 - conf) / max(len(STATE_NAMES) - 1, 1)
        vec[idx] = conf
        return vec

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
