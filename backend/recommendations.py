"""Coaching tips when a social-facing state remains stable."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Shown when the same state stays dominant for several usable readings.
STATE_RECOMMENDATIONS: Dict[str, List[str]] = {
    "Bored": [
        "Try making the conversation more interesting — add a story, joke, or concrete example.",
        "Energy looks low. Change the pace or ask a short interactive question.",
    ],
    "Engaged": [
        "Engagement looks sustained — keep the current flow and deepen the topic.",
        "This is a good moment to invite a short contribution or follow-up.",
    ],
    "Interested": [
        "Attention looks elevated — invite a question or brief reflection.",
        "Curiosity cues are repeating. Expand on what just caught interest.",
    ],
    "Uncomfortable": [
        "Discomfort cues are sustained — slow down and check in without assuming a cause.",
        "Offer a pause, clearer next step, or a softer question.",
    ],
}


@dataclass
class RecommendationTracker:
    """Fire a tip after a short stable streak; at most once per cooldown window."""

    # Live confidence is intentionally soft; require a short streak, not 65% certainty.
    min_repeats: int = 3
    min_confidence: float = 0.40
    cooldown_seconds: float = 18.0

    _streak_state: Optional[str] = None
    _streak_count: int = 0
    _tip_index: Dict[str, int] = field(default_factory=dict)
    _last_tip_at: float = 0.0
    _last_tip: Optional[str] = None

    def update(self, state: str, confidence: float) -> Optional[str]:
        """Return a *new* tip only when earned; otherwise None (UI keeps last tip)."""
        now = time.time()

        if confidence < self.min_confidence:
            # Soft reset: do not wipe the streak on one low-confidence frame.
            self._streak_count = max(0, self._streak_count - 1)
            if self._streak_count == 0:
                self._streak_state = None
            return None

        if state == self._streak_state:
            self._streak_count += 1
        else:
            self._streak_state = state
            self._streak_count = 1

        if self._streak_count < self.min_repeats:
            return None

        if now - self._last_tip_at < self.cooldown_seconds:
            return None

        tips = STATE_RECOMMENDATIONS.get(state) or []
        if not tips:
            return None

        idx = self._tip_index.get(state, 0) % len(tips)
        tip = tips[idx]
        self._tip_index[state] = idx + 1
        self._last_tip_at = now
        self._last_tip = tip
        self._streak_count = 0
        return tip

    @property
    def active_tip(self) -> Optional[str]:
        return self._last_tip
