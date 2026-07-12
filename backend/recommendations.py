"""Actionable coaching tips when a social state repeats with high confidence."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Shown when the same state stays dominant for several high-confidence frames.
STATE_RECOMMENDATIONS: Dict[str, List[str]] = {
    "Bored": [
        "Try making the conversation more interesting — add a story, joke, or concrete example.",
        "Change the topic to something they care about, or ask what they'd rather discuss.",
        "Invite them in with an open question instead of a long monologue.",
        "Speed up the pace: shorter points, more interaction, less lecturing.",
    ],
    "Engaged": [
        "Great — keep this energy. Continue the current thread while it's working.",
        "Deepen the topic with a follow-up question while attention is high.",
        "Acknowledge their focus: summarize together and move to the next clear step.",
    ],
    "Interested": [
        "They're leaning in — share more detail or a hands-on example now.",
        "Ask what part interests them most and expand on that.",
        "Offer a next step (demo, resource, or plan) while curiosity is strong.",
    ],
    "Uncomfortable": [
        "Slow down and check in: 'Does this pace feel okay?'",
        "Switch to a lighter or safer topic and give them space to respond.",
        "Reduce pressure — shorter questions, softer tone, offer a short break.",
        "Avoid pushing for answers; listen more and validate how they feel.",
    ],
}


@dataclass
class RecommendationTracker:
    """Fires a tip when one state repeats with high confidence (max once / 30s)."""

    min_repeats: int = 5
    min_confidence: float = 0.65
    cooldown_seconds: float = 30.0

    _streak_state: Optional[str] = None
    _streak_count: int = 0
    _tip_index: Dict[str, int] = field(default_factory=dict)
    _last_tip_at: float = 0.0
    _last_tip: Optional[str] = None

    def update(self, state: str, confidence: float) -> Optional[str]:
        """Return a *new* tip only when earned; otherwise None (UI keeps last tip)."""
        now = time.time()

        if confidence < self.min_confidence:
            self._streak_state = None
            self._streak_count = 0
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


class RecommendationRegistry:
    def __init__(self) -> None:
        self._sessions: Dict[str, RecommendationTracker] = {}

    def get(self, session_id: str) -> RecommendationTracker:
        if session_id not in self._sessions:
            self._sessions[session_id] = RecommendationTracker()
        return self._sessions[session_id]
