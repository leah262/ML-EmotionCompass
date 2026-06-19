"""In-memory analytics store for dashboard endpoints."""

from __future__ import annotations

import time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List

from config import FEATURE_NAMES, STATE_NAMES


@dataclass
class AnalyticsStore:
    max_events: int = 500
    events: Deque[Dict[str, Any]] = field(default_factory=deque)
    state_counts: Counter = field(default_factory=Counter)
    feature_sums: Dict[str, float] = field(default_factory=lambda: {n: 0.0 for n in FEATURE_NAMES})
    total_frames: int = 0

    def __post_init__(self) -> None:
        self.events = deque(maxlen=self.max_events)
        self.state_counts = Counter()
        self.feature_sums = {n: 0.0 for n in FEATURE_NAMES}

    def record(
        self,
        session_id: str,
        features: Dict[str, float],
        raw_state: str,
        smoothed_state: str,
        confidence: float,
        insight: str | None = None,
    ) -> None:
        self.total_frames += 1
        self.state_counts[smoothed_state] += 1
        for name in FEATURE_NAMES:
            self.feature_sums[name] += float(features.get(name, 0.0))

        event = {
            "timestamp": time.time(),
            "session_id": session_id,
            "features": features,
            "raw_state": raw_state,
            "smoothed_state": smoothed_state,
            "confidence": confidence,
            "insight": insight,
        }
        self.events.appendleft(event)

    def snapshot(self) -> Dict[str, Any]:
        avg_features = {
            name: (self.feature_sums[name] / self.total_frames if self.total_frames else 0.0)
            for name in FEATURE_NAMES
        }
        return {
            "total_frames": self.total_frames,
            "state_distribution": {s: self.state_counts.get(s, 0) for s in STATE_NAMES},
            "average_features": avg_features,
            "recent_events": list(self.events)[:50],
        }
