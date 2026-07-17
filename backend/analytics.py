"""In-memory analytics store for dashboard endpoints."""

from __future__ import annotations

import time
import threading
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List

from config import FEATURE_NAMES, STATE_NAMES


@dataclass
class AnalyticsStore:
    max_events: int = 500
    events: Deque[Dict[str, Any]] = field(default_factory=deque)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    def __post_init__(self) -> None:
        self.events = deque(maxlen=self.max_events)

    def record(
        self,
        session_id: str,
        features: Dict[str, float],
        raw_state: str,
        smoothed_state: str,
        confidence: float,
        insight: str | None = None,
    ) -> None:
        event = {
            "timestamp": time.time(),
            "session_id": session_id,
            "features": features,
            "raw_state": raw_state,
            "smoothed_state": smoothed_state,
            "confidence": confidence,
            "insight": insight,
        }
        with self._lock:
            self.events.appendleft(event)

    def snapshot(self, session_id: str) -> Dict[str, Any]:
        """Return only one authenticated caller's bounded session history."""
        with self._lock:
            session_events = [
                event for event in self.events if event["session_id"] == session_id
            ]
        state_counts = Counter(
            event["smoothed_state"] for event in session_events
        )
        avg_features = {
            name: (
                sum(float(event["features"].get(name, 0.0)) for event in session_events)
                / len(session_events)
                if session_events
                else 0.0
            )
            for name in FEATURE_NAMES
        }
        return {
            "total_frames": len(session_events),
            "state_distribution": {
                state: state_counts.get(state, 0) for state in STATE_NAMES
            },
            "average_features": avg_features,
            "recent_events": session_events[:50],
        }
