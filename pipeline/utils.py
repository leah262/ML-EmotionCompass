"""Shared helpers for HuggingFace score aggregation and label normalization."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

from pipeline.config import AUDIO_STRESS_ALIASES


def average_hf_scores(all_scores: Sequence[Sequence[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Average HuggingFace ``top_k=None`` outputs across chunks."""
    totals: Dict[str, float] = {}
    for score_list in all_scores:
        for entry in score_list:
            label = str(entry["label"])
            totals[label] = totals.get(label, 0.0) + float(entry["score"])

    n = float(len(all_scores))
    averaged = [{"label": k, "score": v / n} for k, v in totals.items()]
    averaged.sort(key=lambda d: d["score"], reverse=True)
    return averaged


def normalize_audio_for_stress(audio_output: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Map audio-model labels into the stress vocabulary used by ``feature_builder``."""
    normalized: List[Dict[str, Any]] = []
    for entry in audio_output:
        label = str(entry.get("label", "")).strip().lower()
        score = float(entry.get("score", 0.0))
        if label in AUDIO_STRESS_ALIASES:
            normalized.append({"label": "stress", "score": score})
        else:
            normalized.append({"label": label, "score": score})
    return normalized


def neutral_sentiment() -> List[List[Dict[str, Any]]]:
    return [[
        {"label": "LABEL_1", "score": 1.0},
        {"label": "LABEL_0", "score": 0.0},
        {"label": "LABEL_2", "score": 0.0},
    ]]
