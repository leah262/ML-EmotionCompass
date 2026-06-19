"""DAiSEE label CSV normalization and social-state mapping."""

from __future__ import annotations

import pandas as pd


def map_daisee_to_social_state(
    boredom: int,
    engagement: int,
    confusion: int,
    frustration: int,
) -> str:
    """Map DAiSEE intensity scores (0..3) to one of ``train.STATE_NAMES``."""
    scores = {
        "Bored": int(boredom),
        "Engaged": int(engagement),
        "Anxious": int(confusion),
        "Defensive": int(frustration),
    }
    primary = max(scores, key=scores.get)
    intensity = scores[primary]

    if primary == "Engaged":
        if intensity >= 3:
            return "Excited"
        if intensity == 2:
            return "Interested"
        return "Engaged"
    if primary == "Bored":
        return "Bored"
    if primary == "Anxious":
        return "Anxious" if intensity >= 2 else "Uncomfortable"
    return "Defensive" if intensity >= 2 else "Uncomfortable"


def normalize_labels_df(df: pd.DataFrame) -> pd.DataFrame:
    """Accept common DAiSEE CSV column variants."""
    rename = {}
    for col in df.columns:
        key = col.strip().lower().replace(" ", "_")
        if key in {"clipid", "clip_id", "video_id", "videoid"}:
            rename[col] = "clip_id"
        elif key == "boredom":
            rename[col] = "boredom"
        elif key == "engagement":
            rename[col] = "engagement"
        elif key == "confusion":
            rename[col] = "confusion"
        elif key == "frustration":
            rename[col] = "frustration"

    out = df.rename(columns=rename)
    required = {"clip_id", "boredom", "engagement", "confusion", "frustration"}
    missing = required - set(out.columns)
    if missing:
        raise ValueError(f"Labels CSV missing columns: {sorted(missing)}")

    out["clip_id"] = out["clip_id"].astype(str).str.strip()
    return out
