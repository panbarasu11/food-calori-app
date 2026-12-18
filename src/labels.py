"""Canonical food-label spelling shared by dataset preparation and inference."""

from __future__ import annotations

import re


LABEL_ALIASES = {
    "burger": "hamburger",
    "hamburger": "hamburger",
    "cholebhature": "chole_bhature",
    "chole_bhatura": "chole_bhature",
    "kathiroll": "kaathi_rolls",
    "kaathi_roll": "kaathi_rolls",
    "panipuri": "paani_puri",
    "pani_puri": "paani_puri",
    "pavbhaji": "pav_bhaji",
    "pakora": "pakode",
    "pakoda": "pakode",
    "steamed_momo": "momos",
    "momo": "momos",
}


def canonicalize_label(value: str) -> str:
    """Normalize spelling and separators, applying only explicit dish synonyms."""
    normalized = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
    if not normalized:
        raise ValueError(f"Dataset label is empty after normalization: {value!r}")
    return LABEL_ALIASES.get(normalized, normalized)
