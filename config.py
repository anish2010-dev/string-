"""Configuration loading and persistence for AirGuitar AI."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any


DEFAULT_SETTINGS: dict[str, Any] = {
    "camera_index": 0,
    "frame_width": 1280,
    "frame_height": 720,
    "mirror": True,
    "smoothing_factor": 0.35,
    "detection_confidence": 0.6,
    "tracking_confidence": 0.6,
    "touch_threshold_px": 38,
    "pinch_threshold_px": 42,
    "swipe_threshold_px_per_sec": 1400,
    "pinch_cooldown_sec": 0.18,
    "swipe_cooldown_sec": 0.32,
    "note_cooldown_sec": 0.08,
    "string_flash_sec": 0.24,
    "volume": 0.75,
    "default_chord": "E",
    "audio_folder": "sounds",
}


def load_settings(path: Path) -> dict[str, Any]:
    """Load settings from disk, creating a default file if needed."""

    settings = deepcopy(DEFAULT_SETTINGS)
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                settings.update(loaded)
        except (OSError, json.JSONDecodeError):
            pass

    save_settings(path, settings)
    return settings


def save_settings(path: Path, settings: dict[str, Any]) -> None:
    """Persist settings with a stable JSON layout."""

    path.write_text(
        json.dumps(settings, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
