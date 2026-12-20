"""Shared singleton lifecycle for the frozen DF-Arena 1B detector."""

from __future__ import annotations

import threading
from typing import Optional

from models.detector import VoiceDetector

_lock = threading.Lock()
_detector: Optional[VoiceDetector] = None


def init_detector() -> VoiceDetector:
    """Initialize and warm up the shared DF-Arena 1B detector exactly once."""
    global _detector
    with _lock:
        if _detector is None:
            _detector = VoiceDetector()
        return _detector


def get_detector() -> VoiceDetector:
    """Return the shared detector, initializing lazily if startup lifespan did not run."""
    if _detector is None:
        return init_detector()
    return _detector


# Eager startup singleton (also compatible with legacy `from models.shared import detector` imports)
detector = init_detector()
