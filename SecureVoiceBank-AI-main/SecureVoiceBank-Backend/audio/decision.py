"""Calibrated temporal aggregation, hysteresis, and decision engine.

Shared identically by Upload detection (`POST /api/detect`) and Live streaming
detection (`WS /ws/live-detect` and `POST /api/live-detect`) so identical audio
produces identical calibrated decisions without single-window flickering.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, asdict
import json
import os
from pathlib import Path
from typing import Optional

import numpy as np


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "calibration.json"

# Canonical decision labels
LABEL_LISTENING = "LISTENING"
LABEL_UNCERTAIN = "UNCERTAIN"
LABEL_HUMAN = "HUMAN"
LABEL_AI = "AI_GENERATED"

# Legacy UI compatibility verdicts (preserves History/Analytics/Dashboard without regression)
VERDICT_MAP = {
    LABEL_LISTENING: "LISTENING",
    LABEL_UNCERTAIN: "UNCERTAIN",
    LABEL_HUMAN: "GENUINE",
    LABEL_AI: "AI",
}


@dataclass(frozen=True)
class CalibrationConfig:
    threshold: float = 0.44
    uncertain_low: float = 0.405
    uncertain_high: float = 0.475
    hysteresis_margin: float = 0.08
    ema_alpha: float = 0.25
    median_window: int = 11
    min_voiced_seconds: float = 3.0
    resolve_uncertain_voiced_seconds: float = 5.0
    resolve_uncertain_min_windows: int = 3
    window_seconds: float = 4.0375
    hop_seconds: float = 1.0
    min_window_seconds: float = 2.0
    confirm_flip_windows: int = 3
    calibration_source: str = "default"

    @classmethod
    def load(cls, path: Optional[str | Path] = None) -> "CalibrationConfig":
        cfg_path = Path(path or os.getenv("SVB_CALIBRATION_PATH") or DEFAULT_CONFIG_PATH)
        if not cfg_path.exists():
            return cls()
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            return cls()
        fields = {k for k in cls.__dataclass_fields__.keys()}
        filtered = {k: v for k, v in raw.items() if k in fields}
        return cls(**filtered)

    def save(self, path: Optional[str | Path] = None) -> Path:
        cfg_path = Path(path or DEFAULT_CONFIG_PATH)
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return cfg_path


@dataclass
class DecisionSnapshot:
    label: str  # LISTENING | UNCERTAIN | HUMAN | AI_GENERATED
    verdict: str  # LISTENING | UNCERTAIN | GENUINE | AI
    ai_probability: float  # 0..1 aggregated calibrated probability
    genuine_probability: float  # 0..1
    confidence: float  # 0..1
    ema_probability: float
    median_probability: float
    last_window_probability: Optional[float]
    peak_ai_probability: float
    voiced_seconds: float
    min_voiced_seconds: float
    listening_progress: float  # 0..1
    windows_scored: int
    threshold: float
    uncertain_low: float
    uncertain_high: float
    hysteresis_margin: float
    reason: str

    def to_api_dict(self) -> dict:
        return {
            "label": self.label,
            "verdict": self.verdict,
            "ai_probability": round(self.ai_probability * 100.0, 2),
            "genuine_probability": round(self.genuine_probability * 100.0, 2),
            "confidence": round(self.confidence * 100.0, 2),
            "ema_ai_probability": round(self.ema_probability * 100.0, 2),
            "median_ai_probability": round(self.median_probability * 100.0, 2),
            "last_window_ai_probability": (
                round(self.last_window_probability * 100.0, 2)
                if self.last_window_probability is not None
                else None
            ),
            "maximum_ai_probability": round(self.peak_ai_probability * 100.0, 2),
            "voiced_seconds": round(self.voiced_seconds, 2),
            "min_voiced_seconds": round(self.min_voiced_seconds, 2),
            "listening_progress": round(self.listening_progress * 100.0, 1),
            "windows_analyzed": self.windows_scored,
            "threshold": round(self.threshold * 100.0, 2),
            "uncertain_band": [
                round(self.uncertain_low * 100.0, 2),
                round(self.uncertain_high * 100.0, 2),
            ],
            "hysteresis_margin": round(self.hysteresis_margin * 100.0, 2),
            "reason": self.reason,
        }


class TemporalDecisionEngine:
    """Temporal smoother + hysteresis state machine for live and upload scoring."""

    def __init__(self, config: Optional[CalibrationConfig] = None):
        self.config = config or CalibrationConfig.load()
        self.reset()

    def reset(self) -> None:
        self._scores: list[float] = []
        self._recent: deque[float] = deque(maxlen=max(1, int(self.config.median_window)))
        self._ema: Optional[float] = None
        self._locked_label: Optional[str] = None
        self._opposite_streak: int = 0
        self._voiced_seconds: float = 0.0

    def update_voiced_only(self, voiced_seconds: float) -> DecisionSnapshot:
        """Update accumulated voiced duration without a new window score."""
        self._voiced_seconds = max(self._voiced_seconds, float(voiced_seconds))
        return self.current_snapshot()

    def update(self, window_ai_prob: float, voiced_seconds: float) -> DecisionSnapshot:
        """Ingest one new window AI probability in [0, 1] and updated voiced duration."""
        p = float(np.clip(window_ai_prob, 0.0, 1.0))
        self._voiced_seconds = max(self._voiced_seconds, float(voiced_seconds))
        self._scores.append(p)
        self._recent.append(p)

        if self._ema is None:
            self._ema = p
        else:
            alpha = float(self.config.ema_alpha)
            self._ema = alpha * p + (1.0 - alpha) * self._ema

        return self.current_snapshot(force_resolve=False)

    def finalize(self) -> DecisionSnapshot:
        """Produce final converged decision (used by Upload and on Live Stop)."""
        return self.current_snapshot(force_resolve=True)

    def _compute_aggregate(self) -> tuple[float, float, float]:
        if not self._scores:
            return 0.0, 0.0, 0.0
        ema = float(self._ema if self._ema is not None else self._scores[-1])
        med = float(np.median(list(self._recent)))
        # Combine EMA + rolling median for fast convergence + single-window outlier immunity.
        # For upload / finalized sessions with >=2 windows, blend full-session median and EMA cleanly.
        agg = 0.5 * ema + 0.5 * med
        return ema, med, float(np.clip(agg, 0.0, 1.0))

    def current_snapshot(self, *, force_resolve: bool = False) -> DecisionSnapshot:
        cfg = self.config
        n_win = len(self._scores)
        voiced = self._voiced_seconds
        progress = float(np.clip(voiced / max(cfg.min_voiced_seconds, 1e-6), 0.0, 1.0))

        # Gate 1: Minimum voiced audio before any verdict (unless finalize with >= min_window_seconds)
        min_req = cfg.min_window_seconds if force_resolve else cfg.min_voiced_seconds
        if n_win == 0 or voiced < min_req:
            return DecisionSnapshot(
                label=LABEL_LISTENING,
                verdict=VERDICT_MAP[LABEL_LISTENING],
                ai_probability=0.0,
                genuine_probability=1.0,
                confidence=0.0,
                ema_probability=0.0,
                median_probability=0.0,
                last_window_probability=None,
                peak_ai_probability=0.0,
                voiced_seconds=voiced,
                min_voiced_seconds=cfg.min_voiced_seconds,
                listening_progress=progress,
                windows_scored=n_win,
                threshold=cfg.threshold,
                uncertain_low=cfg.uncertain_low,
                uncertain_high=cfg.uncertain_high,
                hysteresis_margin=cfg.hysteresis_margin,
                reason=f"Listening... collected {voiced:.1f}s / {cfg.min_voiced_seconds:.1f}s of voiced speech.",
            )

        ema, med, agg = self._compute_aggregate()
        last_p = self._scores[-1]
        peak_p = float(max(self._scores))

        # Narrow uncertainty band: only active before enough speech has accumulated
        can_be_uncertain = (
            not force_resolve
            and voiced < cfg.resolve_uncertain_voiced_seconds
            and n_win < cfg.resolve_uncertain_min_windows
        )

        # Hysteresis + multi-window flip confirmation
        if self._locked_label is None:
            if can_be_uncertain and (cfg.uncertain_low <= agg <= cfg.uncertain_high):
                label = LABEL_UNCERTAIN
                reason = (
                    f"Score {agg*100:.1f}% is inside narrow uncertain band "
                    f"[{cfg.uncertain_low*100:.1f}%, {cfg.uncertain_high*100:.1f}%]; gathering more speech."
                )
            elif agg >= cfg.threshold:
                label = LABEL_AI
                self._locked_label = LABEL_AI
                self._opposite_streak = 0
                reason = f"Smoothed AI probability {agg*100:.1f}% >= calibrated threshold {cfg.threshold*100:.1f}%."
            else:
                label = LABEL_HUMAN
                self._locked_label = LABEL_HUMAN
                self._opposite_streak = 0
                reason = f"Smoothed AI probability {agg*100:.1f}% < calibrated threshold {cfg.threshold*100:.1f}%."
        else:
            # Already locked to HUMAN or AI_GENERATED -> require crossing hysteresis band AND consecutive confirmation
            if self._locked_label == LABEL_AI:
                flip_bound = max(0.0, cfg.threshold - cfg.hysteresis_margin)
                if last_p < cfg.threshold:
                    self._opposite_streak += 1
                else:
                    self._opposite_streak = 0

                if agg <= flip_bound and (
                    self._opposite_streak >= cfg.confirm_flip_windows or force_resolve
                ):
                    self._locked_label = LABEL_HUMAN
                    self._opposite_streak = 0
                    label = LABEL_HUMAN
                    reason = (
                        f"Converged to HUMAN: smoothed AI {agg*100:.1f}% fell below "
                        f"hysteresis floor {flip_bound*100:.1f}%."
                    )
                else:
                    label = LABEL_AI
                    reason = f"Sustained AI_GENERATED (smoothed {agg*100:.1f}%, threshold {cfg.threshold*100:.1f}%)."
            else:
                flip_bound = min(1.0, cfg.threshold + cfg.hysteresis_margin)
                if last_p >= cfg.threshold:
                    self._opposite_streak += 1
                else:
                    self._opposite_streak = 0

                if agg >= flip_bound and (
                    self._opposite_streak >= cfg.confirm_flip_windows or force_resolve
                ):
                    self._locked_label = LABEL_AI
                    self._opposite_streak = 0
                    label = LABEL_AI
                    reason = (
                        f"Converged to AI_GENERATED: smoothed AI {agg*100:.1f}% exceeded "
                        f"hysteresis ceiling {flip_bound*100:.1f}%."
                    )
                else:
                    label = LABEL_HUMAN
                    reason = f"Sustained HUMAN (smoothed {agg*100:.1f}%, threshold {cfg.threshold*100:.1f}%)."

        # On finalize(), guarantee UNCERTAIN resolves decisively if enough windows/speech exist
        if force_resolve and label == LABEL_UNCERTAIN:
            label = LABEL_AI if agg >= cfg.threshold else LABEL_HUMAN
            self._locked_label = label
            reason = f"Final converged verdict at threshold {cfg.threshold*100:.1f}% (smoothed {agg*100:.1f}%)."

        if label == LABEL_AI:
            confidence = agg
        elif label == LABEL_HUMAN:
            confidence = 1.0 - agg
        else:
            # Distance from boundary scaled down in uncertain zone
            confidence = 0.5 + abs(agg - cfg.threshold)

        return DecisionSnapshot(
            label=label,
            verdict=VERDICT_MAP[label],
            ai_probability=agg,
            genuine_probability=1.0 - agg,
            confidence=float(np.clip(confidence, 0.0, 1.0)),
            ema_probability=ema,
            median_probability=med,
            last_window_probability=last_p,
            peak_ai_probability=peak_p,
            voiced_seconds=voiced,
            min_voiced_seconds=cfg.min_voiced_seconds,
            listening_progress=progress,
            windows_scored=n_win,
            threshold=cfg.threshold,
            uncertain_low=cfg.uncertain_low,
            uncertain_high=cfg.uncertain_high,
            hysteresis_margin=cfg.hysteresis_margin,
            reason=reason,
        )
