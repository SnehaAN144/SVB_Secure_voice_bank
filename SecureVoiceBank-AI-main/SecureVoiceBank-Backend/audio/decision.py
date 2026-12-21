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
    upload_threshold: Optional[float] = None
    live_threshold: Optional[float] = None
    replay_threshold: Optional[float] = None
    replay_rule: Optional[dict] = None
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
    live_hop_seconds: Optional[float] = None
    live_contiguous_windows: bool = True
    min_window_voiced_seconds: float = 3.0
    min_window_seconds: float = 2.0
    confirm_flip_windows: int = 3
    calibration_source: str = "default"
    # Capture quality & evidence-based enhancement configuration
    enhancement_mode: str = "none"  # none | highpass_dc | stationary_spectral_gate | mmse_lsa
    enhancement_snr_threshold_db: float = 13.5
    enhancement_snr_transition_db: float = 4.0
    enhancement_min_flatness: float = 0.0
    enhancement_min_bandwidth_hz: float = 6800.0
    browser_dsp: Optional[dict] = None
    quality_weighting_enabled: bool = True
    quality_low_threshold: float = 0.72
    quality_uncertain_widen_max: float = 0.06
    best_segment_snr_spread_db: float = 4.0
    best_segment_boost: float = 1.75

    def get_live_hop_seconds(self) -> float:
        """Return configured live hop (LIVE_HOP_SECONDS env var > live_hop_seconds > hop_seconds)."""
        env_raw = os.getenv("LIVE_HOP_SECONDS")
        if env_raw is not None and env_raw.strip() != "":
            try:
                val = float(env_raw.strip())
                if 0.25 <= val <= 10.0:
                    return val
            except ValueError:
                pass
        if self.live_hop_seconds is not None:
            val = float(self.live_hop_seconds)
            if 0.25 <= val <= 10.0:
                return val
        return float(self.hop_seconds)

    def for_mode(self, mode: str = "live") -> "CalibrationConfig":
        """Return a mode-specific config when separate upload/live thresholds are configured."""
        m = (mode or "live").lower().strip()
        target_t = self.threshold
        if m == "upload" and self.upload_threshold is not None:
            target_t = float(self.upload_threshold)
        elif m == "live" and self.live_threshold is not None:
            target_t = float(self.live_threshold)
        if abs(target_t - self.threshold) < 1e-9:
            return self
        half_band = max(0.01, 0.5 * (self.uncertain_high - self.uncertain_low))
        return CalibrationConfig(
            threshold=target_t,
            upload_threshold=self.upload_threshold,
            live_threshold=self.live_threshold,
            replay_threshold=self.replay_threshold,
            replay_rule=self.replay_rule,
            uncertain_low=round(max(0.0, target_t - half_band), 4),
            uncertain_high=round(min(1.0, target_t + half_band), 4),
            hysteresis_margin=self.hysteresis_margin,
            ema_alpha=self.ema_alpha,
            median_window=self.median_window,
            min_voiced_seconds=self.min_voiced_seconds,
            resolve_uncertain_voiced_seconds=self.resolve_uncertain_voiced_seconds,
            resolve_uncertain_min_windows=self.resolve_uncertain_min_windows,
            window_seconds=self.window_seconds,
            hop_seconds=self.hop_seconds,
            live_hop_seconds=self.live_hop_seconds,
            live_contiguous_windows=self.live_contiguous_windows,
            min_window_voiced_seconds=self.min_window_voiced_seconds,
            min_window_seconds=self.min_window_seconds,
            confirm_flip_windows=self.confirm_flip_windows,
            calibration_source=self.calibration_source,
            enhancement_mode=self.enhancement_mode,
            enhancement_snr_threshold_db=self.enhancement_snr_threshold_db,
            enhancement_snr_transition_db=self.enhancement_snr_transition_db,
            enhancement_min_flatness=self.enhancement_min_flatness,
            enhancement_min_bandwidth_hz=self.enhancement_min_bandwidth_hz,
            browser_dsp=self.browser_dsp,
            quality_weighting_enabled=self.quality_weighting_enabled,
            quality_low_threshold=self.quality_low_threshold,
            quality_uncertain_widen_max=self.quality_uncertain_widen_max,
            best_segment_snr_spread_db=self.best_segment_snr_spread_db,
            best_segment_boost=self.best_segment_boost,
        )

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
    quality_score: float = 1.0
    quality_reason: str = "OK"
    quality_message: Optional[str] = None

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
            "quality_score": round(self.quality_score * 100.0, 1),
            "quality_reason": self.quality_reason,
            "quality_message": self.quality_message,
            "reason": self.reason,
        }


def _weighted_median(values: list[float], weights: list[float]) -> float:
    """Compute weighted median; equals exact numpy median when all weights are equal."""
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    w = np.asarray(weights, dtype=np.float64)
    if float(np.max(w) - np.min(w)) < 1e-9 or float(np.sum(w)) <= 0.0:
        return float(np.median(values))
    v = np.asarray(values, dtype=np.float64)
    order = np.argsort(v)
    v_sorted = v[order]
    w_sorted = w[order]
    cum = np.cumsum(w_sorted) / float(np.sum(w_sorted))
    idx = int(np.searchsorted(cum, 0.5))
    idx = min(max(idx, 0), v_sorted.size - 1)
    return float(v_sorted[idx])


class TemporalDecisionEngine:
    """Quality-weighted temporal smoother + hysteresis state machine for live and upload scoring."""

    def __init__(self, config: Optional[CalibrationConfig] = None):
        self.config = config or CalibrationConfig.load()
        self.reset()

    def reset(self) -> None:
        self._scores: list[float] = []
        # Each entry in _recent: (ai_prob, quality_weight, quality_score, snr_db)
        self._recent: deque[tuple[float, float, float, float]] = deque(
            maxlen=max(1, int(self.config.median_window))
        )
        self._ema: Optional[float] = None
        self._locked_label: Optional[str] = None
        self._opposite_streak: int = 0
        self._last_reason: str = ""
        self._voiced_seconds: float = 0.0
        self._latest_quality_score: float = 1.0
        self._latest_quality_reason: str = "OK"
        self._latest_quality_message: Optional[str] = None

    def update_voiced_only(
        self,
        voiced_seconds: float,
        *,
        quality_score: Optional[float] = None,
        quality_reason: Optional[str] = None,
        quality_message: Optional[str] = None,
    ) -> DecisionSnapshot:
        """Update accumulated voiced duration & active quality feedback without mutating hysteresis streak."""
        self._voiced_seconds = max(self._voiced_seconds, float(voiced_seconds))
        if quality_score is not None:
            self._latest_quality_score = float(np.clip(quality_score, 0.0, 1.0))
        if quality_reason is not None:
            self._latest_quality_reason = str(quality_reason)
        if quality_message is not None:
            self._latest_quality_message = str(quality_message)
        return self.current_snapshot(force_resolve=False)

    def update(
        self,
        window_ai_prob: float,
        voiced_seconds: float,
        *,
        quality_weight: float = 1.0,
        quality_score: float = 1.0,
        snr_db: float = 25.0,
        quality_reason: str = "OK",
        quality_message: Optional[str] = None,
    ) -> DecisionSnapshot:
        """Ingest one passing window AI probability in [0, 1] with its capture quality metadata."""
        p = float(np.clip(window_ai_prob, 0.0, 1.0))
        qw = float(np.clip(quality_weight, 0.05, 1.0)) if self.config.quality_weighting_enabled else 1.0
        qs = float(np.clip(quality_score, 0.0, 1.0))
        self._voiced_seconds = max(self._voiced_seconds, float(voiced_seconds))
        self._latest_quality_score = qs
        self._latest_quality_reason = str(quality_reason or "OK")
        self._latest_quality_message = quality_message

        self._scores.append(p)
        self._recent.append((p, qw, qs, float(snr_db)))

        if self._ema is None:
            self._ema = p
        else:
            alpha = float(self.config.ema_alpha)
            # Clean windows (qw=1.0) use exact alpha; noisy windows have reduced influence on EMA
            alpha_eff = float(np.clip(alpha * qw, 0.05, 0.50))
            self._ema = alpha_eff * p + (1.0 - alpha_eff) * self._ema

        self._advance_live_state()
        return self.current_snapshot(force_resolve=False)

    def finalize(self) -> DecisionSnapshot:
        """Produce final converged decision following the smoothed, quality-weighted score."""
        return self.current_snapshot(force_resolve=True)

    def _effective_uncertain_band(self) -> tuple[float, float, float]:
        """Return ``(uncertain_low, uncertain_high, mean_recent_quality)``."""
        cfg = self.config
        if not self._recent:
            q_avg = self._latest_quality_score
        else:
            q_avg = float(np.mean([item[2] for item in self._recent]))

        if cfg.quality_weighting_enabled and q_avg < cfg.quality_low_threshold:
            extra = min(
                float(cfg.quality_uncertain_widen_max),
                (cfg.quality_low_threshold - q_avg) * 0.16,
            )
        else:
            extra = 0.0

        u_low = max(0.02, cfg.uncertain_low - extra)
        u_high = min(0.98, cfg.uncertain_high + extra)
        return u_low, u_high, float(np.clip(q_avg, 0.0, 1.0))

    def _compute_aggregate(self) -> tuple[float, float, float]:
        if not self._scores:
            return 0.0, 0.0, 0.0
        ema = float(self._ema if self._ema is not None else self._scores[-1])
        items = list(self._recent)
        probs = [x[0] for x in items]
        weights = [x[1] for x in items]
        snrs = [x[3] for x in items]

        # Best-segment preference: when >=4 windows exist with real SNR spread,
        # boost the cleanest top-half SNR segments over noisy windows.
        if (
            self.config.quality_weighting_enabled
            and len(items) >= 4
            and (max(snrs) - min(snrs)) >= self.config.best_segment_snr_spread_db
        ):
            snr_med = float(np.median(snrs))
            weights = [
                w * (self.config.best_segment_boost if snr >= snr_med else 1.0)
                for w, snr in zip(weights, snrs)
            ]

        med = _weighted_median(probs, weights)
        agg = 0.5 * ema + 0.5 * med
        return ema, med, float(np.clip(agg, 0.0, 1.0))

    def _advance_live_state(self) -> None:
        """Update hysteresis state ONCE per newly scored window.

        Design invariants:
        - Hysteresis prevents single-window flickering near the threshold during live streaming.
        - Window 1 can NEVER permanently override later smoothed evidence: once the smoothed
          (aggregated) score remains on the opposite side of ``threshold`` for
          ``confirm_flip_windows`` consecutive windows (or crosses the hysteresis bound for
          >=2 consecutive windows), the live label transitions to match the smoothed score.
        """
        cfg = self.config
        n_win = len(self._scores)
        voiced = self._voiced_seconds
        if n_win == 0 or voiced < cfg.min_voiced_seconds:
            return

        _, _, agg = self._compute_aggregate()
        u_low, u_high, _ = self._effective_uncertain_band()
        desired = LABEL_AI if agg >= cfg.threshold else LABEL_HUMAN

        can_be_uncertain = (
            voiced < cfg.resolve_uncertain_voiced_seconds
            and n_win < cfg.resolve_uncertain_min_windows
        )

        if self._locked_label is None:
            if can_be_uncertain and (u_low <= agg <= u_high):
                self._last_reason = (
                    f"Score {agg*100:.1f}% is inside uncertain band "
                    f"[{u_low*100:.1f}%, {u_high*100:.1f}%]; gathering cleaner speech."
                )
                return
            self._locked_label = desired
            self._opposite_streak = 0
            cmp_op = ">=" if desired == LABEL_AI else "<"
            self._last_reason = (
                f"Smoothed AI probability {agg*100:.1f}% {cmp_op} calibrated threshold {cfg.threshold*100:.1f}%."
            )
            return

        if desired == self._locked_label:
            self._opposite_streak = 0
            self._last_reason = (
                f"Sustained {self._locked_label} (smoothed {agg*100:.1f}%, threshold {cfg.threshold*100:.1f}%)."
            )
            return

        # Smoothed aggregate is on the opposite side of threshold from current locked label.
        self._opposite_streak += 1
        if self._locked_label == LABEL_AI:
            flip_bound = max(0.0, cfg.threshold - cfg.hysteresis_margin)
            crossed_hysteresis = agg <= flip_bound
        else:
            flip_bound = min(1.0, cfg.threshold + cfg.hysteresis_margin)
            crossed_hysteresis = agg >= flip_bound

        confirm_fast = min(2, max(1, int(cfg.confirm_flip_windows)))
        confirm_sustained = max(1, int(cfg.confirm_flip_windows))

        if (crossed_hysteresis and self._opposite_streak >= confirm_fast) or (
            self._opposite_streak >= confirm_sustained
        ):
            self._locked_label = desired
            self._opposite_streak = 0
            if crossed_hysteresis:
                bound_name = "hysteresis floor" if desired == LABEL_HUMAN else "hysteresis ceiling"
                self._last_reason = (
                    f"Converged to {desired}: smoothed AI {agg*100:.1f}% crossed "
                    f"{bound_name} {flip_bound*100:.1f}%."
                )
            else:
                self._last_reason = (
                    f"Converged to {desired}: smoothed AI {agg*100:.1f}% remained on the "
                    f"{desired} side of threshold {cfg.threshold*100:.1f}% for {confirm_sustained} windows."
                )
        else:
            self._last_reason = (
                f"Holding {self._locked_label} pending confirmation "
                f"({self._opposite_streak}/{confirm_sustained} windows, smoothed {agg*100:.1f}%)."
            )

    def current_snapshot(self, *, force_resolve: bool = False) -> DecisionSnapshot:
        cfg = self.config
        n_win = len(self._scores)
        voiced = self._voiced_seconds
        progress = float(np.clip(voiced / max(cfg.min_voiced_seconds, 1e-6), 0.0, 1.0))
        u_low, u_high, q_avg = self._effective_uncertain_band()

        # Gate 1: Minimum voiced audio & at least 1 quality-passing window before any verdict
        min_req = cfg.min_window_seconds if force_resolve else cfg.min_voiced_seconds
        if n_win == 0 or voiced < min_req:
            if self._latest_quality_reason not in ("OK", "NO_SPEECH") and self._latest_quality_message:
                listen_reason = f"Listening... {self._latest_quality_message}"
            else:
                listen_reason = (
                    f"Listening... collected {voiced:.1f}s / {cfg.min_voiced_seconds:.1f}s of clean voiced speech."
                )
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
                uncertain_low=u_low,
                uncertain_high=u_high,
                hysteresis_margin=cfg.hysteresis_margin,
                reason=listen_reason,
                quality_score=q_avg,
                quality_reason=self._latest_quality_reason,
                quality_message=self._latest_quality_message,
            )

        ema, med, agg = self._compute_aggregate()
        last_p = self._scores[-1]
        peak_p = float(max(self._scores))

        if force_resolve:
            # Final converged verdict ALWAYS follows the smoothed, quality-weighted score.
            label = LABEL_AI if agg >= cfg.threshold else LABEL_HUMAN
            self._locked_label = label
            self._opposite_streak = 0
            cmp_op = ">=" if label == LABEL_AI else "<"
            reason = (
                f"Final converged verdict {label}: smoothed AI {agg*100:.1f}% {cmp_op} "
                f"calibrated threshold {cfg.threshold*100:.1f}%."
            )
        else:
            if self._locked_label is None:
                can_be_uncertain = (
                    voiced < cfg.resolve_uncertain_voiced_seconds
                    and n_win < cfg.resolve_uncertain_min_windows
                )
                if can_be_uncertain and (u_low <= agg <= u_high):
                    label = LABEL_UNCERTAIN
                    reason = self._last_reason or (
                        f"Score {agg*100:.1f}% is inside uncertain band "
                        f"[{u_low*100:.1f}%, {u_high*100:.1f}%]; gathering cleaner speech."
                    )
                else:
                    label = LABEL_AI if agg >= cfg.threshold else LABEL_HUMAN
                    self._locked_label = label
                    self._opposite_streak = 0
                    cmp_op = ">=" if label == LABEL_AI else "<"
                    reason = (
                        f"Smoothed AI probability {agg*100:.1f}% {cmp_op} "
                        f"calibrated threshold {cfg.threshold*100:.1f}%."
                    )
            else:
                label = self._locked_label
                reason = self._last_reason or (
                    f"Sustained {label} (smoothed {agg*100:.1f}%, threshold {cfg.threshold*100:.1f}%)."
                )

        if label == LABEL_AI:
            raw_conf = agg
        elif label == LABEL_HUMAN:
            raw_conf = 1.0 - agg
        else:
            raw_conf = 0.5 + abs(agg - cfg.threshold)

        # Scale displayed confidence honestly when audio quality is degraded
        if cfg.quality_weighting_enabled and q_avg < 0.85 and label in (LABEL_AI, LABEL_HUMAN):
            confidence = raw_conf * (0.65 + 0.35 * q_avg)
            if self._latest_quality_reason != "OK":
                reason = f"{reason} (Capture quality: {self._latest_quality_reason}; confidence adjusted.)"
        else:
            confidence = raw_conf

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
            uncertain_low=u_low,
            uncertain_high=u_high,
            hysteresis_margin=cfg.hysteresis_margin,
            reason=reason,
            quality_score=q_avg,
            quality_reason=self._latest_quality_reason,
            quality_message=self._latest_quality_message,
        )
