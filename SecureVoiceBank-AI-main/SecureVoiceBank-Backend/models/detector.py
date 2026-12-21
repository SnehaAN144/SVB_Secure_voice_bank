"""Frozen DF-Arena 1B voice deepfake detector with sliding windows, OOM/CPU fallback,
calibrated temporal aggregation, and structured telemetry.

IMPORTANT: Model weights are NEVER modified or retrained. Inference always runs
in ``eval()`` mode under ``torch.inference_mode()``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from transformers import pipeline

from audio.decision import CalibrationConfig, TemporalDecisionEngine
from audio.loader import normalize_window_rms

logger = logging.getLogger("securevoicebank.detection")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_ID = "Speech-Arena-2025/DF_Arena_1B_V_1"

SAMPLE_RATE = 16000

# DF-Arena 1B native window length: 64,600 samples (~4.0375 s @ 16 kHz)
WINDOW_SAMPLES = 64600

# 1.0 s sliding hop (75% overlap) shared by Upload and Live streaming
HOP_SAMPLES = 16000

# Never score chunks shorter than 2.0 seconds (32,000 samples)
MIN_WINDOW_SAMPLES = 32000

# Backward-compatible export for any legacy callers
MIN_AUDIO_SAMPLES = MIN_WINDOW_SAMPLES

DEBUG_AUDIO_DIR = Path(__file__).resolve().parent.parent / "debug_audio"


def tile_pad_audio(audio: np.ndarray, target_len: int = WINDOW_SAMPLES) -> np.ndarray:
    """Repeat-pad short audio (>=2 s) to DF-Arena's native length with a 10 ms Hann crossfade.

    Matches DF-Arena's native ``AntispoofingFeatureExtractor.pad()`` tiling behavior
    instead of zero-padding (which injects 76.6%-spoof digital silence).
    """
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    n = x.size
    if n == 0:
        raise ValueError("Cannot pad empty audio.")
    if n >= target_len:
        return x[:target_len].astype(np.float32, copy=False)

    fade = min(160, n // 4)  # 10 ms crossfade @ 16 kHz
    out = x.copy()
    while out.size < target_len:
        if fade > 1:
            t = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            # Smooth equal-power crossfade at repeat seam
            w_out = np.cos(0.5 * math.pi * t)
            w_in = np.sin(0.5 * math.pi * t)
            seam = out[-fade:] * w_out + x[:fade] * w_in
            out = np.concatenate([out[:-fade], seam, x[fade:]])
        else:
            out = np.concatenate([out, x])
    return out[:target_len].astype(np.float32, copy=False)


def create_sliding_windows(
    audio_16k: np.ndarray,
    *,
    window_samples: int = WINDOW_SAMPLES,
    hop_samples: int = HOP_SAMPLES,
    min_window_samples: int = MIN_WINDOW_SAMPLES,
) -> list[dict]:
    """Slice 16 kHz voiced speech into overlapping 4.0375 s windows at 1.0 s hop.

    - Never scores chunks shorter than ``min_window_samples`` (2.0 s).
    - If ``min_window_samples <= len < window_samples``, returns one tile-padded window.
    - If ``len >= window_samples``, every window contains 100% real speech (zero padding),
      including a final tail-aligned window when >=0.5 s of voiced speech remains uncovered.
    """
    arr = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    n = arr.size
    if n < min_window_samples:
        return []

    if n < window_samples:
        return [
            {
                "audio": tile_pad_audio(arr, window_samples),
                "start": 0,
                "end": n,
                "padded": True,
            }
        ]

    windows: list[dict] = []
    pos = 0
    while pos + window_samples <= n:
        windows.append(
            {
                "audio": arr[pos : pos + window_samples].astype(np.float32, copy=False),
                "start": pos,
                "end": pos + window_samples,
                "padded": False,
            }
        )
        pos += hop_samples

    last_end = windows[-1]["end"]
    # Cover trailing uncovered speech >= 0.5 s with a full unpadded window aligned to the end
    if (n - last_end) >= (SAMPLE_RATE // 2):
        windows.append(
            {
                "audio": arr[n - window_samples : n].astype(np.float32, copy=False),
                "start": n - window_samples,
                "end": n,
                "padded": False,
            }
        )

    return windows


def _is_debug_save_enabled() -> bool:
    return os.getenv("SVB_DEBUG_SAVE_AUDIO", "false").strip().lower() in {"1", "true", "yes", "on"}


def save_debug_audio(audio_16k: np.ndarray, tag: str) -> Optional[str]:
    """Save exact 16 kHz audio passed to the model when debug mode is explicitly opted in."""
    try:
        DEBUG_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
        safe_tag = "".join(c if c.isalnum() or c in "-_" else "_" for c in tag)[:64]
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_path = DEBUG_AUDIO_DIR / f"{ts}_{safe_tag}.wav"
        sf.write(str(out_path), np.clip(audio_16k, -1.0, 1.0).astype(np.float32), SAMPLE_RATE, subtype="FLOAT")
        return str(out_path)
    except Exception as exc:
        logger.warning("Failed to save debug audio (%s): %s", tag, exc)
        return None


class VoiceDetector:
    """Thread-safe wrapper around frozen DF-Arena 1B with GPU->CPU fallback and startup warmup."""

    def __init__(self, *, force_cpu: bool = False):
        self._infer_lock = threading.Lock()
        self.detector = None
        self.model_path: Optional[str] = None
        self.device: str = "cpu"
        self.load_error: Optional[str] = None
        self.ready: bool = False
        self.warmup_ms: Optional[float] = None
        self.calibration = CalibrationConfig.load()

        preferred_device = (
            "cpu"
            if (force_cpu or os.getenv("SVB_FORCE_CPU", "").strip().lower() in {"1", "true", "yes"})
            else ("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        self._load_with_fallback(preferred_device)

    def _resolve_model_path(self) -> str:
        try:
            return snapshot_download(repo_id=MODEL_ID, local_files_only=True)
        except Exception:
            return snapshot_download(repo_id=MODEL_ID)

    def _build_pipeline(self, device: str):
        pipe = pipeline(
            "antispoofing",
            model=self.model_path,
            trust_remote_code=True,
            device=device,
        )
        # Explicitly guarantee frozen eval() mode on every submodule (including BatchNorm/Dropout)
        pipe.model.eval()
        for param in pipe.model.parameters():
            param.requires_grad_(False)
        return pipe

    def _warmup(self) -> float:
        warmup_audio = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
        t0 = time.perf_counter()
        with self._infer_lock, torch.inference_mode():
            self.detector(warmup_audio)
            if self.device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0

    def _load_with_fallback(self, preferred_device: str) -> None:
        logger.info("Loading SecureVoiceBank DF-Arena 1B voice detector (preferred=%s)...", preferred_device)
        try:
            self.model_path = self._resolve_model_path()
        except Exception as exc:
            self.load_error = f"Failed to locate DF-Arena 1B snapshot: {exc}"
            logger.error(self.load_error)
            return

        devices_to_try = [preferred_device] if preferred_device == "cpu" else [preferred_device, "cpu"]
        last_exc: Optional[Exception] = None
        for dev in devices_to_try:
            try:
                self.device = dev
                self.detector = self._build_pipeline(dev)
                self.warmup_ms = round(self._warmup(), 2)
                self.ready = True
                self.load_error = None
                logger.info(
                    json.dumps(
                        {
                            "event": "model_ready",
                            "model": "DF-Arena 1B",
                            "device": self.device,
                            "warmup_ms": self.warmup_ms,
                            "training_mode": bool(self.detector.model.training),
                            "id2label": dict(self.detector.model.config.id2label),
                            "threshold": self.calibration.threshold,
                        }
                    )
                )
                return
            except Exception as exc:
                last_exc = exc
                logger.warning("Failed to load DF-Arena 1B on %s: %s", dev, exc)
                if dev.startswith("cuda") and torch.cuda.is_available():
                    torch.cuda.empty_cache()

        self.ready = False
        self.detector = None
        self.load_error = f"Failed to initialize DF-Arena 1B on all devices: {last_exc}"
        logger.error(self.load_error)

    def _fallback_to_cpu_locked(self, reason: str) -> None:
        """Migrate model from CUDA to CPU while holding ``_infer_lock``."""
        logger.warning("Triggering GPU -> CPU fallback (%s)...", reason)
        try:
            if self.detector is not None and hasattr(self.detector, "model"):
                self.detector.model.to("cpu")
                self.detector.model.eval()
                self.detector.device = torch.device("cpu")
            else:
                self.detector = self._build_pipeline("cpu")
            self.device = "cpu"
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("Successfully fell back to CPU inference.")
        except Exception as exc:
            logger.error("CPU fallback failed: %s", exc)
            self.ready = False
            self.load_error = f"GPU->CPU fallback failed: {exc}"
            raise

    def reload_calibration(self, path: Optional[str | Path] = None) -> CalibrationConfig:
        self.calibration = CalibrationConfig.load(path)
        return self.calibration

    # ========================================================
    # SCORE ONE 64,600-SAMPLE WINDOW
    # ========================================================

    def prepare_window(self, audio_window: np.ndarray) -> np.ndarray:
        if not self.ready or self.detector is None:
            raise RuntimeError(self.load_error or "Voice detector model is not loaded.")

        window = np.asarray(audio_window, dtype=np.float32).reshape(-1)
        if window.size < MIN_WINDOW_SAMPLES:
            raise ValueError(
                f"Window too short ({window.size} samples); minimum is {MIN_WINDOW_SAMPLES} samples (2.0 s)."
            )
        if window.size != WINDOW_SAMPLES:
            window = tile_pad_audio(window, WINDOW_SAMPLES)
        return normalize_window_rms(window)

    def score_window(self, audio_window: np.ndarray) -> dict:
        return self.score_exact(self.prepare_window(audio_window))

    def score_exact(self, window):
        """Pipeline boundary, deliberately skip all app conditioning."""
        if window.dtype != np.float32 or window.shape != (WINDOW_SAMPLES,) or not np.isfinite(window).all():
            raise ValueError("Expected one finite float32 model window")
        t0 = time.perf_counter()
        with self._infer_lock:
            try:
                with torch.inference_mode():
                    result = self.detector(window)
            except torch.cuda.OutOfMemoryError as oom_err:
                if self.device.startswith("cuda"):
                    self._fallback_to_cpu_locked(f"CUDA OOM: {oom_err}")
                    with torch.inference_mode():
                        result = self.detector(window)
                else:
                    raise
            except RuntimeError as rt_err:
                if self.device.startswith("cuda") and "out of memory" in str(rt_err).lower():
                    self._fallback_to_cpu_locked(f"CUDA runtime OOM: {rt_err}")
                    with torch.inference_mode():
                        result = self.detector(window)
                else:
                    raise
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if not isinstance(result, dict):
            raise RuntimeError(f"Unexpected detector output type: {type(result)}")

        # Strictly extract spoof & bonafide scores; NEVER fall back to winning-class `score`
        # (which would invert bonafide confidence if `all_scores` were missing).
        all_scores = result.get("all_scores")
        logits_raw = result.get("logits")
        logits = [round(float(v), 4) for v in logits_raw[0]] if logits_raw else None

        if isinstance(all_scores, dict) and "spoof" in all_scores:
            spoof_prob = float(all_scores["spoof"])
            bonafide_prob = float(all_scores.get("bonafide", 1.0 - spoof_prob))
        elif logits is not None and len(logits) >= 2:
            spoof_idx = int(self.detector.model.config.label2id.get("spoof", 0))
            bonafide_idx = int(self.detector.model.config.label2id.get("bonafide", 1))
            m = max(logits[spoof_idx], logits[bonafide_idx])
            es = math.exp(logits[spoof_idx] - m)
            eb = math.exp(logits[bonafide_idx] - m)
            spoof_prob = es / (es + eb)
            bonafide_prob = eb / (es + eb)
        else:
            raise RuntimeError(f"Detector output missing both all_scores['spoof'] and logits: {result}")

        spoof_prob = float(np.clip(spoof_prob, 0.0, 1.0))
        bonafide_prob = float(np.clip(bonafide_prob, 0.0, 1.0))

        return {
            "ai_probability": spoof_prob,
            "genuine_probability": bonafide_prob,
            "logits": logits,
            "latency_ms": round(latency_ms, 2),
            "device": self.device,
        }

    # Backwards-compatible alias
    def _analyze_window(self, audio_window: np.ndarray) -> dict:
        return self.score_window(audio_window)

    # ========================================================
    # UNIFIED FULL-SPEECH DETECTION (USED BY UPLOAD & EVAL)
    # ========================================================

    def detect(
        self,
        speech_audio: np.ndarray,
        *,
        config: Optional[CalibrationConfig] = None,
        mode: str = "upload",
        debug_save: Optional[bool] = None,
        debug_tag: str = "upload",
    ) -> dict:
        if not isinstance(speech_audio, np.ndarray):
            raise TypeError("Audio must be a NumPy array.")
        if speech_audio.ndim != 1:
            raise ValueError("Audio must be mono (1-dimensional).")

        audio = speech_audio.astype(np.float32, copy=False)
        voiced_seconds = float(audio.size) / float(SAMPLE_RATE)
        base_cfg = config or self.calibration
        cfg = base_cfg.for_mode("upload" if mode in {"upload", "calibrate_upload"} else "live")

        if audio.size < MIN_WINDOW_SAMPLES:
            raise ValueError(
                f"Audio is too short ({voiced_seconds:.2f}s). At least {MIN_WINDOW_SAMPLES / SAMPLE_RATE:.1f} seconds of voiced speech is required."
            )

        debug_path = None
        if debug_save if debug_save is not None else _is_debug_save_enabled():
            debug_path = save_debug_audio(audio, f"{mode}_{debug_tag}")

        windows = create_sliding_windows(
            audio,
            window_samples=WINDOW_SAMPLES,
            hop_samples=HOP_SAMPLES,
            min_window_samples=MIN_WINDOW_SAMPLES,
        )

        engine = TemporalDecisionEngine(cfg)
        window_results: list[dict] = []
        raw_probs: list[float] = []
        latencies_ms: list[float] = []

        for idx, win in enumerate(windows, start=1):
            start_s = win["start"] / float(SAMPLE_RATE)
            end_s = win["end"] / float(SAMPLE_RATE)
            scored = self.score_window(win["audio"])
            p_ai = scored["ai_probability"]
            p_gen = scored["genuine_probability"]
            raw_probs.append(p_ai)
            latencies_ms.append(scored["latency_ms"])

            snap = engine.update(p_ai, voiced_seconds=end_s)

            window_results.append(
                {
                    "window": idx,
                    "start": round(start_s, 2),
                    "end": round(end_s, 2),
                    "ai_probability": round(p_ai * 100.0, 2),
                    "genuine_probability": round(p_gen * 100.0, 2),
                    "logits": scored["logits"],
                    "latency_ms": scored["latency_ms"],
                    "padded": bool(win["padded"]),
                }
            )

            logger.info(
                json.dumps(
                    {
                        "event": "window_scored",
                        "mode": mode,
                        "window": idx,
                        "total_windows": len(windows),
                        "start_s": round(start_s, 2),
                        "end_s": round(end_s, 2),
                        "raw_ai_pct": round(p_ai * 100.0, 2),
                        "logits": scored["logits"],
                        "aggregate_ai_pct": round(snap.ai_probability * 100.0, 2),
                        "threshold_pct": round(cfg.threshold * 100.0, 2),
                        "label": snap.label,
                        "latency_ms": scored["latency_ms"],
                    }
                )
            )

        final_snap = engine.finalize()
        result_dict = final_snap.to_api_dict()
        result_dict.update(
            {
                "mean_ai_probability": round(float(np.mean(raw_probs)) * 100.0, 2),
                "window_results": window_results,
                "model": "DF-Arena 1B",
                "device": self.device,
                "avg_window_latency_ms": round(float(np.mean(latencies_ms)), 2) if latencies_ms else 0.0,
            }
        )
        if debug_path:
            result_dict["debug_audio_path"] = debug_path

        logger.info(
            json.dumps(
                {
                    "event": "detection_verdict",
                    "mode": mode,
                    "label": final_snap.label,
                    "verdict": final_snap.verdict,
                    "aggregate_ai_pct": result_dict["ai_probability"],
                    "mean_ai_pct": result_dict["mean_ai_probability"],
                    "peak_ai_pct": result_dict["maximum_ai_probability"],
                    "threshold_pct": result_dict["threshold"],
                    "windows": len(window_results),
                    "voiced_s": round(voiced_seconds, 2),
                    "avg_latency_ms": result_dict["avg_window_latency_ms"],
                }
            )
        )
        return result_dict
