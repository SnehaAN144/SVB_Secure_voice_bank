"""Bounded thread-safe ring buffer and live streaming detection session.

Architecture (identical preprocessing + inference path as file uploads):
  raw PCM capture (44.1/48 kHz) -> lossless binary transport ->
  BoundedPCMBuffer (thread-safe, O(1) memory) ->
  single full-buffer condition_mono_audio (DC remove, single polyphase resample to 16 kHz, RMS norm) ->
  Silero VAD (speech-only segmentation) ->
  sliding windows (4.0375 s window, 1.0 s hop, min 2.0 s, tile-pad only for 3.0-4.04 s first preview) ->
  frozen DF-Arena 1B ->
  TemporalDecisionEngine (EMA + median + hysteresis + min 3.0 s voiced gate)
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from typing import Optional

import numpy as np

from audio.decision import CalibrationConfig, DecisionSnapshot, TemporalDecisionEngine
from audio.loader import TARGET_SAMPLE_RATE, condition_mono_audio
from audio.vad import extract_voiced_speech
from models.detector import (
    HOP_SAMPLES,
    MIN_WINDOW_SAMPLES,
    WINDOW_SAMPLES,
    VoiceDetector,
    save_debug_audio,
    tile_pad_audio,
)

logger = logging.getLogger("securevoicebank.live")
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(_h)
    logger.setLevel(logging.INFO)


class BoundedPCMBuffer:
    """Thread-safe bounded ring buffer for native-rate float32 PCM audio."""

    def __init__(self, sample_rate: int, max_seconds: float = 32.0):
        if sample_rate <= 0:
            raise ValueError(f"Invalid sample rate: {sample_rate}")
        self.sample_rate = int(sample_rate)
        self.max_samples = max(int(round(sample_rate * max_seconds)), sample_rate * 8)
        self._buf = np.zeros(self.max_samples, dtype=np.float32)
        self._write_pos = 0
        self._size = 0
        self._total_written = 0
        self._evicted = 0
        self._lock = threading.Lock()

    def append(self, samples: np.ndarray) -> int:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return 0
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

        with self._lock:
            n = arr.size
            if n >= self.max_samples:
                # Keep only the newest max_samples
                overflow = (self._size + n) - self.max_samples
                self._buf[:] = arr[-self.max_samples :]
                self._write_pos = 0
                self._size = self.max_samples
                self._total_written += n
                self._evicted += max(0, overflow)
                return n

            first = min(n, self.max_samples - self._write_pos)
            self._buf[self._write_pos : self._write_pos + first] = arr[:first]
            rem = n - first
            if rem > 0:
                self._buf[:rem] = arr[first:]
            self._write_pos = (self._write_pos + n) % self.max_samples

            new_size = self._size + n
            if new_size > self.max_samples:
                self._evicted += new_size - self.max_samples
                self._size = self.max_samples
            else:
                self._size = new_size
            self._total_written += n
            return n

    def snapshot(self) -> tuple[np.ndarray, int, int]:
        """Return ``(contiguous_audio, total_written, evicted)`` atomically."""
        with self._lock:
            if self._size == 0:
                return np.zeros(0, dtype=np.float32), self._total_written, self._evicted
            if self._size < self.max_samples:
                start = (self._write_pos - self._size) % self.max_samples
                if start < self._write_pos:
                    data = self._buf[start : self._write_pos].copy()
                else:
                    data = np.concatenate([self._buf[start:], self._buf[: self._write_pos]]).copy()
            else:
                # Full ring: oldest sample is at _write_pos
                data = np.concatenate([self._buf[self._write_pos :], self._buf[: self._write_pos]]).copy()
            return data, self._total_written, self._evicted

    def reset(self) -> None:
        with self._lock:
            self._buf.fill(0.0)
            self._write_pos = 0
            self._size = 0
            self._total_written = 0
            self._evicted = 0

    @property
    def total_written(self) -> int:
        with self._lock:
            return self._total_written

    @property
    def buffered_seconds(self) -> float:
        with self._lock:
            return float(self._size) / float(self.sample_rate)


def decode_pcm_payload(
    payload: bytes,
    *,
    pcm_format: str = "f32",
    channels: int = 1,
) -> np.ndarray:
    """Validate and convert incoming binary PCM payload into mono float32 in [-1, 1]."""
    if not payload:
        return np.zeros(0, dtype=np.float32)

    fmt = (pcm_format or "f32").lower().strip()
    if fmt in {"f32", "float32"}:
        if len(payload) % 4 != 0:
            raise ValueError(f"Invalid float32 PCM byte length ({len(payload)} not divisible by 4).")
        raw = np.frombuffer(payload, dtype="<f4").astype(np.float32, copy=True)
    elif fmt in {"i16", "int16", "pcm16"}:
        if len(payload) % 2 != 0:
            raise ValueError(f"Invalid int16 PCM byte length ({len(payload)} not divisible by 2).")
        raw = np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0
    else:
        raise ValueError(f"Unsupported PCM format '{pcm_format}'. Use 'f32' or 'i16'.")

    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    ch = max(1, int(channels))
    if ch > 1:
        n_frames = raw.size // ch
        if n_frames == 0:
            return np.zeros(0, dtype=np.float32)
        raw = np.mean(raw[: n_frames * ch].reshape(n_frames, ch), axis=1, dtype=np.float32)

    return np.clip(raw, -1.0, 1.0).astype(np.float32, copy=False)


class LiveDetectionSession:
    """Stateful streaming live-mic session sharing Upload's exact preprocessing & scoring."""

    def __init__(
        self,
        detector: VoiceDetector,
        *,
        sample_rate: int = 48000,
        channels: int = 1,
        pcm_format: str = "f32",
        config: Optional[CalibrationConfig] = None,
        debug_save_audio: bool = False,
        session_id: Optional[str] = None,
        max_buffer_seconds: float = 45.0,
    ):
        self.session_id = session_id or uuid.uuid4().hex[:10]
        self.detector = detector
        self.input_sample_rate = int(sample_rate)
        self.channels = max(1, int(channels))
        self.pcm_format = pcm_format
        self.config = (config or detector.calibration).for_mode("live")
        self.debug_save_audio = bool(debug_save_audio)
        self.max_buffer_seconds = float(max_buffer_seconds)

        self.buffer = BoundedPCMBuffer(self.input_sample_rate, max_seconds=self.max_buffer_seconds)
        self.engine = TemporalDecisionEngine(self.config)

        # Processing state (serialized by _eval_lock)
        self._eval_lock = threading.Lock()
        self._last_eval_raw_total: int = 0
        self._hop_raw_samples: int = max(1, int(round(self.input_sample_rate * self.config.hop_seconds)))
        self._next_window_start: int = 0
        self._last_scored_window_end: int = 0
        self._has_early_preview_only: bool = False
        self._window_counter: int = 0
        self._window_history: list[dict] = []

        # Long-stream rolling voiced buffer (activated cleanly once raw buffer starts evicting > 32 s)
        self._rolling_mode: bool = False
        self._rolling_voiced = np.zeros(0, dtype=np.float32)
        self._rolling_voiced_evicted: int = 0
        self._rolling_voiced_total: int = 0
        self._rolling_raw_cursor: int = 0

        self._total_voiced_seconds: float = 0.0
        self._created_at: float = time.monotonic()
        self._last_activity: float = self._created_at
        self._debug_saved_path: Optional[str] = None

    def reset(self) -> None:
        with self._eval_lock:
            self.buffer.reset()
            self.engine.reset()
            self._last_eval_raw_total = 0
            self._next_window_start = 0
            self._last_scored_window_end = 0
            self._has_early_preview_only = False
            self._window_counter = 0
            self._window_history = []
            self._rolling_mode = False
            self._rolling_voiced = np.zeros(0, dtype=np.float32)
            self._rolling_voiced_evicted = 0
            self._rolling_voiced_total = 0
            self._rolling_raw_cursor = 0
            self._total_voiced_seconds = 0.0
            self._last_activity = time.monotonic()

    def reconfigure(
        self,
        *,
        sample_rate: int,
        channels: int = 1,
        pcm_format: str = "f32",
        debug_save_audio: Optional[bool] = None,
    ) -> None:
        sr = int(sample_rate)
        if sr < 8000 or sr > 192000:
            raise ValueError(f"Unsupported input sample rate: {sr} Hz (expected 8000..192000).")
        with self._eval_lock:
            self.input_sample_rate = sr
            self.channels = max(1, int(channels))
            self.pcm_format = pcm_format
            if debug_save_audio is not None:
                self.debug_save_audio = bool(debug_save_audio)
            self.buffer = BoundedPCMBuffer(sr, max_seconds=self.max_buffer_seconds)
            self._hop_raw_samples = max(1, int(round(sr * self.config.hop_seconds)))
            self.engine.reset()
            self._last_eval_raw_total = 0
            self._next_window_start = 0
            self._last_scored_window_end = 0
            self._has_early_preview_only = False
            self._window_counter = 0
            self._window_history = []
            self._rolling_mode = False
            self._rolling_voiced = np.zeros(0, dtype=np.float32)
            self._rolling_voiced_evicted = 0
            self._rolling_voiced_total = 0
            self._rolling_raw_cursor = 0
            self._total_voiced_seconds = 0.0
            self._last_activity = time.monotonic()

    def push_pcm_bytes(self, payload: bytes) -> Optional[dict]:
        """Append raw binary PCM frame and run incremental evaluation when hop threshold is met."""
        samples = decode_pcm_payload(payload, pcm_format=self.pcm_format, channels=self.channels)
        return self.push_samples(samples)

    def push_samples(self, samples: np.ndarray) -> Optional[dict]:
        """Append mono float32 samples at native input_sample_rate; evaluate if >= 1 s new audio."""
        self._last_activity = time.monotonic()
        added = self.buffer.append(samples)
        if added == 0:
            return None

        if (self.buffer.total_written - self._last_eval_raw_total) < self._hop_raw_samples:
            return None

        return self.evaluate(force_flush=False)

    def _extract_voiced_for_eval(self) -> tuple[np.ndarray, int, float, dict]:
        """Condition raw buffer ONCE and return ``(voiced_array, voiced_base_offset, total_voiced_s, stats)``."""
        raw, total_written, evicted = self.buffer.snapshot()
        self._last_eval_raw_total = total_written

        if raw.size == 0:
            return np.zeros(0, dtype=np.float32), 0, self._total_voiced_seconds, {"rms_dbfs_after": -120.0}

        if evicted == 0 and not self._rolling_mode:
            # Regime A (<= 32 s): single full-buffer resample + condition + VAD.
            # Sample-for-sample identical to Upload on the same recording!
            audio_16k, stats = condition_mono_audio(
                raw, self.input_sample_rate, target_sr=TARGET_SAMPLE_RATE
            )
            voiced, _, _ = extract_voiced_speech(audio_16k, sample_rate=TARGET_SAMPLE_RATE)
            self._rolling_raw_cursor = total_written
            self._total_voiced_seconds = float(voiced.size) / float(TARGET_SAMPLE_RATE)
            return voiced, 0, self._total_voiced_seconds, stats

        # Regime B (> 32 s long stream): transition once into bounded rolling voiced buffer
        if not self._rolling_mode:
            # Bootstrap rolling voiced buffer from current full raw snapshot
            audio_16k, stats = condition_mono_audio(
                raw, self.input_sample_rate, target_sr=TARGET_SAMPLE_RATE
            )
            voiced, _, _ = extract_voiced_speech(audio_16k, sample_rate=TARGET_SAMPLE_RATE)
            keep_cap = TARGET_SAMPLE_RATE * 12
            if voiced.size > keep_cap:
                self._rolling_voiced = voiced[-keep_cap:].copy()
                self._rolling_voiced_evicted = max(self._last_scored_window_end - keep_cap, 0)
            else:
                self._rolling_voiced = voiced.copy()
                self._rolling_voiced_evicted = max(self._last_scored_window_end - voiced.size, 0)
            self._rolling_voiced_total = self._rolling_voiced_evicted + self._rolling_voiced.size
            self._next_window_start = max(self._next_window_start, self._rolling_voiced_evicted)
            self._rolling_raw_cursor = total_written
            self._rolling_mode = True
            self._total_voiced_seconds = max(
                self._total_voiced_seconds, float(self._rolling_voiced_total) / float(TARGET_SAMPLE_RATE)
            )
            return self._rolling_voiced, self._rolling_voiced_evicted, self._total_voiced_seconds, stats

        # Incremental step in Regime B: resample latest 8 s raw context ONCE, take only newly arrived delta
        new_raw_count = max(0, total_written - self._rolling_raw_cursor)
        self._rolling_raw_cursor = total_written
        if new_raw_count == 0:
            return self._rolling_voiced, self._rolling_voiced_evicted, self._total_voiced_seconds, {"rms_dbfs_after": -120.0}

        ctx_samples = min(raw.size, max(new_raw_count + self.input_sample_rate * 4, self.input_sample_rate * 8))
        raw_ctx = raw[-ctx_samples:]
        audio_16k, stats = condition_mono_audio(
            raw_ctx, self.input_sample_rate, target_sr=TARGET_SAMPLE_RATE
        )
        new_16k_count = min(
            audio_16k.size,
            max(1, int(round(new_raw_count * (float(TARGET_SAMPLE_RATE) / float(self.input_sample_rate))))),
        )
        new_start_16k = audio_16k.size - new_16k_count
        _, segments, _ = extract_voiced_speech(audio_16k, sample_rate=TARGET_SAMPLE_RATE)

        new_parts = []
        for seg in segments:
            s = max(seg["start"], new_start_16k)
            e = seg["end"]
            if e > s:
                new_parts.append(audio_16k[s:e])

        if new_parts:
            delta_voiced = np.concatenate(new_parts).astype(np.float32)
            combined = np.concatenate([self._rolling_voiced, delta_voiced])
            keep_cap = TARGET_SAMPLE_RATE * 12
            if combined.size > keep_cap:
                drop = combined.size - keep_cap
                self._rolling_voiced = combined[drop:].copy()
                self._rolling_voiced_evicted += drop
            else:
                self._rolling_voiced = combined
            self._rolling_voiced_total = self._rolling_voiced_evicted + self._rolling_voiced.size
            self._total_voiced_seconds = float(self._rolling_voiced_total) / float(TARGET_SAMPLE_RATE)

        return self._rolling_voiced, self._rolling_voiced_evicted, self._total_voiced_seconds, stats

    def evaluate(self, *, force_flush: bool = False) -> dict:
        """Run shared conditioning + VAD + sliding-window inference and return current live payload."""
        with self._eval_lock:
            voiced, base_offset, total_voiced_s, stats = self._extract_voiced_for_eval()
            voiced_end_abs = base_offset + voiced.size

            min_voiced_samples = int(round(self.config.min_voiced_seconds * TARGET_SAMPLE_RATE))
            new_windows_scored: list[dict] = []

            if voiced.size > 0:
                # Case 1: Full unpadded sliding windows (>= 4.0375 s of voiced speech)
                if voiced_end_abs >= WINDOW_SAMPLES and voiced.size >= WINDOW_SAMPLES:
                    # If we previously emitted a single temporary tile-padded preview at 3.0-4.0 s,
                    # replace the preview score cleanly so window 1 aligns with Upload [0:64600].
                    if self._has_early_preview_only:
                        prev_lock = self.engine._locked_label
                        self.engine.reset()
                        self.engine._locked_label = prev_lock
                        self._window_history = []
                        self._window_counter = 0
                        self._next_window_start = base_offset
                        self._last_scored_window_end = base_offset
                        self._has_early_preview_only = False

                    start_abs = max(self._next_window_start, base_offset)
                    while start_abs + WINDOW_SAMPLES <= voiced_end_abs:
                        rel_start = start_abs - base_offset
                        win_audio = voiced[rel_start : rel_start + WINDOW_SAMPLES]
                        w_entry = self._score_and_record(
                            win_audio,
                            start_s=start_abs / float(TARGET_SAMPLE_RATE),
                            end_s=(start_abs + WINDOW_SAMPLES) / float(TARGET_SAMPLE_RATE),
                            voiced_s=(start_abs + WINDOW_SAMPLES) / float(TARGET_SAMPLE_RATE),
                            padded=False,
                        )
                        new_windows_scored.append(w_entry)
                        self._last_scored_window_end = start_abs + WINDOW_SAMPLES
                        start_abs += HOP_SAMPLES
                        self._next_window_start = start_abs

                    # On final flush, cover any remaining trailing voiced audio >= 0.5 s with an aligned full window
                    if force_flush and (voiced_end_abs - self._last_scored_window_end) >= (TARGET_SAMPLE_RATE // 2):
                        tail_start_abs = voiced_end_abs - WINDOW_SAMPLES
                        rel_start = tail_start_abs - base_offset
                        if rel_start >= 0:
                            win_audio = voiced[rel_start : rel_start + WINDOW_SAMPLES]
                            w_entry = self._score_and_record(
                                win_audio,
                                start_s=tail_start_abs / float(TARGET_SAMPLE_RATE),
                                end_s=voiced_end_abs / float(TARGET_SAMPLE_RATE),
                                voiced_s=total_voiced_s,
                                padded=False,
                            )
                            new_windows_scored.append(w_entry)
                            self._last_scored_window_end = voiced_end_abs
                            self._next_window_start = voiced_end_abs

                # Case 2: Early preview once >= 3.0 s voiced speech has arrived (or >= 2.0 s on force_flush),
                # and on force_flush upgrade a partial preview if more voiced speech arrived before Stop.
                elif (
                    (
                        not self._has_early_preview_only
                        and self._window_counter == 0
                        and (
                            voiced.size >= min_voiced_samples
                            or (force_flush and voiced.size >= MIN_WINDOW_SAMPLES)
                        )
                    )
                    or (
                        force_flush
                        and self._has_early_preview_only
                        and voiced.size >= MIN_WINDOW_SAMPLES
                        and voiced_end_abs > self._last_scored_window_end + 800
                    )
                ):
                    if self._has_early_preview_only:
                        self.engine.reset()
                        self._window_history = []
                        self._window_counter = 0
                    padded_win = tile_pad_audio(voiced, WINDOW_SAMPLES)
                    w_entry = self._score_and_record(
                        padded_win,
                        start_s=0.0,
                        end_s=total_voiced_s,
                        voiced_s=total_voiced_s,
                        padded=True,
                    )
                    new_windows_scored.append(w_entry)
                    self._last_scored_window_end = voiced_end_abs
                    self._has_early_preview_only = True

            # Optional opt-in debug save of exact 16 kHz voiced audio received by model
            if force_flush and self.debug_save_audio and voiced.size > 0 and self._debug_saved_path is None:
                self._debug_saved_path = save_debug_audio(voiced, f"live_{self.session_id}")

            snap: DecisionSnapshot = (
                self.engine.finalize() if force_flush else self.engine.update_voiced_only(total_voiced_s)
            )
            det_dict = snap.to_api_dict()
            det_dict["model"] = "DF-Arena 1B"
            det_dict["device"] = self.detector.device
            det_dict["window_results"] = list(self._window_history[-60:])
            if self._debug_saved_path:
                det_dict["debug_audio_path"] = self._debug_saved_path

            has_speech = total_voiced_s > 0.05
            payload = {
                "type": "final" if force_flush else "update",
                "success": True,
                "session_id": self.session_id,
                "speech_detected": has_speech,
                "state": snap.label,  # LISTENING | UNCERTAIN | HUMAN | AI_GENERATED
                "voiced_seconds": round(total_voiced_s, 2),
                "buffered_seconds": round(self.buffer.buffered_seconds, 2),
                "total_stream_seconds": round(self.buffer.total_written / float(self.input_sample_rate), 2),
                "rms_dbfs": stats.get("rms_dbfs_after", -120.0),
                "new_windows": new_windows_scored,
                "detection": det_dict,
            }
            return payload

    def _score_and_record(
        self,
        win_audio: np.ndarray,
        *,
        start_s: float,
        end_s: float,
        voiced_s: float,
        padded: bool,
    ) -> dict:
        scored = self.detector.score_window(win_audio)
        p_ai = scored["ai_probability"]
        p_gen = scored["genuine_probability"]
        snap = self.engine.update(p_ai, voiced_seconds=voiced_s)
        self._window_counter += 1

        entry = {
            "window": self._window_counter,
            "start": round(start_s, 2),
            "end": round(end_s, 2),
            "ai_probability": round(p_ai * 100.0, 2),
            "genuine_probability": round(p_gen * 100.0, 2),
            "aggregate_ai_probability": round(snap.ai_probability * 100.0, 2),
            "label": snap.label,
            "verdict": snap.verdict,
            "logits": scored["logits"],
            "latency_ms": scored["latency_ms"],
            "padded": bool(padded),
        }
        self._window_history.append(entry)

        logger.info(
            json.dumps(
                {
                    "event": "live_window_scored",
                    "session_id": self.session_id,
                    "window": self._window_counter,
                    "start_s": entry["start"],
                    "end_s": entry["end"],
                    "voiced_s": round(voiced_s, 2),
                    "raw_ai_pct": entry["ai_probability"],
                    "logits": scored["logits"],
                    "ema_pct": round(snap.ema_probability * 100.0, 2),
                    "median_pct": round(snap.median_probability * 100.0, 2),
                    "aggregate_pct": entry["aggregate_ai_probability"],
                    "threshold_pct": round(self.config.threshold * 100.0, 2),
                    "label": snap.label,
                    "latency_ms": scored["latency_ms"],
                }
            )
        )
        return entry
