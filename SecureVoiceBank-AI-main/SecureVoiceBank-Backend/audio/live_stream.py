"""Bounded thread-safe ring buffer, capture quality gating, and live detection session.

Architecture (identical preprocessing + inference path as file uploads):
  raw PCM capture (44.1/48 kHz, optional SVB1 sequence header) -> lossless binary transport ->
  delay-aligned mono downmix -> BoundedPCMBuffer (thread-safe, O(1) memory) ->
  single full-buffer condition_mono_audio (pre-norm 16 kHz for quality + RMS-norm 16 kHz for VAD/model) ->
  Silero VAD (speech-only segmentation) ->
  per-window Capture Quality Layer (level, clipping, VAD SNR, flatness, bandwidth, echo, non-speech) ->
  quality gate + optional evidence-based enhancement (config-driven) ->
  sliding windows (4.0375 s window, 1.0 s hop, min 2.0 s) ->
  frozen DF-Arena 1B ->
  TemporalDecisionEngine (quality-weighted EMA + best-segment median + hysteresis + min 3.0 s voiced gate)
"""

from __future__ import annotations

import json
import logging
import os
import struct
import threading
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
from audio.decision import CalibrationConfig, DecisionSnapshot, TemporalDecisionEngine
from audio.enhancement import apply_configured_enhancement
from audio.loader import TARGET_SAMPLE_RATE, condition_mono_audio, downmix_to_mono, normalize_window_rms
from audio.quality import WindowQuality, assess_window_quality
from audio.replay import DEFAULT_RULE, likelihood, protect
from audio.vad import extract_voiced_speech
from models.detector import (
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

# Optional 16-byte binary transport header for sequence-number drop detection:
#   magic (4B "SVB1") | seq (uint32 LE) | sample_rate (uint32 LE) | channels (uint16 LE) | flags (uint16 LE)
SVB_FRAME_MAGIC = b"SVB1"
SVB_HEADER_STRUCT = struct.Struct("<4sIIHH")
SVB_FLAG_FLUSHED = 0x01
SVB_FLAG_INT16 = 0x02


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


def unwrap_pcm_frame(
    payload: bytes,
    *,
    default_format: str = "f32",
    default_channels: int = 1,
    default_sample_rate: int = 48000,
) -> tuple[bytes, Optional[int], str, int, int]:
    """Unwrap optional SVB1 sequence header; falls back transparently to raw unframed PCM."""
    if len(payload) >= SVB_HEADER_STRUCT.size and payload[:4] == SVB_FRAME_MAGIC:
        _, seq, sr, ch, flags = SVB_HEADER_STRUCT.unpack_from(payload, 0)
        pcm_fmt = "i16" if (flags & SVB_FLAG_INT16) else "f32"
        return (
            payload[SVB_HEADER_STRUCT.size :],
            int(seq),
            pcm_fmt,
            max(1, int(ch or default_channels)),
            int(sr or default_sample_rate),
        )
    return payload, None, default_format, max(1, int(default_channels)), int(default_sample_rate)


def decode_pcm_payload(
    payload: bytes,
    *,
    pcm_format: str = "f32",
    channels: int = 1,
    sample_rate: int = 48000,
) -> np.ndarray:
    """Validate and convert incoming binary PCM payload into mono float32 in [-1, 1].

    For stereo/multi-channel frames, applies delay-aligned MRC downmix (`downmix_to_mono`)
    to prevent dual-mic array phase cancellation / comb-filtering.
    """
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
        interleaved = raw[: n_frames * ch].reshape(n_frames, ch)
        planar = interleaved.T  # shape (channels, n_frames)
        raw, _ = downmix_to_mono(planar, int(sample_rate))

    return np.clip(raw, -1.0, 1.0).astype(np.float32, copy=False)


def _map_voiced_span_to_raw(
    segments: list[dict[str, int]],
    voiced_start: int,
    voiced_end: int,
    raw_len: int,
) -> tuple[int, int, list[dict[str, int]]]:
    """Map a slice ``[voiced_start, voiced_end)`` in concatenated voiced speech back to ``raw_16k``."""
    if not segments or raw_len <= 0:
        return 0, raw_len, []

    cursor = 0
    raw_start: Optional[int] = None
    raw_end: int = 0
    matched: list[tuple[int, int]] = []

    for seg in segments:
        s = int(seg["start"])
        e = int(seg["end"])
        seg_len = max(0, e - s)
        if seg_len == 0:
            continue
        seg_v0 = cursor
        seg_v1 = cursor + seg_len
        cursor = seg_v1

        ov0 = max(seg_v0, voiced_start)
        ov1 = min(seg_v1, voiced_end)
        if ov1 > ov0:
            rs = s + (ov0 - seg_v0)
            re = s + (ov1 - seg_v0)
            if raw_start is None:
                raw_start = rs
            raw_end = max(raw_end, re)
            matched.append((rs, re))

    if raw_start is None or raw_end <= raw_start:
        return 0, raw_len, []

    # Pad raw span by +/-0.35 s so adjacent VAD non-speech noise frames are included for SNR estimation
    pad = int(TARGET_SAMPLE_RATE * 0.35)
    span_start = max(0, raw_start - pad)
    span_end = min(raw_len, raw_end + pad)

    rel_segs: list[dict[str, int]] = []
    for seg in segments:
        s = max(span_start, int(seg["start"]))
        e = min(span_end, int(seg["end"]))
        if e > s:
            rel_segs.append({"start": s - span_start, "end": e - span_start})

    return span_start, span_end, rel_segs


class LiveDetectionSession:
    """Stateful streaming live-mic session with quality gating, best-segment preference & drop tracking."""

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
        calibrated_noise_floor_dbfs: Optional[float] = None,
        enable_quality_gate: bool = True,
    ):
        self.session_id = session_id or uuid.uuid4().hex[:10]
        self.trace = os.getenv("SVB_DEBUG_TRACE") == "1"
        self.trace_dir = Path(__file__).resolve().parents[1] / "debug_audio" / uuid.uuid4().hex
        self.trace_count = 0
        self.trace_context = None
        self.detector = detector
        self.input_sample_rate = int(sample_rate)
        self.channels = max(1, int(channels))
        self.pcm_format = pcm_format
        self.config = (config or detector.calibration).for_mode("live")
        self.debug_save_audio = bool(debug_save_audio)
        self.max_buffer_seconds = float(max_buffer_seconds)
        self.calibrated_noise_floor_dbfs = (
            float(calibrated_noise_floor_dbfs) if calibrated_noise_floor_dbfs is not None else None
        )
        self.enable_quality_gate = bool(enable_quality_gate)
        self.device_label: Optional[str] = None
        self.track_settings: Optional[dict] = None

        self.buffer = BoundedPCMBuffer(self.input_sample_rate, max_seconds=self.max_buffer_seconds)
        self.engine = TemporalDecisionEngine(self.config)
        self.rule = {**DEFAULT_RULE, **(self.config.replay_rule or {})}

        # Processing state (serialized by _eval_lock)
        self._eval_lock = threading.Lock()
        self._live_hop_seconds: float = self.config.get_live_hop_seconds()
        self._hop_16k_samples: int = max(1, int(round(self._live_hop_seconds * TARGET_SAMPLE_RATE)))
        self._eval_cadence_seconds: float = min(1.0, self._live_hop_seconds)
        self._last_eval_raw_total: int = 0
        self._hop_raw_samples: int = max(1, int(round(self.input_sample_rate * self._eval_cadence_seconds)))
        self._next_window_start: int = 0
        self._last_scored_window_end: int = 0
        self._voiced_scanned_end_16k: int = 0
        self._has_early_preview_only: bool = False
        self._window_counter: int = 0
        self._timeline_counter: int = 0
        self._rejected_windows: int = 0
        self._skipped_speech_windows: int = 0
        self._enhancement_applied_count: int = 0
        self._window_history: list[dict] = []
        self._timeline_history: list[dict] = []
        self._latest_quality: Optional[WindowQuality] = None

        # Sequence / drop telemetry
        self._frames_received: int = 0
        self.duplicates = 0
        self._frames_dropped: int = 0
        self._last_seq: Optional[int] = None

        # Long-stream rolling voiced buffer (activated cleanly once raw buffer starts evicting > 45 s)
        self._rolling_mode: bool = False
        self._rolling_voiced = np.zeros(0, dtype=np.float32)
        self._rolling_voiced_raw = np.zeros(0, dtype=np.float32)
        self._rolling_voiced_evicted: int = 0
        self._rolling_voiced_total: int = 0
        self._rolling_raw_cursor: int = 0

        self._total_voiced_seconds: float = 0.0
        self._recent_raw_clip_ratio: float = 0.0
        self._created_at: float = time.monotonic()
        self._last_activity: float = self._created_at
        self._debug_saved_path: Optional[str] = None

    def reset(self) -> None:
        with self._eval_lock:
            self.trace_context = None
            self.buffer.reset()
            self.engine.config = self.config
            self.engine.reset()
            self._live_hop_seconds = self.config.get_live_hop_seconds()
            self._hop_16k_samples = max(1, int(round(self._live_hop_seconds * TARGET_SAMPLE_RATE)))
            self._eval_cadence_seconds = min(1.0, self._live_hop_seconds)
            self._hop_raw_samples = max(1, int(round(self.input_sample_rate * self._eval_cadence_seconds)))
            self._last_eval_raw_total = 0
            self._next_window_start = 0
            self._last_scored_window_end = 0
            self._voiced_scanned_end_16k = 0
            self._has_early_preview_only = False
            self._window_counter = 0
            self._timeline_counter = 0
            self._rejected_windows = 0
            self._skipped_speech_windows = 0
            self._enhancement_applied_count = 0
            self._window_history = []
            self._timeline_history = []
            self._latest_quality = None
            self._frames_received = 0
            self.duplicates = 0
            self._frames_dropped = 0
            self._last_seq = None
            self._rolling_mode = False
            self._rolling_voiced = np.zeros(0, dtype=np.float32)
            self._rolling_voiced_raw = np.zeros(0, dtype=np.float32)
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
        calibrated_noise_floor_dbfs: Optional[float] = None,
        device_label: Optional[str] = None,
        track_settings: Optional[dict] = None,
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
            if calibrated_noise_floor_dbfs is not None:
                self.calibrated_noise_floor_dbfs = float(calibrated_noise_floor_dbfs)
            if device_label is not None:
                self.device_label = str(device_label)
            if track_settings is not None:
                self.track_settings = dict(track_settings)

            self.buffer = BoundedPCMBuffer(sr, max_seconds=self.max_buffer_seconds)
            self._live_hop_seconds = self.config.get_live_hop_seconds()
            self._hop_16k_samples = max(1, int(round(self._live_hop_seconds * TARGET_SAMPLE_RATE)))
            self._eval_cadence_seconds = min(1.0, self._live_hop_seconds)
            self._hop_raw_samples = max(1, int(round(sr * self._eval_cadence_seconds)))
            self.engine.config = self.config
            self.engine.reset()
            self._last_eval_raw_total = 0
            self._next_window_start = 0
            self._last_scored_window_end = 0
            self._voiced_scanned_end_16k = 0
            self._has_early_preview_only = False
            self._window_counter = 0
            self._timeline_counter = 0
            self._rejected_windows = 0
            self._skipped_speech_windows = 0
            self._enhancement_applied_count = 0
            self._window_history = []
            self._timeline_history = []
            self._latest_quality = None
            self._frames_received = 0
            self.duplicates = 0
            self._frames_dropped = 0
            self._last_seq = None
            self._rolling_mode = False
            self._rolling_voiced = np.zeros(0, dtype=np.float32)
            self._rolling_voiced_raw = np.zeros(0, dtype=np.float32)
            self._rolling_voiced_evicted = 0
            self._rolling_voiced_total = 0
            self._rolling_raw_cursor = 0
            self._total_voiced_seconds = 0.0
            self._last_activity = time.monotonic()

            if self.track_settings or self.device_label:
                logger.info(
                    json.dumps(
                        {
                            "event": "live_mic_configured",
                            "session_id": self.session_id,
                            "sample_rate": self.input_sample_rate,
                            "channels": self.channels,
                            "device_label": self.device_label,
                            "ambient_noise_dbfs": self.calibrated_noise_floor_dbfs,
                            "track_settings": self.track_settings,
                        }
                    )
                )

    def push_pcm_bytes(self, payload: bytes) -> Optional[dict]:
        """Append raw or SVB1-framed binary PCM and run incremental evaluation when hop is met."""
        pcm_bytes, seq, pcm_fmt, ch, sr = unwrap_pcm_frame(
            payload,
            default_format=self.pcm_format,
            default_channels=self.channels,
            default_sample_rate=self.input_sample_rate,
        )
        self._frames_received += 1
        if seq is not None:
            if self._last_seq is not None and seq <= self._last_seq:
                self.duplicates += 1
                return None
            if self._last_seq is not None and seq > self._last_seq + 1:
                dropped = seq - self._last_seq - 1
                self._frames_dropped += dropped
                logger.warning(
                    "Detected %d dropped PCM frame(s) on session %s (seq %d -> %d).",
                    dropped,
                    self.session_id,
                    self._last_seq,
                    seq,
                )
            self._last_seq = seq

        samples = decode_pcm_payload(pcm_bytes, pcm_format=pcm_fmt, channels=ch, sample_rate=sr)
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

    def _extract_voiced_for_eval(
        self,
    ) -> tuple[np.ndarray, np.ndarray, int, float, dict, np.ndarray, list[dict[str, int]]]:
        """Condition raw buffer ONCE and return voiced arrays + pre-norm raw_16k + VAD segments."""
        raw, total_written, evicted = self.buffer.snapshot()
        self._last_eval_raw_total = total_written

        if raw.size == 0:
            empty = np.zeros(0, dtype=np.float32)
            self._recent_raw_clip_ratio = 0.0
            return empty, empty, 0, self._total_voiced_seconds, {"rms_dbfs_after": -120.0}, empty, []

        # Measure true pre-resampling, pre-peak-ceiling clipping directly on raw native capture PCM
        tail_raw_n = min(raw.size, int(self.input_sample_rate * 4.5))
        self._recent_raw_clip_ratio = float(np.mean(np.abs(raw[-tail_raw_n:]) >= 0.985))

        if evicted == 0 and not self._rolling_mode:
            # Regime A (<= 45 s): single full-buffer resample + condition + VAD.
            raw_16k, _ = condition_mono_audio(
                raw, self.input_sample_rate, target_sr=TARGET_SAMPLE_RATE, normalize_rms=False
            )
            audio_16k, stats = condition_mono_audio(
                raw, self.input_sample_rate, target_sr=TARGET_SAMPLE_RATE, normalize_rms=True
            )
            voiced, segments, _ = extract_voiced_speech(audio_16k, sample_rate=TARGET_SAMPLE_RATE)
            if segments:
                voiced_raw = np.concatenate([raw_16k[s["start"] : s["end"]] for s in segments]).astype(
                    np.float32, copy=False
                )
            else:
                voiced_raw = np.zeros(0, dtype=np.float32)
            self._rolling_raw_cursor = total_written
            self._total_voiced_seconds = float(voiced.size) / float(TARGET_SAMPLE_RATE)
            return voiced, voiced_raw, 0, self._total_voiced_seconds, stats, raw_16k, segments

        # Regime B (> 45 s long stream): bounded rolling voiced buffer
        if not self._rolling_mode:
            raw_16k, _ = condition_mono_audio(
                raw, self.input_sample_rate, target_sr=TARGET_SAMPLE_RATE, normalize_rms=False
            )
            audio_16k, stats = condition_mono_audio(
                raw, self.input_sample_rate, target_sr=TARGET_SAMPLE_RATE, normalize_rms=True
            )
            voiced, segments, _ = extract_voiced_speech(audio_16k, sample_rate=TARGET_SAMPLE_RATE)
            voiced_raw = (
                np.concatenate([raw_16k[s["start"] : s["end"]] for s in segments]).astype(np.float32, copy=False)
                if segments
                else np.zeros(0, dtype=np.float32)
            )
            keep_cap = TARGET_SAMPLE_RATE * 12
            if voiced.size > keep_cap:
                self._rolling_voiced = voiced[-keep_cap:].copy()
                self._rolling_voiced_raw = voiced_raw[-keep_cap:].copy()
                self._rolling_voiced_evicted = max(self._last_scored_window_end - keep_cap, 0)
            else:
                self._rolling_voiced = voiced.copy()
                self._rolling_voiced_raw = voiced_raw.copy()
                self._rolling_voiced_evicted = max(self._last_scored_window_end - voiced.size, 0)
            self._rolling_voiced_total = self._rolling_voiced_evicted + self._rolling_voiced.size
            self._next_window_start = max(self._next_window_start, self._rolling_voiced_evicted)
            self._rolling_raw_cursor = total_written
            self._rolling_mode = True
            self._total_voiced_seconds = max(
                self._total_voiced_seconds, float(self._rolling_voiced_total) / float(TARGET_SAMPLE_RATE)
            )
            return (
                self._rolling_voiced,
                self._rolling_voiced_raw,
                self._rolling_voiced_evicted,
                self._total_voiced_seconds,
                stats,
                raw_16k,
                segments,
            )

        new_raw_count = max(0, total_written - self._rolling_raw_cursor)
        self._rolling_raw_cursor = total_written
        if new_raw_count == 0:
            return (
                self._rolling_voiced,
                self._rolling_voiced_raw,
                self._rolling_voiced_evicted,
                self._total_voiced_seconds,
                {"rms_dbfs_after": -120.0},
                np.zeros(0, dtype=np.float32),
                [],
            )

        ctx_samples = min(raw.size, max(new_raw_count + self.input_sample_rate * 4, self.input_sample_rate * 8))
        raw_ctx = raw[-ctx_samples:]
        raw_16k, _ = condition_mono_audio(
            raw_ctx, self.input_sample_rate, target_sr=TARGET_SAMPLE_RATE, normalize_rms=False
        )
        audio_16k, stats = condition_mono_audio(
            raw_ctx, self.input_sample_rate, target_sr=TARGET_SAMPLE_RATE, normalize_rms=True
        )
        new_16k_count = min(
            audio_16k.size,
            max(1, int(round(new_raw_count * (float(TARGET_SAMPLE_RATE) / float(self.input_sample_rate))))),
        )
        new_start_16k = audio_16k.size - new_16k_count
        _, segments, _ = extract_voiced_speech(audio_16k, sample_rate=TARGET_SAMPLE_RATE)

        new_parts = []
        new_raw_parts = []
        for seg in segments:
            s = max(seg["start"], new_start_16k)
            e = seg["end"]
            if e > s:
                new_parts.append(audio_16k[s:e])
                new_raw_parts.append(raw_16k[s:e])

        if new_parts:
            delta_voiced = np.concatenate(new_parts).astype(np.float32)
            delta_raw = np.concatenate(new_raw_parts).astype(np.float32)
            combined = np.concatenate([self._rolling_voiced, delta_voiced])
            combined_raw = np.concatenate([self._rolling_voiced_raw, delta_raw])
            keep_cap = TARGET_SAMPLE_RATE * 12
            if combined.size > keep_cap:
                drop = combined.size - keep_cap
                self._rolling_voiced = combined[drop:].copy()
                self._rolling_voiced_raw = combined_raw[drop:].copy()
                self._rolling_voiced_evicted += drop
            else:
                self._rolling_voiced = combined
                self._rolling_voiced_raw = combined_raw
            self._rolling_voiced_total = self._rolling_voiced_evicted + self._rolling_voiced.size
            self._total_voiced_seconds = float(self._rolling_voiced_total) / float(TARGET_SAMPLE_RATE)

        return (
            self._rolling_voiced,
            self._rolling_voiced_raw,
            self._rolling_voiced_evicted,
            self._total_voiced_seconds,
            stats,
            raw_16k,
            segments,
        )

    def _assess_span_quality(
        self,
        raw_16k: np.ndarray,
        segments: list[dict[str, int]],
        voiced_rel_start: int,
        voiced_rel_end: int,
        voiced_raw_fallback: np.ndarray,
    ) -> tuple[WindowQuality, list[dict[str, int]]]:
        """Compute WindowQuality on the exact raw 16 kHz span matching a candidate voiced window."""
        if not self._rolling_mode and raw_16k.size > 0 and segments:
            s0, s1, rel_segs = _map_voiced_span_to_raw(segments, voiced_rel_start, voiced_rel_end, raw_16k.size)
            span_raw = raw_16k[s0:s1]
            if span_raw.size >= 512:
                q = assess_window_quality(
                    span_raw,
                    sample_rate=TARGET_SAMPLE_RATE,
                    vad_segments=rel_segs,
                    calibrated_noise_floor_dbfs=self.calibrated_noise_floor_dbfs,
                    clipping_ratio_override=self._recent_raw_clip_ratio,
                )
                return q, rel_segs

        # Regime B fallback: assess latest raw_16k context window + segments directly
        if raw_16k.size >= 512:
            tail = min(raw_16k.size, WINDOW_SAMPLES)
            s0 = raw_16k.size - tail
            rel_segs = [
                {"start": max(0, seg["start"] - s0), "end": min(tail, seg["end"] - s0)}
                for seg in segments
                if seg["end"] > s0
            ]
            q = assess_window_quality(
                raw_16k[s0:],
                sample_rate=TARGET_SAMPLE_RATE,
                vad_segments=rel_segs,
                calibrated_noise_floor_dbfs=self.calibrated_noise_floor_dbfs,
                clipping_ratio_override=self._recent_raw_clip_ratio,
            )
            return q, rel_segs

        q = assess_window_quality(
            voiced_raw_fallback,
            sample_rate=TARGET_SAMPLE_RATE,
            vad_segments=[{"start": 0, "end": voiced_raw_fallback.size}],
            calibrated_noise_floor_dbfs=self.calibrated_noise_floor_dbfs,
        )
        return q, []

    def _extract_contiguous_16k(
        self,
    ) -> tuple[np.ndarray, int, int, dict, np.ndarray, int]:
        """Single full-buffer resample to 16 kHz for contiguous 64,600-sample live windowing.

        Never cuts or concatenates VAD segments. Returns:
          ``(raw_16k, buf_start_16k, buf_end_16k, stats, ctx_raw_native, ctx_evicted_native)``.
        """
        raw, total_written, evicted = self.buffer.snapshot()
        self._last_eval_raw_total = total_written

        if raw.size == 0:
            empty = np.zeros(0, dtype=np.float32)
            self._recent_raw_clip_ratio = 0.0
            return empty, 0, 0, {"rms_dbfs_after": -120.0}, empty, 0

        tail_raw_n = min(raw.size, int(self.input_sample_rate * 4.5))
        self._recent_raw_clip_ratio = float(np.mean(np.abs(raw[-tail_raw_n:]) >= 0.985))

        if evicted == 0:
            # Regime A (<= max_buffer_seconds): single full-buffer polyphase resample, zero boundary seams.
            raw_16k, stats = condition_mono_audio(
                raw, self.input_sample_rate, target_sr=TARGET_SAMPLE_RATE, normalize_rms=False
            )
            return raw_16k, 0, raw_16k.size, stats, raw, 0

        # Regime B (> max_buffer_seconds long stream): resample bounded recent native context with >=2s guard.
        sr_ratio = float(TARGET_SAMPLE_RATE) / float(self.input_sample_rate)
        buf_end_est_16k = int(round(total_written * sr_ratio))
        pending_span_16k = max(WINDOW_SAMPLES, buf_end_est_16k - self._next_window_start)
        needed_16k = max(WINDOW_SAMPLES + TARGET_SAMPLE_RATE * 6, pending_span_16k + TARGET_SAMPLE_RATE * 4)
        ctx_raw_n = min(
            raw.size,
            max(int(self.input_sample_rate * 12.0), int(round(needed_16k / sr_ratio))),
        )
        ctx_raw = raw[-ctx_raw_n:]
        ctx_evicted = total_written - ctx_raw_n
        buf_start_16k = int(round(ctx_evicted * sr_ratio))
        raw_16k, stats = condition_mono_audio(
            ctx_raw, self.input_sample_rate, target_sr=TARGET_SAMPLE_RATE, normalize_rms=False
        )
        buf_end_16k = buf_start_16k + raw_16k.size
        self._next_window_start = max(self._next_window_start, buf_start_16k)
        return raw_16k, buf_start_16k, buf_end_16k, stats, ctx_raw, ctx_evicted

    def _evaluate_one_contiguous_window(
        self,
        raw_16k: np.ndarray,
        buf_start_16k: int,
        start_abs: int,
        ctx_raw: np.ndarray,
        ctx_evicted_raw: int,
    ) -> Optional[dict]:
        """Evaluate one EXACT 64,600-sample contiguous 16 kHz window with VAD speech gating only."""
        end_abs = start_abs + WINDOW_SAMPLES
        rel0 = start_abs - buf_start_16k
        rel1 = rel0 + WINDOW_SAMPLES
        win_raw_16k = raw_16k[rel0:rel1]
        if win_raw_16k.size != WINDOW_SAMPLES:
            return None

        start_s = start_abs / float(TARGET_SAMPLE_RATE)
        end_s = end_abs / float(TARGET_SAMPLE_RATE)

        # Measure true native pre-resampling clipping on the exact corresponding native slice
        nat_scale = float(self.input_sample_rate) / float(TARGET_SAMPLE_RATE)
        nat0 = max(0, int(round(start_abs * nat_scale)) - ctx_evicted_raw)
        nat1 = min(ctx_raw.size, int(round(end_abs * nat_scale)) - ctx_evicted_raw)
        win_clip = (
            float(np.mean(np.abs(ctx_raw[nat0:nat1]) >= 0.985))
            if nat1 > nat0
            else self._recent_raw_clip_ratio
        )

        # Run Silero VAD on normalized window ONLY to measure voiced duration & speech/noise mask.
        # NEVER cut out or concatenate VAD segments for the detector.
        win_norm = normalize_window_rms(win_raw_16k)
        win_voiced, win_segs, win_speech_ratio = extract_voiced_speech(
            win_norm, sample_rate=TARGET_SAMPLE_RATE
        )
        voiced_in_window_s = float(win_voiced.size) / float(TARGET_SAMPLE_RATE)

        # Accumulate non-double-counted cumulative voiced seconds across the stream
        new_edge_rel = max(0, self._voiced_scanned_end_16k - start_abs)
        if new_edge_rel < WINDOW_SAMPLES:
            added_voiced = sum(
                max(0, min(WINDOW_SAMPLES, int(seg["end"])) - max(new_edge_rel, int(seg["start"])))
                for seg in win_segs
            )
            self._total_voiced_seconds += added_voiced / float(TARGET_SAMPLE_RATE)
            self._voiced_scanned_end_16k = max(self._voiced_scanned_end_16k, end_abs)

        q = assess_window_quality(
            win_raw_16k,
            sample_rate=TARGET_SAMPLE_RATE,
            vad_segments=win_segs,
            calibrated_noise_floor_dbfs=self.calibrated_noise_floor_dbfs,
            clipping_ratio_override=win_clip,
        )
        self._latest_quality = q

        # Speech gate: require >= min_window_voiced_seconds (default 3.0 s) of voiced speech inside this 4.0375 s window
        if voiced_in_window_s < self.config.min_window_voiced_seconds:
            self._skipped_speech_windows += 1
            self._timeline_counter += 1
            skip_entry = {
                "window": self._timeline_counter,
                "scored_window": None,
                "start": round(start_s, 2),
                "end": round(end_s, 2),
                "real_samples": WINDOW_SAMPLES,
                "model_input_samples": WINDOW_SAMPLES,
                "padded": False,
                "skipped": True,
                "status": "SILENCE",
                "skip_reason": "LOW_SPEECH",
                "voiced_in_window": round(voiced_in_window_s, 2),
                "speech_ratio": round(win_speech_ratio, 3),
                "ai_probability": None,
                "genuine_probability": None,
                "aggregate_ai_probability": None,
                "quality_score": round(q.quality_score * 100.0, 1),
                "quality_weight": 0.0,
                "snr_db": q.snr_db,
                "quality_reason": q.reason_code if q.reason_code != "OK" else "NO_SPEECH",
                "down_weighted": True,
                "contributed_to_verdict": False,
                "in_active_median": False,
                "enhanced": False,
            }
            self._timeline_history.append(skip_entry)
            logger.info(
                json.dumps(
                    {
                        "event": "live_window_skipped_low_speech",
                        "session_id": self.session_id,
                        "timeline_window": self._timeline_counter,
                        "start_s": skip_entry["start"],
                        "end_s": skip_entry["end"],
                        "real_samples": WINDOW_SAMPLES,
                        "voiced_in_window_s": skip_entry["voiced_in_window"],
                        "min_required_s": self.config.min_window_voiced_seconds,
                        "speech_ratio": skip_entry["speech_ratio"],
                    }
                )
            )
            return None

        if self.trace:
            self.trace_context = (raw_16k, win_raw_16k)

        return self._maybe_score_and_record(
            win_norm,
            quality=q,
            vad_segments=win_segs,
            start_s=start_s,
            end_s=end_s,
            voiced_s=max(self._total_voiced_seconds, voiced_in_window_s),
            padded=False,
            voiced_in_window_s=voiced_in_window_s,
            speech_ratio=win_speech_ratio,
            real_samples=WINDOW_SAMPLES,
        )

    def _sync_verdict_driver_flags(self) -> None:
        """Annotate scored vs skipped windows so the UI knows which windows drove the smoothed verdict."""
        active_n = max(1, int(self.config.median_window))
        active_scored_ids = {w["window"] for w in self._window_history[-active_n:]}
        for w in self._window_history:
            w["contributed_to_verdict"] = True
            w["in_active_median"] = w["window"] in active_scored_ids
        for tw in self._timeline_history:
            if tw.get("skipped"):
                tw["contributed_to_verdict"] = False
                tw["in_active_median"] = False
            else:
                tw["contributed_to_verdict"] = True
                tw["in_active_median"] = tw.get("scored_window") in active_scored_ids

    def evaluate(self, *, force_flush: bool = False) -> dict:
        """Run shared conditioning + VAD + capture quality gate + sliding-window inference."""
        with self._eval_lock:
            if self.config.live_contiguous_windows:
                return self._evaluate_contiguous_locked(force_flush=force_flush)
            return self._evaluate_legacy_locked(force_flush=force_flush)

    def _evaluate_contiguous_locked(self, *, force_flush: bool = False) -> dict:
        """Contiguous full-window live path: every scored window is EXACTLY 64,600 real 16 kHz samples.

        No zero-padding, no tile/repeat padding, no scoring of partial windows, and no VAD concatenation.
        """
        raw_16k, buf_start_16k, buf_end_16k, stats, ctx_raw, ctx_evicted = (
            self._extract_contiguous_16k()
        )
        collected_s = float(buf_end_16k) / float(TARGET_SAMPLE_RATE)
        required_s = float(WINDOW_SAMPLES) / float(TARGET_SAMPLE_RATE)

        # Update real-time capture quality telemetry on the latest available audio even while collecting < 4.0375 s
        if raw_16k.size >= 512:
            tail = min(raw_16k.size, WINDOW_SAMPLES)
            tail_raw = raw_16k[-tail:]
            tail_norm = normalize_window_rms(tail_raw)
            _, tail_segs, _ = extract_voiced_speech(tail_norm, sample_rate=TARGET_SAMPLE_RATE)
            self._latest_quality = assess_window_quality(
                tail_raw,
                sample_rate=TARGET_SAMPLE_RATE,
                vad_segments=tail_segs,
                calibrated_noise_floor_dbfs=self.calibrated_noise_floor_dbfs,
                clipping_ratio_override=self._recent_raw_clip_ratio,
            )

        new_windows_scored: list[dict] = []

        # Strict full-window gate: NEVER score until >= 64,600 real contiguous 16 kHz samples exist
        if buf_end_16k >= WINDOW_SAMPLES and raw_16k.size >= WINDOW_SAMPLES:
            start_abs = max(self._next_window_start, buf_start_16k)
            while start_abs + WINDOW_SAMPLES <= buf_end_16k:
                w_entry = self._evaluate_one_contiguous_window(
                    raw_16k, buf_start_16k, start_abs, ctx_raw, ctx_evicted
                )
                if w_entry is not None:
                    new_windows_scored.append(w_entry)
                self._last_scored_window_end = start_abs + WINDOW_SAMPLES
                start_abs += self._hop_16k_samples
                self._next_window_start = start_abs

            # On Stop/flush, if >= 0.5 s of new trailing audio arrived and full 64,600 contiguous
            # samples exist, score one final full unpadded tail-aligned 64,600-sample window.
            if (
                force_flush
                and (buf_end_16k - self._last_scored_window_end) >= (TARGET_SAMPLE_RATE // 2)
                and (buf_end_16k - WINDOW_SAMPLES) >= buf_start_16k
            ):
                tail_start_abs = buf_end_16k - WINDOW_SAMPLES
                w_entry = self._evaluate_one_contiguous_window(
                    raw_16k, buf_start_16k, tail_start_abs, ctx_raw, ctx_evicted
                )
                if w_entry is not None:
                    new_windows_scored.append(w_entry)
                self._last_scored_window_end = buf_end_16k
                self._next_window_start = buf_end_16k

        if force_flush and self.debug_save_audio and raw_16k.size > 0 and self._debug_saved_path is None:
            self._debug_saved_path = save_debug_audio(raw_16k, f"live_{self.session_id}")

        total_voiced_s = self._total_voiced_seconds
        q_active = self._latest_quality
        if force_flush:
            if q_active is not None:
                self.engine.update_voiced_only(
                    total_voiced_s,
                    quality_score=q_active.quality_score,
                    quality_reason=q_active.reason_code,
                    quality_message=q_active.user_message,
                )
            snap: DecisionSnapshot = self.engine.finalize()
        else:
            snap = self.engine.update_voiced_only(
                total_voiced_s,
                quality_score=q_active.quality_score if q_active is not None else None,
                quality_reason=q_active.reason_code if q_active is not None else None,
                quality_message=q_active.user_message if q_active is not None else None,
            )

        # Explicit user-facing LISTENING stage & messages
        if snap.label == "LISTENING":
            if collected_s < required_s:
                listening_stage = "COLLECTING_AUDIO"
                snap = replace(
                    snap,
                    listening_progress=float(np.clip(collected_s / required_s, 0.0, 1.0)),
                    reason=f"Collecting audio ({min(collected_s, 4.0):.1f} / 4.0 s)",
                )
            elif (
                self._rejected_windows > 0
                and q_active is not None
                and not q_active.passed_gate
                and q_active.reason_code != "NO_SPEECH"
            ):
                listening_stage = "LOW_QUALITY"
                snap = replace(
                    snap,
                    listening_progress=1.0,
                    reason=f"Listening... {q_active.user_message}",
                )
            else:
                listening_stage = "WAITING_FOR_SPEECH"
                snap = replace(
                    snap,
                    listening_progress=float(
                        np.clip(total_voiced_s / max(self.config.min_window_voiced_seconds, 0.1), 0.0, 1.0)
                    ),
                    reason=(
                        f"Waiting for speech (need >= {self.config.min_window_voiced_seconds:.1f} s "
                        f"of voiced speech inside a 4.0 s window)"
                    ),
                )
        else:
            listening_stage = "ACTIVE"

        last = self._window_history[-1] if self._window_history else {}
        risk = last.get("session_replay_likelihood", 0.0)
        poor = last.get("quality_score", 100) / 100 < self.config.quality_low_threshold or (
            q_active is not None and q_active.quality_score < self.config.quality_low_threshold
        )
        snap = protect(
            snap,
            max(risk, last.get("replay_likelihood", 0)),
            poor,
            self.rule,
            force_flush,
        )

        self._sync_verdict_driver_flags()
        det_dict = snap.to_api_dict()
        det_dict["replay_likelihood"] = risk
        if (
            self.trace
            and self.trace_count
            and last
            and (force_flush or new_windows_scored)
        ):
            path = self.trace_dir / f"{self.trace_count:06}" / "06_prediction.json"
            info = json.loads(path.read_text())
            info["session_decision"] = det_dict
            info["final"] = force_flush
            path.write_text(json.dumps(info, default=float))

        det_dict["model"] = "DF-Arena 1B"
        det_dict["device"] = self.detector.device
        det_dict["window_results"] = list(self._window_history[-60:])
        det_dict["timeline_windows"] = list(self._timeline_history[-60:])
        det_dict["rejected_windows"] = self._rejected_windows
        det_dict["skipped_speech_windows"] = self._skipped_speech_windows
        det_dict["live_contiguous_windows"] = True
        det_dict["window_seconds"] = round(required_s, 4)
        det_dict["hop_seconds"] = round(self._live_hop_seconds, 2)
        det_dict["min_window_voiced_seconds"] = round(self.config.min_window_voiced_seconds, 2)
        det_dict["collected_seconds"] = round(collected_s, 2)
        det_dict["required_seconds"] = round(required_s, 4)
        det_dict["listening_stage"] = listening_stage
        if self._debug_saved_path:
            det_dict["debug_audio_path"] = self._debug_saved_path

        has_speech = (total_voiced_s > 0.05) or (self._window_counter > 0)
        payload = {
            "type": "final" if force_flush else "update",
            "success": True,
            "session_id": self.session_id,
            "speech_detected": has_speech,
            "state": snap.label,
            "listening_stage": listening_stage,
            "collected_seconds": round(collected_s, 2),
            "required_seconds": round(required_s, 4),
            "voiced_seconds": round(total_voiced_s, 2),
            "buffered_seconds": round(self.buffer.buffered_seconds, 2),
            "total_stream_seconds": round(self.buffer.total_written / float(self.input_sample_rate), 2),
            "rms_dbfs": q_active.rms_dbfs if q_active is not None else stats.get("rms_dbfs_after", -120.0),
            "quality": q_active.to_dict() if q_active is not None else None,
            "transport": {
                "duplicates_or_late": self.duplicates,
                "frames_received": self._frames_received,
                "frames_dropped": self._frames_dropped,
                "rejected_windows": self._rejected_windows,
                "skipped_speech_windows": self._skipped_speech_windows,
                "enhancement_mode": self.config.enhancement_mode,
                "enhancement_applied_windows": self._enhancement_applied_count,
                "hop_seconds": round(self._live_hop_seconds, 2),
                "live_contiguous_windows": True,
            },
            "new_windows": new_windows_scored,
            "detection": det_dict,
        }
        if self.trace:
            logger.info("Live trace %s transport %s", self.trace_dir.name, payload["transport"])
        return payload

    def _evaluate_legacy_locked(self, *, force_flush: bool = False) -> dict:
        """Legacy VAD-concatenated sliding-window path (retained strictly behind config switch)."""
        (
            voiced,
            voiced_raw,
            base_offset,
            total_voiced_s,
            stats,
            raw_16k,
            segments,
        ) = self._extract_voiced_for_eval()
        if self.trace:
            self.trace_context = (raw_16k, voiced)
        voiced_end_abs = base_offset + voiced.size

        if raw_16k.size >= 512:
            tail = min(raw_16k.size, WINDOW_SAMPLES)
            s0 = raw_16k.size - tail
            tail_segs = [
                {"start": max(0, seg["start"] - s0), "end": min(tail, seg["end"] - s0)}
                for seg in segments
                if seg["end"] > s0
            ]
            latest_q = assess_window_quality(
                raw_16k[s0:],
                sample_rate=TARGET_SAMPLE_RATE,
                vad_segments=tail_segs,
                calibrated_noise_floor_dbfs=self.calibrated_noise_floor_dbfs,
                clipping_ratio_override=self._recent_raw_clip_ratio,
            )
            self._latest_quality = latest_q

        min_voiced_samples = int(round(self.config.min_voiced_seconds * TARGET_SAMPLE_RATE))
        new_windows_scored: list[dict] = []

        if voiced.size > 0:
            if voiced_end_abs >= WINDOW_SAMPLES and voiced.size >= WINDOW_SAMPLES:
                if self._has_early_preview_only:
                    prev_lock = self.engine._locked_label
                    self.engine.reset()
                    self.engine._locked_label = prev_lock
                    self._window_history = []
                    self._timeline_history = []
                    self._window_counter = 0
                    self._timeline_counter = 0
                    self._next_window_start = base_offset
                    self._last_scored_window_end = base_offset
                    self._has_early_preview_only = False

                start_abs = max(self._next_window_start, base_offset)
                while start_abs + WINDOW_SAMPLES <= voiced_end_abs:
                    rel_start = start_abs - base_offset
                    win_audio = voiced[rel_start : rel_start + WINDOW_SAMPLES]
                    win_raw_fb = voiced_raw[rel_start : rel_start + WINDOW_SAMPLES]
                    q, rel_segs = self._assess_span_quality(
                        raw_16k, segments, rel_start, rel_start + WINDOW_SAMPLES, win_raw_fb
                    )
                    self._latest_quality = q
                    w_entry = self._maybe_score_and_record(
                        win_audio,
                        quality=q,
                        vad_segments=rel_segs,
                        start_s=start_abs / float(TARGET_SAMPLE_RATE),
                        end_s=(start_abs + WINDOW_SAMPLES) / float(TARGET_SAMPLE_RATE),
                        voiced_s=(start_abs + WINDOW_SAMPLES) / float(TARGET_SAMPLE_RATE),
                        padded=False,
                        real_samples=WINDOW_SAMPLES,
                    )
                    if w_entry is not None:
                        new_windows_scored.append(w_entry)
                    self._last_scored_window_end = start_abs + WINDOW_SAMPLES
                    start_abs += self._hop_16k_samples
                    self._next_window_start = start_abs

                if force_flush and (voiced_end_abs - self._last_scored_window_end) >= (TARGET_SAMPLE_RATE // 2):
                    tail_start_abs = voiced_end_abs - WINDOW_SAMPLES
                    rel_start = tail_start_abs - base_offset
                    if rel_start >= 0:
                        win_audio = voiced[rel_start : rel_start + WINDOW_SAMPLES]
                        win_raw_fb = voiced_raw[rel_start : rel_start + WINDOW_SAMPLES]
                        q, rel_segs = self._assess_span_quality(
                            raw_16k, segments, rel_start, rel_start + WINDOW_SAMPLES, win_raw_fb
                        )
                        self._latest_quality = q
                        w_entry = self._maybe_score_and_record(
                            win_audio,
                            quality=q,
                            vad_segments=rel_segs,
                            start_s=tail_start_abs / float(TARGET_SAMPLE_RATE),
                            end_s=voiced_end_abs / float(TARGET_SAMPLE_RATE),
                            voiced_s=total_voiced_s,
                            padded=False,
                            real_samples=WINDOW_SAMPLES,
                        )
                        if w_entry is not None:
                            new_windows_scored.append(w_entry)
                        self._last_scored_window_end = voiced_end_abs
                        self._next_window_start = voiced_end_abs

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
                q, rel_segs = self._assess_span_quality(
                    raw_16k, segments, 0, voiced.size, voiced_raw
                )
                self._latest_quality = q
                if not self.enable_quality_gate or q.passed_gate:
                    if self._has_early_preview_only:
                        self.engine.reset()
                        self._window_history = []
                        self._timeline_history = []
                        self._window_counter = 0
                        self._timeline_counter = 0
                    padded_win = tile_pad_audio(voiced, WINDOW_SAMPLES)
                    w_entry = self._maybe_score_and_record(
                        padded_win,
                        quality=q,
                        vad_segments=rel_segs,
                        start_s=0.0,
                        end_s=total_voiced_s,
                        voiced_s=total_voiced_s,
                        padded=True,
                        real_samples=int(voiced.size),
                    )
                    if w_entry is not None:
                        new_windows_scored.append(w_entry)
                    self._last_scored_window_end = voiced_end_abs
                    self._has_early_preview_only = True
                else:
                    self._rejected_windows += 1

        if force_flush and self.debug_save_audio and voiced.size > 0 and self._debug_saved_path is None:
            self._debug_saved_path = save_debug_audio(voiced, f"live_{self.session_id}")

        q_active = self._latest_quality
        if force_flush:
            if q_active is not None:
                self.engine.update_voiced_only(
                    total_voiced_s,
                    quality_score=q_active.quality_score,
                    quality_reason=q_active.reason_code,
                    quality_message=q_active.user_message,
                )
            snap: DecisionSnapshot = self.engine.finalize()
        else:
            snap = self.engine.update_voiced_only(
                total_voiced_s,
                quality_score=q_active.quality_score if q_active is not None else None,
                quality_reason=q_active.reason_code if q_active is not None else None,
                quality_message=q_active.user_message if q_active is not None else None,
            )

        last = self._window_history[-1] if self._window_history else {}
        risk = last.get("session_replay_likelihood", 0.0)
        poor = last.get("quality_score", 100) / 100 < self.config.quality_low_threshold or (
            q_active is not None and q_active.quality_score < self.config.quality_low_threshold
        )
        snap = protect(
            snap,
            max(risk, last.get("replay_likelihood", 0)),
            poor,
            self.rule,
            force_flush,
        )
        self._sync_verdict_driver_flags()
        det_dict = snap.to_api_dict()
        det_dict["replay_likelihood"] = risk
        if (
            self.trace
            and self.trace_count
            and last
            and (force_flush or new_windows_scored)
        ):
            path = self.trace_dir / f"{self.trace_count:06}" / "06_prediction.json"
            info = json.loads(path.read_text())
            info["session_decision"] = det_dict
            info["final"] = force_flush
            path.write_text(json.dumps(info, default=float))
        det_dict["model"] = "DF-Arena 1B"
        det_dict["device"] = self.detector.device
        det_dict["window_results"] = list(self._window_history[-60:])
        det_dict["timeline_windows"] = list(self._timeline_history[-60:])
        det_dict["rejected_windows"] = self._rejected_windows
        det_dict["skipped_speech_windows"] = self._skipped_speech_windows
        det_dict["live_contiguous_windows"] = False
        det_dict["window_seconds"] = round(WINDOW_SAMPLES / float(TARGET_SAMPLE_RATE), 4)
        det_dict["hop_seconds"] = round(self._live_hop_seconds, 2)
        if self._debug_saved_path:
            det_dict["debug_audio_path"] = self._debug_saved_path

        has_speech = total_voiced_s > 0.05
        payload = {
            "type": "final" if force_flush else "update",
            "success": True,
            "session_id": self.session_id,
            "speech_detected": has_speech,
            "state": snap.label,
            "voiced_seconds": round(total_voiced_s, 2),
            "buffered_seconds": round(self.buffer.buffered_seconds, 2),
            "total_stream_seconds": round(self.buffer.total_written / float(self.input_sample_rate), 2),
            "rms_dbfs": q_active.rms_dbfs if q_active is not None else stats.get("rms_dbfs_after", -120.0),
            "quality": q_active.to_dict() if q_active is not None else None,
            "transport": {
                "duplicates_or_late": self.duplicates,
                "frames_received": self._frames_received,
                "frames_dropped": self._frames_dropped,
                "rejected_windows": self._rejected_windows,
                "skipped_speech_windows": self._skipped_speech_windows,
                "enhancement_mode": self.config.enhancement_mode,
                "enhancement_applied_windows": self._enhancement_applied_count,
                "hop_seconds": round(self._live_hop_seconds, 2),
                "live_contiguous_windows": False,
            },
            "new_windows": new_windows_scored,
            "detection": det_dict,
        }
        if self.trace:
            logger.info("Live trace %s transport %s", self.trace_dir.name, payload["transport"])
        return payload

    def _maybe_score_and_record(
        self,
        win_audio: np.ndarray,
        *,
        quality: WindowQuality,
        vad_segments: list[dict[str, int]],
        start_s: float,
        end_s: float,
        voiced_s: float,
        padded: bool,
        voiced_in_window_s: Optional[float] = None,
        speech_ratio: Optional[float] = None,
        real_samples: int = WINDOW_SAMPLES,
    ) -> Optional[dict]:
        """Gate window by capture quality, apply configured enhancement if active, and score via DF-Arena 1B."""
        if self.config.live_contiguous_windows:
            if padded or int(real_samples) != WINDOW_SAMPLES or len(win_audio) != WINDOW_SAMPLES:
                raise ValueError(
                    f"Contiguous live mode requires exact {WINDOW_SAMPLES} real unpadded samples "
                    f"(got len={len(win_audio)}, real={real_samples}, padded={padded})."
                )

        if self.enable_quality_gate and not quality.passed_gate:
            self._rejected_windows += 1
            self._timeline_counter += 1
            self._timeline_history.append(
                {
                    "window": self._timeline_counter,
                    "scored_window": None,
                    "start": round(start_s, 2),
                    "end": round(end_s, 2),
                    "real_samples": int(real_samples),
                    "model_input_samples": int(len(win_audio)),
                    "padded": bool(padded),
                    "skipped": True,
                    "status": "LOW_QUALITY",
                    "skip_reason": quality.reason_code,
                    "voiced_in_window": (
                        round(voiced_in_window_s, 2) if voiced_in_window_s is not None else None
                    ),
                    "speech_ratio": (
                        round(speech_ratio, 3) if speech_ratio is not None else round(quality.speech_ratio, 3)
                    ),
                    "ai_probability": None,
                    "genuine_probability": None,
                    "aggregate_ai_probability": None,
                    "quality_score": round(quality.quality_score * 100.0, 1),
                    "quality_weight": 0.0,
                    "snr_db": quality.snr_db,
                    "quality_reason": quality.reason_code,
                    "down_weighted": True,
                    "contributed_to_verdict": False,
                    "in_active_median": False,
                    "enhanced": False,
                }
            )
            self.engine.update_voiced_only(
                voiced_s,
                quality_score=quality.quality_score,
                quality_reason=quality.reason_code,
                quality_message=quality.user_message,
            )
            logger.info(
                json.dumps(
                    {
                        "event": "live_window_rejected",
                        "session_id": self.session_id,
                        "start_s": round(start_s, 2),
                        "end_s": round(end_s, 2),
                        "reason_code": quality.reason_code,
                        "quality_score": quality.quality_score,
                        "snr_db": quality.snr_db,
                        "rms_dbfs": quality.rms_dbfs,
                        "clipping_ratio": quality.clipping_ratio,
                    }
                )
            )
            return None

        started = time.perf_counter()
        proc_audio, was_enhanced = apply_configured_enhancement(
            win_audio,
            mode=self.config.enhancement_mode,
            quality=quality,
            snr_threshold_db=self.config.enhancement_snr_threshold_db,
            snr_transition_db=self.config.enhancement_snr_transition_db,
            min_flatness=self.config.enhancement_min_flatness,
            min_bandwidth_hz=self.config.enhancement_min_bandwidth_hz,
            sr=TARGET_SAMPLE_RATE,
            vad_segments=vad_segments if not padded else None,
        )
        if was_enhanced:
            self._enhancement_applied_count += 1

        if self.trace:
            exact = self.detector.prepare_window(proc_audio)
            scored = self.detector.score_exact(exact.copy())
        else:
            scored = self.detector.score_window(proc_audio)
        p_ai = scored["ai_probability"]
        p_gen = scored["genuine_probability"]
        risk = likelihood(quality.to_dict(), self.rule)
        recent = self._window_history[-max(1, self.config.median_window - 1) :]
        session_risk = float(np.mean([w["replay_likelihood"] for w in recent] + [risk]))
        if (
            session_risk >= self.rule["cutoff"]
            and self.config.replay_threshold is not None
        ):
            self.engine.config = replace(
                self.config, live_threshold=self.config.replay_threshold
            ).for_mode("live")
        else:
            self.engine.config = self.config
        eff_weight = quality.weight if self.enable_quality_gate else 1.0
        snap = self.engine.update(
            p_ai,
            voiced_seconds=voiced_s,
            quality_weight=eff_weight,
            quality_score=quality.quality_score if self.enable_quality_gate else 1.0,
            snr_db=quality.snr_db,
            quality_reason=quality.reason_code,
            quality_message=quality.user_message,
        )
        snap = protect(
            snap,
            max(risk, session_risk),
            quality.quality_score < self.config.quality_low_threshold,
            self.rule,
            False,
        )
        self._window_counter += 1
        self._timeline_counter += 1

        down_weighted = bool(eff_weight < 0.99 or quality.reason_code != "OK")
        win_status = "AI" if p_ai >= self.engine.config.threshold else "GENUINE"
        entry = {
            "window": self._window_counter,
            "timeline_window": self._timeline_counter,
            "scored_window": self._window_counter,
            "replay_likelihood": risk,
            "session_replay_likelihood": session_risk,
            "start": round(start_s, 2),
            "end": round(end_s, 2),
            "real_samples": int(real_samples),
            "model_input_samples": int(len(proc_audio)),
            "voiced_in_window": (
                round(voiced_in_window_s, 2) if voiced_in_window_s is not None else round(end_s - start_s, 2)
            ),
            "speech_ratio": (
                round(speech_ratio, 3) if speech_ratio is not None else round(quality.speech_ratio, 3)
            ),
            "ai_probability": round(p_ai * 100.0, 2),
            "genuine_probability": round(p_gen * 100.0, 2),
            "aggregate_ai_probability": round(snap.ai_probability * 100.0, 2),
            "status": win_status,
            "skipped": False,
            "skip_reason": None,
            "label": snap.label,
            "verdict": snap.verdict,
            "logits": scored["logits"],
            "latency_ms": scored["latency_ms"],
            "padded": bool(padded),
            "quality_score": round(quality.quality_score * 100.0, 1),
            "quality_weight": round(eff_weight, 3),
            "down_weighted": down_weighted,
            "contributed_to_verdict": True,
            "in_active_median": True,
            "snr_db": quality.snr_db,
            "quality_reason": quality.reason_code,
            "capture_metrics": quality.to_dict(),
            "enhanced": bool(was_enhanced),
        }
        if self.trace:
            processing_ms = (time.perf_counter() - started) * 1000
            self.trace_count += 1
            folder = self.trace_dir / f"{self.trace_count:06}"
            folder.mkdir(parents=True)
            native = self.buffer.snapshot()[0]
            for i, (name, wave) in enumerate(
                zip(
                    [
                        "01_raw_microphone",
                        "02_resampled_16k",
                        "03_vad_output",
                        "04_processed_window",
                        "05_exact_model_input",
                    ],
                    [native, *self.trace_context, proc_audio, exact],
                )
            ):
                sf.write(
                    folder / (name + ".wav"),
                    wave,
                    self.input_sample_rate if i == 0 else 16000,
                    subtype="FLOAT",
                )
            info = dict(
                entry,
                track={
                    k: v
                    for k, v in (self.track_settings or {}).items()
                    if k
                    in (
                        "sampleRate",
                        "channelCount",
                        "echoCancellation",
                        "autoGainControl",
                        "noiseSuppression",
                    )
                },
                sample_rate=16000,
                sample_count=len(exact),
                duration=len(exact) / 16000,
                quality=quality.to_dict(),
                ai_score=p_ai,
                human_score=p_gen,
                processing_ms=processing_ms,
                decision=snap.to_api_dict(),
                native_rate=self.input_sample_rate,
                received=self._frames_received,
                dropped=self._frames_dropped,
                duplicates_or_late=self.duplicates,
            )
            (folder / "06_prediction.json").write_text(json.dumps(info, default=float))
        self._window_history.append(entry)
        timeline_entry = dict(entry)
        timeline_entry["window"] = self._timeline_counter
        self._timeline_history.append(timeline_entry)

        logger.info(
            json.dumps(
                {
                    "event": "live_window_scored",
                    "session_id": self.session_id,
                    "window": self._window_counter,
                    "timeline_window": self._timeline_counter,
                    "replay_likelihood": risk,
                    "session_replay_likelihood": session_risk,
                    "start_s": entry["start"],
                    "end_s": entry["end"],
                    "real_samples": entry["real_samples"],
                    "voiced_s": round(voiced_s, 2),
                    "voiced_in_window_s": entry["voiced_in_window"],
                    "raw_ai_pct": entry["ai_probability"],
                    "logits": scored["logits"],
                    "ema_pct": round(snap.ema_probability * 100.0, 2),
                    "median_pct": round(snap.median_probability * 100.0, 2),
                    "aggregate_pct": entry["aggregate_ai_probability"],
                    "threshold_pct": round(self.config.threshold * 100.0, 2),
                    "quality_pct": entry["quality_score"],
                    "snr_db": quality.snr_db,
                    "quality_reason": quality.reason_code,
                    "enhanced": bool(was_enhanced),
                    "label": snap.label,
                    "latency_ms": scored["latency_ms"],
                }
            )
        )
        return entry
