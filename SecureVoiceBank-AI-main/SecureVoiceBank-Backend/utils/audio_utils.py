"""Backward-compatible wrapper delegating to the unified PyAV audio loader."""

from __future__ import annotations

from audio.loader import (
    TARGET_SAMPLE_RATE,
    decode_audio_bytes,
    decode_audio_file,
)


def load_audio(file_path: str):
    """Load and condition audio as a mono 16 kHz float32 waveform in [-1, 1]."""
    audio, meta = decode_audio_file(file_path, target_sr=TARGET_SAMPLE_RATE, condition=True)
    return audio, int(meta.sample_rate)


def load_audio_from_bytes(data: bytes, filename: str = "audio.wav"):
    """Load and condition audio bytes in memory as a mono 16 kHz float32 waveform."""
    audio, meta = decode_audio_bytes(data, filename=filename, target_sr=TARGET_SAMPLE_RATE, condition=True)
    return audio, int(meta.sample_rate), meta
