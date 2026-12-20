"""Backward-compatible WAV conversion helper powered by the unified PyAV loader."""

from __future__ import annotations

import tempfile
from pathlib import Path

from audio.loader import TARGET_SAMPLE_RATE, decode_audio_file, encode_wav_bytes


def convert_to_wav(input_path: str) -> str:
    """Convert any supported audio file to 16 kHz mono PCM16 WAV using unified PyAV decoding."""
    audio, meta = decode_audio_file(input_path, target_sr=TARGET_SAMPLE_RATE, condition=True)
    wav_bytes = encode_wav_bytes(audio, meta.sample_rate)

    output_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    output_path = output_file.name
    try:
        output_file.write(wav_bytes)
    finally:
        output_file.close()
    return output_path
