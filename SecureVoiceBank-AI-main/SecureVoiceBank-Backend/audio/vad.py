import threading
import numpy as np
import torch
from silero_vad import load_silero_vad, get_speech_timestamps


# Load the VAD model once when the backend starts.
model = load_silero_vad()
_vad_lock = threading.Lock()


def detect_speech(
    audio: torch.Tensor,
    sampling_rate: int = 16000,
    threshold: float = 0.45,
    min_speech_duration_ms: int = 200,
    min_silence_duration_ms: int = 150,
    speech_pad_ms: int = 50,
):
    """Detect speech regions in a 16 kHz mono float32 waveform.

    Returns a list of dicts with ``start`` and ``end`` sample indexes.
    """
    if audio.numel() == 0:
        return []

    # Silero VAD holds mutable RNN state internally and resets it per call,
    # so serialize calls across worker threads for thread safety.
    with _vad_lock, torch.inference_mode():
        speech_timestamps = get_speech_timestamps(
            audio,
            model,
            sampling_rate=sampling_rate,
            threshold=threshold,
            min_speech_duration_ms=min_speech_duration_ms,
            min_silence_duration_ms=min_silence_duration_ms,
            speech_pad_ms=speech_pad_ms,
        )

    return speech_timestamps


def extract_voiced_speech(
    audio_16k: np.ndarray,
    sample_rate: int = 16000,
    merge_gap_ms: int = 150,
) -> tuple[np.ndarray, list[dict[str, int]], float]:
    """Extract speech-only regions using Silero VAD, merging tiny inter-word gaps.

    Returns ``(voiced_audio, merged_segments, speech_ratio)``.
    """
    arr = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32), [], 0.0

    # Fast silence short-circuit: avoid wasting VAD cycles on digital zeros
    if float(np.max(np.abs(arr))) < 1e-5:
        return np.zeros(0, dtype=np.float32), [], 0.0

    raw_segments = detect_speech(torch.from_numpy(arr), sampling_rate=sample_rate)
    if not raw_segments:
        return np.zeros(0, dtype=np.float32), [], 0.0

    merge_gap_samples = int(round(merge_gap_ms * sample_rate / 1000.0))
    merged: list[dict[str, int]] = []
    for seg in raw_segments:
        start = max(0, int(seg["start"]))
        end = min(arr.size, int(seg["end"]))
        if end <= start:
            continue
        if merged and (start - merged[-1]["end"]) <= merge_gap_samples:
            merged[-1]["end"] = max(merged[-1]["end"], end)
        else:
            merged.append({"start": start, "end": end})

    if not merged:
        return np.zeros(0, dtype=np.float32), [], 0.0

    parts = [arr[s["start"] : s["end"]] for s in merged]
    voiced = np.concatenate(parts).astype(np.float32, copy=False)
    speech_ratio = float(voiced.size) / float(arr.size)
    return voiced, merged, speech_ratio
