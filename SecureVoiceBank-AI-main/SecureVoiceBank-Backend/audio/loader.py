"""Unified audio decoding, format handling, and signal conditioning.

Used identically by:
- File upload detection (`POST /api/detect`)
- Live microphone WebSocket & HTTP detection (`/ws/live-detect`, `/api/live-detect`)
- Calibration (`scripts/calibrate.py`)
- Unit, integration, and stress tests

Uses PyAV (in-process FFmpeg libavcodec/libavformat/libmp3lame) as the single
consistent decoder for WAV, MP3, MPEG, M4A, FLAC, OGG, AAC, and WebM without
requiring an external ffmpeg binary on PATH and without writing raw audio to disk.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import math
from pathlib import Path
from typing import Optional

import av
import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt


TARGET_SAMPLE_RATE = 16000
SUPPORTED_EXTENSIONS = frozenset(
    {".wav", ".mp3", ".mpeg", ".mpga", ".m4a", ".flac", ".ogg", ".aac", ".webm"}
)

# Cap MP3/MPEG leading/trailing encoder-padding trim to 250 ms so real silence
# recordings or deliberate pauses are never mistakenly stripped.
MAX_MP3_EDGE_TRIM_SECONDS = 0.25
MP3_SILENCE_EPS = 1e-4

TARGET_RMS_DBFS = -20.0
MIN_NORMALIZE_RMS = 1e-4  # -80 dBFS: do not amplify pure silence / digital noise floor
MAX_NORMALIZE_GAIN_DB = 24.0
PEAK_CEILING = 0.95


class AudioDecodeError(ValueError):
    """Raised when an audio file or buffer is empty, corrupt, or unsupported."""


@dataclass(frozen=True)
class AudioMetadata:
    container: str
    codec: str
    original_sample_rate: int
    original_channels: int
    sample_rate: int
    channels: int
    original_duration_s: float
    decoded_duration_s: float
    bad_packets: int
    ok_packets: int
    trimmed_lead_s: float
    trimmed_tail_s: float
    dc_offset_before: float
    rms_dbfs_before: float
    rms_dbfs_after: float
    stereo_lag_samples: int


def _frame_to_planar_float32(frame: av.AudioFrame) -> np.ndarray:
    """Convert any PyAV AudioFrame into shape (channels, samples) float32 in [-1, 1]."""
    arr = frame.to_ndarray()
    if arr.dtype == np.int16:
        arr = arr.astype(np.float32) / 32768.0
    elif arr.dtype == np.int32:
        arr = arr.astype(np.float32) / 2147483648.0
    elif arr.dtype == np.uint8:
        arr = (arr.astype(np.float32) - 128.0) / 128.0
    else:
        arr = arr.astype(np.float32, copy=False)

    n_ch = max(1, int(frame.layout.nb_channels))
    if frame.format.is_planar:
        if arr.ndim == 1:
            return arr.reshape(1, -1)
        return arr[:n_ch, :]
    # Packed format: PyAV returns (1, samples * channels) or (samples, channels)
    flat = arr.reshape(-1)
    n_samples = flat.size // n_ch
    if n_samples == 0:
        return np.zeros((n_ch, 0), dtype=np.float32)
    return flat[: n_samples * n_ch].reshape(n_samples, n_ch).T


def downmix_to_mono(channels_arr: np.ndarray, sample_rate: int) -> tuple[np.ndarray, int]:
    """Convert (channels, samples) float32 array to mono without comb-filtering or +3 dB clipping.

    For dual-mic stereo streams with small acoustic inter-channel time delays
    (typically 0.1-1.3 ms), estimates lag via normalized cross-correlation and
    applies energy-weighted delay-and-sum (Maximum-Ratio Combining). For mono
    or identical channels this reduces cleanly to exact average downmix.
    """
    if channels_arr.ndim == 1:
        return channels_arr.astype(np.float32, copy=False), 0

    n_ch, n_samples = channels_arr.shape
    if n_samples == 0:
        return np.zeros(0, dtype=np.float32), 0
    if n_ch == 1:
        return channels_arr[0].astype(np.float32, copy=False), 0

    if n_ch > 2:
        # Energy-weighted average across active channels
        powers = np.mean(np.square(channels_arr, dtype=np.float64), axis=1) + 1e-12
        weights = (powers / np.sum(powers)).astype(np.float32)
        return np.sum(channels_arr * weights[:, None], axis=0, dtype=np.float32), 0

    left = channels_arr[0].astype(np.float32, copy=False)
    right = channels_arr[1].astype(np.float32, copy=False)
    p_l = float(np.mean(np.square(left, dtype=np.float64))) + 1e-12
    p_r = float(np.mean(np.square(right, dtype=np.float64))) + 1e-12

    # If one channel is effectively dead (>18 dB quieter), take the active channel directly.
    if p_l > p_r * 64.0:
        return left.copy(), 0
    if p_r > p_l * 64.0:
        return right.copy(), 0

    # Estimate small acoustic inter-mic lag (+-1.5 ms) on a middle 2 s segment.
    max_lag = min(64, max(8, int(sample_rate * 0.0015)))
    mid = n_samples // 2
    half = min(sample_rate, n_samples // 2)
    seg_l = left[mid - half : mid + half]
    seg_r = right[mid - half : mid + half]

    best_lag = 0
    sign = 1.0
    if len(seg_l) > 2 * max_lag + 16:
        s_l = seg_l - float(np.mean(seg_l))
        s_r = seg_r - float(np.mean(seg_r))
        denom = float(np.linalg.norm(s_l) * np.linalg.norm(s_r)) + 1e-12
        best_c = float(np.dot(s_l, s_r) / denom)
        c0 = best_c
        # Vectorized FFT cross-correlation for speed and exactness
        n_fft = 1 << (len(s_l) * 2 - 1).bit_length()
        xcorr = np.fft.irfft(np.fft.rfft(s_l, n=n_fft) * np.conj(np.fft.rfft(s_r, n=n_fft)), n=n_fft)
        # Positive lags [0..max_lag] at xcorr[0..max_lag]; negative lags [-max_lag..-1] at xcorr[-max_lag:]
        pos_c = xcorr[: max_lag + 1] / denom
        neg_c = xcorr[n_fft - max_lag :] / denom
        cand_lags = np.concatenate([np.arange(-max_lag, 0), np.arange(0, max_lag + 1)])
        cand_vals = np.concatenate([neg_c, pos_c])
        idx = int(np.argmax(np.abs(cand_vals)))
        if abs(float(cand_vals[idx])) > abs(c0) + 0.05 and abs(float(cand_vals[idx])) > 0.35:
            best_lag = int(cand_lags[idx])
            best_c = float(cand_vals[idx])
        sign = 1.0 if best_c >= 0 else -1.0

    if best_lag > 0:
        right_aligned = np.zeros_like(right)
        right_aligned[best_lag:] = right[:-best_lag]
    elif best_lag < 0:
        right_aligned = np.zeros_like(right)
        right_aligned[:best_lag] = right[-best_lag:]
    else:
        right_aligned = right

    w_l = p_l / (p_l + p_r)
    w_r = p_r / (p_l + p_r)
    mono = (w_l * left + w_r * sign * right_aligned).astype(np.float32)
    return mono, best_lag


def trim_mp3_encoder_padding(
    wav: np.ndarray,
    sample_rate: int,
    codec_delay: int = 0,
) -> tuple[np.ndarray, float, float]:
    """Trim leading/trailing encoder delay and near-zero MP3 frame padding safely.

    Caps trim to MAX_MP3_EDGE_TRIM_SECONDS so genuine silence files or real pauses
    are preserved intact.
    """
    n = len(wav)
    if n == 0:
        return wav, 0.0, 0.0

    # If the entire signal is silence, keep it intact so VAD reports NO_SPEECH cleanly.
    if float(np.max(np.abs(wav))) <= MP3_SILENCE_EPS:
        return wav, 0.0, 0.0

    max_trim = int(round(MAX_MP3_EDGE_TRIM_SECONDS * sample_rate))
    nz = np.flatnonzero(np.abs(wav) > MP3_SILENCE_EPS)
    if len(nz) == 0:
        return wav, 0.0, 0.0

    lead_trim = min(int(nz[0]), max(max_trim, int(codec_delay)))
    tail_zeros = int(n - 1 - nz[-1])
    tail_trim = min(tail_zeros, max_trim)

    # Ensure we never trim away everything
    if lead_trim + tail_trim >= n - int(0.05 * sample_rate):
        return wav, 0.0, 0.0

    end_idx = n - tail_trim if tail_trim > 0 else n
    trimmed = wav[lead_trim:end_idx]
    return trimmed, lead_trim / sample_rate, tail_trim / sample_rate


def normalize_window_rms(window_16k: np.ndarray) -> np.ndarray:
    """Normalize a single 16 kHz analysis window to -20 dBFS (peak <= 0.95) so Upload and Live match identically."""
    x = np.asarray(window_16k, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    x = (x - float(np.mean(x, dtype=np.float64))).astype(np.float32)
    rms_cur = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-12)
    if rms_cur > MIN_NORMALIZE_RMS:
        target_rms = 10.0 ** (TARGET_RMS_DBFS / 20.0)
        max_gain = 10.0 ** (MAX_NORMALIZE_GAIN_DB / 20.0)
        gain = min(target_rms / rms_cur, max_gain)
        x = (x * gain).astype(np.float32)
    peak = float(np.max(np.abs(x)))
    if peak > PEAK_CEILING:
        x = (x * (PEAK_CEILING / peak)).astype(np.float32)
    return np.clip(x, -1.0, 1.0).astype(np.float32, copy=False)


def condition_mono_audio(
    mono: np.ndarray,
    orig_sr: int,
    target_sr: int = TARGET_SAMPLE_RATE,
    *,
    remove_dc: bool = True,
    normalize_rms: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    """Shared conditioning pipeline used identically by Upload, Live, Calibrate, and Tests.

    Steps:
    1. float32 conversion & NaN/Inf sanitization
    2. DC offset removal (mean subtraction)
    3. Single polyphase resample to target_sr (16 kHz) on the full buffer
    4. Gentle 20 Hz 2nd-order Butterworth high-pass filter (removes subsonic DC drift)
    5. Safe RMS normalization to -20 dBFS (capped at +24 dB, skipped on silence)
    6. Soft peak ceiling at 0.95 & strict [-1.0, 1.0] bounds
    """
    if orig_sr <= 0:
        raise AudioDecodeError(f"Invalid sample rate: {orig_sr}")

    x = np.asarray(mono, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return np.zeros(0, dtype=np.float32), {
            "dc_offset_before": 0.0,
            "rms_dbfs_before": -120.0,
            "rms_dbfs_after": -120.0,
        }

    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    dc_before = float(np.mean(x, dtype=np.float64))
    rms_before = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-12)
    rms_dbfs_before = float(20.0 * math.log10(rms_before))

    if remove_dc:
        x = (x - dc_before).astype(np.float32)

    if int(orig_sr) != int(target_sr) and x.size > 0:
        g = math.gcd(int(orig_sr), int(target_sr))
        up = int(target_sr) // g
        down = int(orig_sr) // g
        x = resample_poly(x, up, down).astype(np.float32)

    # Remove residual subsonic DC drift (<20 Hz) without affecting speech fundamentals (>=80 Hz)
    if remove_dc and x.size > 64 and target_sr >= 8000:
        sos = butter(2, 20.0, btype="highpass", fs=float(target_sr), output="sos")
        x = sosfiltfilt(sos, x).astype(np.float32)

    if normalize_rms and x.size > 0:
        rms_cur = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-12)
        if rms_cur > MIN_NORMALIZE_RMS:
            target_rms = 10.0 ** (TARGET_RMS_DBFS / 20.0)
            max_gain = 10.0 ** (MAX_NORMALIZE_GAIN_DB / 20.0)
            gain = min(target_rms / rms_cur, max_gain)
            x = (x * gain).astype(np.float32)

    peak = float(np.max(np.abs(x))) if x.size > 0 else 0.0
    if peak > PEAK_CEILING:
        x = (x * (PEAK_CEILING / peak)).astype(np.float32)

    x = np.clip(x, -1.0, 1.0).astype(np.float32, copy=False)
    rms_after = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-12)
    rms_dbfs_after = float(20.0 * math.log10(rms_after))

    return x, {
        "dc_offset_before": round(dc_before, 6),
        "rms_dbfs_before": round(rms_dbfs_before, 2),
        "rms_dbfs_after": round(rms_dbfs_after, 2),
    }


def decode_audio_bytes(
    data: bytes,
    filename: str = "audio.wav",
    target_sr: int = TARGET_SAMPLE_RATE,
    *,
    condition: bool = True,
) -> tuple[np.ndarray, AudioMetadata]:
    """Decode any supported audio format in memory using PyAV (FFmpeg) and condition it."""
    if not data or len(data) == 0:
        raise AudioDecodeError("Audio input is empty.")

    ext = Path(filename).suffix.lower() if filename else ""
    if ext and ext not in SUPPORTED_EXTENSIONS:
        raise AudioDecodeError(
            f"Unsupported audio format '{ext}'. Supported formats: WAV, MP3, MPEG, M4A, FLAC, OGG, AAC, WebM."
        )

    try:
        container = av.open(io.BytesIO(data))
    except Exception as exc:
        raise AudioDecodeError(
            "Could not decode audio file. Please provide a valid, uncorrupted WAV, MP3, MPEG, M4A, FLAC, OGG, or AAC recording."
        ) from exc

    with container:
        if not container.streams.audio:
            raise AudioDecodeError("Audio file contains no audio stream.")

        stream = container.streams.audio[0]
        container_name = str(container.format.name or "unknown")
        codec_name = str(stream.codec_context.name or "unknown")
        orig_sr = int(stream.rate or 0)
        orig_ch = int(stream.channels or 1)
        codec_delay = int(getattr(stream.codec_context, "delay", 0) or 0)
        orig_dur = float(container.duration) / av.time_base if container.duration else 0.0

        if orig_sr <= 0:
            raise AudioDecodeError("Audio stream reported an invalid sample rate.")

        chunks: list[np.ndarray] = []
        ok_packets = 0
        bad_packets = 0

        try:
            for packet in container.demux(stream):
                if packet.dts is None:
                    continue
                try:
                    frames = packet.decode()
                    ok_packets += 1
                except av.error.FFmpegError:
                    bad_packets += 1
                    continue
                for frame in frames:
                    arr = _frame_to_planar_float32(frame)
                    if arr.shape[1] > 0:
                        chunks.append(arr)
        except av.error.FFmpegError as exc:
            if ok_packets == 0:
                raise AudioDecodeError("Audio stream is corrupted and could not be decoded.") from exc
            bad_packets += 1

        # Flush codec buffer
        try:
            for frame in stream.codec_context.decode(None):
                arr = _frame_to_planar_float32(frame)
                if arr.shape[1] > 0:
                    chunks.append(arr)
        except Exception:
            pass

    if not chunks or ok_packets == 0:
        raise AudioDecodeError("Audio file contains no decodable audio frames.")

    total_packets = ok_packets + bad_packets
    if total_packets > 4 and (bad_packets / total_packets) > 0.25:
        raise AudioDecodeError(
            f"Audio stream is heavily corrupted ({bad_packets}/{total_packets} unreadable packets)."
        )

    raw_channels = np.concatenate(chunks, axis=1)
    if raw_channels.shape[1] == 0:
        raise AudioDecodeError("Decoded audio stream is empty.")

    mono, stereo_lag = downmix_to_mono(raw_channels, orig_sr)

    # Trim MP3/MPEG encoder delay and frame padding consistently
    is_mp3_family = (
        "mp3" in codec_name.lower()
        or "mp3" in container_name.lower()
        or ext in {".mp3", ".mpeg", ".mpga"}
    )
    trimmed_lead_s = 0.0
    trimmed_tail_s = 0.0
    if is_mp3_family:
        mono, trimmed_lead_s, trimmed_tail_s = trim_mp3_encoder_padding(
            mono, orig_sr, codec_delay=codec_delay
        )

    if condition:
        out_wav, stats = condition_mono_audio(mono, orig_sr, target_sr=target_sr)
        out_sr = int(target_sr)
    else:
        if orig_sr != target_sr and mono.size > 0:
            g = math.gcd(orig_sr, target_sr)
            out_wav = resample_poly(mono, target_sr // g, orig_sr // g).astype(np.float32)
            out_sr = int(target_sr)
        else:
            out_wav = mono.astype(np.float32, copy=False)
            out_sr = orig_sr
        rms = float(np.sqrt(np.mean(np.square(out_wav, dtype=np.float64))) + 1e-12)
        rms_db = round(20.0 * math.log10(rms), 2)
        stats = {
            "dc_offset_before": round(float(np.mean(mono, dtype=np.float64)), 6),
            "rms_dbfs_before": rms_db,
            "rms_dbfs_after": rms_db,
        }

    meta = AudioMetadata(
        container=container_name,
        codec=codec_name,
        original_sample_rate=orig_sr,
        original_channels=orig_ch,
        sample_rate=out_sr,
        channels=1,
        original_duration_s=round(orig_dur if orig_dur > 0 else len(mono) / orig_sr, 3),
        decoded_duration_s=round(len(out_wav) / out_sr, 3),
        bad_packets=bad_packets,
        ok_packets=ok_packets,
        trimmed_lead_s=round(trimmed_lead_s, 4),
        trimmed_tail_s=round(trimmed_tail_s, 4),
        dc_offset_before=stats["dc_offset_before"],
        rms_dbfs_before=stats["rms_dbfs_before"],
        rms_dbfs_after=stats["rms_dbfs_after"],
        stereo_lag_samples=stereo_lag,
    )
    return out_wav, meta


def decode_audio_file(
    file_path: str | Path,
    target_sr: int = TARGET_SAMPLE_RATE,
    *,
    condition: bool = True,
) -> tuple[np.ndarray, AudioMetadata]:
    """Read an audio file from disk and decode via the unified PyAV loader."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise AudioDecodeError(f"Audio file not found: {path.name}")
    return decode_audio_bytes(
        path.read_bytes(),
        filename=path.name,
        target_sr=target_sr,
        condition=condition,
    )


def encode_wav_bytes(mono_wav: np.ndarray, sample_rate: int) -> bytes:
    """Encode a mono float32 waveform into standard PCM_16 WAV bytes in memory."""
    buf = io.BytesIO()
    sf.write(buf, np.clip(mono_wav, -1.0, 1.0).astype(np.float32), int(sample_rate), format="WAV", subtype="PCM_16")
    return buf.getvalue()


def transcode_to_mp3_bytes(mono_wav: np.ndarray, sample_rate: int, bitrate: int = 128000) -> bytes:
    """Encode a mono float32 waveform into MP3 bytes via PyAV libmp3lame (in memory)."""
    # LAME supports standard MPEG-1/2 sample rates (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000)
    buf = io.BytesIO()
    pcm = np.clip(np.asarray(mono_wav, dtype=np.float32).reshape(-1), -1.0, 1.0)
    with av.open(buf, mode="w", format="mp3") as out:
        stream = out.add_stream("libmp3lame", rate=int(sample_rate))
        stream.bit_rate = int(bitrate)
        stream.layout = "mono"
        frame_size = 1152
        for pos in range(0, len(pcm), frame_size):
            seg = pcm[pos : pos + frame_size]
            frame = av.AudioFrame.from_ndarray(seg.reshape(1, -1), format="fltp", layout="mono")
            frame.sample_rate = int(sample_rate)
            for pkt in stream.encode(frame):
                out.mux(pkt)
        for pkt in stream.encode(None):
            out.mux(pkt)
    return buf.getvalue()
