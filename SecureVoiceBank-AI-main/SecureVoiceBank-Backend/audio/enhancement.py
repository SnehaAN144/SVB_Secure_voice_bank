"""Configurable, evidence-based audio enhancement for live microphone detection.

IMPORTANT DESIGN CONSTRAINT:
Enhancement is NEVER enabled blindly. Every option (A: none, B: browser DSP,
C: high-pass + DC removal, D: light low-SNR stationary spectral gate,
E: Ephraim-Malah MMSE-LSA speech enhancer) is A/B tested on validation data
against BOTH human and AI recall before selecting a default in config.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy.signal import butter, istft, sosfiltfilt, stft

from audio.quality import WindowQuality


ENHANCEMENT_NONE = "none"
ENHANCEMENT_HIGHPASS_DC = "highpass_dc"
ENHANCEMENT_SPECTRAL_GATE = "stationary_spectral_gate"
ENHANCEMENT_MMSE_LSA = "mmse_lsa"


def apply_highpass_dc(audio_16k: np.ndarray, sr: int = 16000, cutoff_hz: float = 80.0) -> np.ndarray:
    """Option C: DC offset removal + 4th-order 80 Hz high-pass filter.

    Removes HVAC/fan sub-bass rumble, 50/60 Hz hum fundamentals, and desk thumps
    without touching speech formants or high-frequency vocoder artifacts.
    """
    x = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if x.size < 64:
        return x.copy()
    x = x - float(np.mean(x, dtype=np.float64))
    sos = butter(4, float(cutoff_hz), btype="highpass", fs=float(sr), output="sos")
    y = sosfiltfilt(sos, x).astype(np.float32)
    return np.clip(y, -1.0, 1.0).astype(np.float32, copy=False)


def _estimate_noise_psd(
    mag_sq: np.ndarray,
    *,
    non_speech_frame_mask: Optional[np.ndarray] = None,
    percentile: float = 15.0,
) -> np.ndarray:
    """Estimate stationary per-frequency noise power spectral density."""
    if non_speech_frame_mask is not None and int(np.sum(non_speech_frame_mask)) >= 4:
        return np.median(mag_sq[:, non_speech_frame_mask], axis=1, keepdims=True)
    return np.percentile(mag_sq, percentile, axis=1, keepdims=True)


def apply_stationary_spectral_gate(
    audio_16k: np.ndarray,
    *,
    sr: int = 16000,
    vad_segments: Optional[list[dict[str, int]]] = None,
    over_subtraction: float = 0.85,
    gain_floor: float = 0.35,
    preserve_hf_above_hz: float = 4500.0,
) -> np.ndarray:
    """Option D: Light stationary-noise Wiener/spectral gate for low-SNR windows only.

    Uses a conservative gain floor (-9.1 dB) and tapers suppression above 4.5 kHz
    so neural vocoder spectral/phase cues remain intact while reducing steady fan/hum noise.
    """
    x = apply_highpass_dc(audio_16k, sr=sr, cutoff_hz=70.0)
    if x.size < 1024:
        return x

    nperseg = 512
    noverlap = 384  # 75% overlap for artifact-free COLA reconstruction
    freqs, _, Z = stft(x, fs=float(sr), nperseg=nperseg, noverlap=noverlap, window="hann")
    mag_sq = np.abs(Z) ** 2

    # Build frame-level non-speech mask if VAD segments are supplied
    non_speech_mask = None
    if vad_segments is not None and mag_sq.shape[1] > 4:
        hop = nperseg - noverlap
        speech_sample_mask = np.zeros(x.size, dtype=bool)
        for seg in vad_segments:
            s = max(0, min(x.size, int(seg["start"])))
            e = max(0, min(x.size, int(seg["end"])))
            if e > s:
                speech_sample_mask[s:e] = True
        frame_speech = np.zeros(mag_sq.shape[1], dtype=bool)
        for fi in range(mag_sq.shape[1]):
            c = min(x.size - 1, fi * hop)
            s0 = max(0, c - nperseg // 2)
            e0 = min(x.size, c + nperseg // 2)
            if e0 > s0 and float(np.mean(speech_sample_mask[s0:e0])) > 0.3:
                frame_speech[fi] = True
        non_speech_mask = ~frame_speech

    noise_psd = _estimate_noise_psd(mag_sq, non_speech_frame_mask=non_speech_mask, percentile=15.0)
    post_snr = mag_sq / (noise_psd + 1e-12)
    gain = np.clip(1.0 - (over_subtraction / np.maximum(post_snr, 1e-6)), gain_floor, 1.0)

    # Smooth gain slightly across time (3-frame moving average) to eliminate musical noise
    if gain.shape[1] >= 3:
        k = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        gain_sm = np.empty_like(gain)
        gain_sm[:, 0] = gain[:, 0]
        gain_sm[:, -1] = gain[:, -1]
        gain_sm[:, 1:-1] = k[0] * gain[:, :-2] + k[1] * gain[:, 1:-1] + k[2] * gain[:, 2:]
        gain = gain_sm

    # Taper attenuation gently above preserve_hf_above_hz to protect high-frequency vocoder cues
    if preserve_hf_above_hz < (sr / 2.0):
        hf_blend = np.clip((freqs - preserve_hf_above_hz) / (sr / 2.0 - preserve_hf_above_hz), 0.0, 1.0)[:, None]
        # Above 4.5 kHz, raise effective floor toward 0.65
        gain = gain * (1.0 - 0.5 * hf_blend) + 0.5 * hf_blend * np.maximum(gain, 0.65)

    _, y = istft(Z * gain, fs=float(sr), nperseg=nperseg, noverlap=noverlap, window="hann")
    y = y[: x.size].astype(np.float32)
    return np.clip(y, -1.0, 1.0).astype(np.float32, copy=False)


def apply_mmse_lsa_enhancer(
    audio_16k: np.ndarray,
    *,
    sr: int = 16000,
    vad_segments: Optional[list[dict[str, int]]] = None,
    alpha_dd: float = 0.96,
    gain_floor: float = 0.15,
) -> np.ndarray:
    """Option E: Decision-directed Ephraim-Malah MMSE-LSA speech enhancer (pure SciPy/NumPy).

    Stronger statistical speech enhancement (comparable to classical RNNoise/MMSE-STSA)
    used in Step 4 A/B testing to measure whether aggressive denoising helps or hurts AI recall.
    """
    from scipy.special import exp1

    x = apply_highpass_dc(audio_16k, sr=sr, cutoff_hz=70.0)
    if x.size < 1024:
        return x

    nperseg = 512
    noverlap = 384
    _, _, Z = stft(x, fs=float(sr), nperseg=nperseg, noverlap=noverlap, window="hann")
    mag_sq = np.abs(Z) ** 2
    n_bins, n_frames = mag_sq.shape

    non_speech_mask = None
    if vad_segments is not None and n_frames > 4:
        hop = nperseg - noverlap
        speech_sample_mask = np.zeros(x.size, dtype=bool)
        for seg in vad_segments:
            s = max(0, min(x.size, int(seg["start"])))
            e = max(0, min(x.size, int(seg["end"])))
            if e > s:
                speech_sample_mask[s:e] = True
        frame_speech = np.zeros(n_frames, dtype=bool)
        for fi in range(n_frames):
            c = min(x.size - 1, fi * hop)
            s0 = max(0, c - nperseg // 2)
            e0 = min(x.size, c + nperseg // 2)
            if e0 > s0 and float(np.mean(speech_sample_mask[s0:e0])) > 0.3:
                frame_speech[fi] = True
        non_speech_mask = ~frame_speech

    noise_psd = _estimate_noise_psd(mag_sq, non_speech_frame_mask=non_speech_mask, percentile=12.0).reshape(n_bins)
    noise_psd = np.maximum(noise_psd, 1e-12)

    gains = np.ones((n_bins, n_frames), dtype=np.float64)
    prev_gain_sq_gamma = np.ones(n_bins, dtype=np.float64)

    for t in range(n_frames):
        gamma = np.clip(mag_sq[:, t] / noise_psd, 1e-6, 1e4)
        xi = alpha_dd * prev_gain_sq_gamma + (1.0 - alpha_dd) * np.maximum(gamma - 1.0, 0.0)
        xi = np.clip(xi, 1e-4, 1e3)
        v = np.clip((xi / (1.0 + xi)) * gamma, 1e-6, 40.0)
        g = (xi / (1.0 + xi)) * np.exp(0.5 * exp1(v))
        g = np.clip(g, gain_floor, 1.0)
        gains[:, t] = g
        prev_gain_sq_gamma = (g ** 2) * gamma

    _, y = istft(Z * gains, fs=float(sr), nperseg=nperseg, noverlap=noverlap, window="hann")
    y = y[: x.size].astype(np.float32)
    return np.clip(y, -1.0, 1.0).astype(np.float32, copy=False)


def apply_configured_enhancement(
    audio_16k: np.ndarray,
    *,
    mode: str = ENHANCEMENT_NONE,
    quality: Optional[WindowQuality] = None,
    snr_threshold_db: float = 13.5,
    snr_transition_db: float = 4.0,
    min_flatness: float = 0.0,
    min_bandwidth_hz: float = 6800.0,
    sr: int = 16000,
    vad_segments: Optional[list[dict[str, int]]] = None,
) -> tuple[np.ndarray, bool]:
    """Apply configured enhancement mode. Returns ``(processed_audio, was_applied)``.

    For ``stationary_spectral_gate`` and ``mmse_lsa``, requires measured low SNR
    and full-band ambient capture so clean speech and band-limited speaker-playback
    replay are never over-subtracted. When ``snr_transition_db > 0``, blends smoothly
    across ``[snr_threshold_db - half, snr_threshold_db + half]`` so neighbouring
    1 s-hop windows hovering near the SNR boundary do not jump abruptly ON/OFF.
    """
    m = (mode or ENHANCEMENT_NONE).strip().lower()
    if m in {"", ENHANCEMENT_NONE}:
        return audio_16k, False
    if m == ENHANCEMENT_HIGHPASS_DC:
        return apply_highpass_dc(audio_16k, sr=sr), True
    if m in {ENHANCEMENT_SPECTRAL_GATE, ENHANCEMENT_MMSE_LSA}:
        wet = 1.0
        if quality is not None:
            if quality.spectral_flatness < min_flatness:
                return audio_16k, False

            trans = max(0.0, float(snr_transition_db))
            if trans <= 1e-6:
                if quality.snr_db >= snr_threshold_db:
                    return audio_16k, False
                snr_wet = 1.0
            else:
                half = 0.5 * trans
                snr_wet = float(np.clip((snr_threshold_db + half - quality.snr_db) / trans, 0.0, 1.0))

            if quality.spectral_flatness >= 0.03:
                bw_wet = 1.0
            elif trans <= 1e-6:
                bw_wet = 1.0 if quality.bandwidth_hz >= min_bandwidth_hz else 0.0
            else:
                bw_ramp = 400.0
                bw_wet = float(
                    np.clip((quality.bandwidth_hz - (min_bandwidth_hz - bw_ramp)) / bw_ramp, 0.0, 1.0)
                )

            wet = snr_wet * bw_wet
            if wet <= 0.01:
                return audio_16k, False

        if m == ENHANCEMENT_SPECTRAL_GATE:
            enhanced = apply_stationary_spectral_gate(audio_16k, sr=sr, vad_segments=vad_segments)
        else:
            enhanced = apply_mmse_lsa_enhancer(audio_16k, sr=sr, vad_segments=vad_segments)

        if wet >= 0.99:
            return enhanced, True

        blended = ((1.0 - wet) * np.asarray(audio_16k, dtype=np.float32) + wet * enhanced).astype(np.float32)
        return np.clip(blended, -1.0, 1.0).astype(np.float32, copy=False), True
    return audio_16k, False
