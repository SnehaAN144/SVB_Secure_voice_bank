"""Per-window microphone capture quality assessment, gating, and segment scoring.

Computes interpretable acoustic & signal-health metrics on every live window
BEFORE RMS normalization masks quietness, clipping, or noise floor:
  - RMS / speech RMS / peak level (dBFS)
  - Clipping ratio (hard saturation >= 0.985)
  - Estimated noise floor (dBFS) and SNR (dB) using VAD speech vs. non-speech
  - Speech ratio and longest continuous speech segment ratio
  - Spectral flatness (Wiener entropy proxy)
  - Effective bandwidth (f95 Hz), low-freq (80-1000 Hz) & high-freq (4-8 kHz) energy ratios
  - Blind echo / reverberation indicator (modulation depth deficit + decay tail + slap-back)
  - Non-speech sound detector (music, typing, claps, steady background TV)

Outputs a composite quality score in [0, 1], a verdict aggregation weight,
a hard quality gate (`passed_gate`), primary reason code, and actionable UI message.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Optional

import numpy as np
from scipy.signal import butter, sosfilt, stft


# Canonical capture quality reason codes
REASON_OK = "OK"
REASON_TOO_QUIET = "TOO_QUIET"
REASON_CLIPPING = "CLIPPING"
REASON_NOISY = "NOISY"
REASON_NO_SPEECH = "NO_SPEECH"
REASON_MUSIC_OR_NON_SPEECH = "MUSIC_OR_NON_SPEECH"
REASON_ECHO = "ECHO"
REASON_BAND_LIMITED = "BAND_LIMITED"

REASON_MESSAGES: dict[str, str] = {
    REASON_OK: "Audio quality is good.",
    REASON_TOO_QUIET: "Too quiet — move closer to the mic or speak louder.",
    REASON_CLIPPING: "Audio is clipping — lower microphone gain or step back slightly.",
    REASON_NOISY: "Too noisy — move to a quieter room or reduce background noise.",
    REASON_NO_SPEECH: "No speech detected — speak naturally into the microphone.",
    REASON_MUSIC_OR_NON_SPEECH: "Non-speech sound detected (music, typing, or TV) — speak clearly.",
    REASON_ECHO: "Strong room echo detected — move closer to the mic or lower speaker volume.",
    REASON_BAND_LIMITED: "Band-limited audio (speaker or phone coloration) — confidence reduced.",
}


@dataclass(frozen=True)
class QualityThresholds:
    # Hard gate thresholds (fail gate -> window dropped, verdict holds Listening...)
    min_speech_ratio: float = 0.15
    hard_too_quiet_rms_dbfs: float = -46.0
    hard_too_quiet_peak_dbfs: float = -30.0
    hard_clipping_ratio: float = 0.025  # >= 2.5% saturated samples -> hard drop
    hard_min_snr_db: float = 1.5        # unintelligible noise louder than speech
    hard_noisy_flatness: float = 0.25   # requires broadband noise character unless SNR < 0 dB
    hard_non_speech_score: float = 0.74
    hard_non_speech_max_vad_ratio: float = 0.58

    # Soft warning / down-weight thresholds
    soft_too_quiet_rms_dbfs: float = -38.0
    soft_clipping_ratio: float = 0.003  # >= 0.3% clipped samples
    soft_noisy_snr_db: float = 12.0
    soft_spectral_flatness: float = 0.34
    soft_echo_score: float = 0.58
    soft_band_limited_high_ratio: float = 0.0015
    soft_band_limited_low_ratio: float = 0.14
    soft_band_limited_bw_hz: float = 4200.0


@dataclass
class WindowQuality:
    rms_dbfs: float
    speech_rms_dbfs: float
    peak_dbfs: float
    clipping_ratio: float
    noise_floor_dbfs: float
    snr_db: float
    speech_ratio: float
    continuity_ratio: float
    spectral_flatness: float
    bandwidth_hz: float
    low_freq_energy_ratio: float
    high_freq_energy_ratio: float
    echo_reverb_score: float
    non_speech_score: float
    quality_score: float       # 0..1 composite quality
    weight: float              # 0..1 weight for temporal aggregation
    passed_gate: bool
    reason_code: str
    reason_codes: list[str]
    user_message: str

    def to_dict(self) -> dict:
        d = asdict(self)
        d["quality_percent"] = round(self.quality_score * 100.0, 1)
        return d


def _rms_dbfs(x: np.ndarray) -> float:
    if x.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-12)
    return float(max(-120.0, 20.0 * math.log10(rms)))


def _estimate_echo_reverb(audio_16k: np.ndarray, sr: int = 16000) -> float:
    """Blind reverberation / slap-back echo indicator in [0, 1].

    Combines:
      1. Offset decay rate (dB/s): room reverb tails physically slow post-syllable
         energy decay from >100 dB/s (dry speech) down toward 25-65 dB/s.
      2. Inter-syllable valley fill (p20 / p80 envelope ratio on voiced speech).
      3. High-rate (3-10 Hz) vs low-rate (<2 Hz) modulation energy ratio.
      4. Slap-back autocorrelation peak in 20-120 ms lag.
    """
    x = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if x.size < sr // 2:
        return 0.0

    sos = butter(3, [300.0, 3400.0], btype="bandpass", fs=float(sr), output="sos")
    core = sosfilt(sos, x).astype(np.float32)

    # 10 ms hop RMS envelope (100 Hz envelope rate)
    hop = max(1, sr // 100)
    win = hop * 2
    n_frames = max(1, (core.size - win) // hop + 1)
    if n_frames < 25:
        return 0.0

    env = np.empty(n_frames, dtype=np.float64)
    for i in range(n_frames):
        seg = core[i * hop : i * hop + win]
        env[i] = math.sqrt(float(np.mean(seg.astype(np.float64) ** 2)) + 1e-12)

    env_max = float(np.max(env))
    if env_max < 1e-5:
        return 0.0

    env_db = 20.0 * np.log10(np.maximum(env, env_max * 1e-4))
    active_mask = env > (env_max * 0.06)
    active_env = env[active_mask]
    if active_env.size < 20:
        return 0.0

    # 1. Downward offset decay speed over 60 ms steps (6 frames -> dB/s)
    # Dry speech drops sharply after syllables/words (p25 ~ -150..-240 dB/s);
    # reverberant rooms (RT60 >= 0.35 s) smear word offsets down to -40..-90 dB/s.
    diffs_db_s = (env_db[8:] - env_db[:-8]) / 0.08  # dB per second over 80 ms decay step
    neg_slopes = diffs_db_s[diffs_db_s < -4.0]
    if neg_slopes.size >= 8:
        med_decay = float(np.percentile(neg_slopes, 45))  # more negative = drier
        # -115 dB/s or steeper -> 0.0 (dry); -35 dB/s or flatter -> 1.0 (reverberant)
        decay_score = float(np.clip((med_decay - (-115.0)) / 80.0, 0.0, 1.0))
    else:
        decay_score = 0.0

    # 2. Envelope valley fill on active speech (p20 / p80)
    p20, p80 = np.percentile(active_env, [20, 80])
    valley_fill = float(np.clip(((p20 / (p80 + 1e-12)) - 0.14) / 0.32, 0.0, 1.0))

    # 3. Envelope smoothness / syllable modulation deficit (low-freq vs speech-rate modulation)
    env_norm = env / (float(np.mean(env)) + 1e-12)
    env_ac = env_norm - float(np.mean(env_norm))
    env_spec = np.abs(np.fft.rfft(env_ac)) ** 2
    env_freqs = np.fft.rfftfreq(env_ac.size, d=0.01)
    mod_speech = float(np.sum(env_spec[(env_freqs >= 3.0) & (env_freqs <= 10.0)]))
    mod_slow = float(np.sum(env_spec[(env_freqs >= 0.3) & (env_freqs < 2.5)]))
    mod_ratio = mod_speech / (mod_slow + mod_speech + 1e-12)
    mod_deficit = float(np.clip((0.44 - mod_ratio) / 0.28, 0.0, 1.0))

    # 4. Discrete slap-back echo peak in 20-120 ms lag
    diff_env = np.diff(env_norm)
    if diff_env.size > 25:
        d0 = diff_env - float(np.mean(diff_env))
        denom = float(np.dot(d0, d0)) + 1e-12
        max_lag = min(14, diff_env.size - 2)
        ac_peaks = [float(np.dot(d0[:-lag], d0[lag:])) / denom for lag in range(2, max_lag + 1)]
        slap_score = float(np.clip(((max(ac_peaks) if ac_peaks else 0.0) - 0.20) / 0.35, 0.0, 1.0))
    else:
        slap_score = 0.0

    reverb = 0.50 * decay_score + 0.22 * valley_fill + 0.18 * mod_deficit + 0.10 * slap_score
    return round(float(np.clip(reverb, 0.0, 1.0)), 4)


def _estimate_non_speech_score(
    audio_16k: np.ndarray,
    sr: int,
    spectral_flatness: float,
    speech_ratio: float,
    continuity_ratio: float,
) -> float:
    """Detect non-speech sounds (music, steady tones, typing/keyboard bursts, claps, TV).

    Returns a probability-like score in [0, 1] where >= 0.74 strongly indicates non-speech.
    Calibrated carefully so continuous natural human or TTS speech stays well below 0.50.
    """
    x = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if x.size < 512:
        return 1.0

    # Frame-level STFT (32 ms window, 16 ms hop)
    freqs, _, Z = stft(x, fs=float(sr), nperseg=512, noverlap=256, boundary=None)
    mag = np.abs(Z)
    pwr = mag ** 2
    if mag.shape[1] < 6:
        return 0.5

    frame_energy = np.mean(pwr, axis=0)
    e_med = float(np.median(frame_energy)) + 1e-12
    active = frame_energy > (e_med * 0.15)
    if int(np.sum(active)) < 4:
        return 0.9

    # 1. Impulsive transient detector (keyboard typing, claps, bangs)
    # Claps/typing have extreme amplitude kurtosis, high crest factor, and tiny speech continuity
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)
    peak = float(np.max(np.abs(x)))
    crest_factor = peak / rms  # Speech typically 4-9; sparse claps/typing > 12-20
    frame_rms = np.sqrt(frame_energy + 1e-12)
    p95_fr, p50_fr = np.percentile(frame_rms, [95, 50])
    burst_ratio = float(p95_fr / (p50_fr + 1e-12))
    impulsive_score = 0.0
    if crest_factor > 11.0 and continuity_ratio < 0.28:
        impulsive_score = float(np.clip((crest_factor - 10.0) / 8.0, 0.0, 1.0))
    if burst_ratio > 12.0 and speech_ratio < 0.35:
        impulsive_score = max(impulsive_score, float(np.clip((burst_ratio - 10.0) / 10.0, 0.0, 1.0)))

    # 2. Steady tonal / music detector
    # Pure music/tones have very low normalized frame-to-frame spectral flux AND low syllable modulation
    mag_norm = mag / (np.linalg.norm(mag, axis=0, keepdims=True) + 1e-12)
    flux = np.sqrt(np.sum(np.diff(mag_norm, axis=1) ** 2, axis=0))
    mean_flux = float(np.mean(flux))
    std_flux = float(np.std(flux))
    # Speech has dynamic phoneme changes (mean_flux ~ 0.25-0.65); steady tones/synth music < 0.12
    steady_tonal_score = 0.0
    if mean_flux < 0.14 and std_flux < 0.08:
        steady_tonal_score = float(np.clip((0.16 - mean_flux) / 0.12, 0.0, 1.0))

    # Also check energy outside speech core (80-4000 Hz)
    total_p = float(np.sum(pwr)) + 1e-15
    core_p = float(np.sum(pwr[(freqs >= 85.0) & (freqs <= 4000.0), :])) / total_p
    out_of_band_score = float(np.clip((0.55 - core_p) / 0.35, 0.0, 1.0))

    # 3. Broadband noise / hiss score (high flatness + low speech ratio)
    flatness_score = float(np.clip((spectral_flatness - 0.34) / 0.28, 0.0, 1.0))
    if speech_ratio >= 0.65:
        # Strong continuous Silero VAD speech damps false non-speech triggers
        flatness_score *= 0.65
        steady_tonal_score *= 0.70

    score = max(impulsive_score, steady_tonal_score, 0.65 * flatness_score + 0.35 * out_of_band_score)
    return round(float(np.clip(score, 0.0, 1.0)), 4)


def assess_window_quality(
    window_raw_16k: np.ndarray,
    *,
    sample_rate: int = 16000,
    vad_segments: Optional[list[dict[str, int]]] = None,
    calibrated_noise_floor_dbfs: Optional[float] = None,
    clipping_ratio_override: Optional[float] = None,
    thresholds: Optional[QualityThresholds] = None,
) -> WindowQuality:
    """Assess capture quality on a raw (pre-RMS-normalization) 16 kHz audio window."""
    th = thresholds or QualityThresholds()
    x = np.asarray(window_raw_16k, dtype=np.float32).reshape(-1)
    n = x.size

    if n == 0:
        return WindowQuality(
            rms_dbfs=-120.0,
            speech_rms_dbfs=-120.0,
            peak_dbfs=-120.0,
            clipping_ratio=0.0,
            noise_floor_dbfs=-120.0,
            snr_db=-10.0,
            speech_ratio=0.0,
            continuity_ratio=0.0,
            spectral_flatness=1.0,
            bandwidth_hz=0.0,
            low_freq_energy_ratio=0.0,
            high_freq_energy_ratio=0.0,
            echo_reverb_score=0.0,
            non_speech_score=1.0,
            quality_score=0.0,
            weight=0.0,
            passed_gate=False,
            reason_code=REASON_NO_SPEECH,
            reason_codes=[REASON_NO_SPEECH],
            user_message=REASON_MESSAGES[REASON_NO_SPEECH],
        )

    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    rms_db = _rms_dbfs(x)
    peak = float(np.max(np.abs(x)))
    peak_db = float(max(-120.0, 20.0 * math.log10(max(peak, 1e-12))))

    if clipping_ratio_override is not None:
        clip_ratio = float(np.clip(clipping_ratio_override, 0.0, 1.0))
    else:
        clip_ratio = float(np.mean(np.abs(x) >= 0.985))

    # Build speech vs non-speech masks using VAD segments (when provided)
    speech_mask = np.zeros(n, dtype=bool)
    longest_seg = 0
    if vad_segments is not None:
        for seg in vad_segments:
            s = max(0, min(n, int(seg["start"])))
            e = max(0, min(n, int(seg["end"])))
            if e > s:
                speech_mask[s:e] = True
                if (e - s) > longest_seg:
                    longest_seg = e - s
        speech_ratio = float(np.mean(speech_mask))
        continuity_ratio = float(longest_seg) / float(n)
    else:
        # Fallback if called standalone without explicit VAD segments
        speech_mask[:] = np.abs(x) > 1e-4
        speech_ratio = 1.0 if peak > 1e-4 else 0.0
        continuity_ratio = speech_ratio

    speech_samples = x[speech_mask]
    nonspeech_samples = x[~speech_mask]
    speech_rms_db = _rms_dbfs(speech_samples) if speech_samples.size >= 160 else rms_db

    # Frame-level energy percentiles (30 ms frames) for robust noise floor estimation
    f_len = max(160, int(round(sample_rate * 0.03)))
    n_f = max(1, n // f_len)
    trimmed = x[: n_f * f_len].reshape(n_f, f_len)
    frame_rms = np.sqrt(np.mean(np.square(trimmed, dtype=np.float64), axis=1) + 1e-12)
    frame_db = 20.0 * np.log10(frame_rms)
    p10_db = float(np.percentile(frame_db, 10))
    p15_db = float(np.percentile(frame_db, 15))

    # Estimate noise floor from VAD non-speech regions when sufficient non-speech exists (>= 0.25 s)
    if nonspeech_samples.size >= int(sample_rate * 0.25):
        ns_nf = max(1, nonspeech_samples.size // f_len)
        ns_frames = nonspeech_samples[: ns_nf * f_len].reshape(ns_nf, f_len)
        ns_rms = np.sqrt(np.mean(np.square(ns_frames, dtype=np.float64), axis=1) + 1e-12)
        # 25th percentile resists speech tails/breaths near VAD boundaries while tracking steady room noise
        vad_noise_db = float(20.0 * math.log10(float(np.percentile(ns_rms, 25)) + 1e-12))
        noise_floor_db = vad_noise_db
    elif calibrated_noise_floor_dbfs is not None:
        noise_floor_db = max(float(calibrated_noise_floor_dbfs), p10_db - 6.0)
    else:
        noise_floor_db = p10_db

    if calibrated_noise_floor_dbfs is not None and nonspeech_samples.size < int(sample_rate * 0.25):
        noise_floor_db = max(noise_floor_db, float(calibrated_noise_floor_dbfs) - 3.0)

    snr_db = float(np.clip(speech_rms_db - noise_floor_db, -10.0, 60.0))

    # Spectral metrics computed on voiced speech (or full window if no VAD speech)
    spec_src = speech_samples if speech_samples.size >= 512 else x
    freqs, _, Z = stft(spec_src, fs=float(sample_rate), nperseg=512, noverlap=256, boundary=None)
    pwr = np.abs(Z) ** 2
    if pwr.shape[1] > 0:
        p_ac = pwr[1:, :] + 1e-15
        geo_mean = np.exp(np.mean(np.log(p_ac), axis=0))
        arith_mean = np.mean(p_ac, axis=0)
        flatness = float(np.median(geo_mean / (arith_mean + 1e-15)))

        mean_psd = np.mean(pwr, axis=1)
        band_mask = (freqs >= 80.0) & (freqs <= 8000.0)
        tot_band = float(np.sum(mean_psd[band_mask])) + 1e-15
        low_ratio = float(np.sum(mean_psd[(freqs >= 80.0) & (freqs < 1000.0)])) / tot_band
        high_ratio = float(np.sum(mean_psd[(freqs >= 4000.0) & (freqs <= 8000.0)])) / tot_band

        # Effective upper bandwidth via -42 dB log-PSD roll-off (accounts for natural 1/f^2 speech slope)
        psd_db = 10.0 * np.log10(mean_psd + 1e-15)
        speech_core_mask = (freqs >= 150.0) & (freqs <= 3000.0)
        peak_psd_db = float(np.max(psd_db[speech_core_mask])) if np.any(speech_core_mask) else float(np.max(psd_db))
        active_bins = np.where((freqs >= 150.0) & (psd_db >= peak_psd_db - 42.0))[0]
        bw_hz = float(freqs[int(active_bins[-1])]) if active_bins.size > 0 else 0.0
    else:
        flatness = 1.0
        low_ratio = 0.0
        high_ratio = 0.0
        bw_hz = 0.0

    # Refine SNR upper bound when continuous broadband noise inflates spectral flatness during speech
    if flatness > 0.30 and nonspeech_samples.size < int(sample_rate * 0.25):
        flat_snr_cap = max(1.0, 20.0 - (flatness - 0.25) * 60.0)
        snr_db = min(snr_db, flat_snr_cap)

    # Run reverberation estimator on full window `x` (preserving post-word reverb decay tails)
    echo_score = _estimate_echo_reverb(x, sr=sample_rate)
    non_speech_score = _estimate_non_speech_score(
        x, sr=sample_rate, spectral_flatness=flatness, speech_ratio=speech_ratio, continuity_ratio=continuity_ratio
    )

    # Determine triggered reason codes (ordered by severity/priority)
    reasons: list[str] = []
    hard_fail = False

    if speech_ratio < th.min_speech_ratio:
        reasons.append(REASON_NO_SPEECH)
        hard_fail = True

    if clip_ratio >= th.hard_clipping_ratio:
        reasons.append(REASON_CLIPPING)
        hard_fail = True
    elif clip_ratio >= th.soft_clipping_ratio:
        reasons.append(REASON_CLIPPING)

    if speech_rms_db < th.hard_too_quiet_rms_dbfs and peak_db < th.hard_too_quiet_peak_dbfs:
        reasons.append(REASON_TOO_QUIET)
        hard_fail = True
    elif speech_rms_db < th.soft_too_quiet_rms_dbfs:
        reasons.append(REASON_TOO_QUIET)

    if non_speech_score >= th.hard_non_speech_score and speech_ratio < th.hard_non_speech_max_vad_ratio:
        reasons.append(REASON_MUSIC_OR_NON_SPEECH)
        hard_fail = True
    elif non_speech_score >= 0.78 and flatness >= 0.45:
        reasons.append(REASON_MUSIC_OR_NON_SPEECH)
        hard_fail = True

    # Hard NOISY gate triggers on unintelligible noise (<0 dB SNR, or <1.5 dB with broadband noise flatness)
    if snr_db < 0.0 or (snr_db < th.hard_min_snr_db and flatness >= th.hard_noisy_flatness) or (flatness >= 0.44 and snr_db < 4.0):
        reasons.append(REASON_NOISY)
        hard_fail = True
    elif snr_db < th.soft_noisy_snr_db or flatness >= th.soft_spectral_flatness:
        reasons.append(REASON_NOISY)

    if echo_score >= th.soft_echo_score:
        reasons.append(REASON_ECHO)

    if (
        high_ratio < th.soft_band_limited_high_ratio
        or low_ratio < th.soft_band_limited_low_ratio
        or bw_hz < th.soft_band_limited_bw_hz
    ):
        reasons.append(REASON_BAND_LIMITED)

    primary_reason = reasons[0] if reasons else REASON_OK

    # Composite quality score in [0, 1] from smooth sub-scores
    s_snr = float(np.clip((snr_db - 2.0) / 18.0, 0.0, 1.0))          # 2 dB -> 0.0, >=20 dB -> 1.0
    s_level = float(np.clip((speech_rms_db - (-46.0)) / 18.0, 0.0, 1.0))  # -46 -> 0.0, >=-28 -> 1.0
    s_clip = float(np.clip(1.0 - (clip_ratio / 0.025), 0.0, 1.0))
    s_flat = float(np.clip(1.0 - max(0.0, flatness - 0.16) / 0.34, 0.0, 1.0))
    s_echo = float(np.clip(1.0 - max(0.0, echo_score - 0.38) / 0.45, 0.0, 1.0))
    s_bw = 1.0
    if high_ratio < th.soft_band_limited_high_ratio:
        s_bw *= 0.70
    if low_ratio < th.soft_band_limited_low_ratio:
        s_bw *= 0.75
    if bw_hz < th.soft_band_limited_bw_hz:
        s_bw *= 0.75
    s_speech = float(np.clip((speech_ratio - 0.10) / 0.55, 0.0, 1.0))

    quality = (
        0.34 * s_snr
        + 0.15 * s_level
        + 0.14 * s_clip
        + 0.12 * s_flat
        + 0.10 * s_echo
        + 0.08 * s_bw
        + 0.07 * s_speech
    )
    if hard_fail:
        quality = min(quality, 0.22)
    quality = float(np.clip(quality, 0.0, 1.0))

    # Verdict aggregation weight: 0 when gate fails; favors clean high-SNR continuous speech
    if hard_fail:
        weight = 0.0
    else:
        # Clean audio (quality >= 0.80) keeps full weight ~1.0 for exact Upload/Live parity;
        # degraded windows scale down smoothly to [0.15, 0.85]
        cont_bonus = 0.85 + 0.15 * float(np.clip(continuity_ratio / 0.65, 0.0, 1.0))
        weight = float(np.clip((quality ** 1.35) * cont_bonus, 0.12, 1.0))
        if quality >= 0.82 and primary_reason == REASON_OK:
            weight = 1.0

    return WindowQuality(
        rms_dbfs=round(rms_db, 2),
        speech_rms_dbfs=round(speech_rms_db, 2),
        peak_dbfs=round(peak_db, 2),
        clipping_ratio=round(clip_ratio, 5),
        noise_floor_dbfs=round(noise_floor_db, 2),
        snr_db=round(snr_db, 2),
        speech_ratio=round(speech_ratio, 3),
        continuity_ratio=round(continuity_ratio, 3),
        spectral_flatness=round(flatness, 4),
        bandwidth_hz=round(bw_hz, 1),
        low_freq_energy_ratio=round(low_ratio, 4),
        high_freq_energy_ratio=round(high_ratio, 4),
        echo_reverb_score=round(echo_score, 4),
        non_speech_score=round(non_speech_score, 4),
        quality_score=round(quality, 4),
        weight=round(weight, 4),
        passed_gate=not hard_fail,
        reason_code=primary_reason,
        reason_codes=reasons if reasons else [REASON_OK],
        user_message=REASON_MESSAGES[primary_reason],
    )
