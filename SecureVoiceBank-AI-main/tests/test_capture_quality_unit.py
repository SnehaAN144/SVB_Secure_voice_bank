"""Unit tests for the capture quality layer, gating, enhancement triggers,
sequence-number drop detection, best-segment selection, and quality-weighted decisions.
"""

from __future__ import annotations

import math
from pathlib import Path
import struct
import sys
import unittest

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "SecureVoiceBank-Backend"
DATA_DIR = BACKEND_DIR / "data"
sys.path.insert(0, str(BACKEND_DIR))

from audio.decision import CalibrationConfig, LABEL_AI, LABEL_HUMAN, LABEL_LISTENING, TemporalDecisionEngine
from audio.enhancement import (
    ENHANCEMENT_NONE,
    ENHANCEMENT_SPECTRAL_GATE,
    apply_configured_enhancement,
)
from audio.live_stream import (
    LiveDetectionSession,
    SVB_FRAME_MAGIC,
    SVB_HEADER_STRUCT,
    unwrap_pcm_frame,
)
from audio.loader import decode_audio_file
from audio.quality import (
    REASON_BAND_LIMITED,
    REASON_CLIPPING,
    REASON_ECHO,
    REASON_MUSIC_OR_NON_SPEECH,
    REASON_NOISY,
    REASON_NO_SPEECH,
    REASON_OK,
    REASON_TOO_QUIET,
    WindowQuality,
    assess_window_quality,
)
from audio.vad import extract_voiced_speech


class _StubDetector:
    def __init__(self, fixed_prob: float = 0.12):
        self.ready = True
        self.device = "cpu"
        self.calibration = CalibrationConfig(threshold=0.312, min_voiced_seconds=3.0)
        self.fixed_prob = fixed_prob
        self.calls = 0

    def score_window(self, audio_window: np.ndarray) -> dict:
        self.calls += 1
        return {
            "ai_probability": self.fixed_prob,
            "genuine_probability": 1.0 - self.fixed_prob,
            "logits": [-1.5, 1.5],
            "latency_ms": 0.2,
            "device": "cpu",
        }


def _load_clean_speech_sample() -> np.ndarray:
    sample = DATA_DIR / "train" / "human" / "human_01.mpeg"
    if sample.exists():
        raw, _ = decode_audio_file(sample, target_sr=16000, condition=False)
        return raw[: 16000 * 6]
    t = np.arange(16000 * 6, dtype=np.float32) / 16000.0
    mod = 0.5 + 0.5 * np.sin(2.0 * math.pi * 4.0 * t)
    return (0.25 * mod * (np.sin(2.0 * math.pi * 220.0 * t) + 0.5 * np.sin(2.0 * math.pi * 660.0 * t))).astype(np.float32)


class TestCaptureQualityMetricsAndGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.speech = _load_clean_speech_sample()
        _, cls.speech_segs, _ = extract_voiced_speech(cls.speech, sample_rate=16000)

    def test_clean_speech_passes_quality_gate_with_high_score(self):
        q = assess_window_quality(self.speech, sample_rate=16000, vad_segments=self.speech_segs)
        self.assertTrue(q.passed_gate)
        self.assertEqual(q.reason_code, REASON_OK)
        self.assertGreaterEqual(q.quality_score, 0.80)
        self.assertEqual(q.weight, 1.0)
        self.assertGreater(q.snr_db, 15.0)
        self.assertLess(q.clipping_ratio, 0.001)

    def test_too_quiet_blocked_by_gate(self):
        quiet = (self.speech * 0.012).astype(np.float32)
        q = assess_window_quality(quiet, sample_rate=16000, vad_segments=self.speech_segs)
        self.assertFalse(q.passed_gate)
        self.assertEqual(q.reason_code, REASON_TOO_QUIET)
        self.assertEqual(q.weight, 0.0)
        self.assertIn("quiet", q.user_message.lower())

    def test_clipping_blocked_by_gate(self):
        clipped = np.clip(self.speech * 6.0, -1.0, 1.0).astype(np.float32)
        q = assess_window_quality(clipped, sample_rate=16000, vad_segments=self.speech_segs)
        self.assertFalse(q.passed_gate)
        self.assertEqual(q.reason_code, REASON_CLIPPING)
        self.assertGreater(q.clipping_ratio, 0.025)
        self.assertIn("clipping", q.user_message.lower())

    def test_snr_monotonic_and_severe_noise_blocked(self):
        rng = np.random.default_rng(10)
        white = rng.standard_normal(self.speech.size).astype(np.float32)
        s_rms = float(np.sqrt(np.mean(self.speech ** 2)))
        w_rms = float(np.sqrt(np.mean(white ** 2)))

        snrs = []
        qualities = []
        for target_snr in [20.0, 10.0, 5.0, 0.0]:
            noisy = np.clip(self.speech + white * (s_rms / (10.0 ** (target_snr / 20.0)) / w_rms), -1.0, 1.0)
            q = assess_window_quality(noisy.astype(np.float32), sample_rate=16000, vad_segments=self.speech_segs)
            snrs.append(q.snr_db)
            qualities.append(q)

        # Measured SNR decreases strictly monotonically from 20 -> 10 -> 5 -> 0 dB
        self.assertGreater(snrs[0], snrs[1])
        self.assertGreater(snrs[1], snrs[2])
        self.assertGreater(snrs[2], snrs[3])
        # Moderate noise (10 dB, 5 dB) passes with NOISY flag and reduced weight; 0 dB fails hard gate
        self.assertTrue(qualities[1].passed_gate)
        self.assertIn(REASON_NOISY, qualities[1].reason_codes)
        self.assertLess(qualities[2].weight, qualities[0].weight)
        self.assertFalse(qualities[3].passed_gate)
        self.assertEqual(qualities[3].reason_code, REASON_NOISY)

    def test_silence_music_and_claps_rejected(self):
        q_sil = assess_window_quality(np.zeros(16000 * 4, dtype=np.float32), sample_rate=16000, vad_segments=[])
        self.assertFalse(q_sil.passed_gate)
        self.assertEqual(q_sil.reason_code, REASON_NO_SPEECH)

        t = np.arange(16000 * 4, dtype=np.float32) / 16000.0
        music = (0.2 * np.sin(2 * math.pi * 261.6 * t) + 0.15 * np.sin(2 * math.pi * 329.6 * t)).astype(np.float32)
        q_mus = assess_window_quality(music, sample_rate=16000, vad_segments=[{"start": 0, "end": 16000 * 2}])
        self.assertFalse(q_mus.passed_gate)
        self.assertEqual(q_mus.reason_code, REASON_MUSIC_OR_NON_SPEECH)

        rng = np.random.default_rng(20)
        claps = np.zeros(16000 * 4, dtype=np.float32)
        for pos in range(4000, 60000, 12000):
            claps[pos : pos + 180] = rng.standard_normal(180).astype(np.float32) * np.exp(-np.arange(180) / 25.0) * 0.9
        q_clap = assess_window_quality(claps, sample_rate=16000, vad_segments=[{"start": 4000, "end": 4400}])
        self.assertFalse(q_clap.passed_gate)
        self.assertIn(q_clap.reason_code, (REASON_NO_SPEECH, REASON_MUSIC_OR_NON_SPEECH))

    def test_band_limited_and_echo_reverb_indicators(self):
        # Telephone bandpass (300-3000 Hz) triggers BAND_LIMITED
        sos_tel = butter(4, [300.0, 3000.0], btype="bandpass", fs=16000.0, output="sos")
        tel = sosfilt(sos_tel, self.speech).astype(np.float32)
        q_dry = assess_window_quality(self.speech, sample_rate=16000, vad_segments=self.speech_segs)
        q_tel = assess_window_quality(tel, sample_rate=16000, vad_segments=self.speech_segs)
        self.assertIn(REASON_BAND_LIMITED, q_tel.reason_codes)
        self.assertLess(q_tel.bandwidth_hz, 4200.0)

        # Heavy room reverberation raises echo_reverb_score substantially over dry speech
        rng = np.random.default_rng(30)
        rir_len = int(16000 * 0.6)
        tr = np.arange(rir_len, dtype=np.float32) / 16000.0
        rir = rng.standard_normal(rir_len).astype(np.float32) * np.exp(-6.91 * tr / 0.6)
        rir[0] = 0.0
        rir *= math.sqrt((10.0 ** (3.0 / 10.0)) / (float(np.sum(rir ** 2)) + 1e-12))
        rir[0] = 1.0
        rir /= float(np.sqrt(np.sum(rir ** 2)))
        rev = fftconvolve(self.speech, rir, mode="full")[: self.speech.size].astype(np.float32)
        q_rev = assess_window_quality(rev, sample_rate=16000, vad_segments=self.speech_segs)
        self.assertGreater(q_rev.echo_reverb_score, q_dry.echo_reverb_score + 0.15)


class TestQualityWeightingEnhancementAndFraming(unittest.TestCase):
    def test_best_segment_weighting_and_uncertain_widening(self):
        cfg = CalibrationConfig(
            threshold=0.312,
            uncertain_low=0.277,
            uncertain_high=0.347,
            hysteresis_margin=0.06,
            quality_weighting_enabled=True,
            quality_low_threshold=0.72,
            quality_uncertain_widen_max=0.06,
            best_segment_snr_spread_db=4.0,
            best_segment_boost=1.75,
        )
        eng = TemporalDecisionEngine(cfg)
        # 3 clean high-SNR human windows (0.08) + 2 noisy low-SNR windows spiking (0.70)
        eng.update(0.08, 4.0, quality_weight=1.0, quality_score=0.98, snr_db=28.0)
        eng.update(0.09, 5.0, quality_weight=1.0, quality_score=0.97, snr_db=27.0)
        eng.update(0.07, 6.0, quality_weight=1.0, quality_score=0.98, snr_db=29.0)
        eng.update(0.70, 7.0, quality_weight=0.25, quality_score=0.45, snr_db=6.0, quality_reason=REASON_NOISY)
        s_noisy = eng.update(0.68, 8.0, quality_weight=0.25, quality_score=0.45, snr_db=6.0, quality_reason=REASON_NOISY)
        fin = eng.finalize()
        # Clean high-SNR segments must dominate and preserve HUMAN verdict
        self.assertEqual(fin.label, LABEL_HUMAN)
        self.assertLess(fin.ai_probability, cfg.threshold)

        # Low-quality stream widens uncertain band & lowers displayed confidence
        eng_low = TemporalDecisionEngine(cfg)
        s_low = eng_low.update(0.05, 4.0, quality_weight=0.4, quality_score=0.40, snr_db=6.0, quality_reason=REASON_NOISY)
        self.assertLess(s_low.uncertain_low, cfg.uncertain_low)
        self.assertGreater(s_low.uncertain_high, cfg.uncertain_high)
        self.assertEqual(s_low.label, LABEL_HUMAN)
        self.assertLess(s_low.confidence, 0.90)  # scaled down honestly from 95%
        self.assertEqual(s_low.quality_reason, REASON_NOISY)

    def test_svb1_sequence_drop_detection_and_quality_gate_holding_listening(self):
        stub = _StubDetector(fixed_prob=0.10)
        session = LiveDetectionSession(stub, sample_rate=16000, channels=1, pcm_format="f32", enable_quality_gate=True)

        # Send clipped audio with SVB1 header and a deliberate sequence gap (seq 0 -> seq 3 => 2 dropped!)
        clipped_frame = np.full(4000, 1.0, dtype="<f4")
        hdr0 = SVB_HEADER_STRUCT.pack(SVB_FRAME_MAGIC, 0, 16000, 1, 0)
        hdr3 = SVB_HEADER_STRUCT.pack(SVB_FRAME_MAGIC, 3, 16000, 1, 0)

        payload_raw, seq0, fmt0, ch0, sr0 = unwrap_pcm_frame(hdr0 + clipped_frame.tobytes())
        self.assertEqual((seq0, fmt0, ch0, sr0), (0, "f32", 1, 16000))
        self.assertEqual(len(payload_raw), clipped_frame.nbytes)

        session.push_pcm_bytes(hdr0 + clipped_frame.tobytes())
        session.push_pcm_bytes(hdr3 + clipped_frame.tobytes())
        fin = session.evaluate(force_flush=True)
        self.assertEqual(fin["transport"]["frames_received"], 2)
        self.assertEqual(fin["transport"]["frames_dropped"], 2)
        # Hard-clipped constant audio must NOT be scored -> stays LISTENING with 0 detector calls
        self.assertEqual(fin["state"], LABEL_LISTENING)
        self.assertEqual(stub.calls, 0)

    def test_enhancement_trigger_respects_snr_and_bandwidth_guards(self):
        x = _load_clean_speech_sample()[: 16000 * 4]
        q_clean = WindowQuality(
            -18.0, -16.0, -3.0, 0.0, -45.0, 29.0, 0.9, 0.9, 0.004, 7500.0, 0.8, 0.02, 0.1, 0.0, 1.0, 1.0, True, REASON_OK, [REASON_OK], "ok"
        )
        q_noisy_fullband = WindowQuality(
            -15.0, -14.0, -2.0, 0.0, -22.0, 8.0, 0.85, 0.8, 0.02, 7600.0, 0.7, 0.04, 0.3, 0.0, 0.65, 0.55, True, REASON_NOISY, [REASON_NOISY], "noisy"
        )
        q_replay_bandlimited = WindowQuality(
            -16.0, -15.0, -2.0, 0.0, -25.0, 10.0, 0.85, 0.8, 0.003, 6200.0, 0.7, 0.005, 0.55, 0.0, 0.65, 0.55, True, REASON_BAND_LIMITED, [REASON_BAND_LIMITED], "band"
        )

        _, applied_clean = apply_configured_enhancement(x, mode=ENHANCEMENT_SPECTRAL_GATE, quality=q_clean)
        _, applied_noisy = apply_configured_enhancement(x, mode=ENHANCEMENT_SPECTRAL_GATE, quality=q_noisy_fullband)
        _, applied_replay = apply_configured_enhancement(x, mode=ENHANCEMENT_SPECTRAL_GATE, quality=q_replay_bandlimited)
        _, applied_none = apply_configured_enhancement(x, mode=ENHANCEMENT_NONE, quality=q_noisy_fullband)

        self.assertFalse(applied_clean)
        self.assertTrue(applied_noisy)
        self.assertFalse(applied_replay)
        self.assertFalse(applied_none)


if __name__ == "__main__":
    unittest.main(verbosity=2)
