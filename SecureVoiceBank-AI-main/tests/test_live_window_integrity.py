"""Unit & integration tests enforcing full contiguous 4.0375 s (64,600-sample) live windows.

Verifies:
1. Every scored live window passed to the model has EXACTLY 64,600 real contiguous samples
   with zero padding and zero tiling, across chunk sizes (100/250/500/1000 ms) and sample
   rates (48 kHz, 44.1 kHz, 16 kHz).
2. Streams shorter than 4.0375 s (even on force_flush) NEVER invoke the detector and report
   "Collecting audio (x.x / 4.0 s)".
3. Full 4.0375 s windows with < 3.0 s voiced speech are skipped (status SILENCE) and report
   "Waiting for speech".
4. LIVE_HOP_SECONDS (default 1.0 s vs 4.0 s non-overlapping) controls window start spacing.
5. Smooth SNR enhancement blend eliminates binary ON/OFF step transitions at 13.5 dB.
6. Integration test with frozen DF-Arena 1B: streaming a clip through the live path vs
   uploading the same clip gives matching scores on identical 4.0375 s windows (<= 1.0% tol).
"""

from __future__ import annotations

import os
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.signal import resample_poly

os.environ.setdefault("HF_HOME", r"E:\SecureVoiceBank-runtime\hf")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "SecureVoiceBank-Backend"
DATA_DIR = BACKEND_DIR / "data"
sys.path.insert(0, str(BACKEND_DIR))

from audio.decision import CalibrationConfig, LABEL_LISTENING
from audio.enhancement import ENHANCEMENT_SPECTRAL_GATE, apply_configured_enhancement
from audio.live_stream import LiveDetectionSession
from audio.loader import TARGET_SAMPLE_RATE, condition_mono_audio, decode_audio_bytes, decode_audio_file, encode_wav_bytes
from audio.quality import REASON_BAND_LIMITED, REASON_NOISY, REASON_OK, WindowQuality
from models.detector import WINDOW_SAMPLES


WINDOW_PARITY_TOLERANCE_PCT = 1.0  # Max per-window AI% delta between live stream & upload on identical 4.0375s spans


class _SpyDetector:
    """Records every exact numpy array passed to score_window."""

    def __init__(self, fixed_prob: float = 0.14):
        self.ready = True
        self.device = "cpu"
        self.calibration = CalibrationConfig(
            threshold=0.312,
            live_contiguous_windows=True,
            min_window_voiced_seconds=3.0,
            hop_seconds=1.0,
            enhancement_mode="none",
        )
        self.fixed_prob = fixed_prob
        self.received_windows: list[np.ndarray] = []

    def score_window(self, audio_window: np.ndarray) -> dict:
        arr = np.asarray(audio_window, dtype=np.float32)
        self.received_windows.append(arr.copy())
        return {
            "ai_probability": self.fixed_prob,
            "genuine_probability": 1.0 - self.fixed_prob,
            "logits": [-1.4, 1.4],
            "latency_ms": 0.1,
            "device": "cpu",
        }


def _load_real_speech_16k(seconds: float = 12.0) -> np.ndarray:
    sample = DATA_DIR / "train" / "human" / "human_01.mpeg"
    if sample.exists():
        raw, _ = decode_audio_file(sample, target_sr=16000, condition=False)
        n = int(round(seconds * 16000))
        if raw.size >= n:
            return raw[:n].astype(np.float32)
        reps = int(np.ceil(n / raw.size))
        return np.tile(raw, reps)[:n].astype(np.float32)
    t = np.arange(int(round(seconds * 16000)), dtype=np.float32) / 16000.0
    return (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)


class TestLiveWindowIntegrityUnit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.speech_16k = _load_real_speech_16k(12.5)

    def test_every_scored_window_is_exact_64600_real_samples_across_rates_and_chunks(self):
        configs = [
            (48000, 0.10),  # 100 ms @ 48 kHz
            (48000, 0.25),  # 250 ms @ 48 kHz (browser default)
            (48000, 0.50),  # 500 ms @ 48 kHz
            (44100, 0.25),  # 250 ms @ 44.1 kHz
            (44100, 1.00),  # 1000 ms @ 44.1 kHz
            (16000, 0.25),  # 250 ms @ 16 kHz native
            (16000, 1.00),  # 1000 ms @ 16 kHz native
        ]
        for sr, chunk_s in configs:
            with self.subTest(sample_rate=sr, chunk_seconds=chunk_s):
                if sr == 16000:
                    native = self.speech_16k.copy()
                else:
                    g = int(np.gcd(sr, 16000))
                    native = resample_poly(self.speech_16k, sr // g, 16000 // g).astype(np.float32)

                spy = _SpyDetector()
                session = LiveDetectionSession(
                    spy,
                    sample_rate=sr,
                    channels=1,
                    pcm_format="f32",
                    config=spy.calibration,
                )

                # tile_pad_audio MUST NEVER be called in contiguous live mode!
                with mock.patch("audio.live_stream.tile_pad_audio", side_effect=AssertionError("tile_pad_audio called!")):
                    step = max(1, int(round(sr * chunk_s)))
                    for pos in range(0, len(native), step):
                        session.push_samples(native[pos : pos + step])
                    final_payload = session.evaluate(force_flush=True)

                wins = final_payload["detection"]["window_results"]
                self.assertGreaterEqual(len(wins), 5, f"Expected >=5 scored windows for sr={sr}, chunk={chunk_s}")
                self.assertEqual(len(spy.received_windows), len(wins))

                for w_meta, w_arr in zip(wins, spy.received_windows):
                    self.assertEqual(w_arr.shape, (WINDOW_SAMPLES,))
                    self.assertTrue(np.all(np.isfinite(w_arr)))
                    self.assertEqual(w_meta["real_samples"], WINDOW_SAMPLES)
                    self.assertEqual(w_meta["model_input_samples"], WINDOW_SAMPLES)
                    self.assertFalse(w_meta["padded"])
                    self.assertAlmostEqual(w_meta["end"] - w_meta["start"], 4.04, delta=0.02)
                    # Non-zero real speech in both head and tail (no zero-fill)
                    self.assertGreater(float(np.sqrt(np.mean(w_arr[:1600] ** 2))), 1e-4)
                    self.assertGreater(float(np.sqrt(np.mean(w_arr[-1600:] ** 2))), 1e-4)

    def test_short_audio_under_4_0375s_never_scored_and_reports_collecting(self):
        for dur_s in (1.5, 3.0, 3.95):
            with self.subTest(duration_s=dur_s):
                spy = _SpyDetector()
                session = LiveDetectionSession(spy, sample_rate=16000, channels=1, pcm_format="f32", config=spy.calibration)
                clip = self.speech_16k[: int(round(dur_s * 16000))]
                with mock.patch("audio.live_stream.tile_pad_audio", side_effect=AssertionError("tile_pad_audio called!")):
                    for pos in range(0, len(clip), 4000):
                        session.push_samples(clip[pos : pos + 4000])
                    fin = session.evaluate(force_flush=True)

                self.assertEqual(len(spy.received_windows), 0)
                self.assertEqual(fin["state"], LABEL_LISTENING)
                self.assertEqual(fin["listening_stage"], "COLLECTING_AUDIO")
                self.assertIn("Collecting audio", fin["detection"]["reason"])
                self.assertEqual(fin["detection"]["windows_analyzed"], 0)

    def test_low_speech_window_is_skipped_and_shows_waiting_for_speech(self):
        # 4.5 s total: 1.2 s real speech + 3.3 s silence -> full 64,600 samples exist, but < 3.0 s voiced!
        clip = np.concatenate([self.speech_16k[: int(1.2 * 16000)], np.zeros(int(3.3 * 16000), dtype=np.float32)])
        spy = _SpyDetector()
        session = LiveDetectionSession(spy, sample_rate=16000, channels=1, pcm_format="f32", config=spy.calibration)
        for pos in range(0, len(clip), 4000):
            session.push_samples(clip[pos : pos + 4000])
        fin = session.evaluate(force_flush=True)

        self.assertEqual(len(spy.received_windows), 0)
        self.assertEqual(fin["state"], LABEL_LISTENING)
        self.assertEqual(fin["listening_stage"], "WAITING_FOR_SPEECH")
        self.assertIn("Waiting for speech", fin["detection"]["reason"])
        self.assertGreaterEqual(fin["detection"]["skipped_speech_windows"], 1)
        timeline = fin["detection"]["timeline_windows"]
        self.assertGreaterEqual(len(timeline), 1)
        self.assertEqual(timeline[0]["status"], "SILENCE")
        self.assertTrue(timeline[0]["skipped"])
        self.assertFalse(timeline[0]["contributed_to_verdict"])

    def test_configurable_live_hop_seconds_and_env_override(self):
        clip_12s = self.speech_16k[: int(12.2 * 16000)]

        # Default 1.0 s hop -> starts at 0.0, 1.0, 2.0, ..., 8.0 (9 windows)
        spy1 = _SpyDetector()
        s1 = LiveDetectionSession(spy1, sample_rate=16000, config=replace(spy1.calibration, live_hop_seconds=1.0))
        for pos in range(0, len(clip_12s), 4000):
            s1.push_samples(clip_12s[pos : pos + 4000])
        starts_1s = [w["start"] for w in s1.evaluate(force_flush=False)["detection"]["window_results"]]
        self.assertGreaterEqual(len(starts_1s), 8)
        self.assertAlmostEqual(starts_1s[1] - starts_1s[0], 1.0, delta=0.02)

        # LIVE_HOP_SECONDS=4.0 env override -> non-overlapping windows starting at 0.0, 4.0, 8.0
        with mock.patch.dict(os.environ, {"LIVE_HOP_SECONDS": "4.0"}):
            spy4 = _SpyDetector()
            s4 = LiveDetectionSession(spy4, sample_rate=16000, config=spy4.calibration)
            self.assertAlmostEqual(s4._live_hop_seconds, 4.0, places=2)
            for pos in range(0, len(clip_12s), 4000):
                s4.push_samples(clip_12s[pos : pos + 4000])
            starts_4s = [w["start"] for w in s4.evaluate(force_flush=False)["detection"]["window_results"]]
        self.assertEqual(len(starts_4s), 3)
        self.assertAlmostEqual(starts_4s[0], 0.0, delta=0.02)
        self.assertAlmostEqual(starts_4s[1], 4.0, delta=0.02)
        self.assertAlmostEqual(starts_4s[2], 8.0, delta=0.02)

    def test_smooth_enhancement_ramp_eliminates_binary_cliff(self):
        x = self.speech_16k[:WINDOW_SAMPLES]

        def make_q(snr: float, bw: float = 7600.0):
            return WindowQuality(
                -18.0, -16.0, -3.0, 0.0, -16.0 - snr, snr, 0.9, 0.9, 0.02, bw, 0.7, 0.03, 0.2, 0.0, 0.85, 0.85,
                True, REASON_NOISY if snr < 12 else REASON_OK, [REASON_OK], "ok",
            )

        y_clean, app_clean = apply_configured_enhancement(x, mode=ENHANCEMENT_SPECTRAL_GATE, quality=make_q(16.0), snr_transition_db=4.0)
        y_mid, app_mid = apply_configured_enhancement(x, mode=ENHANCEMENT_SPECTRAL_GATE, quality=make_q(13.5), snr_transition_db=4.0)
        y_noisy, app_noisy = apply_configured_enhancement(x, mode=ENHANCEMENT_SPECTRAL_GATE, quality=make_q(10.0), snr_transition_db=4.0)
        y_band, app_band = apply_configured_enhancement(x, mode=ENHANCEMENT_SPECTRAL_GATE, quality=make_q(10.0, bw=6000.0), snr_transition_db=4.0)

        self.assertFalse(app_clean)
        self.assertTrue(app_mid)
        self.assertTrue(app_noisy)
        self.assertFalse(app_band)
        # Smooth midpoint blend must lie strictly between raw (clean) and full gate (noisy)
        diff_mid = float(np.mean(np.abs(y_mid - x)))
        diff_full = float(np.mean(np.abs(y_noisy - x)))
        self.assertGreater(diff_mid, 1e-5)
        self.assertLess(diff_mid, diff_full * 0.75)


class TestLiveVsUploadExactWindowParity(unittest.TestCase):
    """Real DF-Arena 1B integration test: identical 4.0375 s spans agree between live stream & upload."""

    @classmethod
    def setUpClass(cls):
        from models.shared import get_detector

        cls.detector = get_detector()
        assert cls.detector.ready, f"Detector failed: {cls.detector.load_error}"

    def test_streaming_live_matches_upload_on_same_4_0375s_windows(self):
        clips = [
            ("train/ai/ai_01.wav", "AI_GENERATED"),
            ("train/human/human_01.mpeg", "HUMAN"),
            ("train/human/human_04.mpeg", "HUMAN"),
            ("val/human/human_08.mpeg", "HUMAN"),
        ]
        cfg = replace(
            self.detector.calibration.for_mode("live"),
            live_contiguous_windows=True,
            live_hop_seconds=1.0,
            enhancement_mode="none",
        )
        for rel, expected_label in clips:
            p = DATA_DIR / rel
            if not p.exists():
                continue
            w48, _ = decode_audio_file(p, target_sr=48000, condition=False)
            w48 = w48[: 48000 * 12]

            # 1. Stream chunk-by-chunk (250 ms) through contiguous LiveDetectionSession
            session = LiveDetectionSession(
                self.detector,
                sample_rate=48000,
                channels=1,
                pcm_format="f32",
                config=cfg,
                enable_quality_gate=True,
            )
            for pos in range(0, len(w48), 12000):
                session.push_samples(w48[pos : pos + 12000])
            live_fin = session.evaluate(force_flush=False)
            live_wins = live_fin["detection"]["window_results"]
            self.assertGreaterEqual(len(live_wins), 4, f"Expected >=4 scored live windows on {rel}")

            # 2. Upload WAV bytes through shared decode_audio_bytes and score the EXACT same 4.0375 s spans
            wav_bytes = encode_wav_bytes(w48, 48000)
            up_16k, _ = decode_audio_bytes(wav_bytes, f"{p.stem}.wav", target_sr=TARGET_SAMPLE_RATE, condition=True)

            max_win_delta = 0.0
            for w in live_wins:
                self.assertEqual(w["real_samples"], WINDOW_SAMPLES)
                self.assertFalse(w["padded"])
                s_idx = int(round(w["start"] * TARGET_SAMPLE_RATE))
                up_slice = up_16k[s_idx : s_idx + WINDOW_SAMPLES]
                self.assertEqual(len(up_slice), WINDOW_SAMPLES)
                up_score_pct = self.detector.score_window(up_slice)["ai_probability"] * 100.0
                delta = abs(up_score_pct - w["ai_probability"])
                max_win_delta = max(max_win_delta, delta)

            print(
                f"  WINDOW PARITY {rel:26s} | n={len(live_wins):2d} | max_win_delta={max_win_delta:.3f}% | live_label={live_fin['detection']['label']}",
                flush=True,
            )
            self.assertLessEqual(
                max_win_delta,
                WINDOW_PARITY_TOLERANCE_PCT,
                f"Per-window live vs upload delta {max_win_delta:.3f}% exceeded {WINDOW_PARITY_TOLERANCE_PCT}% on {rel}",
            )
            self.assertEqual(live_fin["detection"]["label"], expected_label)


if __name__ == "__main__":
    unittest.main(verbosity=2)
