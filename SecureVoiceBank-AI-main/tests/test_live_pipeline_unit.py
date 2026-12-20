"""Unit tests & 12-minute stream stress test for SecureVoiceBank-AI live detection pipeline.

Tests covered:
- Unified PyAV audio loader (WAV, MP3, MPEG, corrupt/empty rejection, MP3 delay trim)
- Stereo delay-aligned MRC downmix & Right-only channel preservation
- Single polyphase resampling (48/44.1 -> 16 kHz), DC offset removal, RMS normalization
- Silero VAD speech/silence gating
- Sliding window creation (4.0375 s window, 1.0 s hop, min 2.0 s, tile-padding without zero-pad)
- Bounded thread-safe ring buffer (O(1) memory, wraparound, concurrency)
- TemporalDecisionEngine (3.0 s Listening gate, EMA+median smoothing, hysteresis, uncertain resolution)
- 12-minute (720 s) continuous stress test: speech, silence, noise bursts, corrupt frames,
  dropped chunks, and mid-stream 48 kHz -> 44.1 kHz device switch with zero crashes.
"""

from __future__ import annotations

import math
import sys
import threading
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "SecureVoiceBank-Backend"
DATA_DIR = BACKEND_DIR / "data"

sys.path.insert(0, str(BACKEND_DIR))

from audio.decision import (
    CalibrationConfig,
    LABEL_AI,
    LABEL_HUMAN,
    LABEL_LISTENING,
    LABEL_UNCERTAIN,
    TemporalDecisionEngine,
)
from audio.live_stream import BoundedPCMBuffer, LiveDetectionSession, decode_pcm_payload
from audio.loader import (
    AudioDecodeError,
    TARGET_SAMPLE_RATE,
    condition_mono_audio,
    decode_audio_bytes,
    decode_audio_file,
    downmix_to_mono,
    encode_wav_bytes,
    transcode_to_mp3_bytes,
)
from audio.vad import extract_voiced_speech
from models.detector import MIN_WINDOW_SAMPLES, WINDOW_SAMPLES, create_sliding_windows, tile_pad_audio


class _StubDetector:
    """Fast deterministic stub detector for 12-minute continuous stress testing."""

    def __init__(self, fixed_prob: float = 0.15):
        self.fixed_prob = fixed_prob
        self.device = "cpu"
        self.ready = True
        self.calibration = CalibrationConfig(threshold=0.45)
        self.calls = 0

    def score_window(self, audio_window: np.ndarray) -> dict:
        assert len(audio_window) == WINDOW_SAMPLES
        assert np.all(np.isfinite(audio_window))
        self.calls += 1
        return {
            "ai_probability": self.fixed_prob,
            "genuine_probability": 1.0 - self.fixed_prob,
            "logits": [-1.5, 1.5],
            "latency_ms": 0.2,
            "device": "cpu",
        }


class TestAudioLoaderAndConditioning(unittest.TestCase):
    def test_resample_dc_removal_and_rms_normalization(self):
        sr = 48000
        dur = 4.0
        t = np.arange(int(sr * dur), dtype=np.float32) / sr
        # Quiet 440 Hz tone (-45 dBFS) with heavy +0.20 DC offset
        tone = (np.sin(2.0 * np.pi * 440.0 * t) * 0.008).astype(np.float32) + 0.20
        out, stats = condition_mono_audio(tone, orig_sr=sr, target_sr=16000)

        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(len(out), int(16000 * dur))
        # DC offset removed
        self.assertLess(abs(float(np.mean(out))), 1e-3)
        self.assertGreater(abs(stats["dc_offset_before"]), 0.19)
        # Quiet signal boosted cleanly without clipping
        rms_after = 20.0 * math.log10(float(np.sqrt(np.mean(out ** 2)) + 1e-12))
        self.assertGreater(rms_after, -25.0)
        self.assertLessEqual(float(np.max(np.abs(out))), 0.951)

    def test_silence_not_amplified_and_peaks_capped(self):
        zeros = np.zeros(16000 * 2, dtype=np.float32)
        out_z, _ = condition_mono_audio(zeros, orig_sr=16000, target_sr=16000)
        self.assertEqual(float(np.max(np.abs(out_z))), 0.0)

        t = np.arange(16000 * 2, dtype=np.float32) / 16000.0
        loud = np.sin(2.0 * np.pi * 300.0 * t).astype(np.float32) * 1.4
        out_l, _ = condition_mono_audio(loud, orig_sr=16000, target_sr=16000)
        self.assertLessEqual(float(np.max(np.abs(out_l))), 0.951)

    def test_stereo_right_only_and_delayed_mrc_downmix(self):
        sr = 48000
        t = np.arange(sr * 3, dtype=np.float32) / sr
        sig = (np.sin(2.0 * np.pi * 1200.0 * t) * 0.4).astype(np.float32)

        # Right-channel only (Left silent) must preserve full signal
        stereo_r = np.stack([np.zeros_like(sig), sig], axis=0)
        mono_r, _ = downmix_to_mono(stereo_r, sr)
        self.assertGreater(float(np.sqrt(np.mean(mono_r ** 2))), 0.2)

        # Delayed broadband stereo (12 samples @ 48 kHz = 0.25 ms -> comb-filtered without delay alignment)
        rng = np.random.default_rng(42)
        broadband = (
            np.sin(2.0 * np.pi * 2000.0 * t) * 0.35
            + np.sin(2.0 * np.pi * 1350.0 * t) * 0.20
            + rng.standard_normal(len(t)) * 0.08
        ).astype(np.float32)
        delayed = np.roll(broadband, 12)
        stereo_del = np.stack([broadband, delayed], axis=0)
        naive_rms = float(np.sqrt(np.mean((0.5 * (broadband + delayed)) ** 2)))
        aligned_mono, lag = downmix_to_mono(stereo_del, sr)
        aligned_rms = float(np.sqrt(np.mean(aligned_mono ** 2)))
        self.assertGreater(aligned_rms, naive_rms * 1.4)
        self.assertEqual(abs(lag), 12)

    def test_unified_loader_wav_mp3_mpeg_and_corrupt_rejection(self):
        # Round-trip WAV and MP3-128k via PyAV
        sr = 48000
        t = np.arange(sr * 3, dtype=np.float32) / sr
        sig = (np.sin(2.0 * np.pi * 350.0 * t) * 0.3).astype(np.float32)
        wav_b = encode_wav_bytes(sig, sr)
        mp3_b = transcode_to_mp3_bytes(sig, sr, bitrate=128000)

        w_wav, m_wav = decode_audio_bytes(wav_b, "tone.wav")
        w_mp3, m_mp3 = decode_audio_bytes(mp3_b, "tone.mp3")
        self.assertEqual(m_wav.sample_rate, 16000)
        self.assertEqual(m_mp3.sample_rate, 16000)
        self.assertAlmostEqual(len(w_wav) / 16000.0, 3.0, delta=0.05)
        self.assertAlmostEqual(len(w_mp3) / 16000.0, 3.0, delta=0.12)

        # Corrupt / empty / unsupported must raise AudioDecodeError explicitly
        with self.assertRaises(AudioDecodeError):
            decode_audio_bytes(b"", "empty.wav")
        with self.assertRaises(AudioDecodeError):
            decode_audio_bytes(b"not valid audio data at all 1234567890", "corrupt.wav")
        with self.assertRaises(AudioDecodeError):
            decode_audio_bytes(wav_b, "bad.xyz")

        # Real .mpeg file in data/train decodes cleanly
        sample_mpeg = DATA_DIR / "train" / "human" / "human_01.mpeg"
        if sample_mpeg.exists():
            w_m, meta = decode_audio_file(sample_mpeg)
            self.assertEqual(meta.sample_rate, 16000)
            self.assertGreater(len(w_m), 16000 * 5)

    def test_decode_pcm_payload_f32_and_i16(self):
        arr = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype="<f4")
        out_f = decode_pcm_payload(arr.tobytes(), pcm_format="f32")
        np.testing.assert_allclose(out_f, arr, atol=1e-6)

        i16 = np.array([-32768, -16384, 0, 16384, 32767], dtype="<i2")
        out_i = decode_pcm_payload(i16.tobytes(), pcm_format="i16")
        np.testing.assert_allclose(out_i, [-1.0, -0.5, 0.0, 0.5, 32767 / 32768.0], atol=1e-4)

        with self.assertRaises(ValueError):
            decode_pcm_payload(b"\x01\x02\x03", pcm_format="f32")


class TestVADAndWindowing(unittest.TestCase):
    def test_vad_rejects_silence_and_noise_and_detects_real_speech(self):
        zeros = np.zeros(16000 * 4, dtype=np.float32)
        v_z, segs_z, r_z = extract_voiced_speech(zeros)
        self.assertEqual(len(v_z), 0)
        self.assertEqual(len(segs_z), 0)
        self.assertEqual(r_z, 0.0)

        rng = np.random.default_rng(7)
        noise = (rng.standard_normal(16000 * 4) * 0.01).astype(np.float32)
        v_n, _, _ = extract_voiced_speech(noise)
        self.assertEqual(len(v_n), 0)

        sample_human = DATA_DIR / "train" / "human" / "human_01.mpeg"
        if sample_human.exists():
            wav, _ = decode_audio_file(sample_human)
            v_s, segs_s, r_s = extract_voiced_speech(wav)
            self.assertGreater(len(segs_s), 0)
            self.assertGreater(len(v_s), 16000 * 5)
            self.assertGreater(r_s, 0.5)

    def test_sliding_windows_no_zero_padding_and_min_2s(self):
        # < 2.0 s rejected
        short = np.ones(MIN_WINDOW_SAMPLES - 100, dtype=np.float32) * 0.1
        self.assertEqual(create_sliding_windows(short), [])

        # 2.5 s -> single tile-padded window of exact WINDOW_SAMPLES (non-zero everywhere!)
        med = np.ones(40000, dtype=np.float32) * 0.25
        wins_med = create_sliding_windows(med)
        self.assertEqual(len(wins_med), 1)
        self.assertEqual(len(wins_med[0]["audio"]), WINDOW_SAMPLES)
        self.assertTrue(wins_med[0]["padded"])
        self.assertGreater(float(np.min(np.abs(wins_med[0]["audio"]))), 0.1)

        # 7.0 s -> overlapping 1 s hop full unpadded windows + aligned tail
        long_sig = np.linspace(-0.5, 0.5, 16000 * 7, dtype=np.float32)
        wins = create_sliding_windows(long_sig)
        self.assertGreaterEqual(len(wins), 4)
        for w in wins:
            self.assertEqual(len(w["audio"]), WINDOW_SAMPLES)
            self.assertFalse(w["padded"])
        # Verify 1.0 s hop between consecutive full windows
        self.assertEqual(wins[1]["start"] - wins[0]["start"], 16000)


class TestRingBufferAndDecisionEngine(unittest.TestCase):
    def test_bounded_ring_buffer_wraparound_and_thread_safety(self):
        buf = BoundedPCMBuffer(sample_rate=100, max_seconds=8.0)  # cap = 800 samples
        errors = []

        def producer():
            try:
                for i in range(50):
                    chunk = np.full(50, float(i), dtype=np.float32)
                    buf.append(chunk)
            except Exception as exc:
                errors.append(exc)

        def consumer():
            try:
                for _ in range(50):
                    snap, tot, ev = buf.snapshot()
                    assert len(snap) <= 800
                    assert tot >= len(snap)
                    assert ev >= 0
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=producer)
        t2 = threading.Thread(target=consumer)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        self.assertEqual(errors, [])
        snap, tot, ev = buf.snapshot()
        self.assertEqual(tot, 2500)
        self.assertEqual(len(snap), 800)
        self.assertEqual(ev, 1700)
        # Newest values preserved at end of ring
        self.assertEqual(float(snap[-1]), 49.0)

    def test_decision_engine_listening_gate_uncertain_resolution_and_hysteresis(self):
        cfg = CalibrationConfig(
            threshold=0.45,
            uncertain_low=0.41,
            uncertain_high=0.49,
            hysteresis_margin=0.05,
            min_voiced_seconds=3.0,
            resolve_uncertain_voiced_seconds=5.0,
            resolve_uncertain_min_windows=3,
            confirm_flip_windows=2,
        )
        eng = TemporalDecisionEngine(cfg)

        # Under 3.0 s -> LISTENING (never guesses!)
        s1 = eng.update_voiced_only(1.5)
        self.assertEqual(s1.label, LABEL_LISTENING)
        self.assertAlmostEqual(s1.listening_progress, 0.5, places=2)

        # Borderline score at 3.5 s (1 window) -> UNCERTAIN
        s2 = eng.update(0.46, voiced_seconds=3.5)
        self.assertEqual(s2.label, LABEL_UNCERTAIN)

        # More speech arrives (>= 5.0 s, 3 windows) -> resolves decisively to AI_GENERATED
        eng.update(0.47, voiced_seconds=4.5)
        s3 = eng.update(0.48, voiced_seconds=5.5)
        self.assertEqual(s3.label, LABEL_AI)

        # Single sudden low outlier window must NOT flip locked AI_GENERATED (hysteresis!)
        s4 = eng.update(0.10, voiced_seconds=6.5)
        self.assertEqual(s4.label, LABEL_AI)

        # Sustained strong human evidence eventually crosses hysteresis floor and flips cleanly
        for step in range(8):
            s_last = eng.update(0.05, voiced_seconds=7.5 + step)
        self.assertEqual(s_last.label, LABEL_HUMAN)

    def test_first_window_never_overrides_converged_smoothed_score(self):
        """Regression test for the ai_07.mpeg bug: window 1 (78.6%) must NOT keep
        the final verdict stuck at AI_GENERATED when later evidence converges to 25.1% (< 32.5%).
        """
        cfg = CalibrationConfig(
            threshold=0.325,
            uncertain_low=0.29,
            uncertain_high=0.36,
            hysteresis_margin=0.08,
            ema_alpha=0.25,
            median_window=11,
            min_voiced_seconds=3.0,
            confirm_flip_windows=3,
        )
        eng = TemporalDecisionEngine(cfg)
        trace = [
            (4.04, 0.7864),
            (5.04, 0.1460),
            (6.04, 0.2596),
            (7.04, 0.1139),
            (8.04, 0.1939),
            (9.04, 0.3593),
            (10.04, 0.1289),
        ]
        snaps = [eng.update(p, voiced_seconds=t) for t, p in trace]
        # W1 locks AI, W4-W5 hold pending 3-window confirmation, W6 converges to HUMAN
        self.assertEqual(snaps[0].label, LABEL_AI)
        self.assertEqual(snaps[3].label, LABEL_AI)
        self.assertEqual(snaps[4].label, LABEL_AI)
        self.assertEqual(snaps[5].label, LABEL_HUMAN)
        self.assertEqual(snaps[6].label, LABEL_HUMAN)
        self.assertAlmostEqual(snaps[6].ai_probability, 0.251, delta=0.002)

        # Calling update_voiced_only must never mutate hysteresis state
        snap_same = eng.update_voiced_only(10.5)
        self.assertEqual(snap_same.label, LABEL_HUMAN)

        # Finalize MUST always follow the smoothed score relative to threshold
        fin = eng.finalize()
        self.assertEqual(fin.label, LABEL_HUMAN)

        # Also test finalize() directly when < confirm_flip_windows have passed after crossing
        eng2 = TemporalDecisionEngine(cfg)
        eng2.update(0.75, voiced_seconds=4.04)
        eng2.update(0.10, voiced_seconds=5.04)
        s_mid = eng2.update(0.10, voiced_seconds=6.04)
        self.assertLess(s_mid.ai_probability, cfg.threshold)
        self.assertEqual(eng2.finalize().label, LABEL_HUMAN)


class TestTwelveMinuteStressStream(unittest.TestCase):
    def test_12_minute_stream_with_silence_noise_corrupt_chunks_and_device_switch(self):
        sample_human = DATA_DIR / "train" / "human" / "human_01.mpeg"
        if sample_human.exists():
            speech_16k, _ = decode_audio_file(sample_human, target_sr=16000, condition=True)
        else:
            t = np.arange(16000 * 10, dtype=np.float32) / 16000.0
            speech_16k = (np.sin(2.0 * np.pi * 220.0 * t) * 0.25).astype(np.float32)

        # Upsample speech clip to 48 kHz and 44.1 kHz
        speech_48k = np.repeat(speech_16k, 3).astype(np.float32)  # fast 3x for stress timing
        rng = np.random.default_rng(99)

        stub = _StubDetector(fixed_prob=0.12)
        session = LiveDetectionSession(stub, sample_rate=48000, channels=1, pcm_format="f32")

        chunk_samples = 48000 // 4  # 250 ms chunks
        total_seconds = 720  # 12 minutes (> 10 min stress requirement)
        total_chunks = total_seconds * 4  # 2,880 chunks

        speech_cursor = 0
        for idx in range(total_chunks):
            sec = idx // 4

            # Inject malformed / empty / bad frames periodically and verify recovery
            if idx in (120, 900, 1800):
                with self.assertRaises(ValueError):
                    session.push_pcm_bytes(b"\xff\x00\x01")  # bad alignment
                continue
            if idx in (121, 901):
                self.assertIsNone(session.push_pcm_bytes(b""))  # empty chunk
                continue
            if idx in (500, 1500):
                # Dropped chunk gap (nothing pushed)
                continue

            # Mid-stream device switch at minute 6 (48 kHz -> 44.1 kHz)
            if idx == 1440:
                session.reconfigure(sample_rate=44100, channels=1, pcm_format="f32")
                chunk_samples = 44100 // 4

            # Alternate regimes: speech -> silence -> noise bursts -> speech
            phase = sec % 60
            if phase < 20:
                # Real speech
                end = speech_cursor + chunk_samples
                if end > len(speech_48k):
                    speech_cursor = 0
                    end = chunk_samples
                chunk = speech_48k[speech_cursor:end]
                speech_cursor = end
            elif phase < 40:
                # Pure silence
                chunk = np.zeros(chunk_samples, dtype=np.float32)
            elif phase < 50:
                # Background noise burst
                chunk = (rng.standard_normal(chunk_samples) * 0.02).astype(np.float32)
            else:
                # Speech + noise burst
                end = min(len(speech_48k), speech_cursor + chunk_samples)
                base = speech_48k[speech_cursor:end]
                if len(base) < chunk_samples:
                    base = np.pad(base, (0, chunk_samples - len(base)))
                chunk = np.clip(base + rng.standard_normal(chunk_samples).astype(np.float32) * 0.015, -1.0, 1.0)
                speech_cursor = (speech_cursor + chunk_samples) % max(1, len(speech_48k) - chunk_samples)

            session.push_pcm_bytes(chunk.astype("<f4").tobytes())

            # Memory strictly bounded (never exceeds max_buffer_seconds)
            self.assertLessEqual(session.buffer.buffered_seconds, 45.1)

        final = session.evaluate(force_flush=True)
        self.assertTrue(final["success"])
        self.assertEqual(final["detection"]["label"], LABEL_HUMAN)
        self.assertGreater(stub.calls, 20)
        self.assertLessEqual(session.buffer.buffered_seconds, 45.1)
        # Verify cleanup zeroes buffer
        session.reset()
        self.assertEqual(session.buffer.buffered_seconds, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
