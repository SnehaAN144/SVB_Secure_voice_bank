"""Real model round-trip. Only train audio is used."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "SecureVoiceBank-Backend"))


class TraceTest(unittest.TestCase):
    def test_direct_round_trip(self):
        import replay_eval as bench
        from diagnose_live import check_trace

        x = bench.ab.decode_audio_file(
            bench.ab.OWN_DATA_DIR / "train/human/human_01.mpeg",
            target_sr=16000,
            condition=False,
        )[0]
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(os.environ, SVB_DEBUG_TRACE="1"),
        ):
            s = bench.ls.LiveDetectionSession(
                bench.detector, sample_rate=16000, channels=1, pcm_format="f32"
            )
            s.trace_dir = Path(folder)
            for i in range(0, min(len(x), 160000), 4000):
                s.push_samples(x[i : i + 4000])
            s.evaluate(force_flush=True)
            self.assertGreater(s.trace_count, 0)
            self.assertNotEqual(check_trace(s), "no window")

    def test_risky_human_abstains(self):
        from audio.decision import CalibrationConfig, TemporalDecisionEngine
        from audio.replay import likelihood, protect

        engine = TemporalDecisionEngine(CalibrationConfig.load())
        for seconds in (4, 5, 6):
            engine.update(0.23, voiced_seconds=seconds)
        snap = engine.finalize()
        q = dict(
            bandwidth_hz=3400,
            high_freq_energy_ratio=0.0005,
            echo_reverb_score=0.64,
            snr_db=10,
        )
        protected = protect(snap, likelihood(q, None), False, None, True)
        self.assertEqual(protected.label, "UNCERTAIN")
        self.assertLessEqual(protected.confidence, 0.5)
        self.assertAlmostEqual(protected.ai_probability, 0.23)
        # High-bandwidth playback may pass every quality check.
        self.assertLessEqual(
            protect(snap, 0, False, engine.config.replay_rule, True).confidence, 0.5
        )
