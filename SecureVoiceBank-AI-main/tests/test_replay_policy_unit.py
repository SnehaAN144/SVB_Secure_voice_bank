"""Unit tests for conservative replay risk scoring and protection policy (audio/replay.py)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "SecureVoiceBank-Backend"
sys.path.insert(0, str(BACKEND_DIR))

from audio.decision import (
    DecisionSnapshot,
    LABEL_AI,
    LABEL_HUMAN,
    LABEL_LISTENING,
    LABEL_UNCERTAIN,
    VERDICT_MAP,
)
from audio.replay import DEFAULT_RULE, likelihood, protect


def _make_snap(label: str, ai_prob: float, windows_scored: int = 4, confidence: float = 0.90) -> DecisionSnapshot:
    return DecisionSnapshot(
        label=label,
        verdict=VERDICT_MAP[label],
        ai_probability=ai_prob,
        genuine_probability=1.0 - ai_prob,
        confidence=confidence,
        ema_probability=ai_prob,
        median_probability=ai_prob,
        last_window_probability=ai_prob,
        peak_ai_probability=ai_prob,
        voiced_seconds=6.0,
        min_voiced_seconds=3.0,
        listening_progress=1.0,
        windows_scored=windows_scored,
        threshold=0.312,
        uncertain_low=0.277,
        uncertain_high=0.347,
        hysteresis_margin=0.06,
        reason="Base decision.",
    )


class TestReplayPolicy(unittest.TestCase):
    def test_likelihood_low_on_clean_high_on_bandlimited_or_reverberant(self):
        clean_q = {
            "bandwidth_hz": 7600.0,
            "high_freq_energy_ratio": 0.025,
            "echo_reverb_score": 0.10,
            "snr_db": 28.0,
            "reason_codes": ["OK"],
        }
        self.assertLess(likelihood(clean_q, DEFAULT_RULE), 0.25)

        band_q = {
            "bandwidth_hz": 3600.0,
            "high_freq_energy_ratio": 0.0005,
            "echo_reverb_score": 0.20,
            "snr_db": 22.0,
            "reason_codes": ["BAND_LIMITED"],
        }
        self.assertGreaterEqual(likelihood(band_q, DEFAULT_RULE), DEFAULT_RULE["cutoff"])

        echo_q = {
            "bandwidth_hz": 7400.0,
            "high_freq_energy_ratio": 0.01,
            "echo_reverb_score": 0.72,
            "snr_db": 18.0,
            "reason_codes": ["ECHO"],
        }
        self.assertGreaterEqual(likelihood(echo_q, DEFAULT_RULE), DEFAULT_RULE["cutoff"])

    def test_protect_leaves_listening_and_clean_multiwindow_unchanged(self):
        s_listen = _make_snap(LABEL_LISTENING, 0.0, windows_scored=0, confidence=0.0)
        self.assertEqual(protect(s_listen, 0.95, True, DEFAULT_RULE, True), s_listen)

        s_clean = _make_snap(LABEL_HUMAN, 0.05, windows_scored=5, confidence=0.95)
        out = protect(s_clean, 0.15, False, DEFAULT_RULE, True)
        self.assertEqual(out.label, LABEL_HUMAN)
        self.assertAlmostEqual(out.confidence, 0.95)

    def test_protect_withholds_human_on_suspect_poor_or_single_window(self):
        s_human = _make_snap(LABEL_HUMAN, 0.08, windows_scored=4, confidence=0.92)
        out_suspect = protect(s_human, 0.80, False, DEFAULT_RULE, False)
        self.assertEqual(out_suspect.label, LABEL_UNCERTAIN)
        self.assertLessEqual(out_suspect.confidence, DEFAULT_RULE["confidence_cap"])

        out_poor = protect(s_human, 0.10, True, DEFAULT_RULE, False)
        self.assertEqual(out_poor.label, LABEL_UNCERTAIN)
        self.assertLessEqual(out_poor.confidence, DEFAULT_RULE["confidence_cap"])

        s_single = _make_snap(LABEL_HUMAN, 0.05, windows_scored=1, confidence=0.95)
        out_single = protect(s_single, 0.10, False, DEFAULT_RULE, True)
        self.assertEqual(out_single.label, LABEL_UNCERTAIN)

    def test_protect_caps_confidence_on_ambiguous_human_and_suspect_ai_without_dropping_ai_flag(self):
        rule = {**DEFAULT_RULE, "human_caution_from": 0.205}
        s_border_human = _make_snap(LABEL_HUMAN, 0.23, windows_scored=4, confidence=0.77)
        out_bh = protect(s_border_human, 0.10, False, rule, True)
        # Clean multi-window human above human_caution_from stays HUMAN with capped confidence
        self.assertEqual(out_bh.label, LABEL_HUMAN)
        self.assertLessEqual(out_bh.confidence, 0.5)

        s_ai = _make_snap(LABEL_AI, 0.88, windows_scored=4, confidence=0.88)
        out_ai = protect(s_ai, 0.85, False, rule, True)
        # Suspect playback still keeps AI alert while lowering confidence honestly
        self.assertEqual(out_ai.label, LABEL_AI)
        self.assertLessEqual(out_ai.confidence, 0.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
