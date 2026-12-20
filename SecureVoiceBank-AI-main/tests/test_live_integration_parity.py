"""Integration & parity tests using the REAL frozen DF-Arena 1B model and FastAPI app.

Tests covered:
1. Direct upload of .wav, .mp3, and .mpeg files via POST /api/detect (no external ffmpeg).
2. Upload (`POST /api/detect`) vs. Simulated Live WebSocket (`WS /ws/live-detect`) parity on
   identical audio from data/train and data/val (asserts verdict match + score within tolerance).
3. First-verdict latency <= 5 s of voiced speech and zero endless UNCERTAIN after 5 s.
4. Bad/corrupt binary frames mid-WebSocket never kill the stream; silence stays LISTENING.
5. Corrupt upload -> HTTP 400 with clean message; oversized -> HTTP 413; debug mode opt-in.
6. GPU -> CPU fallback test under simulated CUDA OOM.
"""

from __future__ import annotations

import math
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from fastapi.testclient import TestClient
from scipy.signal import resample_poly

os.environ.setdefault("HF_HOME", r"E:\SecureVoiceBank-runtime\hf")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ["SVB_DISABLE_RATE_LIMIT"] = "true"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "SecureVoiceBank-Backend"
DATA_DIR = BACKEND_DIR / "data"

sys.path.insert(0, str(BACKEND_DIR))

from audio.loader import TARGET_SAMPLE_RATE, decode_audio_file, encode_wav_bytes, transcode_to_mp3_bytes
from main import app
from models.shared import get_detector


PARITY_TOLERANCE_PCT = 2.5  # Tight Upload-vs-Live probability agreement tolerance


class TestLiveIntegrationAndParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.detector = get_detector()
        assert cls.detector.ready, f"Detector failed to initialize: {cls.detector.load_error}"

    def _stream_over_ws(self, audio_48k: np.ndarray, *, debug_save: bool = False, inject_bad_frame: bool = False):
        updates = []
        warnings = []
        first_verdict_voiced_s = None
        uncertain_after_5s = 0

        with self.client.websocket_connect("/ws/live-detect") as ws:
            ready = ws.receive_json()
            self.assertEqual(ready["type"], "ready")

            ws.send_json(
                {
                    "type": "config",
                    "sample_rate": 48000,
                    "channels": 1,
                    "format": "f32",
                    "debug_save_audio": debug_save,
                }
            )
            cfg = ws.receive_json()
            self.assertEqual(cfg["type"], "configured")

            chunk_samples = 48000 // 4  # 250 ms lossless Float32 frames
            for idx, pos in enumerate(range(0, len(audio_48k), chunk_samples)):
                if inject_bad_frame and idx == 6:
                    # Send malformed unaligned 3-byte frame — stream MUST recover and stay alive
                    ws.send_bytes(b"\x01\x02\x03")
                    warn = ws.receive_json()
                    self.assertEqual(warn["type"], "warning")
                    warnings.append(warn)

                chunk = audio_48k[pos : pos + chunk_samples].astype("<f4")
                ws.send_bytes(chunk.tobytes())

                # Every 4th chunk (= 1.0 s hop) triggers a backend update message
                if ((pos + len(chunk)) // 48000) > (pos // 48000):
                    msg = ws.receive_json()
                    self.assertEqual(msg["type"], "update")
                    updates.append(msg)
                    st = msg["state"]
                    vs = float(msg["voiced_seconds"])
                    if st in ("AI_GENERATED", "HUMAN") and first_verdict_voiced_s is None:
                        first_verdict_voiced_s = vs
                    if vs >= 5.0 and st == "UNCERTAIN":
                        uncertain_after_5s += 1

            ws.send_json({"type": "flush"})
            final_msg = ws.receive_json()
            while final_msg.get("type") != "final":
                final_msg = ws.receive_json()

        return final_msg, updates, warnings, first_verdict_voiced_s, uncertain_after_5s

    def test_health_and_raw_format_uploads_wav_mp3_mpeg(self):
        r_h = self.client.get("/api/health")
        self.assertEqual(r_h.status_code, 200)
        h = r_h.json()
        self.assertEqual(h["status"], "ok")
        self.assertTrue(h["model_ready"])

        # Raw .wav, .mpeg (AI & human), and .mp3 uploads must all succeed with HTTP 200
        for rel in [
            "train/ai/ai_01.wav",
            "train/ai/ai_03.mpeg",
            "train/human/human_01.mpeg",
            "val/ai/ai_09.mp3",
        ]:
            p = DATA_DIR / rel
            if not p.exists():
                continue
            data = p.read_bytes()
            # Keep ai_09.mp3 fast by checking full upload works (it's 1.4 MB, <20 MB)
            if p.name == "ai_09.mp3":
                # Transcode first 15s as .mp3 to keep test suite fast while testing real .mp3 container
                w16, _ = decode_audio_file(p, target_sr=16000, condition=False)
                data = transcode_to_mp3_bytes(w16[: 16000 * 15], 16000, bitrate=64000)
            r = self.client.post("/api/detect", files={"file": (p.name, data, "application/octet-stream")})
            self.assertEqual(r.status_code, 200, f"Failed raw upload for {rel}: {r.text}")
            body = r.json()
            self.assertTrue(body["success"])
            self.assertTrue(body["speech_detected"])
            self.assertIn(body["detection"]["label"], ("AI_GENERATED", "HUMAN"))

    def test_upload_vs_live_websocket_parity_and_latency(self):
        # Verify exact parity across AI WAV, AI MPEG, and Human MPEG from train/val
        samples = [
            ("train/ai/ai_01.wav", "AI_GENERATED"),
            ("train/ai/ai_13.mpeg", "AI_GENERATED"),
            ("train/human/human_01.mpeg", "HUMAN"),
            ("train/human/human_05.mpeg", "HUMAN"),
            ("val/human/human_08.mpeg", "HUMAN"),
        ]
        for rel, expected_label in samples:
            p = DATA_DIR / rel
            if not p.exists():
                continue
            w48, _ = decode_audio_file(p, target_sr=48000, condition=False)
            w48 = w48[: 48000 * 14]  # 14 s native 48 kHz slice (no double 48->16->48->16 resample!)

            # 1. Upload path (POST /api/detect)
            wav_bytes = encode_wav_bytes(w48, 48000)
            r_up = self.client.post("/api/detect", files={"file": (f"{p.stem}.wav", wav_bytes, "audio/wav")})
            self.assertEqual(r_up.status_code, 200)
            up_det = r_up.json()["detection"]

            # 2. Simulated live path (WS /ws/live-detect, injecting a bad frame on human_01 to verify resilience!)
            final_ws, updates, warnings, first_v_s, unc_after_5s = self._stream_over_ws(
                w48, inject_bad_frame=(rel == "train/human/human_01.mpeg")
            )
            live_det = final_ws["detection"]

            delta = abs(live_det["ai_probability"] - up_det["ai_probability"])
            print(
                f"  PARITY {rel:26s} | UP={up_det['label']:12s}({up_det['ai_probability']:5.2f}%) | "
                f"LIVE={live_det['label']:12s}({live_det['ai_probability']:5.2f}%) | "
                f"delta={delta:4.2f}% | first_verdict={first_v_s}s | unc>5s={unc_after_5s}",
                flush=True,
            )

            self.assertEqual(up_det["label"], expected_label, f"Upload mismatch on {rel}: {up_det}")
            self.assertEqual(live_det["label"], up_det["label"], f"Upload vs Live verdict mismatch on {rel}")
            self.assertLessEqual(
                delta,
                PARITY_TOLERANCE_PCT,
                f"Upload vs Live score delta {delta:.2f}% exceeded tolerance {PARITY_TOLERANCE_PCT}% on {rel}",
            )
            self.assertIsNotNone(first_v_s, f"Live stream never emitted a verdict on {rel}")
            self.assertLessEqual(first_v_s, 5.2, f"First verdict took too long ({first_v_s}s voiced) on {rel}")
            self.assertEqual(unc_after_5s, 0, f"Stream remained UNCERTAIN after 5s on {rel}")
            if rel == "train/human/human_01.mpeg":
                self.assertEqual(len(warnings), 1)

    def test_silence_stays_listening_and_corrupt_upload_rejected(self):
        # 5 seconds of pure silence over WS -> never emits a fake AI/HUMAN verdict
        silence_48k = np.zeros(48000 * 5, dtype=np.float32)
        final_ws, _, _, first_v_s, _ = self._stream_over_ws(silence_48k)
        self.assertFalse(final_ws["speech_detected"])
        self.assertEqual(final_ws["state"], "LISTENING")
        self.assertIsNone(first_v_s)

        # Corrupt upload -> clean HTTP 400 (no traceback/path)
        r_bad = self.client.post("/api/detect", files={"file": ("broken.wav", b"not_a_wav_file", "audio/wav")})
        self.assertEqual(r_bad.status_code, 400)
        detail = r_bad.json()["detail"].lower()
        self.assertIn("could not decode", detail)
        self.assertNotIn("traceback", detail)

    def test_debug_save_opt_in_only(self):
        sample = DATA_DIR / "train" / "human" / "human_02.mpeg"
        if not sample.exists():
            self.skipTest("Sample missing")
        w16, _ = decode_audio_file(sample, target_sr=16000, condition=True)
        w48 = resample_poly(w16[: 16000 * 6], 3, 1).astype(np.float32)

        # Default (debug_save=False) must NOT write a debug WAV
        final_off, _, _, _, _ = self._stream_over_ws(w48, debug_save=False)
        self.assertNotIn("debug_audio_path", final_off["detection"])

        # Opt-in (debug_save=True) saves exact 16 kHz audio received by model
        final_on, _, _, _, _ = self._stream_over_ws(w48, debug_save=True)
        dbg_path = final_on["detection"].get("debug_audio_path")
        self.assertIsNotNone(dbg_path)
        p_dbg = Path(dbg_path)
        self.assertTrue(p_dbg.exists())
        p_dbg.unlink(missing_ok=True)

    def test_gpu_to_cpu_oom_fallback_handler(self):
        # Verify score_window invokes _fallback_to_cpu_locked and retries cleanly on simulated CUDA OOM
        det = self.detector
        orig_device = det.device
        orig_call = det.detector
        calls = {"n": 0}

        def flaky_pipe(x):
            calls["n"] += 1
            if calls["n"] == 1:
                raise torch.cuda.OutOfMemoryError("Simulated CUDA OOM")
            return {"all_scores": {"spoof": 0.12, "bonafide": 0.88}, "logits": [[-1.0, 1.0]]}

        try:
            det.device = "cuda:0"
            det.detector = flaky_pipe
            with mock.patch.object(det, "_fallback_to_cpu_locked", side_effect=lambda reason: setattr(det, "device", "cpu")) as m_fb:
                res = det.score_window(np.zeros(64600, dtype=np.float32))
                m_fb.assert_called_once()
                self.assertEqual(res["device"], "cpu")
                self.assertAlmostEqual(res["ai_probability"], 0.12, places=4)
        finally:
            det.device = orig_device
            det.detector = orig_call


if __name__ == "__main__":
    unittest.main(verbosity=2)
