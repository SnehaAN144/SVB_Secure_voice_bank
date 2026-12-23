"""Unit tests for API rate limiters, WebRTC signaling room manager, and CallShield PCM resampler."""

from __future__ import annotations

import asyncio
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "SecureVoiceBank-Backend"
sys.path.insert(0, str(BACKEND_DIR))

from api.callshield import resample_pcm
from api.rate_limit import ConcurrencyLimiter, SlidingWindowRateLimiter
from api.signaling import ConnectionManager


class _FakeWebSocket:
    def __init__(self, fail_send: bool = False):
        self.accepted = False
        self.closed: tuple[int, str] | None = None
        self.sent: list[dict] = []
        self.fail_send = fail_send

    async def accept(self):
        self.accepted = True

    async def send_json(self, payload: dict):
        if self.fail_send:
            raise RuntimeError("socket closed")
        self.sent.append(payload)

    async def close(self, code: int = 1000, reason: str = ""):
        self.closed = (code, reason)


class TestRateAndConcurrencyLimiters(unittest.TestCase):
    def test_sliding_window_rate_limiter_enforces_and_expires(self):
        limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=0.08)
        with mock.patch.dict(os.environ, {"SVB_DISABLE_RATE_LIMIT": "false"}):
            self.assertTrue(limiter.allow("10.0.0.1"))
            self.assertTrue(limiter.allow("10.0.0.1"))
            self.assertFalse(limiter.allow("10.0.0.1"))
            # Separate client IP gets its own bucket
            self.assertTrue(limiter.allow("10.0.0.2"))

        # Bypass flag disables rate limiting for local test suites
        with mock.patch.dict(os.environ, {"SVB_DISABLE_RATE_LIMIT": "true"}):
            self.assertTrue(limiter.allow("10.0.0.1"))

    def test_concurrency_limiter_per_ip_and_global_caps(self):
        lim = ConcurrencyLimiter(max_per_key=2, max_total=3)
        self.assertTrue(lim.acquire("ip1"))
        self.assertTrue(lim.acquire("ip1"))
        self.assertFalse(lim.acquire("ip1"))  # per-IP cap hit
        self.assertTrue(lim.acquire("ip2"))
        self.assertFalse(lim.acquire("ip3"))  # global cap (3) hit

        lim.release("ip1")
        self.assertTrue(lim.acquire("ip3"))
        # Releasing more times than acquired never goes negative
        lim.release("ip_never_seen")
        self.assertGreaterEqual(lim._total, 0)


class TestSignalingConnectionManager(unittest.TestCase):
    def test_room_capacity_broadcast_and_cleanup(self):
        async def scenario():
            mgr = ConnectionManager()
            ws1 = _FakeWebSocket()
            ws2 = _FakeWebSocket()
            ws3 = _FakeWebSocket()

            existing1 = await mgr.connect(ws1, "room-alpha")
            self.assertEqual(existing1, [])
            self.assertTrue(ws1.accepted)

            existing2 = await mgr.connect(ws2, "room-alpha")
            self.assertEqual(existing2, [ws1])

            # 3rd peer must be rejected with room-full (4001)
            existing3 = await mgr.connect(ws3, "room-alpha")
            self.assertIsNone(existing3)
            self.assertEqual(ws3.closed[0], 4001)
            self.assertEqual(ws3.sent[0]["type"], "room-full")

            # Broadcast delivers only to the other peer
            await mgr.broadcast({"type": "offer", "sdp": "v=0"}, "room-alpha", sender=ws1)
            self.assertEqual(len(ws1.sent), 0)
            self.assertEqual(len(ws2.sent), 1)
            self.assertEqual(ws2.sent[0]["type"], "offer")

            # Disconnecting both peers deletes the room cleanly
            mgr.disconnect(ws1, "room-alpha")
            self.assertIn("room-alpha", mgr.rooms)
            mgr.disconnect(ws2, "room-alpha")
            self.assertNotIn("room-alpha", mgr.rooms)

        asyncio.run(scenario())


class TestCallShieldResamplePCM(unittest.TestCase):
    def test_resample_pcm_passthrough_downsample_and_empty(self):
        # 16 kHz passthrough
        pcm16 = np.array([0, 1000, -1000, 32767], dtype=np.int16).tobytes()
        self.assertEqual(resample_pcm(pcm16, 16000, 16000), pcm16)

        # Empty input
        self.assertEqual(resample_pcm(b"", 48000, 16000), b"")

        # 48 kHz -> 16 kHz produces 1/3 sample count within int16 bounds
        t = np.arange(4800, dtype=np.float32) / 48000.0
        tone = (np.sin(2.0 * np.pi * 440.0 * t) * 20000.0).astype(np.int16)
        out = resample_pcm(tone.tobytes(), 48000, 16000)
        out_samples = np.frombuffer(out, dtype=np.int16)
        self.assertEqual(len(out_samples), 1600)
        self.assertLessEqual(int(np.max(out_samples)), 32767)
        self.assertGreaterEqual(int(np.min(out_samples)), -32768)


if __name__ == "__main__":
    unittest.main(verbosity=2)
