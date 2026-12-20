"""Lightweight thread-safe in-memory rate and concurrency guards for API endpoints."""

from __future__ import annotations

from collections import deque
import os
import threading
import time


class SlidingWindowRateLimiter:
    def __init__(self, max_requests: int = 120, window_seconds: float = 60.0):
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = float(window_seconds)
        self._buckets: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        if os.getenv("SVB_DISABLE_RATE_LIMIT", "").strip().lower() in {"1", "true", "yes"}:
            return True
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._buckets.setdefault(key, deque())
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                return False
            q.append(now)
            return True


class ConcurrencyLimiter:
    def __init__(self, max_per_key: int = 8, max_total: int = 64):
        self.max_per_key = max(1, int(max_per_key))
        self.max_total = max(1, int(max_total))
        self._counts: dict[str, int] = {}
        self._total = 0
        self._lock = threading.Lock()

    def acquire(self, key: str) -> bool:
        with self._lock:
            if self._total >= self.max_total:
                return False
            cur = self._counts.get(key, 0)
            if cur >= self.max_per_key:
                return False
            self._counts[key] = cur + 1
            self._total += 1
            return True

    def release(self, key: str) -> None:
        with self._lock:
            cur = self._counts.get(key, 0)
            if cur <= 1:
                self._counts.pop(key, None)
            else:
                self._counts[key] = cur - 1
            self._total = max(0, self._total - 1)


http_rate_limiter = SlidingWindowRateLimiter(
    max_requests=int(os.getenv("SVB_HTTP_RATE_LIMIT_PER_MIN", "180")),
    window_seconds=60.0,
)
ws_live_limiter = ConcurrencyLimiter(
    max_per_key=int(os.getenv("SVB_MAX_LIVE_WS_PER_IP", "8")),
    max_total=int(os.getenv("SVB_MAX_LIVE_WS_TOTAL", "64")),
)
