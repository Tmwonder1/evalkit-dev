"""Per-API-key in-process token-bucket rate limiter.

For multi-process or multi-replica deployments, replace this in-memory bucket
store with Redis (e.g. a Lua script implementing atomic token refill/consume).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from uuid import UUID


class TokenBucketLimiter:
    """Simple thread-safe token bucket keyed by API key UUID."""

    def __init__(
        self,
        *,
        rate_per_sec: float = 5.0,
        burst: float = 20.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._rate = rate_per_sec
        self._burst = burst
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: dict[UUID, tuple[float, float]] = {}

    def allow(self, key_id: UUID) -> tuple[bool, float]:
        """Consume one token for ``key_id``.

        Returns ``(allowed, retry_after_seconds)``.
        """
        now = self._clock()
        with self._lock:
            tokens, last_ts = self._buckets.get(key_id, (self._burst, now))
            elapsed = max(0.0, now - last_ts)
            tokens = min(self._burst, tokens + elapsed * self._rate)

            if tokens >= 1.0:
                self._buckets[key_id] = (tokens - 1.0, now)
                return True, 0.0

            deficit = 1.0 - tokens
            retry_after = deficit / self._rate if self._rate > 0 else 1.0
            self._buckets[key_id] = (tokens, now)
            return False, retry_after
