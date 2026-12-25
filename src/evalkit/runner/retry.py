"""Async exponential-backoff retry helper."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable

from pydantic import BaseModel, Field

from evalkit.adapters.base import RetryableAdapterError


class RetryPolicy(BaseModel):
    """Configuration for exponential backoff with optional jitter."""

    max_attempts: int = Field(default=3, ge=1)
    base_delay: float = Field(default=0.5, ge=0.0)
    max_delay: float = Field(default=10.0, ge=0.0)
    jitter: float = Field(default=0.1, ge=0.0, le=1.0)

    def delay_for_attempt(self, attempt: int, *, rng: Callable[[], float] = random.random) -> float:
        """Compute wait time (seconds) before retrying after 1-indexed ``attempt``."""
        exp_delay = min(self.max_delay, self.base_delay * (2 ** (attempt - 1)))
        if self.jitter == 0.0 or exp_delay == 0.0:
            return exp_delay
        factor = 1.0 + ((rng() * 2.0) - 1.0) * self.jitter
        return max(0.0, exp_delay * factor)


async def retry_async[T](
    operation: Callable[[], Awaitable[T]],
    policy: RetryPolicy,
    *,
    retryable: tuple[type[Exception], ...] = (RetryableAdapterError,),
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    rng: Callable[[], float] = random.random,
) -> tuple[T, int]:
    """Execute ``operation`` with retries on ``retryable`` exceptions.

    Returns a ``(result, attempts)`` tuple. When attempts are exhausted, the
    last exception is re-raised with an ``attempts`` attribute attached so
    callers can record how many tries were performed.
    """
    for attempt in range(1, policy.max_attempts + 1):
        try:
            result = await operation()
            return result, attempt
        except retryable as exc:
            if attempt >= policy.max_attempts:
                setattr(exc, "_evalkit_attempts", attempt)  # noqa: B010
                raise
            delay = policy.delay_for_attempt(attempt, rng=rng)
            await sleep(delay)

    raise AssertionError("unreachable: retry loop must return or raise")
