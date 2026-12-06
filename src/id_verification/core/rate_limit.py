"""Sliding-window rate limiter with Redis and in-memory fallback."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from redis import Redis

from id_verification.core.exceptions import RateLimitExceededError


class RateLimiter:
    """Per-client sliding-window rate limiter."""

    def __init__(
        self,
        max_requests: int,
        window_seconds: int,
        redis_client: Redis | None = None,
    ) -> None:
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._redis = redis_client
        self._lock = threading.Lock()
        self._events: dict[str, deque[float]] = defaultdict(deque)

    def check(self, client_key: str) -> None:
        if self._max_requests <= 0:
            return
        if self._redis is not None:
            self._check_redis(client_key)
        else:
            self._check_memory(client_key)

    def _check_memory(self, client_key: str) -> None:
        now = time.monotonic()
        cutoff = now - self._window_seconds
        with self._lock:
            bucket = self._events[client_key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self._max_requests:
                retry_after = max(1, int(self._window_seconds - (now - bucket[0])) + 1)
                raise RateLimitExceededError(retry_after)
            bucket.append(now)

    def _check_redis(self, client_key: str) -> None:
        assert self._redis is not None
        now = time.time()
        key = f"rl:{client_key}"
        cutoff = now - self._window_seconds
        pipe = self._redis.pipeline()
        pipe.zremrangebyscore(key, 0, cutoff)
        pipe.zcard(key)
        pipe.zadd(key, {f"{now:.6f}": now})
        pipe.expire(key, self._window_seconds + 5)
        _, current_count, _, _ = pipe.execute()
        if int(current_count) >= self._max_requests:
            raise RateLimitExceededError(self._window_seconds)

