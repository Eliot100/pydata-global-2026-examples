"""In-process TTL cache for Open OnDemand Passenger apps.

Completed Slurm jobs are immutable — cache forever (ttl=None).
Git freshness and similar live views use a 1 hour TTL.
Modules are read from Lmod's spiderT.lua cache and stay until a
manual refresh; they are not re-parsed on every request.

Passenger memory limits make a thread pool of `module spider` children
a non-starter; this cache is a plain dict on the request thread.
"""
from __future__ import annotations

import threading
import time
from typing import Any, Callable, Optional


class TTLCache:
    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._store: dict[str, tuple[Any, Optional[float]]] = {}
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> tuple[Any, bool]:
        now = self._clock()
        with self._lock:
            item = self._store.get(key)
            if item is None:
                self.misses += 1
                return None, False
            value, expires_at = item
            if expires_at is not None and now >= expires_at:
                del self._store[key]
                self.misses += 1
                return None, False
            self.hits += 1
            return value, True

    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> Any:
        expires_at = None if ttl is None else self._clock() + float(ttl)
        with self._lock:
            self._store[key] = (value, expires_at)
        return value

    def get_or_set(self, key: str, factory: Callable[[], Any], ttl: Optional[float] = None) -> tuple[Any, bool]:
        value, hit = self.get(key)
        if hit:
            return value, True
        value = factory()
        self.set(key, value, ttl=ttl)
        return value, False

    def clear(self, key: str | None = None) -> None:
        with self._lock:
            if key is None:
                self._store.clear()
            else:
                self._store.pop(key, None)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"hits": self.hits, "misses": self.misses, "size": len(self._store)}
