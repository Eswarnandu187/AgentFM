"""Share one NIM request budget across run threads and their event loops."""
import random
import threading
import time

from ..contracts.model import RateLimited


class NimBudget:
    def __init__(self):
        self._lock = threading.Lock()
        self._active = 0
        self._ready = 0.0
        self._cooldown = 0.0
        self._strikes = 0

    def reserve(self, rpm, concurrency):
        """Return a delay without consuming capacity, or zero for an acquired slot."""
        with self._lock:
            now = time.monotonic()
            if now < self._cooldown:
                raise RateLimited(self._cooldown - now)
            if now < self._ready:
                return self._ready - now
            if self._active >= concurrency:
                return 0.1
            self._active += 1
            self._ready = now + 60 / rpm
            return 0

    def limited(self, retry_after):
        with self._lock:
            self._strikes = min(5, self._strikes + 1)
            wait = max(retry_after or 0, 2 ** self._strikes + random.random())
            self._cooldown = max(self._cooldown, time.monotonic() + wait)
            return wait

    def release(self, success):
        with self._lock:
            self._active -= 1
            if success and time.monotonic() >= self._cooldown:
                self._strikes = 0


# Keep the account-level budget shared, including when both names hold the same key.
SHARED_NIM = NimBudget()
