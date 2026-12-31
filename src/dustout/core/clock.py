"""Monotonic and deterministic clock abstractions for Dustout."""

from __future__ import annotations

import math
import threading
import time
from typing import Protocol, runtime_checkable


@runtime_checkable
class Clock(Protocol):
    """Protocol for monotonic clocks used across pipeline and tests."""

    def now_ns(self) -> int:
        """Return current monotonic timestamp in nanoseconds."""
        ...

    def now_s(self) -> float:
        """Return current monotonic timestamp in seconds."""
        ...


class SystemClock:
    """Wall-clock monotonic timer backed by ``time.monotonic_ns``."""

    def now_ns(self) -> int:
        return time.monotonic_ns()

    def now_s(self) -> float:
        return self.now_ns() / 1_000_000_000.0


class FixedClock:
    """Thread-safe deterministic clock for unit, integration, and E2E tests."""

    def __init__(self, initial_ns: int = 0) -> None:
        if isinstance(initial_ns, bool) or not isinstance(initial_ns, int):
            raise TypeError(f"initial_ns must be int, got {type(initial_ns).__name__}")
        if initial_ns < 0:
            raise ValueError(f"initial_ns must be >= 0, got {initial_ns}")
        self._lock = threading.Lock()
        self._now_ns = initial_ns

    def now_ns(self) -> int:
        with self._lock:
            return self._now_ns

    def now_s(self) -> float:
        return self.now_ns() / 1_000_000_000.0

    def advance_ns(self, delta_ns: int) -> int:
        """Advance clock by ``delta_ns`` (>= 0) and return the new timestamp."""
        if isinstance(delta_ns, bool) or not isinstance(delta_ns, int):
            raise TypeError(f"delta_ns must be int, got {type(delta_ns).__name__}")
        if delta_ns < 0:
            raise ValueError(f"delta_ns must be >= 0 to preserve monotonicity, got {delta_ns}")
        with self._lock:
            self._now_ns += delta_ns
            return self._now_ns

    def advance_s(self, delta_s: float) -> int:
        """Advance clock by ``delta_s`` (>= 0.0, finite) seconds and return timestamp in ns."""
        if isinstance(delta_s, bool) or not isinstance(delta_s, (int, float)):
            raise TypeError(f"delta_s must be float, got {type(delta_s).__name__}")
        val = float(delta_s)
        if not math.isfinite(val):
            raise ValueError(f"delta_s must be finite, got {delta_s!r}")
        if val < 0.0:
            raise ValueError(f"delta_s must be >= 0.0 to preserve monotonicity, got {delta_s!r}")
        delta_ns = round(val * 1_000_000_000)
        return self.advance_ns(delta_ns)

    def set_ns(self, timestamp_ns: int) -> None:
        """Set clock timestamp explicitly (>= 0)."""
        if isinstance(timestamp_ns, bool) or not isinstance(timestamp_ns, int):
            raise TypeError(f"timestamp_ns must be int, got {type(timestamp_ns).__name__}")
        if timestamp_ns < 0:
            raise ValueError(f"timestamp_ns must be >= 0, got {timestamp_ns}")
        with self._lock:
            self._now_ns = timestamp_ns


__all__ = ["Clock", "FixedClock", "SystemClock"]
