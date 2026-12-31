"""Non-blocking latest-frame ring buffer and decoupled capture pump thread."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
from typing import Callable

from dustout.core.types import Frame
from dustout.pipeline.frame_source import FrameSource


@dataclass(frozen=True, slots=True)
class RingBufferStats:
    """Thread-safe telemetry snapshot for ``FrameRingBuffer``."""

    capacity: int
    size: int
    total_pushed: int
    total_popped: int
    total_dropped: int
    last_seq: int | None = None
    last_timestamp_ns: int | None = None


class FrameRingBuffer:
    """Bounded thread-safe ring buffer with non-blocking latest-frame overwrite semantics."""

    def __init__(self, capacity: int = 4) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise TypeError(f"capacity must be int, got {type(capacity).__name__}")
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")

        self._capacity = capacity
        self._cond = threading.Condition(threading.Lock())
        self._buf: deque[Frame] = deque()
        self._total_pushed = 0
        self._total_popped = 0
        self._total_dropped = 0
        self._last_seq: int | None = None
        self._last_timestamp_ns: int | None = None

    @property
    def capacity(self) -> int:
        return self._capacity

    def push(self, frame: Frame) -> bool:
        """Push a frame without blocking, dropping the oldest frame if at capacity."""
        if not isinstance(frame, Frame):
            raise TypeError(f"frame must be Frame, got {type(frame).__name__}")
        with self._cond:
            if len(self._buf) >= self._capacity:
                self._buf.popleft()
                self._total_dropped += 1
            self._buf.append(frame)
            self._total_pushed += 1
            self._last_seq = frame.seq
            self._last_timestamp_ns = frame.timestamp_ns
            self._cond.notify_all()
            return True

    def pop_latest(self, timeout_ms: int = 0) -> Frame | None:
        """Pop and return the newest frame, discarding older buffered frames."""
        if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int):
            raise TypeError(f"timeout_ms must be int, got {type(timeout_ms).__name__}")
        with self._cond:
            if not self._buf and timeout_ms > 0:
                self._cond.wait(timeout=float(timeout_ms) / 1000.0)
            if not self._buf:
                return None
            newest = self._buf.pop()
            stale = len(self._buf)
            if stale > 0:
                self._buf.clear()
                self._total_dropped += stale
            self._total_popped += 1
            return newest

    def get_latest(self, timeout_ms: int = 0) -> Frame | None:
        """Alias for ``pop_latest(timeout_ms)`` consuming up to the newest frame."""
        return self.pop_latest(timeout_ms=timeout_ms)

    def peek_latest(self) -> Frame | None:
        """Non-blocking, non-destructive peek of the newest buffered frame."""
        with self._cond:
            return self._buf[-1] if self._buf else None

    def latest(self) -> Frame | None:
        """Non-blocking peek of the newest buffered frame (``None`` when empty)."""
        return self.peek_latest()

    def clear(self) -> None:
        """Discard all currently buffered frames."""
        with self._cond:
            self._buf.clear()

    def stats(self) -> RingBufferStats:
        """Return a consistent snapshot of buffer counters."""
        with self._cond:
            return RingBufferStats(
                capacity=self._capacity,
                size=len(self._buf),
                total_pushed=self._total_pushed,
                total_popped=self._total_popped,
                total_dropped=self._total_dropped,
                last_seq=self._last_seq,
                last_timestamp_ns=self._last_timestamp_ns,
            )

    def __len__(self) -> int:
        with self._cond:
            return len(self._buf)


class CapturePump:
    """Daemon thread pulling frames from a ``FrameSource`` into a ``FrameRingBuffer``."""

    def __init__(
        self,
        source: FrameSource,
        ring_buffer: FrameRingBuffer,
        read_timeout_ms: int = 50,
        idle_sleep_s: float = 0.002,
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        self._source = source
        self._ring_buffer = ring_buffer
        self._read_timeout_ms = read_timeout_ms
        self._idle_sleep_s = float(idle_sleep_s)
        self._on_error = on_error

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._frames_captured = 0
        self._last_error: str | None = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    @property
    def frames_captured(self) -> int:
        with self._lock:
            return self._frames_captured

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def start(self) -> None:
        """Start the background capture thread idempotently."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name="dustout-capture-pump",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        """Signal the capture thread to exit and wait up to ``timeout_s``."""
        self._stop_event.set()
        with self._lock:
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_s)
        with self._lock:
            if self._thread is thread and (thread is None or not thread.is_alive()):
                self._thread = None

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                frame = self._source.read(timeout_ms=self._read_timeout_ms)
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self._last_error = str(exc)
                if self._on_error is not None:
                    try:
                        self._on_error(exc)
                    except Exception:  # noqa: BLE001
                        pass
                self._stop_event.wait(max(0.005, self._idle_sleep_s))
                continue

            if frame is not None:
                self._ring_buffer.push(frame)
                with self._lock:
                    self._frames_captured += 1
            else:
                self._stop_event.wait(self._idle_sleep_s)


__all__ = ["CapturePump", "FrameRingBuffer", "RingBufferStats"]
