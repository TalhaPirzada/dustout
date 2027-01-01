"""Abstract virtual camera sink interface, validation, and continuity stats."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import threading
import time
from types import TracebackType
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class VirtualCamStats:
    """Runtime statistics and continuity metrics for a virtual camera sink."""

    is_open: bool
    frames_sent: int
    reopen_count: int
    disconnect_count: int
    last_pts_ns: int | None = None
    measured_fps: float = 0.0
    dropped_frames: int = 0
    width: int = 0
    height: int = 0
    fps: int = 0
    backend: str = "unknown"
    last_error: str | None = None


@dataclass(frozen=True, slots=True)
class VirtualCamDeviceStatus:
    """Diagnostic availability and readiness status for a virtual camera backend."""

    backend: str
    available: bool
    ready: bool
    device_name: str | None = None
    limitation_reason: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


def validate_stream_params(width: int, height: int, fps: int) -> tuple[int, int, int]:
    """Validate virtual camera stream width, height, and fps."""
    for name, val in (("width", width), ("height", height), ("fps", fps)):
        if isinstance(val, bool) or not isinstance(val, int):
            raise TypeError(f"{name} must be int, got {type(val).__name__}")
        if val <= 0:
            raise ValueError(f"{name} must be > 0, got {val}")
    return width, height, fps


def validate_rgb_frame(
    frame_rgb: np.ndarray,
    pts_ns: int,
    expected_width: int,
    expected_height: int,
) -> np.ndarray:
    """Validate RGB24 frame shape, dtype, and presentation timestamp."""
    if not isinstance(frame_rgb, np.ndarray):
        raise TypeError(f"frame_rgb must be numpy.ndarray, got {type(frame_rgb).__name__}")
    if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
        raise ValueError(f"frame_rgb must have shape (H, W, 3), got {frame_rgb.shape}")
    if frame_rgb.dtype != np.uint8:
        raise ValueError(f"frame_rgb must have dtype uint8, got {frame_rgb.dtype}")
    if frame_rgb.shape[0] != expected_height or frame_rgb.shape[1] != expected_width:
        raise ValueError(
            f"frame_rgb shape {frame_rgb.shape} does not match stream "
            f"({expected_height}, {expected_width}, 3)"
        )
    if isinstance(pts_ns, bool) or not isinstance(pts_ns, int):
        raise TypeError(f"pts_ns must be int, got {type(pts_ns).__name__}")
    if pts_ns < 0:
        raise ValueError(f"pts_ns must be >= 0, got {pts_ns}")
    return np.ascontiguousarray(frame_rgb)


class VirtualCameraSink(ABC):
    """Abstract base class for continuous virtual camera output sinks."""

    def __init__(self, backend: str = "unknown") -> None:
        self._lock = threading.RLock()
        self._backend = backend
        self._is_open = False
        self._has_opened_once = False
        self._frames_sent = 0
        self._reopen_count = 0
        self._disconnect_count = 0
        self._dropped_frames = 0
        self._width = 0
        self._height = 0
        self._fps = 0
        self._last_pts_ns: int | None = None
        self._last_error: str | None = None
        self._first_send_wall_ns: int | None = None
        self._last_send_wall_ns: int | None = None

    @property
    def problem(self) -> str | None:
        """Why other apps can't see the picture, in words for the person using Dustout."""
        return None

    @abstractmethod
    def open(self, width: int, height: int, fps: int) -> bool:
        """Open the virtual camera stream with the given geometry and frame rate."""

    @abstractmethod
    def send(self, frame_rgb: np.ndarray, pts_ns: int) -> bool:
        """Send an RGB24 frame to the virtual camera stream."""

    @abstractmethod
    def close(self) -> None:
        """Close the virtual camera stream idempotently."""

    def stats(self) -> VirtualCamStats:
        """Return thread-safe snapshot of current stream and continuity statistics."""
        with self._lock:
            measured_fps = 0.0
            if (
                self._frames_sent >= 2
                and self._first_send_wall_ns is not None
                and self._last_send_wall_ns is not None
            ):
                elapsed_ns = self._last_send_wall_ns - self._first_send_wall_ns
                if elapsed_ns > 0:
                    measured_fps = float(self._frames_sent - 1) / (elapsed_ns / 1_000_000_000.0)
            return VirtualCamStats(
                is_open=self._is_open,
                frames_sent=self._frames_sent,
                reopen_count=self._reopen_count,
                disconnect_count=self._disconnect_count,
                last_pts_ns=self._last_pts_ns,
                measured_fps=measured_fps,
                dropped_frames=self._dropped_frames,
                width=self._width,
                height=self._height,
                fps=self._fps,
                backend=self._backend,
                last_error=self._last_error,
            )

    def probe_status(self) -> VirtualCamDeviceStatus:
        """Return diagnostic availability status for this virtual camera sink."""
        return VirtualCamDeviceStatus(
            backend=self._backend,
            available=False,
            ready=False,
            limitation_reason="probe_status not implemented for this sink",
        )

    def _begin_open_locked(self, width: int, height: int, fps: int) -> tuple[bool, bool]:
        """Handle idempotent open and reopen-count bookkeeping under self._lock.

        Returns ``(already_open_matching, should_increment_reopen_on_success)``.
        """
        validate_stream_params(width, height, fps)
        if self._is_open and (self._width, self._height, self._fps) == (width, height, fps):
            return True, False
        should_increment_reopen = self._has_opened_once
        return False, should_increment_reopen

    def _mark_opened_locked(
        self,
        width: int,
        height: int,
        fps: int,
        increment_reopen: bool,
    ) -> None:
        if increment_reopen:
            self._reopen_count += 1
        self._has_opened_once = True
        self._is_open = True
        self._width = width
        self._height = height
        self._fps = fps
        self._last_error = None

    def _record_send_success_locked(self, pts_ns: int) -> None:
        now_wall_ns = time.monotonic_ns()
        if self._first_send_wall_ns is None:
            self._first_send_wall_ns = now_wall_ns
        self._last_send_wall_ns = now_wall_ns
        self._frames_sent += 1
        self._last_pts_ns = pts_ns

    def _record_disconnect_locked(self, reason: str) -> None:
        self._is_open = False
        self._disconnect_count += 1
        self._last_error = reason

    def __enter__(self) -> VirtualCameraSink:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()


__all__ = [
    "VirtualCamDeviceStatus",
    "VirtualCamStats",
    "VirtualCameraSink",
    "validate_rgb_frame",
    "validate_stream_params",
]
