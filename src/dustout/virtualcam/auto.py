"""The system's virtual camera, with patience.

The camera belongs to OBS. It can be missing when Dustout starts, or busy because OBS is
sending its own picture. Video has to keep running either way, so this sink stays open, says
what is wrong in words people can act on, and connects by itself once the camera is free.
"""

from __future__ import annotations

from collections.abc import Callable
import logging
import sys
import time

import numpy as np

from dustout.virtualcam.sink import (
    VirtualCamDeviceStatus,
    VirtualCameraSink,
    VirtualCamStats,
    validate_stream_params,
)

log = logging.getLogger("dustout.virtualcam")

RETRY_S = 3.0
"""How often to try again while the camera is missing or busy."""

_UNSEEN = "Meeting apps can't see Dustout yet. "
_SETUP = {
    "win32": "OBS Virtual Camera isn't installed. Install OBS Studio from obsproject.com. "
    "Dustout connects by itself when it's ready.",
    "darwin": "OBS Virtual Camera isn't ready. Install OBS Studio from obsproject.com, open it, click "
    "Start Virtual Camera, approve it when macOS asks, then quit OBS. If this message stays, restart Dustout.",
}
_BUSY = (
    "OBS Virtual Camera is busy, most likely because OBS is using it. In OBS, click Stop Virtual Camera "
    "or quit OBS. Dustout connects by itself when it's free."
)


class AutoVirtualCamSink(VirtualCameraSink):
    """Feeds ``camera`` whenever it can be opened, and drops frames while it can't."""

    def __init__(
        self,
        camera: VirtualCameraSink,
        *,
        platform: str | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(backend="auto")
        self._camera = camera
        self._platform = sys.platform if platform is None else platform
        self._clock = clock
        self._next_try = 0.0
        self._problem: str | None = None

    @property
    def problem(self) -> str | None:
        with self._lock:
            return self._problem

    def open(self, width: int, height: int, fps: int) -> bool:
        """Always succeeds: a camera that isn't ready is tried again while frames come in."""
        with self._lock:
            validate_stream_params(width, height, fps)
            self._width, self._height, self._fps = width, height, fps
            self._is_open = True
            self._connect_locked()
            return True

    def send(self, frame_rgb: np.ndarray, pts_ns: int) -> bool:
        with self._lock:
            if not self._is_open:
                return False
            if not self._camera.stats().is_open:
                if self._clock() < self._next_try or not self._connect_locked():
                    self._dropped_frames += 1
                    return False
            return self._camera.send(frame_rgb, pts_ns)

    def close(self) -> None:
        with self._lock:
            self._is_open = False
            self._problem = None
            self._camera.close()

    def stats(self) -> VirtualCamStats:
        """The real camera's numbers, except that this sink is open while it waits for one."""
        with self._lock:
            inner = self._camera.stats()
            return VirtualCamStats(
                is_open=self._is_open,
                frames_sent=inner.frames_sent,
                reopen_count=inner.reopen_count,
                disconnect_count=inner.disconnect_count,
                last_pts_ns=inner.last_pts_ns,
                measured_fps=inner.measured_fps if inner.is_open else 0.0,
                dropped_frames=inner.dropped_frames + self._dropped_frames,
                width=self._width,
                height=self._height,
                fps=self._fps,
                backend=inner.backend if inner.is_open else "not connected",
                last_error=inner.last_error,
            )

    def probe_status(self) -> VirtualCamDeviceStatus:
        return self._camera.probe_status()

    def _connect_locked(self) -> bool:
        if self._camera.open(self._width, self._height, self._fps):
            self._problem = None
            return True
        self._next_try = self._clock() + RETRY_S
        status = self._camera.probe_status()
        missing = not status.ready or not status.details.get("obs_directshow_registered", True)
        problem = _UNSEEN + (_SETUP.get(self._platform, _BUSY) if missing else _BUSY)
        if problem != self._problem:
            log.warning("%s (%s)", problem, self._camera.stats().last_error)
        self._problem = problem
        return False


__all__ = ["RETRY_S", "AutoVirtualCamSink"]
