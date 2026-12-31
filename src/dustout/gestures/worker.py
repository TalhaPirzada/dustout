"""Background thread that watches the camera for hand gestures.

It reads frames from the camera tap, like the live-background worker, so it keeps working
while you are hidden. Frames are only searched for hands: none are stored, and none reach
the virtual camera from here.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any

import cv2

from dustout.core.types import Frame
from dustout.gestures.recognizer import Gesture, GestureRecognizer, GestureUpdate
from dustout.pipeline.live_background import WORK_WIDTH, TapFrameSource

log = logging.getLogger("dustout.gestures")

SCAN_INTERVAL_S = 0.1
"""Look for hands about ten times a second; each look takes roughly 10 ms."""
_ERROR_BACKOFF_S = 1.0


class GestureWorker:
    """Runs hand detection on the newest camera frame and reports completed gestures."""

    def __init__(
        self,
        tap: TapFrameSource,
        detector: Any,
        on_gesture: Callable[[Gesture], None],
        *,
        enabled: bool = True,
    ) -> None:
        self._tap = tap
        self._detector = detector
        self._on_gesture = on_gesture
        self._enabled = bool(enabled)
        self._recognizer = GestureRecognizer()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_seq: int | None = None
        self.current = GestureUpdate()
        self.last_error: str | None = None

    @property
    def is_listening(self) -> bool:
        return self._enabled and self._thread is not None and self._thread.is_alive()

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="dustout-gestures", daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
        self._thread = None

    def process_frame(self, frame: Frame) -> GestureUpdate:
        """Look for a gesture in one frame (also used by tests)."""
        image = frame.data
        h, w = image.shape[:2]
        if w > WORK_WIDTH:
            h, w = max(1, round(h * WORK_WIDTH / w)), WORK_WIDTH
            image = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        hands = self._detector.detect(image)
        update = self._recognizer.update(hands, w, h, frame.timestamp_ns / 1e9)
        self.current = update
        self.last_error = None
        # Detection can take a while; don't act if gestures were turned off meanwhile.
        if update.fired is not None and self._enabled and not self._stop.is_set():
            self._on_gesture(update.fired)
        return update

    def _run(self) -> None:
        while not self._stop.is_set():
            if not self._enabled:
                self._recognizer.reset()
                self.current = GestureUpdate()
                self._stop.wait(SCAN_INTERVAL_S)
                continue
            frame = self._tap.latest()
            if frame is None or frame.seq == self._last_seq:
                self._stop.wait(0.01)
                continue
            self._last_seq = frame.seq
            try:
                self.process_frame(frame)
            except Exception as exc:  # noqa: BLE001 - gestures are optional, keep trying
                self._recognizer.reset()
                self.current = GestureUpdate()
                self.last_error = f"hand gestures: {exc}"
                log.warning(self.last_error)
                self._stop.wait(_ERROR_BACKOFF_S)
                continue
            self._stop.wait(SCAN_INTERVAL_S)
        self.current = GestureUpdate()


__all__ = ["GestureWorker", "SCAN_INTERVAL_S"]
