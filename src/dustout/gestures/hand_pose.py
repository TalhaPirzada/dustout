"""Hand landmarks from Apple Vision (``gf_vision_detect_hands_rgb`` in ``libgf_vision``)."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import numpy as np

from dustout.segmentation.mac_vision import find_vision_library

NUM_LANDMARKS = 21
"""Wrist, then thumb, index, middle, ring, little finger, each from base joint to tip."""

_ERR_BUF_LEN = 512


class HandPoseError(RuntimeError):
    """Raised when hand detection is unavailable or a detection call fails."""


class MacHandPoseDetector:
    """Finds hands in an RGB frame. macOS only; needs the native Vision library."""

    def __init__(self, lib_path: str | Path | None = None, *, max_hands: int = 2) -> None:
        self._max_hands = int(max_hands)
        self._fn = None
        self.last_error: str | None = None
        if sys.platform != "darwin":
            self.last_error = "Hand gestures need macOS (Apple Vision)."
            return
        path = find_vision_library(lib_path)
        if path is None:
            self.last_error = (
                "Hand gestures need the Vision library: run native/platform/vision/build_vision.sh"
            )
            return
        try:
            fn = ctypes.CDLL(str(path)).gf_vision_detect_hands_rgb
        except AttributeError:
            self.last_error = (
                "The Vision library is too old for hand gestures: "
                "re-run native/platform/vision/build_vision.sh"
            )
            return
        except OSError as exc:
            self.last_error = f"Could not load the Vision library: {exc}"
            return
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_int32,
        ]
        fn.restype = ctypes.c_int32
        self._fn = fn

    def is_available(self) -> bool:
        """Whether detection can be tried. Cheap: the model itself loads on first use."""
        return self._fn is not None

    def detect(self, frame_rgb: np.ndarray) -> np.ndarray:
        """Return ``(hands, 21, 3)`` landmarks: x and y in 0..1 from the top left, confidence."""
        if self._fn is None:
            raise HandPoseError(self.last_error or "Hand detection is unavailable")
        rgb = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"frame_rgb must have shape (H, W, 3), got {rgb.shape}")
        h, w = rgb.shape[:2]
        out = np.zeros((self._max_hands, NUM_LANDMARKS, 3), dtype=np.float32)
        count = ctypes.c_int32(0)
        native_err = ctypes.c_int32(0)
        err_buf = ctypes.create_string_buffer(_ERR_BUF_LEN)
        rc = int(
            self._fn(
                rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                w,
                h,
                self._max_hands,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(count),
                ctypes.byref(native_err),
                err_buf,
                _ERR_BUF_LEN,
            )
        )
        if rc != 0:
            msg = err_buf.value.decode("utf-8", errors="replace").strip()
            raise HandPoseError(msg or f"Hand detection failed ({rc}, native {native_err.value})")
        return out[: count.value]


__all__ = ["NUM_LANDMARKS", "HandPoseError", "MacHandPoseDetector"]
