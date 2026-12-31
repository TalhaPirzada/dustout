"""macOS Vision VNGeneratePersonSegmentationRequest adapter with graceful fallback."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from dustout.core.paths import bundled_library
from dustout.core.types import MaskResult, QualityTier
from dustout.segmentation.base import (
    SegmenterBackend,
    SegmenterUnavailableError,
    validate_clean_plate_rgb,
    validate_frame_rgb,
    validate_quality_tier,
    validate_timestamp_ns,
)
from dustout.segmentation.conditioning import (
    compute_edge_distance,
    compute_mask_centroid,
)

_ERR_BUF_LEN = 512
_VISION_QUALITY_FAST = 0
_VISION_QUALITY_BALANCED = 1
_VISION_QUALITY_ACCURATE = 2


def _default_vision_lib_candidates() -> list[Path]:
    repo_root = Path(__file__).resolve().parents[3]
    candidates: list[Path] = []
    env_path = os.environ.get("DUSTOUT_VISION_LIB")
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend(bundled_library("libgf_vision.dylib"))
    candidates.extend(
        [
            repo_root / "build" / "native" / "libgf_vision.dylib",
            repo_root / "build" / "vision" / "libgf_vision.dylib",
        ]
    )
    return candidates


def find_vision_library(lib_path: str | Path | None = None) -> Path | None:
    """Locate ``libgf_vision.dylib`` without raising if absent."""
    if lib_path is not None:
        p = Path(lib_path)
        return p if p.is_file() else None
    for candidate in _default_vision_lib_candidates():
        if candidate.is_file():
            return candidate
    return None


def _tier_to_vision_quality(tier: QualityTier) -> int:
    if tier is QualityTier.HIGH:
        return _VISION_QUALITY_ACCURATE
    if tier is QualityTier.MEDIUM:
        return _VISION_QUALITY_BALANCED
    return _VISION_QUALITY_FAST


class _CtypesVisionBridge:
    """Thin ctypes wrapper around ``libgf_vision.dylib``."""

    def __init__(self, lib_path: Path) -> None:
        self._lib_path = lib_path
        self._lib = ctypes.CDLL(str(lib_path))

        self._lib.gf_vision_probe.argtypes = [
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_int32,
        ]
        self._lib.gf_vision_probe.restype = ctypes.c_int32

        self._lib.gf_vision_segment_rgb.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_int32,
        ]
        self._lib.gf_vision_segment_rgb.restype = ctypes.c_int32

    def probe(self) -> tuple[bool, int | None, str]:
        native_err = ctypes.c_int32(0)
        err_buf = ctypes.create_string_buffer(_ERR_BUF_LEN)
        rc = int(self._lib.gf_vision_probe(ctypes.byref(native_err), err_buf, _ERR_BUF_LEN))
        if rc == 0:
            return True, None, ""
        code = int(native_err.value) if native_err.value != 0 else rc
        msg = err_buf.value.decode("utf-8", errors="replace").strip()
        if not msg:
            msg = f"gf_vision_probe failed with status {rc} (native_code={code})"
        return False, code, msg

    def segment_rgb(self, frame_rgb: np.ndarray, quality_level: int) -> np.ndarray:
        h, w = frame_rgb.shape[:2]
        rgb_c = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
        out_mask = np.empty((h, w), dtype=np.float32)
        native_err = ctypes.c_int32(0)
        err_buf = ctypes.create_string_buffer(_ERR_BUF_LEN)

        rc = int(
            self._lib.gf_vision_segment_rgb(
                rgb_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_int32(w),
                ctypes.c_int32(h),
                ctypes.c_int32(quality_level),
                out_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(native_err),
                err_buf,
                ctypes.c_int32(_ERR_BUF_LEN),
            )
        )
        if rc != 0:
            code = int(native_err.value) if native_err.value != 0 else rc
            msg = err_buf.value.decode("utf-8", errors="replace").strip()
            if not msg:
                msg = f"gf_vision_segment_rgb failed with status {rc} (native_code={code})"
            raise SegmenterUnavailableError(msg, native_code=code)
        return out_mask


class MacVisionSegmenter:
    """macOS Apple Vision foreground person segmenter with cached availability probe."""

    def __init__(
        self,
        lib_path: str | Path | None = None,
        *,
        bridge: Any | None = None,
        platform: str | None = None,
    ) -> None:
        self._explicit_lib_path = Path(lib_path) if lib_path is not None else None
        self._bridge: Any | None = bridge
        self._platform = platform if platform is not None else sys.platform
        self._available_cached: bool | None = None
        self._last_error: str | None = None
        self._last_native_code: int | None = None

    @property
    def backend_name(self) -> str:
        return SegmenterBackend.VISION.value

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def last_native_code(self) -> int | None:
        return self._last_native_code

    def is_available(self) -> bool:
        """Lazily probe Vision availability once and cache result."""
        if self._available_cached is not None:
            return self._available_cached

        if self._bridge is None:
            if self._platform != "darwin":
                self._last_error = f"MacVisionSegmenter requires darwin, got {self._platform!r}"
                self._last_native_code = None
                self._available_cached = False
                return False

            resolved = find_vision_library(self._explicit_lib_path)
            if resolved is None:
                self._last_error = "libgf_vision.dylib not found"
                self._last_native_code = None
                self._available_cached = False
                return False

            try:
                self._bridge = _CtypesVisionBridge(resolved)
            except (OSError, AttributeError) as exc:
                self._last_error = f"Failed to load Vision bridge {resolved}: {exc}"
                self._last_native_code = None
                self._available_cached = False
                return False

        try:
            ok, code, msg = self._bridge.probe()
        except Exception as exc:
            self._last_error = str(exc)
            self._last_native_code = getattr(exc, "native_code", None)
            self._available_cached = False
            return False

        if ok:
            self._last_error = None
            self._last_native_code = None
            self._available_cached = True
            return True

        self._last_error = msg or "Vision probe returned unavailable"
        self._last_native_code = code
        self._available_cached = False
        return False

    def segment(
        self,
        frame_rgb: np.ndarray,
        clean_plate_rgb: np.ndarray | None,
        quality_tier: QualityTier = QualityTier.HIGH,
        timestamp_ns: int = 0,
    ) -> MaskResult:
        """Run macOS Vision person segmentation on ``frame_rgb``."""
        frame = validate_frame_rgb(frame_rgb)
        validate_clean_plate_rgb(clean_plate_rgb, frame.shape)
        tier = validate_quality_tier(quality_tier)
        ts = validate_timestamp_ns(timestamp_ns)

        if not self.is_available() or self._bridge is None:
            raise SegmenterUnavailableError(
                self._last_error or "MacVisionSegmenter is unavailable",
                native_code=self._last_native_code,
            )

        quality_level = _tier_to_vision_quality(tier)
        try:
            raw_mask = self._bridge.segment_rgb(frame, quality_level)
        except SegmenterUnavailableError as exc:
            self._available_cached = False
            self._last_error = str(exc)
            self._last_native_code = exc.native_code
            raise
        except Exception as exc:
            self._available_cached = False
            self._last_error = str(exc)
            self._last_native_code = getattr(exc, "native_code", None)
            raise SegmenterUnavailableError(
                f"MacVisionSegmenter runtime failure: {exc}",
                native_code=self._last_native_code,
            ) from exc

        h, w = frame.shape[:2]
        soft_mask = np.asarray(raw_mask, dtype=np.float32)
        if soft_mask.shape != (h, w):
            raise SegmenterUnavailableError(
                f"Vision bridge returned shape {soft_mask.shape}, expected {(h, w)}"
            )
        soft_mask = np.nan_to_num(soft_mask, nan=0.0, posinf=1.0, neginf=0.0)
        soft_mask = np.ascontiguousarray(np.clip(soft_mask, 0.0, 1.0), dtype=np.float32)
        binary_mask = np.ascontiguousarray((soft_mask >= 0.5).astype(np.uint8))
        edge_distance = compute_edge_distance(binary_mask, quality_tier=tier)
        centroid_xy = compute_mask_centroid(binary_mask)

        return MaskResult(
            soft_mask=soft_mask,
            binary_mask=binary_mask,
            edge_distance=edge_distance,
            centroid_xy=centroid_xy,
            backend=self.backend_name,
            timestamp_ns=ts,
        )


__all__ = ["MacVisionSegmenter", "find_vision_library"]
