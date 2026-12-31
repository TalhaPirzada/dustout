"""Base protocol, backend enum, exceptions, and validation helpers for M3 segmentation."""

from __future__ import annotations

from enum import StrEnum
import os
from typing import Any

import numpy as np

from dustout.core.types import MaskResult, QualityTier


class SegmenterBackend(StrEnum):
    """Supported foreground segmentation backends and router modes."""

    AUTO = "auto"
    VISION = "vision"
    ONNX = "onnx"
    BACKGROUND_REF = "background_ref"


class SegmenterUnavailableError(RuntimeError):
    """Raised when a requested segmentation backend is unavailable or fails at runtime."""

    def __init__(self, message: str, *, native_code: int | None = None) -> None:
        super().__init__(message)
        self.native_code = native_code


class _ForegroundSegmenterMeta(type):
    """Structural ``isinstance`` check, like a runtime-checkable Protocol."""

    def __instancecheck__(cls, instance: Any) -> bool:
        if type.__instancecheck__(cls, instance):
            return True
        return (
            hasattr(instance, "backend_name")
            and callable(getattr(instance, "is_available", None))
            and callable(getattr(instance, "segment", None))
        )


class ForegroundSegmenter(metaclass=_ForegroundSegmenterMeta):
    """Interface implemented by all foreground person segmentation backends and routers.

    ``isinstance`` is structural (any object with ``backend_name``, ``is_available`` and
    ``segment`` qualifies). Calling ``ForegroundSegmenter(...)`` is a factory: it returns
    the clean-plate differencing ``BackgroundRefSegmenter`` by default (deterministic and
    always available once a clean plate exists), or a ``SegmenterRouter`` for any other
    ``preferred_backend``. ``DUSTOUT_SEGMENTER`` overrides the default backend.
    """

    def __new__(cls, preferred_backend: SegmenterBackend | str | None = None, **kwargs: Any) -> Any:
        if cls is not ForegroundSegmenter:
            return super().__new__(cls)
        choice = preferred_backend or os.environ.get("DUSTOUT_SEGMENTER") or SegmenterBackend.BACKGROUND_REF
        backend = SegmenterBackend(str(choice).strip().lower())
        if backend == SegmenterBackend.BACKGROUND_REF:
            from dustout.segmentation.background_ref import BackgroundRefSegmenter

            return BackgroundRefSegmenter(**kwargs)
        from dustout.segmentation.factory import SegmenterRouter

        return SegmenterRouter(backend, **kwargs)

    @property
    def backend_name(self) -> str:
        """Identifier of this segmenter backend (or active routed backend)."""
        raise NotImplementedError

    def is_available(self) -> bool:
        """Return True if this segmenter can currently execute inference."""
        raise NotImplementedError

    def segment(
        self,
        frame_rgb: np.ndarray,
        clean_plate_rgb: np.ndarray | None,
        quality_tier: QualityTier = QualityTier.HIGH,
        timestamp_ns: int = 0,
    ) -> MaskResult:
        """Segment foreground subject from ``frame_rgb`` and return a validated ``MaskResult``."""
        raise NotImplementedError


def validate_frame_rgb(frame_rgb: np.ndarray, *, name: str = "frame_rgb") -> np.ndarray:
    """Validate an RGB24 uint8 frame of shape ``(H, W, 3)`` with positive dimensions."""
    if not isinstance(frame_rgb, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(frame_rgb).__name__}")
    if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
        raise ValueError(f"{name} must have shape (H, W, 3), got {frame_rgb.shape}")
    if frame_rgb.shape[0] <= 0 or frame_rgb.shape[1] <= 0:
        raise ValueError(f"{name} dimensions must be positive, got {frame_rgb.shape}")
    if frame_rgb.dtype != np.uint8:
        raise ValueError(f"{name} must have dtype uint8, got {frame_rgb.dtype}")
    return frame_rgb


def validate_clean_plate_rgb(
    clean_plate_rgb: np.ndarray | None,
    frame_shape: tuple[int, int, int],
) -> np.ndarray | None:
    """Validate optional clean-plate RGB24 reference matching ``frame_shape``."""
    if clean_plate_rgb is None:
        return None
    validated = validate_frame_rgb(clean_plate_rgb, name="clean_plate_rgb")
    if validated.shape != frame_shape:
        raise ValueError(
            f"clean_plate_rgb shape {validated.shape} does not match frame_rgb shape {frame_shape}"
        )
    return validated


def validate_quality_tier(quality_tier: QualityTier | str) -> QualityTier:
    """Validate and coerce ``quality_tier`` to ``QualityTier``."""
    if isinstance(quality_tier, QualityTier):
        return quality_tier
    if isinstance(quality_tier, str):
        try:
            return QualityTier(quality_tier)
        except ValueError as exc:
            raise ValueError(f"Unknown QualityTier value: {quality_tier!r}") from exc
    raise TypeError(
        f"quality_tier must be QualityTier or str, got {type(quality_tier).__name__}"
    )


def validate_timestamp_ns(timestamp_ns: int) -> int:
    """Validate a non-negative integer timestamp in nanoseconds."""
    if isinstance(timestamp_ns, bool) or not isinstance(timestamp_ns, int):
        raise TypeError(f"timestamp_ns must be int, got {type(timestamp_ns).__name__}")
    if timestamp_ns < 0:
        raise ValueError(f"timestamp_ns must be >= 0, got {timestamp_ns}")
    return timestamp_ns


__all__ = [
    "ForegroundSegmenter",
    "SegmenterBackend",
    "SegmenterUnavailableError",
    "validate_clean_plate_rgb",
    "validate_frame_rgb",
    "validate_quality_tier",
    "validate_timestamp_ns",
]
