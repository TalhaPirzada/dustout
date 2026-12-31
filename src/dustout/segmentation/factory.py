"""Tiered foreground segmenter router with automatic fallback and temporal stabilization."""

from __future__ import annotations

import numpy as np

from dustout.core.types import MaskResult, QualityTier
from dustout.segmentation.background_ref import BackgroundRefSegmenter
from dustout.segmentation.base import (
    ForegroundSegmenter,
    SegmenterBackend,
    SegmenterUnavailableError,
    validate_clean_plate_rgb,
    validate_frame_rgb,
    validate_quality_tier,
    validate_timestamp_ns,
)
from dustout.segmentation.conditioning import (
    TemporalMaskStabilizer,
    compute_edge_distance,
    compute_mask_centroid,
)
from dustout.segmentation.mac_vision import MacVisionSegmenter
from dustout.segmentation.onnx_segmenter import MODEL_INPUT, OnnxPersonSegmenter, find_person_model

_AUTO_PRIORITY: tuple[SegmenterBackend, ...] = (
    SegmenterBackend.VISION,
    SegmenterBackend.ONNX,
    SegmenterBackend.BACKGROUND_REF,
)


def _coerce_backend(backend: SegmenterBackend | str) -> SegmenterBackend:
    if isinstance(backend, SegmenterBackend):
        return backend
    if isinstance(backend, str):
        try:
            return SegmenterBackend(backend)
        except ValueError as exc:
            raise ValueError(f"Unknown SegmenterBackend value: {backend!r}") from exc
    raise TypeError(f"preferred_backend must be SegmenterBackend or str, got {type(backend).__name__}")


class SegmenterRouter:
    """Routes segmentation across ``VISION -> ONNX -> BACKGROUND_REF`` with fallback."""

    def __init__(
        self,
        preferred_backend: SegmenterBackend | str = SegmenterBackend.AUTO,
        *,
        allow_fallback: bool = True,
        stabilize: bool = True,
        temporal_alpha: float = 0.65,
        vision_segmenter: ForegroundSegmenter | None = None,
        onnx_segmenter: ForegroundSegmenter | None = None,
        background_segmenter: ForegroundSegmenter | None = None,
    ) -> None:
        self._preferred = _coerce_backend(preferred_backend)
        self._allow_fallback = bool(allow_fallback)
        self._backends: dict[SegmenterBackend, ForegroundSegmenter] = {
            SegmenterBackend.VISION: (
                vision_segmenter if vision_segmenter is not None else MacVisionSegmenter()
            ),
            SegmenterBackend.ONNX: (
                onnx_segmenter if onnx_segmenter is not None else OnnxPersonSegmenter(find_person_model(), input_size=MODEL_INPUT)
            ),
            SegmenterBackend.BACKGROUND_REF: (
                background_segmenter
                if background_segmenter is not None
                else BackgroundRefSegmenter()
            ),
        }
        self._stabilizer: TemporalMaskStabilizer | None = (
            TemporalMaskStabilizer(temporal_alpha=temporal_alpha) if stabilize else None
        )
        self._last_fallback_reason: str | None = None
        self._active_backend: str = self._resolve_initial_backend()

    def _candidate_chain(self) -> list[SegmenterBackend]:
        if self._preferred is SegmenterBackend.AUTO:
            return list(_AUTO_PRIORITY)
        if not self._allow_fallback:
            return [self._preferred]
        idx = _AUTO_PRIORITY.index(self._preferred)
        return list(_AUTO_PRIORITY[idx:])

    def _resolve_initial_backend(self) -> str:
        for b in self._candidate_chain():
            seg = self._backends[b]
            if seg.is_available():
                return seg.backend_name
        return self._backends[self._candidate_chain()[-1]].backend_name

    @property
    def backend_name(self) -> str:
        return self._active_backend

    @property
    def active_backend(self) -> str:
        return self._active_backend

    @property
    def preferred_backend(self) -> SegmenterBackend:
        return self._preferred

    @property
    def last_fallback_reason(self) -> str | None:
        return self._last_fallback_reason

    @property
    def temporal_alpha(self) -> float | None:
        return self._stabilizer.temporal_alpha if self._stabilizer is not None else None

    @temporal_alpha.setter
    def temporal_alpha(self, value: float) -> None:
        if self._stabilizer is None:
            self._stabilizer = TemporalMaskStabilizer(temporal_alpha=value)
        else:
            self._stabilizer.temporal_alpha = value

    def is_available(self) -> bool:
        return any(self._backends[b].is_available() for b in self._candidate_chain())

    def reset(self) -> None:
        """Reset temporal mask stabilization history."""
        if self._stabilizer is not None:
            self._stabilizer.reset()

    def segment(
        self,
        frame_rgb: np.ndarray,
        clean_plate_rgb: np.ndarray | None,
        quality_tier: QualityTier = QualityTier.HIGH,
        timestamp_ns: int = 0,
    ) -> MaskResult:
        """Execute segmentation with automatic fallback and optional temporal smoothing."""
        frame = validate_frame_rgb(frame_rgb)
        clean = validate_clean_plate_rgb(clean_plate_rgb, frame.shape)
        tier = validate_quality_tier(quality_tier)
        ts = validate_timestamp_ns(timestamp_ns)

        chain = self._candidate_chain()
        errors: list[str] = []
        last_native_code: int | None = None
        raw_result: MaskResult | None = None
        raw_soft_and_backend: tuple[np.ndarray, str] | None = None

        for idx, backend_key in enumerate(chain):
            seg = self._backends[backend_key]
            if not seg.is_available():
                reason = getattr(seg, "last_error", None) or f"{backend_key.value} unavailable"
                code = getattr(seg, "last_native_code", None)
                if code is not None:
                    last_native_code = code
                errors.append(f"{backend_key.value}: {reason}")
                if not self._allow_fallback and self._preferred is not SegmenterBackend.AUTO:
                    raise SegmenterUnavailableError(
                        f"Requested backend {backend_key.value!r} unavailable: {reason}",
                        native_code=last_native_code,
                    )
                continue

            try:
                if self._stabilizer is not None and hasattr(seg, "_segment_soft"):
                    raw_soft_and_backend = seg._segment_soft(frame, clean, tier)  # type: ignore[attr-defined]
                    active_name = raw_soft_and_backend[1]
                else:
                    raw_result = seg.segment(frame, clean, quality_tier=tier, timestamp_ns=ts)
                    active_name = raw_result.backend
            except (SegmenterUnavailableError, RuntimeError) as exc:
                errors.append(f"{backend_key.value}: {exc}")
                exc_code = getattr(exc, "native_code", None)
                if exc_code is not None:
                    last_native_code = exc_code
                if not self._allow_fallback:
                    raise SegmenterUnavailableError(
                        f"Requested backend {backend_key.value!r} failed: {exc}",
                        native_code=exc_code if exc_code is not None else last_native_code,
                    ) from exc
                continue

            self._active_backend = active_name
            if idx > 0 and errors:
                self._last_fallback_reason = "; ".join(errors)
            elif idx == 0:
                self._last_fallback_reason = None
            break

        if raw_result is None and raw_soft_and_backend is None:
            detail = "; ".join(errors) if errors else "no available backends"
            raise SegmenterUnavailableError(
                f"All segmentation backends failed: {detail}",
                native_code=last_native_code,
            )

        if self._stabilizer is None:
            assert raw_result is not None
            return raw_result

        if raw_soft_and_backend is not None:
            in_soft, backend_label = raw_soft_and_backend
        else:
            assert raw_result is not None
            in_soft, backend_label = raw_result.soft_mask, raw_result.backend

        soft_mask, binary_mask = self._stabilizer.update(in_soft)
        edge_distance = compute_edge_distance(binary_mask, quality_tier=tier)
        centroid_xy = compute_mask_centroid(binary_mask)

        return MaskResult(
            soft_mask=soft_mask,
            binary_mask=binary_mask,
            edge_distance=edge_distance,
            centroid_xy=centroid_xy,
            backend=backend_label,
            timestamp_ns=ts,
        )


__all__ = ["SegmenterRouter"]
