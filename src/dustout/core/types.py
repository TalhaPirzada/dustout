"""Core enums and pipeline DTOs for Dustout."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np


class PipelineMode(StrEnum):
    """Operational states of the Dustout video pipeline."""

    LIVE = "live"
    DISINTEGRATING = "disintegrating"
    DISINTEGRATED = "disintegrated"
    INVISIBLE = "invisible"
    PRIVACY_SHUTTER = "privacy_shutter"


class TriggerSource(StrEnum):
    """Sources capable of triggering or interrupting disintegration."""

    SNAP = "snap"
    GESTURE = "gesture"
    HOTKEY = "hotkey"
    UI = "ui"
    API = "api"


class QualityTier(StrEnum):
    """Hardware degradation and fallback quality tiers."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    CPU_FALLBACK = "cpu_fallback"

    def to_c_tier(self) -> int:
        """Convert to the native C ABI ``gf_degradation_tier_t`` integer."""
        return _QUALITY_TIER_TO_C[self]

    @classmethod
    def from_c_tier(cls, value: int) -> QualityTier:
        """Construct a ``QualityTier`` from a native C ABI integer."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"Expected int for C quality tier, got {type(value).__name__}")
        if value not in _C_TO_QUALITY_TIER:
            raise ValueError(f"Unknown C quality tier value: {value}")
        return _C_TO_QUALITY_TIER[value]


_QUALITY_TIER_TO_C: dict[QualityTier, int] = {
    QualityTier.HIGH: 0,
    QualityTier.MEDIUM: 1,
    QualityTier.LOW: 2,
    QualityTier.CPU_FALLBACK: 3,
}
_C_TO_QUALITY_TIER: dict[int, QualityTier] = {v: k for k, v in _QUALITY_TIER_TO_C.items()}


class DisintegrationStyle(StrEnum):
    """Supported Mode 3 disintegration motion/visual styles."""

    SLOW_CINEMATIC_DRIFT = "slow_cinematic_drift"
    WIND_RIGHT = "wind_right"
    WIND_LEFT = "wind_left"
    RISING_UPWARD = "rising_upward"
    OUTWARD_EXPLOSION = "outward_explosion"

    def to_c_style(self) -> int:
        """Convert to the native C ABI ``gf_disintegration_style_t`` integer."""
        return _STYLE_TO_C[self]

    @classmethod
    def from_c_style(cls, value: int) -> DisintegrationStyle:
        """Construct a ``DisintegrationStyle`` from a native C ABI integer."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"Expected int for C disintegration style, got {type(value).__name__}")
        if value not in _C_TO_STYLE:
            raise ValueError(f"Unknown C disintegration style value: {value}")
        return _C_TO_STYLE[value]


_STYLE_TO_C: dict[DisintegrationStyle, int] = {
    DisintegrationStyle.SLOW_CINEMATIC_DRIFT: 0,
    DisintegrationStyle.WIND_RIGHT: 1,
    DisintegrationStyle.WIND_LEFT: 2,
    DisintegrationStyle.RISING_UPWARD: 3,
    DisintegrationStyle.OUTWARD_EXPLOSION: 4,
}
_C_TO_STYLE: dict[int, DisintegrationStyle] = {v: k for k, v in _STYLE_TO_C.items()}


@dataclass(slots=True)
class Frame:
    """An RGB24 video frame flowing through the pipeline."""

    data: np.ndarray
    timestamp_ns: int
    seq: int = 0
    source_id: str = "camera"

    def __post_init__(self) -> None:
        if not isinstance(self.data, np.ndarray):
            raise TypeError(f"Frame.data must be a numpy.ndarray, got {type(self.data).__name__}")
        if self.data.ndim != 3 or self.data.shape[2] != 3:
            raise ValueError(f"Frame.data must have shape (H, W, 3), got {self.data.shape}")
        if self.data.shape[0] <= 0 or self.data.shape[1] <= 0:
            raise ValueError(f"Frame.data dimensions must be positive, got {self.data.shape}")
        if self.data.dtype != np.uint8:
            raise ValueError(f"Frame.data must have dtype uint8, got {self.data.dtype}")
        if isinstance(self.timestamp_ns, bool) or not isinstance(self.timestamp_ns, int):
            raise TypeError(
                f"Frame.timestamp_ns must be int, got {type(self.timestamp_ns).__name__}"
            )
        if self.timestamp_ns < 0:
            raise ValueError(f"Frame.timestamp_ns must be >= 0, got {self.timestamp_ns}")
        if isinstance(self.seq, bool) or not isinstance(self.seq, int) or self.seq < 0:
            raise ValueError(f"Frame.seq must be a non-negative int, got {self.seq!r}")

    @property
    def height(self) -> int:
        return int(self.data.shape[0])

    @property
    def width(self) -> int:
        return int(self.data.shape[1])

    @property
    def shape(self) -> tuple[int, int, int]:
        h, w, c = self.data.shape
        return (int(h), int(w), int(c))


@dataclass(slots=True)
class MaskResult:
    """Foreground segmentation and edge-distance conditioning result."""

    soft_mask: np.ndarray
    binary_mask: np.ndarray
    edge_distance: np.ndarray
    centroid_xy: tuple[float, float]
    backend: str
    timestamp_ns: int = 0

    def __post_init__(self) -> None:
        for name, arr, expected_dtype in (
            ("soft_mask", self.soft_mask, np.float32),
            ("binary_mask", self.binary_mask, np.uint8),
            ("edge_distance", self.edge_distance, np.float32),
        ):
            if not isinstance(arr, np.ndarray):
                raise TypeError(f"MaskResult.{name} must be numpy.ndarray, got {type(arr).__name__}")
            if arr.ndim != 2:
                raise ValueError(f"MaskResult.{name} must be 2D (H, W), got shape {arr.shape}")
            if arr.dtype != expected_dtype:
                raise ValueError(
                    f"MaskResult.{name} must have dtype {expected_dtype.__name__}, got {arr.dtype}"
                )
        if not (self.soft_mask.shape == self.binary_mask.shape == self.edge_distance.shape):
            raise ValueError(
                "MaskResult arrays must share identical (H, W) shapes: "
                f"{self.soft_mask.shape}, {self.binary_mask.shape}, {self.edge_distance.shape}"
            )
        if len(self.centroid_xy) != 2:
            raise ValueError(f"MaskResult.centroid_xy must be (cx, cy), got {self.centroid_xy!r}")
        if isinstance(self.timestamp_ns, bool) or not isinstance(self.timestamp_ns, int):
            raise TypeError(
                f"MaskResult.timestamp_ns must be int, got {type(self.timestamp_ns).__name__}"
            )
        if self.timestamp_ns < 0:
            raise ValueError(f"MaskResult.timestamp_ns must be >= 0, got {self.timestamp_ns}")


@dataclass(slots=True)
class AudioChunk:
    """Mono float32 PCM audio chunk held strictly in memory."""

    samples: np.ndarray
    sample_rate: int
    timestamp_ns: int
    channels: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.samples, np.ndarray):
            raise TypeError(
                f"AudioChunk.samples must be numpy.ndarray, got {type(self.samples).__name__}"
            )
        if self.samples.ndim != 1:
            raise ValueError(f"AudioChunk.samples must be 1D (N,), got shape {self.samples.shape}")
        if self.samples.dtype != np.float32:
            raise ValueError(
                f"AudioChunk.samples must have dtype float32, got {self.samples.dtype}"
            )
        if isinstance(self.sample_rate, bool) or not isinstance(self.sample_rate, int):
            raise TypeError("AudioChunk.sample_rate must be int")
        if self.sample_rate <= 0:
            raise ValueError(f"AudioChunk.sample_rate must be > 0, got {self.sample_rate}")
        if isinstance(self.channels, bool) or not isinstance(self.channels, int):
            raise TypeError("AudioChunk.channels must be int")
        if self.channels < 1:
            raise ValueError(f"AudioChunk.channels must be >= 1, got {self.channels}")
        if isinstance(self.timestamp_ns, bool) or not isinstance(self.timestamp_ns, int):
            raise TypeError("AudioChunk.timestamp_ns must be int")
        if self.timestamp_ns < 0:
            raise ValueError(f"AudioChunk.timestamp_ns must be >= 0, got {self.timestamp_ns}")


@dataclass(frozen=True, slots=True)
class TriggerEvent:
    """Immutable audit record of a trigger, interrupt, or fallback transition."""

    source: TriggerSource
    timestamp_ns: int
    accepted: bool = True
    reason: str = "ok"
    mode_before: PipelineMode | None = None
    mode_after: PipelineMode | None = None
    latency_ns: int | None = None


@dataclass(slots=True)
class ParticleMetrics:
    """Per-frame metrics returned by the particle simulation and renderer."""

    active_particles: int = 0
    emitted_this_frame: int = 0
    outside_mask_spawn_count: int = 0
    render_ms: float = 0.0
    active_backend: str = "cpu"
    degradation_tier: QualityTier = QualityTier.HIGH
    first_emission_timestamp_ns: int = 0


__all__ = [
    "AudioChunk",
    "DisintegrationStyle",
    "Frame",
    "MaskResult",
    "ParticleMetrics",
    "PipelineMode",
    "QualityTier",
    "TriggerEvent",
    "TriggerSource",
]
