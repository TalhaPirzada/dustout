"""Mask conditioning primitives: edge distance, temporal EMA, coherent noise, and centroid."""

from __future__ import annotations

import math
import threading

import cv2
import numpy as np

from dustout.core.rng import SeededRNG
from dustout.core.types import QualityTier
from dustout.segmentation.base import validate_quality_tier

_EROSION_KERNEL_3X3 = np.ones((3, 3), dtype=np.uint8)


def _validate_2d_mask(mask: np.ndarray, *, name: str = "mask") -> np.ndarray:
    if not isinstance(mask, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(mask).__name__}")
    if mask.ndim != 2:
        raise ValueError(f"{name} must be 2D (H, W), got shape {mask.shape}")
    if mask.shape[0] <= 0 or mask.shape[1] <= 0:
        raise ValueError(f"{name} dimensions must be positive, got {mask.shape}")
    return mask


def compute_mask_centroid(mask: np.ndarray) -> tuple[float, float]:
    """Compute foreground centroid ``(cx, cy)`` with safe center fallback on empty masks."""
    arr = _validate_2d_mask(mask, name="mask")
    h, w = arr.shape
    fallback = (float(w) * 0.5, float(h) * 0.5)

    if np.issubdtype(arr.dtype, np.floating):
        bin_u8 = (arr >= 0.5).astype(np.uint8)
    elif arr.dtype == np.uint8:
        _, bin_u8 = cv2.threshold(arr, 0, 1, cv2.THRESH_BINARY)
    else:
        bin_u8 = (arr > 0).astype(np.uint8)

    col_sums = cv2.reduce(bin_u8, 0, cv2.REDUCE_SUM, dtype=cv2.CV_32S).ravel()
    m00 = float(col_sums.sum())
    if m00 <= 1e-6 or not math.isfinite(m00):
        return fallback

    row_sums = cv2.reduce(bin_u8, 1, cv2.REDUCE_SUM, dtype=cv2.CV_32S).ravel()
    cx = float(np.dot(col_sums, np.arange(w, dtype=np.float64)) / m00)
    cy = float(np.dot(row_sums, np.arange(h, dtype=np.float64)) / m00)
    if not (math.isfinite(cx) and math.isfinite(cy)):
        return fallback
    return (cx, cy)


def compute_edge_distance(
    binary_mask: np.ndarray,
    *,
    quality_tier: QualityTier = QualityTier.HIGH,
) -> np.ndarray:
    """Compute normalized ``[0.0, 1.0]`` inward distance from the 8-connected mask boundary.

    Erodes ``binary_mask`` by a 3x3 ones kernel prior to ``cv2.distanceTransform`` so that
    all exterior pixels AND all 8-connected boundary pixels are strictly ``0.0``, while
    interior pixels increase monotonically inward to ``1.0`` at the deepest core.
    """
    arr = _validate_2d_mask(binary_mask, name="binary_mask")
    tier = validate_quality_tier(quality_tier)
    h, w = arr.shape

    if np.issubdtype(arr.dtype, np.floating):
        mask_u8 = np.ascontiguousarray((arr >= 0.5).astype(np.uint8))
    elif arr.dtype == np.uint8:
        if tier in (QualityTier.HIGH, QualityTier.MEDIUM):
            mask_u8 = np.ascontiguousarray(arr)
        else:
            _, mask_u8 = cv2.threshold(np.ascontiguousarray(arr), 0, 1, cv2.THRESH_BINARY)
    else:
        mask_u8 = np.ascontiguousarray((arr > 0).astype(np.uint8))

    if cv2.countNonZero(mask_u8) == 0:
        return np.zeros((h, w), dtype=np.float32)

    eroded_full = cv2.erode(mask_u8, _EROSION_KERNEL_3X3, iterations=1)
    if cv2.countNonZero(eroded_full) == 0:
        return np.zeros((h, w), dtype=np.float32)

    if tier in (QualityTier.HIGH, QualityTier.MEDIUM):
        # 5x5 chamfer L2 is within ~2% of the exact transform at a fraction of the cost,
        # which keeps 720p segmentation well above real time.
        mask_size = cv2.DIST_MASK_5
        dist = cv2.distanceTransform(eroded_full, cv2.DIST_L2, mask_size)
    else:
        mask_size = cv2.DIST_MASK_3
        if min(h, w) >= 64:
            # Downsample eroded mask, run fast 3x3 distance transform, upsample, and re-zero boundaries.
            down = cv2.pyrDown(eroded_full * 255)
            down_u8 = (down >= 128).astype(np.uint8)
            if np.any(down_u8):
                dist_small = cv2.distanceTransform(down_u8, cv2.DIST_L2, mask_size)
                dist = cv2.resize(dist_small, (w, h), interpolation=cv2.INTER_LINEAR)
                dist[eroded_full == 0] = 0.0
            else:
                dist = cv2.distanceTransform(eroded_full, cv2.DIST_L2, mask_size)
        else:
            dist = cv2.distanceTransform(eroded_full, cv2.DIST_L2, mask_size)

    max_dist = float(dist.max())
    if max_dist <= 0.0 or not math.isfinite(max_dist):
        return np.zeros((h, w), dtype=np.float32)

    cv2.multiply(dist, 1.0 / max_dist, dst=dist)
    if tier not in (QualityTier.HIGH, QualityTier.MEDIUM) and min(h, w) >= 64:
        dist[eroded_full == 0] = 0.0
    cv2.min(dist, 1.0, dst=dist)
    return np.ascontiguousarray(dist, dtype=np.float32)


def generate_coherent_noise(
    height: int,
    width: int,
    seed: int | SeededRNG = 42,
    *,
    octaves: int = 3,
    base_scale: float = 16.0,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
) -> np.ndarray:
    """Generate deterministic multi-octave 2D coherent value noise in ``[0.0, 1.0]``."""
    if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
        raise ValueError(f"height must be a positive int, got {height!r}")
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise ValueError(f"width must be a positive int, got {width!r}")
    if isinstance(octaves, bool) or not isinstance(octaves, int) or octaves < 1:
        raise ValueError(f"octaves must be >= 1, got {octaves!r}")
    if base_scale < 2.0:
        raise ValueError(f"base_scale must be >= 2.0, got {base_scale!r}")
    if not (0.0 < persistence <= 1.0):
        raise ValueError(f"persistence must be in (0.0, 1.0], got {persistence!r}")
    if lacunarity < 1.0:
        raise ValueError(f"lacunarity must be >= 1.0, got {lacunarity!r}")

    if isinstance(seed, SeededRNG):
        derived_seed = int(seed.integers(0, 2**31 - 1))
        base_rng = SeededRNG(derived_seed)
    else:
        base_rng = SeededRNG(seed)

    acc = np.zeros((height, width), dtype=np.float32)
    amp = 1.0
    amp_sum = 0.0

    for octave in range(octaves):
        scale = max(2.0, float(base_scale) / (float(lacunarity) ** octave))
        grid_h = max(2, int(math.ceil(height / scale)) + 1)
        grid_w = max(2, int(math.ceil(width / scale)) + 1)
        child_rng = base_rng.spawn_child(octave)
        grid = child_rng.uniform(0.0, 1.0, size=(grid_h, grid_w), dtype=np.float32)
        layer = cv2.resize(grid, (width, height), interpolation=cv2.INTER_CUBIC)
        acc += np.float32(amp) * layer
        amp_sum += amp
        amp *= float(persistence)

    if amp_sum > 0.0:
        acc *= np.float32(1.0 / amp_sum)

    lo = float(acc.min())
    hi = float(acc.max())
    if hi - lo > 1e-6:
        acc = (acc - np.float32(lo)) * np.float32(1.0 / (hi - lo))
    else:
        acc.fill(0.5)

    np.clip(acc, 0.0, 1.0, out=acc)
    return np.ascontiguousarray(acc, dtype=np.float32)


class TemporalMaskStabilizer:
    """Thread-safe temporal EMA smoother with optional hysteresis binarization."""

    def __init__(
        self,
        temporal_alpha: float = 0.65,
        *,
        alpha: float | None = None,
        binary_threshold: float = 0.5,
        hysteresis_low: float | None = None,
        hysteresis_high: float | None = None,
    ) -> None:
        effective_init_alpha = alpha if alpha is not None else temporal_alpha
        self._alpha = _validate_alpha(effective_init_alpha)
        if not (0.0 < binary_threshold < 1.0):
            raise ValueError(f"binary_threshold must be in (0, 1), got {binary_threshold!r}")
        if (hysteresis_low is None) != (hysteresis_high is None):
            raise ValueError("hysteresis_low and hysteresis_high must both be set or both None")
        if hysteresis_low is not None and hysteresis_high is not None:
            if not (0.0 <= hysteresis_low < binary_threshold < hysteresis_high <= 1.0):
                raise ValueError(
                    "Expected 0 <= hysteresis_low < binary_threshold < hysteresis_high <= 1, "
                    f"got ({hysteresis_low}, {binary_threshold}, {hysteresis_high})"
                )

        self._binary_threshold = float(binary_threshold)
        self._hysteresis_low = float(hysteresis_low) if hysteresis_low is not None else None
        self._hysteresis_high = float(hysteresis_high) if hysteresis_high is not None else None
        self._lock = threading.Lock()
        self._prev_soft: np.ndarray | None = None
        self._prev_binary: np.ndarray | None = None

    @property
    def temporal_alpha(self) -> float:
        with self._lock:
            return self._alpha

    @temporal_alpha.setter
    def temporal_alpha(self, value: float) -> None:
        validated = _validate_alpha(value)
        with self._lock:
            self._alpha = validated

    @property
    def alpha(self) -> float:
        return self.temporal_alpha

    @alpha.setter
    def alpha(self, value: float) -> None:
        self.temporal_alpha = value

    def update(
        self,
        soft_mask: np.ndarray,
        alpha: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Blend ``soft_mask`` with previous state and return C-contiguous ``(soft, binary)``."""
        arr = _validate_2d_mask(soft_mask, name="soft_mask")
        cur = np.ascontiguousarray(arr, dtype=np.float32)
        if cur is arr:
            cur = cur.copy()
        np.nan_to_num(cur, nan=0.0, posinf=1.0, neginf=0.0, copy=False)
        cv2.max(cur, 0.0, dst=cur)
        cv2.min(cur, 1.0, dst=cur)

        effective_alpha = _validate_alpha(alpha) if alpha is not None else None

        with self._lock:
            a = effective_alpha if effective_alpha is not None else self._alpha
            if self._prev_soft is None or self._prev_soft.shape != cur.shape:
                smoothed = cur
                self._prev_binary = None
            elif a >= 1.0:
                smoothed = cur
            else:
                smoothed = cv2.addWeighted(cur, a, self._prev_soft, 1.0 - a, 0.0)
                cv2.max(smoothed, 0.0, dst=smoothed)
                cv2.min(smoothed, 1.0, dst=smoothed)

            self._prev_soft = smoothed

            if (
                self._hysteresis_low is not None
                and self._hysteresis_high is not None
                and self._prev_binary is not None
                and self._prev_binary.shape == smoothed.shape
            ):
                binary = np.where(
                    self._prev_binary > 0,
                    smoothed >= self._hysteresis_low,
                    smoothed >= self._hysteresis_high,
                ).astype(np.uint8)
            else:
                _, binary = cv2.threshold(smoothed, self._binary_threshold - 1e-7, 1.0, cv2.THRESH_BINARY)
                binary = binary.astype(np.uint8)

            self._prev_binary = binary

        return (
            np.ascontiguousarray(smoothed, dtype=np.float32),
            np.ascontiguousarray(binary, dtype=np.uint8),
        )

    def reset(self) -> None:
        """Clear accumulated temporal history."""
        with self._lock:
            self._prev_soft = None
            self._prev_binary = None


def _validate_alpha(alpha: float) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise TypeError(f"temporal_alpha must be float, got {type(alpha).__name__}")
    val = float(alpha)
    if not math.isfinite(val) or not (0.0 < val <= 1.0):
        raise ValueError(f"temporal_alpha must be in (0.0, 1.0], got {alpha!r}")
    return val


__all__ = [
    "TemporalMaskStabilizer",
    "compute_edge_distance",
    "compute_mask_centroid",
    "generate_coherent_noise",
]
