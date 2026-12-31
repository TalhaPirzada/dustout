"""EWMA frame-time monitor that drives HIGH -> MEDIUM -> LOW quality degradation."""

from __future__ import annotations

import math
import threading

from dustout.core.types import QualityTier

_TIER_ORDER: tuple[QualityTier, ...] = (
    QualityTier.HIGH,
    QualityTier.MEDIUM,
    QualityTier.LOW,
)


class HardwareDegradationMonitor:
    """Track an EWMA of render frame times and pick a quality tier with hysteresis.

    * Degrade when the smoothed frame time stays above a tier threshold for
      ``degrade_hold`` consecutive samples (jumping straight to the needed tier).
    * Recover one tier at a time, only after the smoothed time stays below
      ``recover_margin`` x the threshold for ``recover_hold`` consecutive samples.

    The asymmetric hold counts and the recovery margin keep oscillating frame times
    from thrashing between tiers.
    """

    def __init__(
        self,
        target_fps: float = 30.0,
        *,
        alpha: float = 0.2,
        low_threshold_ms: float = 50.0,
        medium_threshold_ms: float | None = None,
        recover_margin: float = 0.8,
        degrade_hold: int = 4,
        recover_hold: int = 12,
        initial_tier: QualityTier = QualityTier.HIGH,
    ) -> None:
        if isinstance(target_fps, bool) or not isinstance(target_fps, (int, float)):
            raise TypeError("target_fps must be a number")
        if not math.isfinite(float(target_fps)) or target_fps <= 0.0:
            raise ValueError(f"target_fps must be finite and > 0, got {target_fps!r}")
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {alpha!r}")
        if not 0.0 < recover_margin <= 1.0:
            raise ValueError(f"recover_margin must be in (0, 1], got {recover_margin!r}")
        if degrade_hold < 1 or recover_hold < 1:
            raise ValueError("degrade_hold and recover_hold must be >= 1")
        initial = QualityTier(initial_tier)
        if initial not in _TIER_ORDER:
            raise ValueError(f"initial_tier must be one of {[t.value for t in _TIER_ORDER]}")

        medium_ms = 1000.0 / float(target_fps) if medium_threshold_ms is None else medium_threshold_ms
        if not 0.0 < medium_ms < low_threshold_ms:
            raise ValueError(
                f"thresholds must satisfy 0 < medium ({medium_ms}) < low ({low_threshold_ms})"
            )

        self._lock = threading.Lock()
        self._alpha = float(alpha)
        # Entering tier i (index into _TIER_ORDER) requires EWMA above _thresholds[i].
        self._thresholds = (0.0, float(medium_ms), float(low_threshold_ms))
        self._recover_margin = float(recover_margin)
        self._degrade_hold = int(degrade_hold)
        self._recover_hold = int(recover_hold)
        self._initial_tier = initial
        self.reset()

    def reset(self) -> None:
        """Forget history and return to the initial tier."""
        with self._lock:
            self._tier_idx = _TIER_ORDER.index(self._initial_tier)
            self._ewma_ms: float | None = None
            self._samples = 0
            self._degrade_count = 0
            self._recover_count = 0

    @property
    def current_tier(self) -> QualityTier:
        with self._lock:
            return _TIER_ORDER[self._tier_idx]

    tier = current_tier

    @property
    def ewma_ms(self) -> float:
        with self._lock:
            return 0.0 if self._ewma_ms is None else self._ewma_ms

    @property
    def sample_count(self) -> int:
        with self._lock:
            return self._samples

    def _target_index(self, ewma: float) -> int:
        idx = 0
        for i, threshold in enumerate(self._thresholds):
            if ewma > threshold:
                idx = i
        return idx

    def record_frame_time(self, frame_ms: float) -> QualityTier:
        """Add one frame-time sample (milliseconds) and return the resulting tier."""
        if isinstance(frame_ms, bool) or not isinstance(frame_ms, (int, float)):
            raise TypeError(f"frame_ms must be a number, got {type(frame_ms).__name__}")
        sample = float(frame_ms)
        if not math.isfinite(sample) or sample < 0.0:
            raise ValueError(f"frame_ms must be finite and >= 0, got {frame_ms!r}")

        with self._lock:
            self._samples += 1
            if self._ewma_ms is None:
                self._ewma_ms = sample
            else:
                self._ewma_ms += self._alpha * (sample - self._ewma_ms)
            ewma = self._ewma_ms

            target = self._target_index(ewma)
            if target > self._tier_idx:
                self._recover_count = 0
                self._degrade_count += 1
                if self._degrade_count >= self._degrade_hold:
                    self._tier_idx = target
                    self._degrade_count = 0
            elif target < self._tier_idx and ewma < (
                self._thresholds[self._tier_idx] * self._recover_margin
            ):
                self._degrade_count = 0
                self._recover_count += 1
                if self._recover_count >= self._recover_hold:
                    self._tier_idx -= 1
                    self._recover_count = 0
            else:
                self._degrade_count = 0
                self._recover_count = 0
            return _TIER_ORDER[self._tier_idx]

    update = record_frame_time


__all__ = ["HardwareDegradationMonitor"]
