"""Deterministic thread-safe state machine with zero-leakage gating."""

from __future__ import annotations

from collections import deque
import math
import threading
import time
from typing import Literal

from dustout.core.clock import Clock
from dustout.core.types import PipelineMode, TriggerEvent, TriggerSource


def _validate_duration(duration_s: float) -> float:
    if isinstance(duration_s, bool) or not isinstance(duration_s, (int, float)):
        raise TypeError(f"effect_duration must be float, got {type(duration_s).__name__}")
    val = float(duration_s)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"effect_duration must be finite and > 0.0, got {duration_s!r}")
    return val


def _validate_timestamp_ns(t_ns: int) -> int:
    if isinstance(t_ns, bool) or not isinstance(t_ns, int):
        raise TypeError(f"timestamp_ns must be int, got {type(t_ns).__name__}")
    if t_ns < 0:
        raise ValueError(f"timestamp_ns must be >= 0, got {t_ns}")
    return t_ns


def _validate_source(source: TriggerSource | str) -> TriggerSource:
    if isinstance(source, TriggerSource):
        return source
    if isinstance(source, str):
        return TriggerSource(source)
    raise TypeError(f"source must be TriggerSource or str, got {type(source).__name__}")


class ModeStateMachine:
    """Authoritative Mode 3 pipeline state machine enforcing zero live-frame leakage."""

    def __init__(
        self,
        clock: Clock | None = None,
        effect_duration: float = 2.5,
        has_clean_plate: bool = False,
        max_event_history: int = 256,
    ) -> None:
        if not isinstance(has_clean_plate, bool):
            raise TypeError(
                f"has_clean_plate must be bool, got {type(has_clean_plate).__name__}"
            )
        if isinstance(max_event_history, bool) or not isinstance(max_event_history, int):
            raise TypeError("max_event_history must be int")
        if max_event_history < 1:
            raise ValueError("max_event_history must be >= 1")

        self._lock = threading.RLock()
        self._clock = clock
        self._mode: PipelineMode = PipelineMode.LIVE
        self._has_clean_plate: bool = has_clean_plate
        self._effect_duration: float = _validate_duration(effect_duration)
        self._t_trigger_ns: int | None = None
        self._effect_elapsed_s: float = 0.0
        self._clear_particles: bool = False
        self._last_trigger_source: TriggerSource | None = None
        self._last_error_reason: str | None = None
        self._events: deque[TriggerEvent] = deque(maxlen=max_event_history)

    def _resolve_now_ns(self, t_ns: int | None) -> int:
        if t_ns is not None:
            return _validate_timestamp_ns(t_ns)
        if self._clock is not None:
            return self._clock.now_ns()
        return time.monotonic_ns()

    def _record_event(
        self,
        source: TriggerSource,
        timestamp_ns: int,
        accepted: bool,
        reason: str,
        mode_before: PipelineMode,
        mode_after: PipelineMode,
        latency_ns: int | None = None,
    ) -> None:
        self._events.append(
            TriggerEvent(
                source=source,
                timestamp_ns=timestamp_ns,
                accepted=accepted,
                reason=reason,
                mode_before=mode_before,
                mode_after=mode_after,
                latency_ns=latency_ns,
            )
        )

    @property
    def mode(self) -> PipelineMode:
        with self._lock:
            return self._mode

    @property
    def has_clean_plate(self) -> bool:
        with self._lock:
            return self._has_clean_plate

    @property
    def t_trigger_ns(self) -> int | None:
        with self._lock:
            return self._t_trigger_ns

    @property
    def effect_elapsed_s(self) -> float:
        with self._lock:
            return self._effect_elapsed_s

    @property
    def effect_duration(self) -> float:
        with self._lock:
            return self._effect_duration

    @property
    def clear_particles(self) -> bool:
        with self._lock:
            return self._clear_particles

    @property
    def last_trigger_source(self) -> TriggerSource | None:
        with self._lock:
            return self._last_trigger_source

    @property
    def last_error_reason(self) -> str | None:
        with self._lock:
            return self._last_error_reason

    @property
    def last_event(self) -> TriggerEvent | None:
        with self._lock:
            return self._events[-1] if self._events else None

    @property
    def events(self) -> tuple[TriggerEvent, ...]:
        with self._lock:
            return tuple(self._events)

    def set_clean_plate_available(self, available: bool) -> None:
        """Update clean-plate readiness; degrades INVISIBLE/active effect if lost."""
        if not isinstance(available, bool):
            raise TypeError(f"available must be bool, got {type(available).__name__}")
        with self._lock:
            self._has_clean_plate = available
            if not available and self._mode in {
                PipelineMode.INVISIBLE,
                PipelineMode.DISINTEGRATING,
                PipelineMode.DISINTEGRATED,
            }:
                prev = self._mode
                self._mode = PipelineMode.PRIVACY_SHUTTER
                self._t_trigger_ns = None
                self._effect_elapsed_s = 0.0
                self._clear_particles = True
                self._last_error_reason = "clean_plate_lost"
                self._record_event(
                    source=TriggerSource.API,
                    timestamp_ns=self._resolve_now_ns(None),
                    accepted=False,
                    reason="clean_plate_lost",
                    mode_before=prev,
                    mode_after=PipelineMode.PRIVACY_SHUTTER,
                )

    def set_effect_duration(self, duration_s: float) -> None:
        """Update effect duration in seconds (> 0.0, finite)."""
        validated = _validate_duration(duration_s)
        with self._lock:
            self._effect_duration = validated

    def trigger_disintegration(
        self,
        t_ns: int | None = None,
        source: TriggerSource = TriggerSource.UI,
    ) -> bool:
        """Attempt to start Mode 3 disintegration from LIVE state."""
        validated_source = _validate_source(source)
        with self._lock:
            now_ns = self._resolve_now_ns(t_ns)
            prev = self._mode

            if prev == PipelineMode.DISINTEGRATING:
                self._record_event(
                    source=validated_source,
                    timestamp_ns=now_ns,
                    accepted=False,
                    reason="already_disintegrating",
                    mode_before=prev,
                    mode_after=prev,
                )
                return False

            if prev == PipelineMode.DISINTEGRATED:
                self._record_event(
                    source=validated_source,
                    timestamp_ns=now_ns,
                    accepted=False,
                    reason="already_disintegrated",
                    mode_before=prev,
                    mode_after=prev,
                )
                return False

            if prev in {PipelineMode.INVISIBLE, PipelineMode.PRIVACY_SHUTTER}:
                self._record_event(
                    source=validated_source,
                    timestamp_ns=now_ns,
                    accepted=False,
                    reason="override_active",
                    mode_before=prev,
                    mode_after=prev,
                )
                return False

            if not self._has_clean_plate:
                self._mode = PipelineMode.PRIVACY_SHUTTER
                self._t_trigger_ns = None
                self._effect_elapsed_s = 0.0
                self._clear_particles = True
                self._last_error_reason = "missing_clean_plate"
                self._record_event(
                    source=validated_source,
                    timestamp_ns=now_ns,
                    accepted=False,
                    reason="missing_clean_plate",
                    mode_before=prev,
                    mode_after=PipelineMode.PRIVACY_SHUTTER,
                )
                return False

            self._mode = PipelineMode.DISINTEGRATING
            self._t_trigger_ns = now_ns
            self._effect_elapsed_s = 0.0
            self._clear_particles = False
            self._last_trigger_source = validated_source
            self._last_error_reason = None
            self._record_event(
                source=validated_source,
                timestamp_ns=now_ns,
                accepted=True,
                reason="ok",
                mode_before=prev,
                mode_after=PipelineMode.DISINTEGRATING,
            )
            return True

    def step(
        self,
        t_ns: int | None = None,
        effect_duration: float | None = None,
    ) -> PipelineMode:
        """Advance disintegration progress and transition to DISINTEGRATED on completion."""
        with self._lock:
            if effect_duration is not None:
                self._effect_duration = _validate_duration(effect_duration)
            now_ns = self._resolve_now_ns(t_ns)

            if self._mode == PipelineMode.DISINTEGRATED and self._t_trigger_ns is not None:
                # Keep the effect clock running after completion so residual dust keeps
                # aging and fades out instead of freezing at effect_duration.
                self._effect_elapsed_s = max(
                    self._effect_elapsed_s, (now_ns - self._t_trigger_ns) / 1_000_000_000.0
                )
            elif self._mode == PipelineMode.DISINTEGRATING and self._t_trigger_ns is not None:
                elapsed_s = max(0.0, (now_ns - self._t_trigger_ns) / 1_000_000_000.0)
                self._effect_elapsed_s = elapsed_s
                if elapsed_s >= self._effect_duration:
                    self._mode = PipelineMode.DISINTEGRATED
                    # Do NOT clear particles here; drifting dust fades over the clean plate
                    # while live-frame reads are strictly locked out.
            return self._mode

    update = step

    def allow_live_frame_read(
        self,
        t_ns: int | None = None,
        effect_duration: float | None = None,
    ) -> bool:
        """Return True ONLY when reading live camera pixels is strictly permitted."""
        # Validate inputs in every mode so a malformed timestamp is never silently accepted.
        if t_ns is not None:
            _validate_timestamp_ns(t_ns)
        if effect_duration is not None:
            _validate_duration(effect_duration)
        with self._lock:
            if self._mode == PipelineMode.LIVE:
                return True
            if self._mode == PipelineMode.DISINTEGRATING:
                if self._t_trigger_ns is None:
                    return False
                dur = (
                    self._effect_duration
                    if effect_duration is None
                    else _validate_duration(effect_duration)
                )
                if self._effect_elapsed_s >= dur:
                    return False
                if t_ns is not None:
                    now_ns = _validate_timestamp_ns(t_ns)
                    elapsed_s = max(0.0, (now_ns - self._t_trigger_ns) / 1_000_000_000.0)
                elif self._clock is not None:
                    elapsed_s = max(
                        0.0, (self._clock.now_ns() - self._t_trigger_ns) / 1_000_000_000.0
                    )
                else:
                    elapsed_s = self._effect_elapsed_s
                return elapsed_s < dur
            return False

    def interrupt_restore(self, t_ns: int | None = None) -> None:
        """Immediately cancel any effect/override, clear particles, and restore LIVE video."""
        with self._lock:
            now_ns = self._resolve_now_ns(t_ns)
            prev = self._mode
            self._mode = PipelineMode.LIVE
            self._clear_particles = True
            self._t_trigger_ns = None
            self._effect_elapsed_s = 0.0
            self._last_error_reason = None
            self._record_event(
                source=TriggerSource.API,
                timestamp_ns=now_ns,
                accepted=True,
                reason="interrupt_restore",
                mode_before=prev,
                mode_after=PipelineMode.LIVE,
            )

    def set_override(
        self,
        mode: Literal[PipelineMode.INVISIBLE, PipelineMode.PRIVACY_SHUTTER] | None,
        t_ns: int | None = None,
    ) -> PipelineMode:
        """Immediately apply INVISIBLE/PRIVACY_SHUTTER override, or exit override when None."""
        with self._lock:
            now_ns = self._resolve_now_ns(t_ns)
            prev = self._mode

            if mode is None:
                if prev in {PipelineMode.INVISIBLE, PipelineMode.PRIVACY_SHUTTER}:
                    self._mode = PipelineMode.LIVE
                    self._clear_particles = True
                    self._t_trigger_ns = None
                    self._effect_elapsed_s = 0.0
                    self._last_error_reason = None
                    self._record_event(
                        source=TriggerSource.API,
                        timestamp_ns=now_ns,
                        accepted=True,
                        reason="override_cleared",
                        mode_before=prev,
                        mode_after=PipelineMode.LIVE,
                    )
                return self._mode

            if isinstance(mode, str) and not isinstance(mode, PipelineMode):
                mode = PipelineMode(mode)

            if mode == PipelineMode.INVISIBLE:
                if self._has_clean_plate:
                    target = PipelineMode.INVISIBLE
                    reason = "override_invisible"
                    self._last_error_reason = None
                else:
                    target = PipelineMode.PRIVACY_SHUTTER
                    reason = "missing_clean_plate"
                    self._last_error_reason = "missing_clean_plate"
                self._mode = target
                self._clear_particles = True
                self._t_trigger_ns = None
                self._effect_elapsed_s = 0.0
                self._record_event(
                    source=TriggerSource.API,
                    timestamp_ns=now_ns,
                    accepted=(target == PipelineMode.INVISIBLE),
                    reason=reason,
                    mode_before=prev,
                    mode_after=target,
                )
                return self._mode

            if mode == PipelineMode.PRIVACY_SHUTTER:
                self._mode = PipelineMode.PRIVACY_SHUTTER
                self._clear_particles = True
                self._t_trigger_ns = None
                self._effect_elapsed_s = 0.0
                self._last_error_reason = None
                self._record_event(
                    source=TriggerSource.API,
                    timestamp_ns=now_ns,
                    accepted=True,
                    reason="override_privacy_shutter",
                    mode_before=prev,
                    mode_after=PipelineMode.PRIVACY_SHUTTER,
                )
                return self._mode

            raise ValueError(
                "set_override only accepts PipelineMode.INVISIBLE, "
                f"PipelineMode.PRIVACY_SHUTTER, or None; got {mode!r}"
            )

    def on_effect_error(self, reason: str, t_ns: int | None = None) -> PipelineMode:
        """Immediately degrade to INVISIBLE (if clean plate available) or PRIVACY_SHUTTER."""
        if not isinstance(reason, str) or not reason:
            raise ValueError("reason must be a non-empty string")
        with self._lock:
            now_ns = self._resolve_now_ns(t_ns)
            prev = self._mode
            target = (
                PipelineMode.INVISIBLE
                if self._has_clean_plate
                else PipelineMode.PRIVACY_SHUTTER
            )
            self._mode = target
            self._clear_particles = True
            self._t_trigger_ns = None
            self._effect_elapsed_s = 0.0
            self._last_error_reason = reason
            self._record_event(
                source=TriggerSource.API,
                timestamp_ns=now_ns,
                accepted=False,
                reason=reason,
                mode_before=prev,
                mode_after=target,
            )
            return self._mode

    def consume_clear_particles(self) -> bool:
        """Atomically read and reset the ``clear_particles`` flag."""
        with self._lock:
            flag = self._clear_particles
            self._clear_particles = False
            return flag


__all__ = ["ModeStateMachine"]
