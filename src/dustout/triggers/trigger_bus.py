"""Central TriggerBus aggregating SNAP, HOTKEY, UI, and API triggers with latency telemetry."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
import time
from typing import Callable, Literal

from dustout.core.clock import Clock
from dustout.core.config import EffectConfig
from dustout.core.state_machine import ModeStateMachine
from dustout.core.types import PipelineMode, TriggerEvent, TriggerSource


def _validate_source(source: TriggerSource | str) -> TriggerSource:
    if isinstance(source, TriggerSource):
        return source
    if isinstance(source, str):
        return TriggerSource(source)
    raise TypeError(f"source must be TriggerSource or str, got {type(source).__name__}")


def _validate_timestamp_ns(t_ns: int | None, clock: Clock | None) -> int:
    if t_ns is None:
        return clock.now_ns() if clock is not None else time.monotonic_ns()
    if isinstance(t_ns, bool) or not isinstance(t_ns, int):
        raise TypeError(f"t_ns must be int, got {type(t_ns).__name__}")
    if t_ns < 0:
        raise ValueError(f"t_ns must be >= 0, got {t_ns}")
    return t_ns


@dataclass(frozen=True, slots=True)
class LatencyReport:
    """Trigger-to-first-particle-emission latency telemetry record."""

    source: TriggerSource
    t_trigger_ns: int
    t_first_emission_ns: int | None
    latency_ns: int | None
    latency_ms: float | None
    budget_ms: float = 250.0
    within_budget: bool | None = None
    particle_count: int = 0


class TriggerBus:
    """Thread-safe trigger aggregator forwarding to ``ModeStateMachine``."""

    def __init__(
        self,
        state_machine: ModeStateMachine | None = None,
        clock: Clock | None = None,
        config: EffectConfig | None = None,
        latency_budget_ms: float = 250.0,
        max_history: int = 256,
        on_event: Callable[[TriggerEvent], None] | None = None,
    ) -> None:
        if isinstance(latency_budget_ms, bool) or not isinstance(
            latency_budget_ms, (int, float)
        ):
            raise TypeError("latency_budget_ms must be numeric")
        if latency_budget_ms <= 0.0:
            raise ValueError(f"latency_budget_ms must be > 0, got {latency_budget_ms}")
        if isinstance(max_history, bool) or not isinstance(max_history, int) or max_history < 1:
            raise ValueError(f"max_history must be int >= 1, got {max_history!r}")

        self._lock = threading.RLock()
        self._state_machine = state_machine
        self._clock = clock
        self._config = config
        self._latency_budget_ms = float(latency_budget_ms)
        self._on_event = on_event
        self._history: deque[TriggerEvent] = deque(maxlen=max_history)

        self._active_t_trigger_ns: int | None = None
        self._active_source: TriggerSource | None = None
        self._active_t_first_emission_ns: int | None = None
        self._last_latency_report: LatencyReport | None = None

    @property
    def state_machine(self) -> ModeStateMachine | None:
        return self._state_machine

    @property
    def config(self) -> EffectConfig | None:
        return self._config

    def _emit_callback(self, event: TriggerEvent) -> None:
        if self._on_event is not None:
            self._on_event(event)

    def emit_trigger(
        self,
        source: TriggerSource | str,
        t_ns: int | None = None,
    ) -> TriggerEvent:
        """Emit a Mode 3 disintegration trigger from SNAP, HOTKEY, UI, or API."""
        validated_source = _validate_source(source)
        with self._lock:
            now_ns = _validate_timestamp_ns(t_ns, self._clock)
            sm = self._state_machine
            mode_before = sm.mode if sm is not None else None

            if (
                validated_source == TriggerSource.SNAP
                and self._config is not None
                and not self._config.snap_enabled
            ):
                event = TriggerEvent(
                    source=validated_source,
                    timestamp_ns=now_ns,
                    accepted=False,
                    reason="snap_disabled",
                    mode_before=mode_before,
                    mode_after=mode_before,
                )
                self._history.append(event)
            elif sm is not None:
                accepted = sm.trigger_disintegration(now_ns, validated_source)
                mode_after = sm.mode
                sm_last = sm.last_event
                reason = sm_last.reason if sm_last is not None else ("ok" if accepted else "rejected")
                event = TriggerEvent(
                    source=validated_source,
                    timestamp_ns=now_ns,
                    accepted=accepted,
                    reason=reason,
                    mode_before=mode_before,
                    mode_after=mode_after,
                )
                self._history.append(event)
                if accepted:
                    self._active_t_trigger_ns = now_ns
                    self._active_source = validated_source
                    self._active_t_first_emission_ns = None
                    self._last_latency_report = LatencyReport(
                        source=validated_source,
                        t_trigger_ns=now_ns,
                        t_first_emission_ns=None,
                        latency_ns=None,
                        latency_ms=None,
                        budget_ms=self._latency_budget_ms,
                        within_budget=None,
                        particle_count=0,
                    )
            else:
                event = TriggerEvent(
                    source=validated_source,
                    timestamp_ns=now_ns,
                    accepted=True,
                    reason="ok",
                    mode_before=None,
                    mode_after=PipelineMode.DISINTEGRATING,
                )
                self._history.append(event)
                self._active_t_trigger_ns = now_ns
                self._active_source = validated_source
                self._active_t_first_emission_ns = None
                self._last_latency_report = LatencyReport(
                    source=validated_source,
                    t_trigger_ns=now_ns,
                    t_first_emission_ns=None,
                    latency_ns=None,
                    latency_ms=None,
                    budget_ms=self._latency_budget_ms,
                    within_budget=None,
                    particle_count=0,
                )

        self._emit_callback(event)
        return event

    def record_first_emission(
        self,
        t_first_emission_ns: int | None = None,
        particle_count: int = 0,
    ) -> LatencyReport | None:
        """Record timestamp of first emitted particle for the active trigger cycle."""
        with self._lock:
            if self._active_t_trigger_ns is None or self._active_source is None:
                return None
            if self._active_t_first_emission_ns is not None:
                return self._last_latency_report

            t_emit = _validate_timestamp_ns(t_first_emission_ns, self._clock)
            latency_ns = max(0, t_emit - self._active_t_trigger_ns)
            latency_ms = latency_ns / 1_000_000.0
            within_budget = latency_ms <= self._latency_budget_ms

            self._active_t_first_emission_ns = t_emit
            report = LatencyReport(
                source=self._active_source,
                t_trigger_ns=self._active_t_trigger_ns,
                t_first_emission_ns=t_emit,
                latency_ns=latency_ns,
                latency_ms=latency_ms,
                budget_ms=self._latency_budget_ms,
                within_budget=within_budget,
                particle_count=max(0, int(particle_count)),
            )
            self._last_latency_report = report
            return report

    def emit_interrupt(
        self,
        source: TriggerSource | str,
        t_ns: int | None = None,
    ) -> TriggerEvent:
        """Immediately interrupt disintegration/override and restore live video."""
        validated_source = _validate_source(source)
        with self._lock:
            now_ns = _validate_timestamp_ns(t_ns, self._clock)
            sm = self._state_machine
            mode_before = sm.mode if sm is not None else None
            if sm is not None:
                sm.interrupt_restore(now_ns)
                mode_after = sm.mode
            else:
                mode_after = PipelineMode.LIVE

            if self._active_t_first_emission_ns is None:
                self._active_t_trigger_ns = None
                self._active_source = None

            event = TriggerEvent(
                source=validated_source,
                timestamp_ns=now_ns,
                accepted=True,
                reason="interrupt_restore",
                mode_before=mode_before,
                mode_after=mode_after,
            )
            self._history.append(event)

        self._emit_callback(event)
        return event

    def emit_override(
        self,
        mode: Literal[PipelineMode.INVISIBLE, PipelineMode.PRIVACY_SHUTTER] | str | None,
        t_ns: int | None = None,
        source: TriggerSource | str = TriggerSource.API,
    ) -> TriggerEvent:
        """Immediately apply INVISIBLE or PRIVACY_SHUTTER override (or clear with None)."""
        validated_source = _validate_source(source)
        parsed_mode: PipelineMode | None
        if mode is None:
            parsed_mode = None
        elif isinstance(mode, PipelineMode):
            parsed_mode = mode
        elif isinstance(mode, str):
            parsed_mode = PipelineMode(mode)
        else:
            raise TypeError(f"mode must be PipelineMode, str, or None, got {type(mode).__name__}")

        with self._lock:
            now_ns = _validate_timestamp_ns(t_ns, self._clock)
            sm = self._state_machine
            mode_before = sm.mode if sm is not None else None
            if sm is not None:
                mode_after = sm.set_override(parsed_mode, now_ns)
                sm_last = sm.last_event
                accepted = sm_last.accepted if sm_last is not None else True
                reason = sm_last.reason if sm_last is not None else "override"
            else:
                mode_after = PipelineMode.LIVE if parsed_mode is None else parsed_mode
                accepted = True
                reason = (
                    "override_cleared"
                    if parsed_mode is None
                    else f"override_{parsed_mode.value}"
                )

            if self._active_t_first_emission_ns is None:
                self._active_t_trigger_ns = None
                self._active_source = None

            event = TriggerEvent(
                source=validated_source,
                timestamp_ns=now_ns,
                accepted=accepted,
                reason=reason,
                mode_before=mode_before,
                mode_after=mode_after,
            )
            self._history.append(event)

        self._emit_callback(event)
        return event

    def last_latency_report(self) -> LatencyReport | None:
        """Return the most recent trigger-to-emission latency report."""
        with self._lock:
            return self._last_latency_report

    def history(self) -> tuple[TriggerEvent, ...]:
        """Return immutable snapshot of trigger events recorded by this bus."""
        with self._lock:
            return tuple(self._history)

    @property
    def last_event(self) -> TriggerEvent | None:
        with self._lock:
            return self._history[-1] if self._history else None


__all__ = ["LatencyReport", "TriggerBus"]
