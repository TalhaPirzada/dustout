"""Constant-cadence OutputPacer, privacy shutter card, and zero-leakage gating."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import threading
import time
from typing import Callable, Protocol

import cv2
import numpy as np

from dustout.core.clock import Clock, SystemClock
from dustout.core.config import EffectConfig
from dustout.core.state_machine import ModeStateMachine
from dustout.core.types import PipelineMode
from dustout.pipeline.clean_plate import CleanPlateManager
from dustout.pipeline.frame_source import FrameSource
from dustout.pipeline.ring_buffer import CapturePump, FrameRingBuffer
from dustout.virtualcam.sink import VirtualCameraSink


@lru_cache(maxsize=16)
def _build_slate_card(width: int, height: int, label: str, accent_rgb: tuple[int, int, int]) -> np.ndarray:
    """Build and cache a deterministic dark slate RGB24 card."""
    yy = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    vignette = np.clip(1.0 - 0.25 * (xx * xx + yy * yy), 0.72, 1.0)[..., None]

    base = np.empty((height, width, 3), dtype=np.float32)
    base[..., 0] = 22.0
    base[..., 1] = 26.0
    base[..., 2] = 36.0
    arr = np.ascontiguousarray(np.clip(np.rint(base * vignette), 0.0, 255.0).astype(np.uint8))

    cx, cy = width // 2, max(12, int(round(height * 0.43)))
    r = max(6, int(round(min(width, height) * 0.10)))

    try:
        from PIL import Image, ImageDraw, ImageFont  # type: ignore[import-not-found]

        img = Image.fromarray(arr, mode="RGB")
        draw = ImageDraw.Draw(img)

        # Geometric lock / camera-off emblem
        stroke = max(2, r // 5)
        draw.ellipse(
            [cx - r, cy - r, cx + r, cy + r],
            outline=accent_rgb,
            width=stroke,
        )
        # Inner camera lens rectangle + diagonal slash
        box_w = max(3, int(round(r * 0.58)))
        box_h = max(2, int(round(r * 0.40)))
        draw.rectangle(
            [cx - box_w, cy - box_h, cx + box_w, cy + box_h],
            outline=(210, 218, 232),
            width=max(1, stroke - 1),
        )
        slash_r = int(round(r * 0.72))
        draw.line(
            [(cx - slash_r, cy + slash_r), (cx + slash_r, cy - slash_r)],
            fill=accent_rgb,
            width=stroke,
        )

        # Label text scaled safely for any card dimension
        font = ImageFont.load_default()
        text_y = min(height - 14, cy + r + max(6, height // 16))
        bbox = draw.textbbox((0, 0), label, font=font)
        tw = bbox[2] - bbox[0]
        text_x = max(2, (width - tw) // 2)
        draw.text((text_x, text_y), label, fill=(224, 230, 240), font=font)
        out = np.ascontiguousarray(np.asarray(img, dtype=np.uint8))
    except ImportError:
        cv2.circle(arr, (cx, cy), r, accent_rgb, thickness=max(1, r // 5))
        out = arr

    out.setflags(write=False)
    return out


def render_privacy_shutter_card(width: int, height: int) -> np.ndarray:
    """Render a deterministic dark-slate RGB24 ``PRIVACY SHUTTER`` card."""
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise ValueError(f"width must be positive int, got {width!r}")
    if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
        raise ValueError(f"height must be positive int, got {height!r}")
    return _build_slate_card(width, height, "PRIVACY SHUTTER", (232, 92, 86)).copy()


def _render_waiting_card(width: int, height: int) -> np.ndarray:
    return _build_slate_card(width, height, "WAITING FOR CAMERA", (96, 165, 250)).copy()


@dataclass(frozen=True, slots=True)
class RenderContext:
    """Per-frame rendering context passed by ``OutputPacer`` to a ``FrameRenderer``."""

    mode: PipelineMode
    live_rgb: np.ndarray | None
    clean_rgb: np.ndarray | None
    allow_live_read: bool
    elapsed_s: float
    dt_s: float
    timestamp_ns: int
    clear_particles: bool
    width: int
    height: int


class FrameRenderer(Protocol):
    """Callable frame renderer hook (implemented by Mode 3 particle engine in M4)."""

    def __call__(self, ctx: RenderContext) -> np.ndarray:
        """Render the next RGB24 output frame for ``ctx``."""
        ...


@dataclass(frozen=True, slots=True)
class PacerStats:
    """Snapshot of ``OutputPacer`` execution and pacing telemetry."""

    is_running: bool
    target_fps: float
    frames_rendered: int
    last_pts_ns: int
    last_mode: PipelineMode
    last_render_ms: float
    error_count: int
    last_error: str | None
    measured_fps: float = 0.0


class OutputPacer:
    """Dedicated constant-cadence virtual camera output driver with zero-leakage gating."""

    def __init__(
        self,
        state_machine: ModeStateMachine,
        clean_plate_manager: CleanPlateManager,
        sink: VirtualCameraSink,
        ring_buffer: FrameRingBuffer | None = None,
        frame_source: FrameSource | None = None,
        width: int = 640,
        height: int = 480,
        target_fps: float = 30.0,
        clock: Clock | None = None,
        effect_config: EffectConfig | None = None,
        renderer: FrameRenderer | None = None,
        on_output_frame: Callable[[np.ndarray, PipelineMode, int], None] | None = None,
    ) -> None:
        if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
            raise ValueError(f"width must be positive int, got {width!r}")
        if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
            raise ValueError(f"height must be positive int, got {height!r}")
        if isinstance(target_fps, bool) or not isinstance(target_fps, (int, float)):
            raise TypeError(f"target_fps must be float, got {type(target_fps).__name__}")
        fps_val = float(target_fps)
        if not math.isfinite(fps_val) or fps_val <= 0.0:
            raise ValueError(f"target_fps must be finite and > 0.0, got {target_fps!r}")

        self._state_machine = state_machine
        self._clean_plate_manager = clean_plate_manager
        self._sink = sink
        self._ring_buffer = ring_buffer
        self._frame_source = frame_source
        self._width = width
        self._height = height
        self._target_fps = fps_val
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._effect_config = effect_config
        self._renderer = renderer
        self._on_output_frame = on_output_frame

        self._lock = threading.RLock()
        self._render_lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._retiring_threads: list[threading.Thread] = []
        self._own_pump: CapturePump | None = None
        self._opened_source_here = False
        self._pending_clear_particles = False

        self._last_live_frame: np.ndarray | None = None
        self._last_pts_ns = -1
        self._last_tick_ns: int | None = None
        self._frames_rendered = 0
        self._last_mode = state_machine.mode
        self._last_render_ms = 0.0
        self._error_count = 0
        self._last_error: str | None = None
        self._first_render_wall_ns: int | None = None
        self._last_render_wall_ns: int | None = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return (
                self._thread is not None
                and self._thread.is_alive()
                and not self._stop_event.is_set()
            )

    def set_renderer(self, renderer: FrameRenderer | None) -> None:
        """Hot-swap the ``FrameRenderer`` without restarting the pacer or sink."""
        with self._lock:
            self._renderer = renderer

    def set_effect_config(self, config: EffectConfig | None) -> None:
        """Hot-swap the active ``EffectConfig`` without interrupting streaming."""
        with self._lock:
            self._effect_config = config

    def start(self) -> None:
        """Open the sink once (if closed), start optional capture pump, and start pacer."""
        with self._lock:
            if (
                self._thread is not None
                and self._thread.is_alive()
                and not self._stop_event.is_set()
            ):
                return
            self._retiring_threads = [t for t in self._retiring_threads if t.is_alive()]
            if self._thread is not None and self._thread.is_alive():
                # Keep the old thread's stop_event permanently set so it exits after any
                # single in-flight render_once() call and cannot loop alongside the new thread.
                self._retiring_threads.append(self._thread)
                self._thread = None

            if not self._sink.stats().is_open:
                opened = self._sink.open(self._width, self._height, max(1, int(round(self._target_fps))))
                if not opened:
                    raise RuntimeError(
                        self._sink.stats().last_error or "Failed to open VirtualCameraSink"
                    )

            if self._frame_source is not None:
                caller_ring = self._ring_buffer is not None
                if self._ring_buffer is None:
                    self._ring_buffer = FrameRingBuffer(capacity=4)
                # Duck-typed sources may not expose ``is_open``; treat them as caller-managed.
                source_open = bool(getattr(self._frame_source, "is_open", True))
                if not source_open:
                    self._frame_source.open(
                        width=self._width,
                        height=self._height,
                        fps=max(1, int(round(self._target_fps))),
                    )
                    self._opened_source_here = True
                # When the caller supplies both an already-open source and its own ring
                # buffer, it is already pumping frames; a second pump would double-read.
                if self._opened_source_here or not caller_ring:
                    if self._own_pump is None:
                        self._own_pump = CapturePump(self._frame_source, self._ring_buffer)
                    self._own_pump.start()

            stop_event = threading.Event()
            self._stop_event = stop_event
            self._thread = threading.Thread(
                target=self._run_loop,
                args=(stop_event,),
                name="dustout-output-pacer",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        """Stop the pacer thread, stop owned capture pump, and close sink once."""
        with self._lock:
            stop_event = self._stop_event
            stop_event.set()
            thread = self._thread
            retiring = [t for t in self._retiring_threads if t.is_alive()]

        for old_thread in retiring:
            old_thread.join(timeout=timeout_s)
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_s)

        with self._lock:
            self._retiring_threads = [t for t in self._retiring_threads if t.is_alive()]
            if self._thread is thread and (thread is None or not thread.is_alive()):
                self._thread = None
            self._pending_clear_particles = False
            close_source = self._opened_source_here
            self._opened_source_here = False
            frame_source = self._frame_source
            own_pump = self._own_pump
            self._own_pump = None

        if close_source and frame_source is not None:
            frame_source.close()
        if own_pump is not None:
            own_pump.stop(timeout_s=timeout_s)
        with self._lock:
            if self._sink.stats().is_open:
                self._sink.close()

    def stats(self) -> PacerStats:
        """Return a thread-safe snapshot of pacer telemetry."""
        with self._lock:
            measured_fps = 0.0
            if (
                self._frames_rendered >= 2
                and self._first_render_wall_ns is not None
                and self._last_render_wall_ns is not None
            ):
                elapsed_ns = self._last_render_wall_ns - self._first_render_wall_ns
                if elapsed_ns > 0:
                    measured_fps = float(self._frames_rendered - 1) / (
                        elapsed_ns / 1_000_000_000.0
                    )
            return PacerStats(
                is_running=(
                    self._thread is not None
                    and self._thread.is_alive()
                    and not self._stop_event.is_set()
                ),
                target_fps=self._target_fps,
                frames_rendered=self._frames_rendered,
                last_pts_ns=self._last_pts_ns,
                last_mode=self._last_mode,
                last_render_ms=self._last_render_ms,
                error_count=self._error_count,
                last_error=self._last_error,
                measured_fps=measured_fps,
            )

    def _normalize_rgb(self, arr: np.ndarray) -> np.ndarray:
        if not isinstance(arr, np.ndarray):
            raise TypeError(f"Rendered frame must be numpy.ndarray, got {type(arr).__name__}")
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Rendered frame must have shape (H, W, 3), got {arr.shape}")
        if arr.shape[0] <= 0 or arr.shape[1] <= 0:
            raise ValueError(f"Rendered frame dimensions must be positive, got {arr.shape}")
        if arr.dtype != np.uint8:
            raise ValueError(f"Rendered frame must have dtype uint8, got {arr.dtype}")
        if arr.shape[0] != self._height or arr.shape[1] != self._width:
            arr = cv2.resize(arr, (self._width, self._height), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(arr, dtype=np.uint8)

    def _sync_missing_clean_plate(self, now_ns: int) -> PipelineMode:
        if self._state_machine.has_clean_plate:
            self._state_machine.set_clean_plate_available(False)
        return self._state_machine.on_effect_error("missing_clean_plate", now_ns)

    def _safe_clean_copy(self, clean_rgb: np.ndarray | None) -> np.ndarray | None:
        if clean_rgb is None:
            return None
        if clean_rgb.shape == (self._height, self._width, 3) and clean_rgb.dtype == np.uint8:
            return np.ascontiguousarray(clean_rgb.copy(), dtype=np.uint8)
        return self._normalize_rgb(clean_rgb)

    def render_once(self, now_ns: int | None = None) -> np.ndarray:
        """Advance state machine one step, enforce zero-leakage gate, render, and send."""
        t0 = time.perf_counter_ns()
        resolved_ns = self._clock.now_ns() if now_ns is None else now_ns

        with self._render_lock:
            with self._lock:
                cfg = self._effect_config
                renderer = self._renderer
                on_output = self._on_output_frame
                pts_ns = (
                    resolved_ns
                    if self._last_pts_ns < 0
                    else max(resolved_ns, self._last_pts_ns + 1)
                )
                self._last_pts_ns = pts_ns
                dt_s = (
                    1.0 / self._target_fps
                    if self._last_tick_ns is None
                    else max(0.0, (resolved_ns - self._last_tick_ns) / 1_000_000_000.0)
                )
                self._last_tick_ns = resolved_ns

            dur_s = cfg.effect_duration if cfg is not None else None

            # Snapshot (mode, allow_live, elapsed_s) consistently and accumulate clear_particles.
            mode = self._state_machine.step(resolved_ns, effect_duration=dur_s)
            allow_live = False
            elapsed_s = 0.0
            for _ in range(8):
                if self._state_machine.consume_clear_particles():
                    with self._lock:
                        self._pending_clear_particles = True
                allow_live = self._state_machine.allow_live_frame_read(
                    resolved_ns, effect_duration=dur_s
                )
                elapsed_s = self._state_machine.effect_elapsed_s
                if self._state_machine.mode == mode:
                    break
                mode = self._state_machine.step(resolved_ns, effect_duration=dur_s)
            else:
                if self._state_machine.consume_clear_particles():
                    with self._lock:
                        self._pending_clear_particles = True
                allow_live = self._state_machine.allow_live_frame_read(
                    resolved_ns, effect_duration=dur_s
                )
                elapsed_s = self._state_machine.effect_elapsed_s
                mode = self._state_machine.mode

            with self._lock:
                if renderer is None:
                    self._pending_clear_particles = False
                    clear_particles = False
                else:
                    clear_particles = self._pending_clear_particles

            # Strict zero-leakage gate: NEVER touch ring_buffer or _last_live_frame when allow_live is False.
            live_rgb: np.ndarray | None = None
            if allow_live:
                if self._ring_buffer is not None:
                    frame = self._ring_buffer.pop_latest(timeout_ms=0)
                    if frame is not None:
                        live_rgb = self._normalize_rgb(frame.data)
                        with self._lock:
                            self._last_live_frame = live_rgb
                    else:
                        with self._lock:
                            live_rgb = self._last_live_frame
                else:
                    with self._lock:
                        live_rgb = self._last_live_frame

            raw_clean = self._clean_plate_manager.get_clean_plate(copy=False)
            clean_rgb: np.ndarray | None = None
            if raw_clean is not None:
                clean_rgb = (
                    raw_clean
                    if raw_clean.shape == (self._height, self._width, 3)
                    else self._normalize_rgb(raw_clean)
                )

            try:
                if mode == PipelineMode.PRIVACY_SHUTTER:
                    normalized_out = render_privacy_shutter_card(self._width, self._height)
                elif mode == PipelineMode.INVISIBLE:
                    if clean_rgb is None:
                        mode = self._sync_missing_clean_plate(resolved_ns)
                        normalized_out = render_privacy_shutter_card(self._width, self._height)
                    else:
                        normalized_out = clean_rgb.copy()
                elif mode == PipelineMode.DISINTEGRATED:
                    if clean_rgb is None:
                        mode = self._sync_missing_clean_plate(resolved_ns)
                        normalized_out = render_privacy_shutter_card(self._width, self._height)
                    elif renderer is not None:
                        ctx = RenderContext(
                            mode=mode,
                            live_rgb=None,
                            clean_rgb=clean_rgb,
                            allow_live_read=False,
                            elapsed_s=elapsed_s,
                            dt_s=dt_s,
                            timestamp_ns=resolved_ns,
                            clear_particles=clear_particles,
                            width=self._width,
                            height=self._height,
                        )
                        out_rgb = renderer(ctx)
                        normalized_out = self._normalize_rgb(out_rgb)
                        if clear_particles:
                            with self._lock:
                                self._pending_clear_particles = False
                    else:
                        normalized_out = clean_rgb.copy()
                elif mode == PipelineMode.DISINTEGRATING:
                    if clean_rgb is None:
                        mode = self._sync_missing_clean_plate(resolved_ns)
                        normalized_out = render_privacy_shutter_card(self._width, self._height)
                    elif renderer is not None:
                        ctx = RenderContext(
                            mode=mode,
                            live_rgb=live_rgb if allow_live else None,
                            clean_rgb=clean_rgb,
                            allow_live_read=allow_live,
                            elapsed_s=elapsed_s,
                            dt_s=dt_s,
                            timestamp_ns=resolved_ns,
                            clear_particles=clear_particles,
                            width=self._width,
                            height=self._height,
                        )
                        out_rgb = renderer(ctx)
                        normalized_out = self._normalize_rgb(out_rgb)
                        if clear_particles:
                            with self._lock:
                                self._pending_clear_particles = False
                    else:
                        out_rgb = (
                            live_rgb
                            if (allow_live and live_rgb is not None)
                            else clean_rgb.copy()
                        )
                        normalized_out = self._normalize_rgb(out_rgb)
                else:  # PipelineMode.LIVE
                    if renderer is not None and (live_rgb is not None or clear_particles):
                        ctx = RenderContext(
                            mode=mode,
                            live_rgb=live_rgb,
                            clean_rgb=clean_rgb,
                            allow_live_read=allow_live,
                            elapsed_s=0.0,
                            dt_s=dt_s,
                            timestamp_ns=resolved_ns,
                            clear_particles=clear_particles,
                            width=self._width,
                            height=self._height,
                        )
                        out_rgb = renderer(ctx)
                        normalized_out = self._normalize_rgb(out_rgb)
                        if clear_particles:
                            with self._lock:
                                self._pending_clear_particles = False
                    else:
                        out_rgb = (
                            live_rgb
                            if live_rgb is not None
                            else _render_waiting_card(self._width, self._height)
                        )
                        normalized_out = self._normalize_rgb(out_rgb)
            except Exception as exc:  # noqa: BLE001
                err_msg = str(exc) or type(exc).__name__
                with self._lock:
                    self._error_count += 1
                    self._last_error = err_msg
                mode = self._state_machine.on_effect_error(err_msg, resolved_ns)
                if self._state_machine.consume_clear_particles():
                    with self._lock:
                        self._pending_clear_particles = True
                if mode == PipelineMode.INVISIBLE and clean_rgb is not None:
                    normalized_out = clean_rgb.copy()
                else:
                    if mode == PipelineMode.INVISIBLE and clean_rgb is None:
                        mode = self._sync_missing_clean_plate(resolved_ns)
                    normalized_out = render_privacy_shutter_card(self._width, self._height)

            # Post-render zero-leakage gate: re-verify override/gate immediately before sink.send()
            # so a concurrent set_override() or effect completion during rendering never leaks.
            if mode in {
                PipelineMode.LIVE,
                PipelineMode.DISINTEGRATING,
                PipelineMode.DISINTEGRATED,
                PipelineMode.INVISIBLE,
            }:
                check_ns = self._clock.now_ns() if now_ns is None else resolved_ns
                cur_mode = self._state_machine.mode
                if mode in {PipelineMode.LIVE, PipelineMode.DISINTEGRATING}:
                    cur_allow = self._state_machine.allow_live_frame_read(
                        check_ns, effect_duration=dur_s
                    )
                    gate_tripped = cur_mode != mode or not cur_allow
                else:
                    cur_allow = False
                    gate_tripped = cur_mode != mode

                if gate_tripped:
                    if self._state_machine.consume_clear_particles():
                        with self._lock:
                            self._pending_clear_particles = True
                    if cur_mode == PipelineMode.PRIVACY_SHUTTER:
                        mode = cur_mode
                        normalized_out = render_privacy_shutter_card(self._width, self._height)
                    elif mode in {PipelineMode.LIVE, PipelineMode.DISINTEGRATING} and (
                        cur_mode in {PipelineMode.INVISIBLE, PipelineMode.DISINTEGRATED}
                        or not cur_allow
                    ):
                        latest_clean = self._safe_clean_copy(
                            self._clean_plate_manager.get_clean_plate(copy=False)
                        )
                        if latest_clean is not None:
                            mode = (
                                PipelineMode.DISINTEGRATED
                                if cur_mode == PipelineMode.DISINTEGRATING and not cur_allow
                                else cur_mode
                            )
                            normalized_out = latest_clean
                        else:
                            mode = self._sync_missing_clean_plate(check_ns)
                            normalized_out = render_privacy_shutter_card(self._width, self._height)
                    elif (
                        mode == PipelineMode.DISINTEGRATED
                        and cur_mode == PipelineMode.INVISIBLE
                    ):
                        latest_clean = self._safe_clean_copy(
                            self._clean_plate_manager.get_clean_plate(copy=False)
                        )
                        if latest_clean is not None:
                            mode = cur_mode
                            normalized_out = latest_clean
                        else:
                            mode = self._sync_missing_clean_plate(check_ns)
                            normalized_out = render_privacy_shutter_card(self._width, self._height)
                    elif mode in {PipelineMode.LIVE, PipelineMode.DISINTEGRATING}:
                        mode = cur_mode

            if self._sink.stats().is_open:
                self._sink.send(normalized_out, pts_ns)

            now_wall_ns = time.monotonic_ns()
            render_ms = float(time.perf_counter_ns() - t0) / 1_000_000.0
            with self._lock:
                if self._first_render_wall_ns is None:
                    self._first_render_wall_ns = now_wall_ns
                self._last_render_wall_ns = now_wall_ns
                self._frames_rendered += 1
                self._last_mode = mode
                self._last_render_ms = render_ms

            if on_output is not None:
                on_output(normalized_out, mode, pts_ns)

            return normalized_out

    def _run_loop(self, stop_event: threading.Event) -> None:
        period_ns = max(1, int(round(1_000_000_000.0 / self._target_fps)))
        next_deadline_ns = time.monotonic_ns()

        while not stop_event.is_set():
            self.render_once()
            if stop_event.is_set():
                break
            next_deadline_ns += period_ns
            now_ns = time.monotonic_ns()
            if now_ns - next_deadline_ns > 2 * period_ns:
                next_deadline_ns = now_ns + period_ns
            remaining_ns = next_deadline_ns - now_ns
            if remaining_ns > 0:
                stop_event.wait(timeout=float(remaining_ns) / 1_000_000_000.0)


__all__ = [
    "FrameRenderer",
    "OutputPacer",
    "PacerStats",
    "RenderContext",
    "render_privacy_shutter_card",
]
