"""DustoutRuntime: wires camera, segmentation, particles, pacer, virtual camera and triggers."""

from __future__ import annotations

import base64
import logging
import threading
import time
from pathlib import Path
from typing import Any, ClassVar

import cv2
import numpy as np

from dustout import __version__
from dustout.app.settings import load_settings, save_setting
from dustout.core.clock import SystemClock
from dustout.core.config import EffectConfig
from dustout.core.state_machine import ModeStateMachine
from dustout.core.types import PipelineMode, TriggerEvent, TriggerSource
from dustout.gestures import Gesture, GestureWorker, create_hand_detector
from dustout.particles import HardwareDegradationMonitor, ParticleEngine
from dustout.pipeline import (
    Camera,
    CleanPlateManager,
    FrameRingBuffer,
    FrameSource,
    LiveCameraSource,
    OutputPacer,
    RenderContext,
    SyntheticPersonSource,
    list_cameras,
    pick_camera,
    probe_camera_permission,
    usable_cameras,
)
from dustout.pipeline.live_background import (
    LiveBackgroundModel,
    LiveBackgroundWorker,
    TapFrameSource,
    default_person_segmenter,
    fit_image_to_frame,
)
from dustout.segmentation import ForegroundSegmenter
from dustout.triggers import PermissionReport, PermissionStatus, PermissionStatusProvider, TriggerBus
from dustout.virtualcam import VirtualCameraSink, create_virtual_cam_sink

log = logging.getLogger("dustout.app")

OVERRIDE_MODES: dict[str, PipelineMode] = {
    PipelineMode.INVISIBLE.value: PipelineMode.INVISIBLE,
    PipelineMode.PRIVACY_SHUTTER.value: PipelineMode.PRIVACY_SHUTTER,
}

_PERMISSION_CACHE_S = 2.0
_CLEAN_PLATE_FRAMES = 5
_CLEAN_PLATE_TIMEOUT_S = 1.5
_CAMERA_STALLED_NS = 2_000_000_000

BACKGROUND_LIVE = "live"
BACKGROUND_IMAGE = "image"
BACKGROUND_CAPTURE = "capture"
BACKGROUND_MODES = (BACKGROUND_LIVE, BACKGROUND_IMAGE, BACKGROUND_CAPTURE)
"""How the "empty room" behind you is produced.

* ``live``: no capture needed. A person model finds you in every frame and you are removed
  from the live video; everything else in the room stays live.
* ``image``: a picture you choose replaces the whole frame once you have vanished.
* ``capture``: a photo of the empty room, taken while you step out of frame (the original mode).
"""


class CleanPlateUnavailableError(RuntimeError):
    """Raised when no camera frames arrive in time to capture a clean plate."""


class BackgroundUnavailableError(RuntimeError):
    """Raised when a background mode cannot be used (no person model, or no image yet)."""


class CameraUnavailableError(RuntimeError):
    """Raised when a camera can't be chosen: not connected, in use, or a test picture is shown."""


def _resolve_source(source: str | FrameSource, seed: int) -> tuple[FrameSource, str]:
    if not isinstance(source, str):
        return source, type(source).__name__
    key = source.strip().lower()
    if key == "synthetic":
        return SyntheticPersonSource(seed=seed), "synthetic"
    if key in {"camera", "live"}:
        return LiveCameraSource(camera_lister=list_cameras), "camera"
    raise ValueError(f"Unknown frame source {source!r}; expected 'synthetic' or 'camera'")


def _resolve_sink(sink: str | VirtualCameraSink) -> VirtualCameraSink:
    if isinstance(sink, str):
        return create_virtual_cam_sink(sink)
    return sink


class DustoutRuntime:
    """One live Dustout pipeline. Only one runtime streams per process at a time.

    A process owns at most one camera and one virtual camera, so starting a runtime
    stops whichever runtime was active before it.
    """

    _active: ClassVar[DustoutRuntime | None] = None
    _active_lock: ClassVar[threading.Lock] = threading.Lock()

    def __init__(
        self,
        *,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        source: str | FrameSource = "synthetic",
        sink: str | VirtualCameraSink = "loopback",
        permission_provider: PermissionStatusProvider | None = None,
        config: EffectConfig | None = None,
        enable_audio: bool = False,
        enable_hotkeys: bool = False,
        seed: int = 42,
        idle_timeout_s: float | None = None,
        background: str = BACKGROUND_CAPTURE,
        background_image: np.ndarray | None = None,
        person_segmenter: Any | None = None,
        background_image_path: str | Path | None = None,
        room_path: str | Path | None = None,
        enable_gestures: bool = False,
        hand_detector: Any | None = None,
        settings_path: str | Path | None = None,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self._lock = threading.RLock()
        # Held while the camera is swapped, which can take seconds. Always taken before _lock.
        self._camera_lock = threading.Lock()
        self._config = (config or EffectConfig()).with_updates()

        self.clock = SystemClock()
        self.state_machine = ModeStateMachine(
            clock=self.clock, effect_duration=self._config.effect_duration, has_clean_plate=False
        )
        self.clean_plate = CleanPlateManager(state_machine=self.state_machine, clock=self.clock)
        self.ring = FrameRingBuffer(capacity=4)
        inner_source, self.source_kind = _resolve_source(source, seed)
        self._settings_path = Path(settings_path) if settings_path else None
        saved = load_settings(self._settings_path).get("camera")
        self._saved_camera: dict[str, Any] | None = saved if isinstance(saved, dict) else None
        if isinstance(inner_source, LiveCameraSource) and self._saved_camera is not None:
            inner_source.camera_id = self._saved_camera.get("id")
        # Tapping the source lets the live-background worker see every captured frame.
        self.source = TapFrameSource(inner_source)
        self.sink = _resolve_sink(sink)
        self.segmenter = ForegroundSegmenter()
        self.engine = ParticleEngine(self.width, self.height, seed=seed, config=self._config)
        self.monitor = HardwareDegradationMonitor(target_fps=float(self.fps))
        self.bus = TriggerBus(state_machine=self.state_machine, clock=self.clock, config=self._config)
        self.permissions = permission_provider or PermissionStatusProvider()

        self.pacer = OutputPacer(
            state_machine=self.state_machine,
            clean_plate_manager=self.clean_plate,
            sink=self.sink,
            ring_buffer=self.ring,
            frame_source=self.source,
            width=self.width,
            height=self.height,
            target_fps=float(self.fps),
            clock=self.clock,
            effect_config=self._config,
            renderer=self._render,
            on_output_frame=self._on_output,
        )

        self._enable_audio = bool(enable_audio)
        self._enable_hotkeys = bool(enable_hotkeys)
        self._audio_stream: Any = None
        self._snap_detector: Any = None
        self._hotkeys: Any = None
        self._gestures: GestureWorker | None = None
        self._gesture_error: str | None = None
        if enable_gestures:
            detector = hand_detector if hand_detector is not None else create_hand_detector()
            if detector.is_available():
                self._gestures = GestureWorker(
                    self.source, detector, self._on_gesture, enabled=self._config.gesture_enabled
                )
            else:
                self._gesture_error = detector.last_error or "Hand gestures are unavailable"
        self._started = False
        self._version = 0
        self._engine_trigger_ns: int | None = None
        self._last_metrics: Any = None
        self._last_output: np.ndarray | None = None
        self._perm_cache: tuple[float, PermissionReport] | None = None
        self._last_error: str | None = None
        # Lazily started pipelines (tests, embedded use) stop after this long without any
        # API request or preview client, so abandoned apps don't keep streaming.
        self._idle_timeout_s = idle_timeout_s
        self._last_activity = time.monotonic()
        self._preview_clients = 0
        self._idle_stopping = False

        # Background ("empty room") handling.
        self._person_segmenter = person_segmenter
        self._person_segmenter_desc = "custom person segmenter" if person_segmenter is not None else None
        self._bg_worker: LiveBackgroundWorker | None = None
        self._background_mode = BACKGROUND_CAPTURE
        self._custom_image: np.ndarray | None = None
        self._captured_plate: np.ndarray | None = None
        self._background_image_path = Path(background_image_path) if background_image_path else None
        self._room_path = Path(room_path) if room_path else None
        if background_image is not None:
            self._custom_image = fit_image_to_frame(background_image, self.width, self.height)
        self.set_background_mode(background)

    # ------------------------------------------------------------------ lifecycle
    @property
    def is_running(self) -> bool:
        return self._started and self.pacer.is_running

    def touch(self) -> None:
        """Record API activity (resets the idle timeout)."""
        self._last_activity = time.monotonic()

    def preview_client(self, delta: int) -> None:
        with self._lock:
            self._preview_clients = max(0, self._preview_clients + delta)
        self.touch()

    def _check_idle(self) -> None:
        timeout = self._idle_timeout_s
        if (
            timeout is None
            or self._idle_stopping
            or self._preview_clients > 0
            or time.monotonic() - self._last_activity < timeout
        ):
            return
        self._idle_stopping = True

        def _stop() -> None:
            try:
                self.stop()
            finally:
                self._idle_stopping = False

        threading.Thread(target=_stop, name="dustout-idle-stop", daemon=True).start()

    def ensure_started(self) -> None:
        """Start streaming if not already running (idempotent)."""
        self.touch()
        if self.is_running:
            return
        with DustoutRuntime._active_lock:
            previous = DustoutRuntime._active
            if previous is not None and previous is not self:
                previous.stop()
            with self._lock:
                if not self.is_running:
                    self.pacer.start()
                    self._started = True
                    self._start_triggers()
                    self._sync_background_worker()
                    if self._gestures is not None:
                        self._gestures.start()
            DustoutRuntime._active = self

    def stop(self) -> None:
        """Stop streaming, triggers and the virtual camera (idempotent)."""
        if self._gestures is not None:
            # Before taking the lock: a gesture that is firing right now needs it to finish.
            self._gestures.stop()
        with self._camera_lock, self._lock:
            self._stop_triggers()
            self._stop_background_worker()
            if self._started:
                self.pacer.stop(timeout_s=2.0)
                self._started = False
        if DustoutRuntime._active is self:
            DustoutRuntime._active = None

    def _start_triggers(self) -> None:
        if self._enable_hotkeys and self._hotkeys is None:
            try:
                from dustout.triggers import HotkeyManager, bind_trigger_bus

                manager = HotkeyManager(clock=self.clock)
                results = bind_trigger_bus(manager, self.bus)
                manager.start()
                self._hotkeys = manager
                failed = sorted(action for action, ok in results.items() if not ok)
                if failed:
                    self._last_error = (
                        f"hotkeys already in use by another app: {', '.join(failed)}"
                    )
            except Exception as exc:  # noqa: BLE001 - hotkeys are optional
                self._last_error = f"hotkeys unavailable: {exc}"
                log.warning(self._last_error)
        if self._enable_audio and self._audio_stream is None:
            self._start_audio()

    def _start_audio(self) -> None:
        mic = self.permissions.microphone_status()
        if mic.status != PermissionStatus.GRANTED:
            self._last_error = mic.limitation_message or "microphone unavailable"
            return
        try:
            from dustout.audio import SnapDetector, create_audio_stream

            detector = SnapDetector()
            detector.set_sensitivity(self._config.snap_sensitivity)
            detector.set_enabled(self._config.snap_enabled)
            stream = create_audio_stream("auto", clock=self.clock)

            def _on_chunk(samples: np.ndarray, sample_rate: int, timestamp_ns: int) -> None:
                event = detector.process_chunk(samples, sample_rate, timestamp_ns)
                if event is not None and self.state_machine.mode == PipelineMode.LIVE:
                    self.bus.emit_trigger(TriggerSource.SNAP, int(event.timestamp_ns))
                    self._bump()

            if stream.start(_on_chunk):
                self._audio_stream = stream
                self._snap_detector = detector
            else:
                self._last_error = "microphone stream failed to start"
        except Exception as exc:  # noqa: BLE001 - snap trigger is optional
            self._last_error = f"snap detection unavailable: {exc}"
            log.warning(self._last_error)

    def _expected_gesture(self) -> Gesture | None:
        """The gesture that would do something in the current mode."""
        sm = self.state_machine
        if sm.mode == PipelineMode.LIVE:
            return Gesture.OPEN_PALM
        # A shutter you chose yourself stays until you lift it yourself. One that came up
        # because no background was ready can be lifted by hand.
        if sm.mode == PipelineMode.PRIVACY_SHUTTER and sm.last_error_reason is None:
            return None
        return Gesture.CALL_ME

    def _on_gesture(self, gesture: Gesture) -> None:
        """Open palm makes you disappear; "call me" brings you back."""
        if gesture is not self._expected_gesture():
            return
        if gesture is Gesture.OPEN_PALM:
            self.bus.emit_trigger(TriggerSource.GESTURE)
        else:
            self.bus.emit_interrupt(TriggerSource.GESTURE)
        self._bump()

    def _stop_triggers(self) -> None:
        if self._hotkeys is not None:
            try:
                self._hotkeys.unregister_all()
                self._hotkeys.stop()
            finally:
                self._hotkeys = None
        if self._audio_stream is not None:
            try:
                self._audio_stream.stop()
            finally:
                self._audio_stream = None
                self._snap_detector = None

    # ------------------------------------------------------------------ rendering
    def _render(self, ctx: RenderContext) -> np.ndarray:
        engine = self.engine
        if ctx.clear_particles:
            engine.reset()
            self._engine_trigger_ns = None
        t_trigger = self.state_machine.t_trigger_ns
        if (
            ctx.mode == PipelineMode.DISINTEGRATING
            and t_trigger is not None
            and t_trigger != self._engine_trigger_ns
        ):
            engine.set_config(self.config)
            engine.trigger(t_trigger / 1e9)
            self._engine_trigger_ns = t_trigger

        t0 = time.perf_counter()
        soft_mask: np.ndarray | None = None
        edge_dist: np.ndarray | None = None
        live_rgb = ctx.live_rgb if ctx.allow_live_read else None
        if engine.is_triggered and live_rgb is not None and ctx.clean_rgb is not None:
            worker = self._bg_worker
            if worker is not None and self._background_mode != BACKGROUND_CAPTURE:
                latest = worker.latest_mask()
                if latest is not None:
                    soft_mask, edge_dist = latest
                    live_rgb = self._crossfade_to_plate(live_rgb, ctx.clean_rgb, soft_mask, ctx.elapsed_s)
            else:
                mask = self.segmenter.segment(live_rgb, ctx.clean_rgb, engine.tier)
                soft_mask, edge_dist = mask.soft_mask, mask.edge_distance
        out, metrics = engine.step_and_render(
            live_rgb=live_rgb,
            clean_rgb=ctx.clean_rgb,
            soft_mask=soft_mask,
            edge_dist=edge_dist,
            dt=ctx.dt_s,
            elapsed=ctx.elapsed_s,
            allow_live_read=ctx.allow_live_read,
        )
        if metrics.emitted_this_frame and metrics.first_emission_timestamp_ns:
            self.bus.record_first_emission(
                metrics.first_emission_timestamp_ns, particle_count=metrics.active_particles
            )
        if engine.is_triggered:
            tier = self.monitor.record_frame_time((time.perf_counter() - t0) * 1000.0)
            if tier != engine.tier:
                engine.force_tier(tier)
        self._last_metrics = metrics
        self._check_idle()
        return out

    def _crossfade_to_plate(
        self, live_rgb: np.ndarray, plate_rgb: np.ndarray, soft_mask: np.ndarray, elapsed_s: float
    ) -> np.ndarray:
        """Fade the room (not you) from live video to what replaces it as you dissolve.

        That is your picture, or the live room, which may be softly out of focus.
        """
        duration = max(self.config.effect_duration, 1e-3)
        f = float(np.clip(elapsed_s / duration, 0.0, 1.0))
        if f <= 0.0:
            return live_rgb
        w_img = (f * (1.0 - np.clip(soft_mask, 0.0, 1.0))).astype(np.float32)
        return cv2.blendLinear(plate_rgb, live_rgb, w_img, 1.0 - w_img)

    def _on_output(self, frame: np.ndarray, mode: PipelineMode, pts_ns: int) -> None:
        del mode, pts_ns
        self._last_output = frame

    # ------------------------------------------------------------------ controls
    def _bump(self) -> None:
        with self._lock:
            self._version += 1

    @property
    def config(self) -> EffectConfig:
        with self._lock:
            return self._config

    def update_config(self, updates: dict[str, Any]) -> EffectConfig:
        """Validate and apply a partial config update (raises ValueError/TypeError)."""
        self.touch()
        with self._lock:
            new_cfg = self._config.with_updates(**updates)
            self._config = new_cfg
            self.engine.set_config(new_cfg)
            self.pacer.set_effect_config(new_cfg)
            if self._snap_detector is not None:
                self._snap_detector.set_sensitivity(new_cfg.snap_sensitivity)
                self._snap_detector.set_enabled(new_cfg.snap_enabled)
            if self._gestures is not None:
                self._gestures.set_enabled(new_cfg.gesture_enabled)
            self._version += 1
            return new_cfg

    def trigger(self, source: TriggerSource = TriggerSource.UI) -> TriggerEvent:
        self.ensure_started()
        event = self.bus.emit_trigger(source)
        self._bump()
        return event

    def restore(self, source: TriggerSource = TriggerSource.UI) -> TriggerEvent:
        self.ensure_started()
        event = self.bus.emit_interrupt(source)
        self._bump()
        return event

    def override(self, mode: str | None, source: TriggerSource = TriggerSource.UI) -> TriggerEvent:
        if mode is not None and mode not in OVERRIDE_MODES:
            raise ValueError(f"mode must be one of {sorted(OVERRIDE_MODES)} or null, got {mode!r}")
        self.ensure_started()
        event = self.bus.emit_override(OVERRIDE_MODES[mode] if mode else None, source=source)
        self._bump()
        return event

    def capture_clean_plate(self) -> None:
        """Average a few distinct recent camera frames into the clean plate.

        Step out of frame first: the clean plate must show the empty room.
        """
        self.ensure_started()
        frames = []
        seen: set[int] = set()
        deadline = time.monotonic() + _CLEAN_PLATE_TIMEOUT_S
        while len(frames) < _CLEAN_PLATE_FRAMES and time.monotonic() < deadline:
            frame = self.source.latest() or self.ring.peek_latest()
            if frame is not None and frame.seq not in seen:
                seen.add(frame.seq)
                frames.append(frame)
            else:
                time.sleep(0.01)
        if not frames:
            raise CleanPlateUnavailableError("No camera frames available to capture a clean plate")
        with self._lock:
            self._stop_background_worker()
            self._background_mode = BACKGROUND_CAPTURE
            record = self.clean_plate.capture_from_frames(frames)
            self._captured_plate = record.data
        self._bump()

    # ------------------------------------------------------------------ camera
    def cameras(self) -> dict[str, Any]:
        """The cameras to choose from, the one chosen (``None``: automatic) and the one in use."""
        source = self.source.inner
        if not isinstance(source, LiveCameraSource):
            return {"available": False, "cameras": [], "selected": None, "active": None}
        found = source.list_cameras()
        chosen = [{"id": c.id, "name": c.name, "kind": c.kind} for c in usable_cameras(found or [])]
        selected = source.camera_id
        if selected is not None and all(c["id"] != selected for c in chosen):
            name = (self._saved_camera or {}).get("name") or "Saved camera"
            chosen.append({"id": selected, "name": name, "kind": "webcam", "connected": False})
        active = source.camera
        return {
            "available": found is not None,
            "cameras": chosen,
            "selected": selected,
            "active": active.id if active is not None else None,
        }

    def set_camera(self, camera_id: str | None) -> None:
        """Use another camera from now on. ``None`` picks the best one that is connected."""
        self.touch()
        source = self.source.inner
        if not isinstance(source, LiveCameraSource):
            raise CameraUnavailableError("Dustout is showing a test picture, not a camera")
        with self._camera_lock:
            found = source.list_cameras() or []
            choices = {c.id: c for c in usable_cameras(found)}
            if camera_id is not None and camera_id not in choices:
                raise CameraUnavailableError("That camera isn't connected")
            previous = source.camera_id
            source.camera_id = camera_id
            if self._started and not self._is_showing(pick_camera(found, camera_id)):
                if not self._reopen_camera():
                    problem = source.last_error or "The camera could not be opened"
                    source.camera_id = previous
                    self._reopen_camera()
                    self._bump()
                    raise CameraUnavailableError(problem)
            chosen = choices.get(camera_id) if camera_id is not None else None
            self._saved_camera = {"id": chosen.id, "name": chosen.name} if chosen is not None else None
            save_setting(self._settings_path, "camera", self._saved_camera)
        self._bump()

    def _is_showing(self, camera: Camera | None) -> bool:
        """Whether ``camera`` is the one in use and still sends pictures."""
        source, frame = self.source.inner, self.source.latest()
        active = source.camera if isinstance(source, LiveCameraSource) else None
        if camera is None or active is None or active.id != camera.id or frame is None:
            return False
        return self.clock.now_ns() - frame.timestamp_ns < _CAMERA_STALLED_NS

    def _reopen_camera(self) -> bool:
        """Open the chosen camera and forget the view of the last one (holds the camera lock)."""
        with self._lock:
            self._stop_background_worker()
            self._bg_worker = None  # what it learned belongs to the other camera
        opened = self.source.open(self.width, self.height, self.fps)
        self.source.forget_latest()
        self.ring.clear()
        with self._lock:
            self._captured_plate = None
            self.set_background_mode(self._background_mode)
        return opened

    # ------------------------------------------------------------------ background modes
    @property
    def background_mode(self) -> str:
        return self._background_mode

    def _resolve_person_segmenter(self) -> Any | None:
        if self._person_segmenter is None and self._person_segmenter_desc is None:
            self._person_segmenter, self._person_segmenter_desc = default_person_segmenter()
        return self._person_segmenter

    def background_availability(self) -> dict[str, bool]:
        has_model = self._resolve_person_segmenter() is not None
        return {
            BACKGROUND_LIVE: has_model,
            BACKGROUND_IMAGE: has_model and self._custom_image is not None,
            BACKGROUND_CAPTURE: True,
        }

    def set_background_mode(self, mode: str) -> str:
        """Switch how the empty room is produced (see ``BACKGROUND_MODES``)."""
        self.touch()
        key = str(mode).strip().lower()
        if key not in BACKGROUND_MODES:
            raise ValueError(f"background mode must be one of {list(BACKGROUND_MODES)}, got {mode!r}")
        if key in (BACKGROUND_LIVE, BACKGROUND_IMAGE) and self._resolve_person_segmenter() is None:
            raise BackgroundUnavailableError(
                f"{key!r} background needs person detection: {self._person_segmenter_desc}. "
                "Use 'capture' (photo of the empty room) instead."
            )
        if key == BACKGROUND_IMAGE and self._custom_image is None:
            raise BackgroundUnavailableError("Upload a background image first")
        with self._lock:
            self._stop_background_worker()
            self._background_mode = key
            if key == BACKGROUND_CAPTURE:
                if self._captured_plate is not None:
                    self.clean_plate.set_plate(self._captured_plate)
                else:
                    self.clean_plate.clear()
            elif key == BACKGROUND_IMAGE:
                assert self._custom_image is not None
                self.clean_plate.set_plate(self._custom_image)
            else:
                # The live room is published by the worker as soon as it has seen a frame.
                self.clean_plate.clear()
            if self._started:
                self._sync_background_worker()
            self._version += 1
        return key

    def set_background_image(self, image_rgb: np.ndarray, *, activate: bool = True) -> None:
        """Use ``image_rgb`` (any size; cover-fitted to the output) as the empty room."""
        fitted = fit_image_to_frame(np.asarray(image_rgb, dtype=np.uint8), self.width, self.height)
        with self._lock:
            self._custom_image = fitted
            path = self._background_image_path
            if path is not None:
                try:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(path), cv2.cvtColor(fitted, cv2.COLOR_RGB2BGR))
                except OSError as exc:  # noqa: PERF203 - persisting is best effort
                    self._last_error = f"could not save background image: {exc}"
        if activate:
            self.set_background_mode(BACKGROUND_IMAGE)
        else:
            self._bump()

    def _sync_background_worker(self) -> None:
        """Run the person-removal worker in live and image modes (caller holds the lock)."""
        if self._background_mode == BACKGROUND_CAPTURE:
            self._stop_background_worker()
            return
        segmenter = self._resolve_person_segmenter()
        if segmenter is None:
            return
        if self._bg_worker is None:
            model = LiveBackgroundModel(self.width, self.height, segmenter)
            self._bg_worker = LiveBackgroundWorker(
                self.source, self.clean_plate, model, room_path=self._room_path
            )
        self._bg_worker.set_publish_plate(self._background_mode == BACKGROUND_LIVE)
        self._bg_worker.start()

    def _stop_background_worker(self) -> None:
        if self._bg_worker is not None:
            self._bg_worker.stop()

    # ------------------------------------------------------------------ status
    def change_token(self) -> tuple[int, str]:
        with self._lock:
            return self._version, str(self.state_machine.mode)

    def permission_report(self) -> PermissionReport:
        now = time.monotonic()
        cached = self._perm_cache
        if cached is not None and now - cached[0] < _PERMISSION_CACHE_S:
            return cached[1]
        report = self.permissions.check_all()
        self._perm_cache = (now, report)
        return report

    def preview_jpeg_b64(self, max_width: int = 480) -> str | None:
        """Latest virtual-camera output frame as a base64 JPEG (what viewers see)."""
        frame = self._last_output
        if frame is None:
            return None
        h, w = frame.shape[:2]
        if w > max_width:
            frame = cv2.resize(frame, (max_width, int(round(h * max_width / w))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 75])
        return base64.b64encode(buf.tobytes()).decode("ascii") if ok else None

    def _background_state(self) -> dict[str, Any]:
        worker = self._bg_worker
        active = worker is not None and worker.is_running
        return {
            "mode": self._background_mode,
            "available": self.background_availability(),
            "person_detection": self._person_segmenter_desc,
            "has_custom_image": self._custom_image is not None,
            "ready": self.clean_plate.has_clean_plate,
            "worker_running": active,
            "room_seen": round(worker.model.room_seen, 2) if active and worker else 0.0,
            "process_ms": round(worker.process_ms, 1) if active and worker else 0.0,
            "last_error": worker.last_error if worker is not None else None,
        }

    def gesture_state(self) -> dict[str, Any]:
        """Whether gestures are watched for, which one would act now, and how far it is held."""
        worker = self._gestures
        expected = self._expected_gesture()
        current = worker.current if worker is not None else None
        holding = current is not None and expected is not None and current.gesture is expected
        return {
            "listening": worker is not None and worker.is_listening,
            "expected": str(expected) if expected else None,
            "progress": round(current.progress, 2) if holding else 0.0,
            "holding": holding,
            "error": worker.last_error if worker is not None else self._gesture_error,
        }

    def state(self) -> dict[str, Any]:
        """JSON-safe snapshot of mode, controls, effect telemetry and diagnostics.

        Never contains audio samples or camera pixels.
        """
        self.touch()
        sm = self.state_machine
        metrics = self._last_metrics
        report = self.permission_report()
        vstats = self.sink.stats()
        pstats = self.pacer.stats()
        last_event = sm.last_event
        cam = probe_camera_permission() if self.source_kind == "camera" else None
        source = self.source.inner
        in_use = source.camera if isinstance(source, LiveCameraSource) else None
        return {
            "version": __version__,
            "mode": str(sm.mode),
            "has_clean_plate": self.clean_plate.has_clean_plate,
            "background": self._background_state(),
            "config": self.config.to_dict(),
            "effect": {
                "elapsed_s": round(sm.effect_elapsed_s, 4),
                "active_particles": int(metrics.active_particles) if metrics else 0,
                "render_ms": round(float(metrics.render_ms), 3) if metrics else 0.0,
                "backend": str(metrics.active_backend) if metrics else "cpu",
                "quality_tier": str(self.engine.tier),
            },
            "permissions": report.to_dict(),
            "limitations": report.summary_messages(),
            "camera": {
                "source": self.source_kind,
                "permission": cam.state if cam else "fixture",
                "detail": cam.detail if cam else "Synthetic test-pattern camera",
                "name": in_use.name if in_use is not None else None,
                "last_error": source.last_error if isinstance(source, LiveCameraSource) else None,
            },
            "virtualcam": {
                "backend": vstats.backend,
                "is_open": vstats.is_open,
                "problem": self.sink.problem,
                "frames_sent": vstats.frames_sent,
                "reopen_count": vstats.reopen_count,
                "disconnect_count": vstats.disconnect_count,
                "measured_fps": round(vstats.measured_fps, 2),
            },
            "pacer": {
                "running": pstats.is_running,
                "measured_fps": round(pstats.measured_fps, 2),
                "error_count": pstats.error_count,
                "last_error": pstats.last_error,
            },
            "triggers": {
                "snap_listening": self._audio_stream is not None,
                "hotkeys_active": self._hotkeys is not None,
                "gestures": self.gesture_state(),
                "last_event": (
                    {
                        "source": str(last_event.source),
                        "accepted": last_event.accepted,
                        "reason": last_event.reason,
                    }
                    if last_event is not None
                    else None
                ),
                "last_error": self._last_error,
            },
        }


__all__ = [
    "BACKGROUND_MODES",
    "BackgroundUnavailableError",
    "CameraUnavailableError",
    "CleanPlateUnavailableError",
    "DustoutRuntime",
    "OVERRIDE_MODES",
]
