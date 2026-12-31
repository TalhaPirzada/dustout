"""Unit tests for Dustout — Milestone M2 deliverables."""

from __future__ import annotations

from enum import Enum
import json
from pathlib import Path
import plistlib
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from dustout.core import (
    EffectConfig,
    FixedClock,
    Frame,
    ModeStateMachine,
    PipelineMode,
    TriggerSource,
)
from dustout.pipeline import (
    CameraPermissionStatus,
    CapturePump,
    CleanPlateManager,
    FixtureFrameSource,
    FrameRingBuffer,
    LiveCameraSource,
    OutputPacer,
    RenderContext,
    SyntheticPersonSource,
    VideoFixtureSource,
    probe_camera_permission,
    request_camera_permission,
    render_privacy_shutter_card,
)
from dustout.virtualcam import (
    CMIODeviceInfo,
    FrameSequenceRecorderSink,
    LoopbackVirtualCamSink,
    ObsMacVirtualCamSink,
    VirtualCamDeviceStatus,
    VirtualCameraSink,
    VirtualCamStats,
    WinVirtualCamSink,
    create_virtual_cam_sink,
    enumerate_cmio_devices,
    probe_obs_mac_status,
    probe_win_vcam_status,
)


def _generate_clean_room_plate(width: int = 160, height: int = 120, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    nx = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    ny = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    plate = np.empty((height, width, 3), dtype=np.float32)
    plate[..., 0] = 210.0 - 30.0 * nx
    plate[..., 1] = 200.0 - 25.0 * ny
    plate[..., 2] = 190.0 - 15.0 * (nx + ny) * 0.5
    plate += rng.normal(0.0, 3.0, size=(height, width, 1)).astype(np.float32)
    plate[int(height * 0.8) :, :] = np.array([120.0, 88.0, 62.0], dtype=np.float32)
    return np.ascontiguousarray(np.clip(np.rint(plate), 0.0, 255.0).astype(np.uint8))


def _write_mp4_file(frames_rgb: list[np.ndarray], out_path: Path, fps: int = 30) -> Path:
    h, w, _ = frames_rgb[0].shape
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (w, h))
    assert writer.isOpened()
    try:
        for frame in frames_rgb:
            writer.write(frame[:, :, ::-1])
    finally:
        writer.release()
    return out_path


def _make_frame(seq: int, ts_ns: int, color: tuple[int, int, int], w: int = 160, h: int = 120) -> Frame:
    arr = np.empty((h, w, 3), dtype=np.uint8)
    arr[..., 0] = color[0]
    arr[..., 1] = color[1]
    arr[..., 2] = color[2]
    return Frame(data=arr, timestamp_ns=ts_ns, seq=seq, source_id="test")


# ---------------------------------------------------------------------------
# 1. Non-Blocking Camera Ingestion, Ring Buffer & FrameSources (F01, F18)
# ---------------------------------------------------------------------------


def test_ring_buffer_overwrite_latest_and_nonblocking_empty() -> None:
    with pytest.raises(ValueError):
        FrameRingBuffer(capacity=0)
    with pytest.raises(TypeError):
        FrameRingBuffer(capacity=True)  # type: ignore[arg-type]

    buf = FrameRingBuffer(capacity=3)
    assert len(buf) == 0
    assert buf.latest() is None
    assert buf.peek_latest() is None
    assert buf.pop_latest(timeout_ms=0) is None
    assert buf.get_latest(timeout_ms=0) is None

    for i in range(6):
        assert buf.push(_make_frame(seq=i, ts_ns=(i + 1) * 1000, color=(i, i, i))) is True

    stats = buf.stats()
    assert len(buf) == 3
    assert stats.capacity == 3
    assert stats.total_pushed == 6
    assert stats.total_dropped == 3
    assert stats.last_seq == 5

    peeked = buf.latest()
    assert peeked is not None and peeked.seq == 5
    assert len(buf) == 3

    popped = buf.pop_latest(timeout_ms=0)
    assert popped is not None and popped.seq == 5
    assert len(buf) == 0
    after_pop = buf.stats()
    assert after_pop.total_popped == 1
    assert after_pop.total_dropped == 5  # 3 overwritten + 2 stale skipped on pop_latest

    buf.push(_make_frame(seq=6, ts_ns=7000, color=(1, 2, 3)))
    buf.clear()
    assert len(buf) == 0


def test_ring_buffer_concurrent_producer_consumer_stress() -> None:
    buf = FrameRingBuffer(capacity=4)
    stop_event = threading.Event()
    errors: list[BaseException] = []
    consumed: list[int] = []

    def producer() -> None:
        try:
            for seq in range(400):
                arr = np.full((32, 32, 3), seq % 256, dtype=np.uint8)
                buf.push(Frame(data=arr, timestamp_ns=seq * 1000, seq=seq, source_id="stress"))
                if seq % 20 == 0:
                    time.sleep(0.0005)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            stop_event.set()

    def consumer() -> None:
        try:
            last_seq = -1
            while not stop_event.is_set() or len(buf) > 0:
                frame = buf.pop_latest(timeout_ms=5)
                if frame is not None:
                    # Verify no torn frames (uniform fill per frame)
                    val = int(frame.data[0, 0, 0])
                    assert np.all(frame.data == val)
                    assert frame.seq >= last_seq
                    last_seq = frame.seq
                    consumed.append(frame.seq)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t_prod = threading.Thread(target=producer)
    t_cons = threading.Thread(target=consumer)
    t_prod.start()
    t_cons.start()
    t_prod.join(timeout=5.0)
    t_cons.join(timeout=5.0)

    assert not errors
    assert len(consumed) > 0
    assert buf.stats().total_pushed == 400


def test_slow_camera_source_never_blocks_output_pacer_above_24fps() -> None:
    clean = _generate_clean_room_plate(160, 120, seed=7)
    source = SyntheticPersonSource(seed=7, read_delay_s=0.14)
    sm = ModeStateMachine(has_clean_plate=True)
    clean_mgr = CleanPlateManager(state_machine=sm)
    clean_mgr.capture_from_frames([clean])
    sink = LoopbackVirtualCamSink(max_history=200)

    pacer = OutputPacer(
        state_machine=sm,
        clean_plate_manager=clean_mgr,
        sink=sink,
        frame_source=source,
        width=160,
        height=120,
        target_fps=30.0,
    )

    pacer.start()
    try:
        time.sleep(0.65)
    finally:
        pacer.stop(timeout_s=2.0)

    sink_stats = sink.stats()
    pacer_stats = pacer.stats()
    assert sink_stats.reopen_count == 0
    assert sink_stats.disconnect_count == 0
    assert sink_stats.frames_sent >= 14
    assert sink_stats.measured_fps >= 24.0
    assert pacer_stats.measured_fps >= 24.0


def test_fixture_sources_video_synthetic_zero_frames_and_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        VideoFixtureSource(tmp_path / "does_not_exist.mp4")

    with pytest.raises(FileNotFoundError):
        FixtureFrameSource(path=tmp_path / "missing.mp4")

    # Zero-frame synthetic source boundary test
    zero_src = SyntheticPersonSource(max_frames=0)
    assert zero_src.open(160, 120, 30) is True
    assert zero_src.read(timeout_ms=10) is None
    zero_src.close()

    # Deterministic synthetic source + capability inspection
    clock = FixedClock(initial_ns=5_000_000)
    syn_a = FixtureFrameSource(seed=11, motion_mode="sway", clock=clock, max_frames=3)
    syn_b = FixtureFrameSource(seed=11, motion_mode="sway", clock=FixedClock(initial_ns=5_000_000), max_frames=3)
    assert syn_a.open(160, 120, 30)
    assert syn_b.open(160, 120, 30)
    caps = syn_a.capabilities()
    assert caps.width == 160 and caps.height == 120 and caps.fps == 30.0
    assert caps.is_live is False

    f_a0 = syn_a.read()
    f_b0 = syn_b.read()
    assert f_a0 is not None and f_b0 is not None
    assert f_a0.shape == (120, 160, 3)
    assert np.array_equal(f_a0.data, f_b0.data)
    assert syn_a.read() is not None
    assert syn_a.read() is not None
    assert syn_a.read() is None  # max_frames=3 exhausted
    syn_a.close()
    syn_b.close()

    # Real MP4 VideoFixtureSource via write_video_file
    mp4_frames = [
        _make_frame(i, i * 1000, (30 + i * 20, 80, 180), w=160, h=120).data
        for i in range(6)
    ]
    mp4_path = _write_mp4_file(mp4_frames, tmp_path / "sample.mp4", fps=30)
    vid_src = FixtureFrameSource(path=mp4_path, loop=True)
    with vid_src:
        assert vid_src.open(160, 120, 30) is True
        vcaps = vid_src.capabilities()
        assert vcaps.backend == "video_fixture"
        assert vcaps.width == 160 and vcaps.height == 120
        read_seq = [vid_src.read() for _ in range(8)]  # verifies looping past 6 frames
        assert all(f is not None and f.shape == (120, 160, 3) for f in read_seq)


def test_live_camera_source_tcc_guard_and_mocked_bgr_to_rgb(monkeypatch: pytest.MonkeyPatch) -> None:
    # Real probe must never crash or raise regardless of host TCC status
    host_perm = probe_camera_permission()
    assert isinstance(host_perm, CameraPermissionStatus)
    assert host_perm.state in {
        "granted",
        "denied",
        "restricted",
        "not_determined",
        "unavailable",
        "fixture",
    }

    # TCC denied -> VideoCapture factory MUST NOT be invoked
    called = False

    def fail_if_called(idx: int, backend: int) -> Any:
        nonlocal called
        called = True
        return None

    denied_cam = LiveCameraSource(
        device_index=0,
        permission_prober=lambda: CameraPermissionStatus("denied", 0, "denied by test"),
        capture_factory=fail_if_called,
    )
    assert denied_cam.open(640, 480, 30) is False
    assert called is False
    assert denied_cam.capabilities().permission_state == "denied"
    assert denied_cam.capabilities().last_error is not None

    # Mocked granted camera returning BGR pixels (B=10, G=20, R=240)
    class FakeCap:
        def __init__(self) -> None:
            self.opened = True
            self.props: dict[int, float] = {}

        def isOpened(self) -> bool:  # noqa: N802
            return self.opened

        def set(self, prop: int, val: float) -> bool:
            self.props[prop] = val
            return True

        def read(self) -> tuple[bool, np.ndarray]:
            bgr = np.zeros((100, 120, 3), dtype=np.uint8)
            bgr[..., 0] = 10   # B
            bgr[..., 1] = 20   # G
            bgr[..., 2] = 240  # R
            return True, bgr

        def release(self) -> None:
            self.opened = False

    fake_cap = FakeCap()
    clock = FixedClock(initial_ns=1_000_000)
    granted_cam = LiveCameraSource(
        device_index=0,
        clock=clock,
        permission_prober=lambda: CameraPermissionStatus("granted", 1, "ok"),
        capture_factory=lambda idx, backend: fake_cap,
    )
    assert granted_cam.open(160, 120, 30) is True
    frame = granted_cam.read()
    assert frame is not None
    assert frame.shape == (120, 160, 3)
    # BGR(10, 20, 240) -> RGB(240, 20, 10)
    assert tuple(int(v) for v in frame.data[60, 80]) == (240, 20, 10)
    assert frame.timestamp_ns == 1_000_000
    assert frame.seq == 0
    granted_cam.close()
    assert granted_cam.is_open is False


def test_request_camera_permission_asks_once_and_waits_for_the_answer() -> None:
    def ask(states: list[str], timeout_s: float = 5.0) -> tuple[str, int]:
        prompts: list[int] = []
        last = states[-1]

        def prober() -> CameraPermissionStatus:
            return CameraPermissionStatus(states.pop(0) if states else last, 1, "")  # type: ignore[arg-type]

        status = request_camera_permission(
            timeout_s, prober=prober, show_prompt=lambda: prompts.append(1), poll_s=0.001
        )
        return status.state, len(prompts)

    assert ask(["granted"]) == ("granted", 0)
    assert ask(["denied"]) == ("denied", 0)  # macOS never asks twice
    assert ask(["not_determined", "not_determined", "not_determined", "granted"]) == ("granted", 1)
    assert ask(["not_determined", "not_determined", "denied"]) == ("denied", 1)
    assert ask(["not_determined"], timeout_s=0.02) == ("not_determined", 1)


def test_capture_pump_handles_source_errors_without_crashing() -> None:
    class FlakySource(SyntheticPersonSource):
        def read(self, timeout_ms: int = 100) -> Frame | None:
            raise RuntimeError("transient read error")

    src = FlakySource()
    src.open(64, 64, 30)
    buf = FrameRingBuffer(capacity=2)
    seen_errors: list[str] = []
    pump = CapturePump(src, buf, on_error=lambda exc: seen_errors.append(str(exc)))
    pump.start()
    time.sleep(0.05)
    pump.stop(timeout_s=1.0)
    src.close()

    assert len(seen_errors) >= 1
    assert pump.last_error == "transient read error"
    assert len(buf) == 0


# ---------------------------------------------------------------------------
# 2. CleanPlateManager: Capture, Noise Averaging, Validation & State Sync (F02)
# ---------------------------------------------------------------------------


def test_clean_plate_averaging_alignment_and_validation() -> None:
    base = _generate_clean_room_plate(160, 120, seed=99)
    rng = np.random.default_rng(1234)

    # Create 16 noisy frames with zero-mean Gaussian noise (sigma=8)
    noisy_frames: list[np.ndarray] = []
    for _ in range(16):
        noise = rng.normal(0.0, 8.0, size=base.shape)
        noisy = np.clip(np.rint(base.astype(np.float32) + noise), 0.0, 255.0).astype(np.uint8)
        noisy_frames.append(noisy)

    single_mae = float(np.mean(np.abs(noisy_frames[0].astype(np.float32) - base.astype(np.float32))))

    clock = FixedClock(initial_ns=42_000)
    sm = ModeStateMachine(clock=clock, has_clean_plate=False)
    mgr = CleanPlateManager(state_machine=sm, clock=clock)
    assert mgr.has_clean_plate is False
    assert sm.has_clean_plate is False

    plate_rec = mgr.capture_from_frames(noisy_frames)
    assert mgr.has_clean_plate is True
    assert sm.has_clean_plate is True
    assert plate_rec.frame_count == 16
    assert plate_rec.captured_at_ns == 42_000
    assert plate_rec.data.flags.writeable is False

    avg_mae = float(np.mean(np.abs(plate_rec.data.astype(np.float32) - base.astype(np.float32))))
    assert avg_mae < single_mae * 0.45
    assert avg_mae <= 2.2

    # Writable copy & shape checks
    copied = mgr.get_clean_plate(copy=True)
    assert copied is not None and copied.flags.writeable is True
    assert mgr.matches_shape(base) is True
    assert mgr.matches_shape((120, 160, 3)) is True
    assert mgr.matches_shape((120, 160)) is True
    assert mgr.matches_shape(np.zeros((240, 320, 3), dtype=np.uint8)) is False
    assert mgr.matches_shape((120, 160, 4)) is False

    # Phase-correlation alignment path on small 2px jitter
    shifted = np.roll(base, shift=(0, 2), axis=(0, 1))
    aligned_rec = mgr.capture_from_frames([base, shifted], align=True)
    assert aligned_rec.alignment_applied is True

    # Invalid inputs rejected
    with pytest.raises(ValueError):
        mgr.capture_from_frames([])
    with pytest.raises(ValueError):
        mgr.capture_from_frames([np.full((120, 160, 3), np.nan, dtype=np.float32)])
    with pytest.raises(ValueError):
        mgr.capture_from_frames([np.zeros((120, 160, 4), dtype=np.uint8)])
    with pytest.raises(ValueError):
        mgr.capture_from_frames([base, np.zeros((100, 100, 3), dtype=np.uint8)])
    with pytest.raises(TypeError):
        mgr.capture_from_frames(["not_an_array"])  # type: ignore[list-item]

    # Clear updates state machine
    mgr.clear()
    assert mgr.has_clean_plate is False
    assert sm.has_clean_plate is False


def test_clean_plate_capture_from_source() -> None:
    src = SyntheticPersonSource(seed=5, include_empty_lead_frames=5, max_frames=5)
    src.open(160, 120, 30)
    mgr = CleanPlateManager()
    rec = mgr.capture_from_source(src, num_frames=4, timeout_ms=50)
    src.close()
    assert rec.frame_count == 4
    assert rec.shape == (120, 160, 3)


# ---------------------------------------------------------------------------
# 3. Continuous VirtualCameraSink & OutputPacer (F03)
# ---------------------------------------------------------------------------


def test_loopback_sink_validation_defensive_copy_and_continuity() -> None:
    sink = LoopbackVirtualCamSink()  # zero-arg constructor required by E2E harness
    assert sink.probe_status().ready is True
    assert sink.open(160, 120, 30) is True
    # Idempotent re-open with identical params does NOT increment reopen_count
    assert sink.open(160, 120, 30) is True
    assert sink.stats().reopen_count == 0

    buf = np.full((120, 160, 3), 77, dtype=np.uint8)
    assert sink.send(buf, 1000) is True
    buf[:] = 0  # mutate caller buffer after send
    latest = sink.latest()
    assert latest is not None and latest[0] == 1000
    assert np.all(latest[1] == 77)

    # Validation checks
    with pytest.raises(ValueError):
        sink.send(np.zeros((100, 160, 3), dtype=np.uint8), 2000)
    with pytest.raises(ValueError):
        sink.send(np.zeros((120, 160, 3), dtype=np.float32), 2000)
    with pytest.raises(ValueError):
        sink.send(np.zeros((120, 160, 3), dtype=np.uint8), -1)

    sink.simulate_disconnect("cable_unplugged")
    assert sink.stats().is_open is False
    assert sink.stats().disconnect_count == 1
    assert sink.send(buf, 3000) is False

    # Re-open increments reopen_count
    assert sink.open(160, 120, 30) is True
    assert sink.stats().reopen_count == 1
    sink.close()


def test_pacer_continuous_virtualcam_across_all_mode_transitions() -> None:
    clean = _generate_clean_room_plate(160, 120, seed=12)
    clock = FixedClock(initial_ns=1_000_000_000)
    sm = ModeStateMachine(clock=clock, effect_duration=0.5, has_clean_plate=True)
    clean_mgr = CleanPlateManager(state_machine=sm, clock=clock)
    clean_mgr.capture_from_frames([clean])
    ring = FrameRingBuffer(capacity=4)
    sink = LoopbackVirtualCamSink(max_history=100)

    def push_live(seq: int) -> None:
        ring.push(_make_frame(seq, clock.now_ns(), (20, 200, 40), w=160, h=120))

    pacer = OutputPacer(
        state_machine=sm,
        clean_plate_manager=clean_mgr,
        sink=sink,
        ring_buffer=ring,
        width=160,
        height=120,
        target_fps=30.0,
        clock=clock,
    )

    sink.open(160, 120, 30)
    step_ns = 33_333_333

    # LIVE -> DISINTEGRATING -> DISINTEGRATED -> interrupt_restore -> LIVE -> INVISIBLE -> PRIVACY_SHUTTER -> LIVE
    push_live(0)
    pacer.render_once()
    assert sink.stats().is_open is True

    assert sm.trigger_disintegration(clock.now_ns(), TriggerSource.UI) is True
    for seq in range(1, 6):
        clock.advance_ns(step_ns)
        push_live(seq)
        pacer.render_once()
        assert sink.stats().is_open is True

    # Advance past 0.5s -> DISINTEGRATED
    clock.advance_ns(600_000_000)
    pacer.render_once()
    assert sm.mode == PipelineMode.DISINTEGRATED
    assert sink.stats().is_open is True

    # Interrupt -> LIVE
    clock.advance_ns(step_ns)
    push_live(10)
    sm.interrupt_restore(clock.now_ns())
    pacer.render_once()
    assert sm.mode == PipelineMode.LIVE

    # Overrides
    clock.advance_ns(step_ns)
    sm.set_override(PipelineMode.INVISIBLE, clock.now_ns())
    pacer.render_once()
    assert sm.mode == PipelineMode.INVISIBLE

    clock.advance_ns(step_ns)
    sm.set_override(PipelineMode.PRIVACY_SHUTTER, clock.now_ns())
    pacer.render_once()
    assert sm.mode == PipelineMode.PRIVACY_SHUTTER

    clock.advance_ns(step_ns)
    push_live(11)
    sm.set_override(None, clock.now_ns())
    pacer.render_once()
    assert sm.mode == PipelineMode.LIVE

    stats = sink.stats()
    assert stats.is_open is True
    assert stats.reopen_count == 0
    assert stats.disconnect_count == 0
    assert stats.frames_sent == 11
    sink.close()


def test_frame_sequence_recorder_sink_png_manifest_and_video(tmp_path: Path) -> None:
    inner = LoopbackVirtualCamSink(max_history=20)
    out_dir = tmp_path / "rec"
    rec = FrameSequenceRecorderSink(
        output_dir=out_dir,
        inner=inner,
        write_pngs=True,
        write_video=True,
    )
    assert rec.open(128, 96, 30) is True
    for idx in range(4):
        frame = np.full((96, 128, 3), idx * 50, dtype=np.uint8)
        assert rec.send(frame, (idx + 1) * 33_333_333) is True
    rec.close()

    assert inner.stats().reopen_count == 0
    assert inner.stats().disconnect_count == 0
    assert inner.stats().frames_sent == 4
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["frames_sent"] == 4
    assert len(manifest["frames"]) == 4
    for idx in range(4):
        png_path = out_dir / f"frame_{idx:06d}.png"
        assert png_path.is_file()
        decoded = cv2.imread(str(png_path))
        assert decoded is not None and decoded.shape == (96, 128, 3)
    assert (out_dir / "output.mp4").is_file()


# ---------------------------------------------------------------------------
# 4. Zero Live-Frame Leakage & Instant Overrides / Error Fallback (F10, F17)
# ---------------------------------------------------------------------------


def test_zero_live_frame_leakage_and_instant_restore_and_error_fallback() -> None:
    w, h = 160, 120
    clean = _generate_clean_room_plate(w, h, seed=21)
    magenta = (255, 0, 255)
    shutter_ref = render_privacy_shutter_card(w, h)
    # Deterministic shutter card check
    assert shutter_ref.shape == (h, w, 3)
    assert shutter_ref.dtype == np.uint8
    assert np.array_equal(shutter_ref, render_privacy_shutter_card(w, h))

    class SpyRingBuffer(FrameRingBuffer):
        def __init__(self) -> None:
            super().__init__(capacity=4)
            self.pop_calls = 0

        def pop_latest(self, timeout_ms: int = 0) -> Frame | None:
            self.pop_calls += 1
            return super().pop_latest(timeout_ms=timeout_ms)

    clock = FixedClock(initial_ns=1_000_000_000)
    sm = ModeStateMachine(clock=clock, effect_duration=0.3, has_clean_plate=True)
    clean_mgr = CleanPlateManager(state_machine=sm, clock=clock)
    clean_mgr.capture_from_frames([clean])
    spy_ring = SpyRingBuffer()
    sink = LoopbackVirtualCamSink(max_history=50)

    seen_contexts: list[RenderContext] = []
    raise_on_render = False

    def spy_renderer(ctx: RenderContext) -> np.ndarray:
        seen_contexts.append(ctx)
        if raise_on_render:
            raise RuntimeError("gpu shader failure")
        if ctx.mode == PipelineMode.DISINTEGRATING and ctx.live_rgb is not None:
            return ctx.live_rgb.copy()
        if ctx.mode == PipelineMode.LIVE and ctx.live_rgb is not None:
            return ctx.live_rgb.copy()
        assert ctx.clean_rgb is not None
        return ctx.clean_rgb.copy()

    pacer = OutputPacer(
        state_machine=sm,
        clean_plate_manager=clean_mgr,
        sink=sink,
        ring_buffer=spy_ring,
        width=w,
        height=h,
        target_fps=30.0,
        clock=clock,
        effect_config=EffectConfig(effect_duration=0.5),
        renderer=spy_renderer,
    )
    sink.open(w, h, 30)

    # 1. LIVE frame emits magenta sentinel
    spy_ring.push(_make_frame(0, clock.now_ns(), magenta, w=w, h=h))
    out_live = pacer.render_once()
    assert int(out_live[10, 10, 0]) == 255 and int(out_live[10, 10, 1]) == 0 and int(out_live[10, 10, 2]) == 255

    # 2. INVISIBLE override: zero pop_latest calls, exact clean plate output
    clock.advance_ns(33_000_000)
    spy_ring.push(_make_frame(1, clock.now_ns(), magenta, w=w, h=h))
    pops_before = spy_ring.pop_calls
    sm.set_override(PipelineMode.INVISIBLE, clock.now_ns())
    out_inv = pacer.render_once()
    assert spy_ring.pop_calls == pops_before
    assert np.array_equal(out_inv, clean)

    # 3. PRIVACY_SHUTTER override: zero pop_latest calls, exact shutter card
    clock.advance_ns(33_000_000)
    spy_ring.push(_make_frame(2, clock.now_ns(), magenta, w=w, h=h))
    pops_before = spy_ring.pop_calls
    sm.set_override(PipelineMode.PRIVACY_SHUTTER, clock.now_ns())
    out_shutter = pacer.render_once()
    assert spy_ring.pop_calls == pops_before
    assert np.array_equal(out_shutter, shutter_ref)

    # Return to LIVE -> trigger disintegration -> complete past effect_duration
    clock.advance_ns(33_000_000)
    sm.set_override(None, clock.now_ns())
    spy_ring.push(_make_frame(3, clock.now_ns(), magenta, w=w, h=h))
    pacer.render_once()

    assert sm.trigger_disintegration(clock.now_ns(), TriggerSource.SNAP) is True
    clock.advance_ns(600_000_000)  # > EffectConfig(effect_duration=0.5)
    spy_ring.push(_make_frame(4, clock.now_ns(), magenta, w=w, h=h))
    pops_before = spy_ring.pop_calls
    seen_contexts.clear()
    out_done = pacer.render_once()

    # 4. DISINTEGRATED: zero pop_latest calls, live_rgb=None, allow_live_read=False, zero magenta leakage
    assert sm.mode == PipelineMode.DISINTEGRATED
    assert spy_ring.pop_calls == pops_before
    assert len(seen_contexts) == 1
    assert seen_contexts[0].live_rgb is None
    assert seen_contexts[0].allow_live_read is False
    assert np.array_equal(out_done, clean)

    # 5. Instant interrupt_restore -> clear_particles=True and LIVE magenta on very next frame
    clock.advance_ns(33_000_000)
    spy_ring.push(_make_frame(5, clock.now_ns(), magenta, w=w, h=h))
    sm.interrupt_restore(clock.now_ns())
    seen_contexts.clear()
    out_restored = pacer.render_once()
    assert sm.mode == PipelineMode.LIVE
    assert seen_contexts[0].clear_particles is True
    assert tuple(int(v) for v in out_restored[10, 10]) == magenta

    # 6. Renderer exception mid-disintegration -> instant INVISIBLE fallback (clean plate), zero sink reopen
    clock.advance_ns(33_000_000)
    assert sm.trigger_disintegration(clock.now_ns(), TriggerSource.HOTKEY) is True
    raise_on_render = True
    clock.advance_ns(33_000_000)
    out_err = pacer.render_once()
    assert sm.mode == PipelineMode.INVISIBLE
    assert pacer.stats().error_count == 1
    assert np.array_equal(out_err, clean)

    # 7. Without clean plate, renderer error / PRIVACY_SHUTTER degrades to shutter card
    clean_mgr.clear()
    out_no_plate = pacer.render_once()
    assert sm.mode == PipelineMode.PRIVACY_SHUTTER
    assert np.array_equal(out_no_plate, shutter_ref)

    assert sink.stats().reopen_count == 0
    assert sink.stats().disconnect_count == 0
    sink.close()


# ---------------------------------------------------------------------------
# 5. Cross-Platform Virtual Cam Adapters (ObsMacVirtualCamSink & WinVirtualCamSink)
# ---------------------------------------------------------------------------


def _make_fake_pyvirtualcam(fail_on_send: bool = False) -> tuple[Any, list[dict[str, Any]]]:
    instances: list[dict[str, Any]] = []

    class FakePixelFormat(Enum):
        RGB = "RGB"

    class FakeCamera:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.sent: list[np.ndarray] = []
            self.closed = False
            instances.append({"cam": self, "kwargs": kwargs})

        def send(self, frame: np.ndarray) -> None:
            if fail_on_send:
                raise OSError("virtual cam pipe broken")
            self.sent.append(frame.copy())

        def close(self) -> None:
            self.closed = True

    mod = SimpleNamespace(PixelFormat=FakePixelFormat, Camera=FakeCamera)
    return mod, instances


def test_obs_mac_probe_and_sink_real_and_mocked(tmp_path: Path) -> None:
    # Real host read-only probe must succeed cleanly without raising
    host_status = probe_obs_mac_status()
    assert isinstance(host_status, VirtualCamDeviceStatus)
    assert host_status.backend == "obs_mac"
    assert isinstance(enumerate_cmio_devices(), list)

    # Mocked non-macOS platform
    non_mac = probe_obs_mac_status(platform="linux")
    assert non_mac.available is False and non_mac.ready is False

    # Mocked db.plist: activated_waiting_for_user vs activated_enabled
    plist_path = tmp_path / "db.plist"
    plist_path.write_bytes(
        plistlib.dumps(
            {
                "extensions": [
                    {
                        "identifier": "com.obsproject.obs-studio.mac-camera-extension",
                        "state": "activated_waiting_for_user",
                    }
                ]
            }
        )
    )
    fake_pvc, instances = _make_fake_pyvirtualcam()

    waiting_status = probe_obs_mac_status(
        platform="darwin",
        sys_ext_plist_path=plist_path,
        dal_plugin_path=tmp_path / "no_dal.plugin",
        obs_app_path=tmp_path,
        cmio_enumerator=lambda: [],
        pyvirtualcam_module=fake_pvc,
    )
    assert waiting_status.available is True
    assert waiting_status.ready is False
    assert "activated_waiting_for_user" in (waiting_status.limitation_reason or "")

    plist_path.write_bytes(
        plistlib.dumps(
            {
                "extensions": [
                    {
                        "identifier": "com.obsproject.obs-studio.mac-camera-extension",
                        "state": "activated_enabled",
                    }
                ]
            }
        )
    )
    ready_status = probe_obs_mac_status(
        platform="darwin",
        sys_ext_plist_path=plist_path,
        dal_plugin_path=tmp_path / "no_dal.plugin",
        obs_app_path=tmp_path,
        cmio_enumerator=lambda: [
            CMIODeviceInfo(object_id=42, name="OBS Virtual Camera", uid="7626645E-4425-469E-9D8B-97E0FA59AC75")
        ],
        pyvirtualcam_module=fake_pvc,
    )
    assert ready_status.ready is True
    assert ready_status.device_name == "OBS Virtual Camera"

    sink = ObsMacVirtualCamSink(
        pyvirtualcam_module=fake_pvc,
        status_prober=lambda: ready_status,
    )
    assert sink.open(320, 240, 30) is True
    assert len(instances) == 1
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    assert sink.send(frame, 1000) is True
    assert sink.stats().reopen_count == 0
    assert sink.stats().disconnect_count == 0
    sink.close()

    # Send failure increments disconnect_count
    err_pvc, _ = _make_fake_pyvirtualcam(fail_on_send=True)
    err_sink = ObsMacVirtualCamSink(
        pyvirtualcam_module=err_pvc,
        status_prober=lambda: ready_status,
    )
    assert err_sink.open(320, 240, 30) is True
    assert err_sink.send(frame, 1000) is False
    assert err_sink.stats().disconnect_count == 1
    assert err_sink.stats().is_open is False


def test_win_vcam_importable_on_macos_and_mocked_win32_parity() -> None:
    if sys.platform != "win32":
        non_win = probe_win_vcam_status()
        assert non_win.backend == "win_vcam"
        assert non_win.available is False
        assert non_win.ready is False
        assert "Windows" in (non_win.limitation_reason or "")

    # Mocked win32 without driver
    missing_drv = probe_win_vcam_status(
        platform="win32",
        registry_probe=lambda _key: False,
        pyvirtualcam_module=None,
    )
    assert missing_drv.available is False and missing_drv.ready is False

    # Mocked win32 ready
    fake_pvc, instances = _make_fake_pyvirtualcam()
    ready_win = probe_win_vcam_status(
        platform="win32",
        registry_probe=lambda key: "A3FCE0F5" in key,
        pyvirtualcam_module=fake_pvc,
    )
    assert ready_win.available is True
    assert ready_win.ready is True
    assert ready_win.device_name == "OBS Virtual Camera"

    win_sink = WinVirtualCamSink(
        pyvirtualcam_module=fake_pvc,
        status_prober=lambda: ready_win,
        platform_override="win32",
    )
    assert win_sink.open(320, 240, 30) is True
    assert len(instances) == 1
    frame = np.full((240, 320, 3), 12, dtype=np.uint8)
    assert win_sink.send(frame, 1000) is True
    assert win_sink.stats().reopen_count == 0
    assert win_sink.stats().disconnect_count == 0
    win_sink.close()

    # Factory test
    auto_sink = create_virtual_cam_sink("loopback")
    assert isinstance(auto_sink, VirtualCameraSink)
    assert isinstance(auto_sink, LoopbackVirtualCamSink)
    assert isinstance(VirtualCamStats(False, 0, 0, 0), VirtualCamStats)


# ---------------------------------------------------------------------------
# 6. Iteration 2 Regression Tests (Exception Safety, Atomicity, Teardown)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("start_mode", "bad_return"),
    [
        (PipelineMode.DISINTEGRATING, None),
        (PipelineMode.LIVE, np.zeros((64, 64, 4), dtype=np.uint8)),
        (PipelineMode.LIVE, None),
        (PipelineMode.DISINTEGRATED, np.zeros((64, 64), dtype=np.uint8)),
        (PipelineMode.DISINTEGRATING, np.zeros((64, 64, 3), dtype=np.float32)),
        (PipelineMode.LIVE, "not_an_array"),
    ],
)
def test_pacer_invalid_renderer_output_never_crashes_run_loop(
    start_mode: PipelineMode,
    bad_return: Any,
) -> None:
    w, h = 64, 64
    clean = _generate_clean_room_plate(w, h, seed=31)
    sm = ModeStateMachine(has_clean_plate=True, effect_duration=0.2)
    clean_mgr = CleanPlateManager(state_machine=sm)
    clean_mgr.capture_from_frames([clean])
    ring = FrameRingBuffer(capacity=2)
    ring.push(_make_frame(0, 1_000_000, (10, 200, 30), w=w, h=h))
    sink = LoopbackVirtualCamSink(max_history=50)

    if start_mode == PipelineMode.DISINTEGRATING:
        assert sm.trigger_disintegration(source=TriggerSource.UI) is True
    elif start_mode == PipelineMode.DISINTEGRATED:
        t0 = 1_000_000_000
        assert sm.trigger_disintegration(t_ns=t0, source=TriggerSource.UI) is True
        sm.step(t_ns=t0 + 500_000_000)
        assert sm.mode == PipelineMode.DISINTEGRATED

    pacer = OutputPacer(
        state_machine=sm,
        clean_plate_manager=clean_mgr,
        sink=sink,
        ring_buffer=ring,
        width=w,
        height=h,
        target_fps=30.0,
        renderer=lambda _ctx: bad_return,  # type: ignore[arg-type,return-value]
    )
    pacer.start()
    try:
        time.sleep(0.18)
        stats = pacer.stats()
        assert stats.is_running is True
        assert stats.frames_rendered >= 2
        assert stats.error_count >= 1
        assert stats.last_error is not None
        assert sm.mode == PipelineMode.INVISIBLE
    finally:
        pacer.stop(timeout_s=2.0)

    assert sink.stats().reopen_count == 0
    assert sink.stats().disconnect_count == 0
    latest = sink.latest()
    assert latest is not None
    assert np.array_equal(latest[1], clean)


def test_pacer_preserves_clear_particles_across_interleavings_and_missing_live_frame() -> None:
    w, h = 64, 64
    clean = _generate_clean_room_plate(w, h, seed=41)
    clock = FixedClock(initial_ns=1_000_000_000)

    class InterleavingStateMachine(ModeStateMachine):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.hook_after_first_step = False
            self._fired = False

        def step(
            self,
            t_ns: int | None = None,
            effect_duration: float | None = None,
        ) -> PipelineMode:
            mode = super().step(t_ns, effect_duration=effect_duration)
            if self.hook_after_first_step and not self._fired:
                self._fired = True
                # Simulate concurrent interrupt_restore() right between step() and consume_clear_particles()
                self.interrupt_restore(t_ns)
            return mode

    # 1. Interleaving during INVISIBLE -> interrupt_restore() must deliver clear_particles=True & allow_live_read=True
    sm1 = InterleavingStateMachine(clock=clock, has_clean_plate=True)
    clean_mgr1 = CleanPlateManager(state_machine=sm1, clock=clock)
    clean_mgr1.capture_from_frames([clean])
    sm1.set_override(PipelineMode.INVISIBLE, clock.now_ns())
    sm1.consume_clear_particles()  # clear initial override flag
    sm1.hook_after_first_step = True

    seen1: list[RenderContext] = []
    sink1 = LoopbackVirtualCamSink(max_history=20)
    pacer1 = OutputPacer(
        state_machine=sm1,
        clean_plate_manager=clean_mgr1,
        sink=sink1,
        width=w,
        height=h,
        clock=clock,
        renderer=lambda ctx: seen1.append(ctx) or clean.copy(),
    )
    sink1.open(w, h, 30)
    pacer1.render_once()
    assert len(seen1) == 1
    assert seen1[0].mode == PipelineMode.LIVE
    assert seen1[0].clear_particles is True
    assert seen1[0].allow_live_read is True  # also delivered even when live_rgb is None!
    assert seen1[0].live_rgb is None
    sink1.close()

    # 2. Interleaving during DISINTEGRATING -> interrupt_restore() must deliver clear_particles=True to LIVE
    sm2 = InterleavingStateMachine(clock=clock, has_clean_plate=True, effect_duration=1.0)
    clean_mgr2 = CleanPlateManager(state_machine=sm2, clock=clock)
    clean_mgr2.capture_from_frames([clean])
    assert sm2.trigger_disintegration(clock.now_ns(), TriggerSource.UI) is True
    sm2.hook_after_first_step = True

    seen2: list[RenderContext] = []
    sink2 = LoopbackVirtualCamSink(max_history=20)
    pacer2 = OutputPacer(
        state_machine=sm2,
        clean_plate_manager=clean_mgr2,
        sink=sink2,
        width=w,
        height=h,
        clock=clock,
        renderer=lambda ctx: seen2.append(ctx) or clean.copy(),
    )
    sink2.open(w, h, 30)
    pacer2.render_once()
    assert len(seen2) == 1
    assert seen2[0].mode == PipelineMode.LIVE
    assert seen2[0].clear_particles is True
    assert seen2[0].allow_live_read is True

    # 3. clear_particles accumulated while in PRIVACY_SHUTTER must survive until LIVE renderer runs
    sm2.set_override(PipelineMode.PRIVACY_SHUTTER, clock.now_ns())
    pacer2.render_once()  # PRIVACY_SHUTTER does not invoke renderer, must NOT drop clear_particles
    seen2.clear()
    sm2.set_override(None, clock.now_ns())
    pacer2.render_once()
    assert len(seen2) == 1
    assert seen2[0].mode == PipelineMode.LIVE
    assert seen2[0].clear_particles is True
    sink2.close()


def test_pacer_post_override_gate_blocks_inflight_live_frame_after_set_override() -> None:
    w, h = 64, 64
    clean = _generate_clean_room_plate(w, h, seed=51)
    magenta = (255, 0, 255)
    shutter_ref = render_privacy_shutter_card(w, h)

    sm = ModeStateMachine(has_clean_plate=True)
    clean_mgr = CleanPlateManager(state_machine=sm)
    clean_mgr.capture_from_frames([clean])
    ring = FrameRingBuffer(capacity=2)
    ring.push(_make_frame(0, 1_000_000, magenta, w=w, h=h))
    sink = LoopbackVirtualCamSink(max_history=50)

    entered_render = threading.Event()
    proceed_render = threading.Event()

    def slow_live_renderer(ctx: RenderContext) -> np.ndarray:
        entered_render.set()
        proceed_render.wait(timeout=2.0)
        assert ctx.live_rgb is not None
        return ctx.live_rgb.copy()

    pacer = OutputPacer(
        state_machine=sm,
        clean_plate_manager=clean_mgr,
        sink=sink,
        ring_buffer=ring,
        width=w,
        height=h,
        target_fps=30.0,
        renderer=slow_live_renderer,
    )
    pacer.start()
    try:
        assert entered_render.wait(timeout=2.0) is True
        # Trigger PRIVACY_SHUTTER while renderer is mid-flight in LIVE
        sm.set_override(PipelineMode.PRIVACY_SHUTTER)
        proceed_render.set()

        # Wait for the in-flight render (and any subsequent ticks) to complete
        deadline = time.monotonic() + 2.0
        while pacer.stats().frames_rendered < 2 and time.monotonic() < deadline:
            time.sleep(0.01)

        sent = sink.frames()
        assert len(sent) >= 1
        for frame in sent:
            assert np.array_equal(frame, shutter_ref)
            assert not (frame[0, 0, 0] == 255 and frame[0, 0, 1] == 0 and frame[0, 0, 2] == 255)
    finally:
        proceed_render.set()
        pacer.stop(timeout_s=2.0)


def test_pacer_stop_unblocks_slow_frame_source_promptly() -> None:
    w, h = 64, 64
    clean = _generate_clean_room_plate(w, h, seed=61)
    source = SyntheticPersonSource(seed=61, read_delay_s=3.0)
    sm = ModeStateMachine(has_clean_plate=True)
    clean_mgr = CleanPlateManager(state_machine=sm)
    clean_mgr.capture_from_frames([clean])
    sink = LoopbackVirtualCamSink(max_history=20)

    pacer = OutputPacer(
        state_machine=sm,
        clean_plate_manager=clean_mgr,
        sink=sink,
        frame_source=source,
        width=w,
        height=h,
        target_fps=30.0,
    )
    pacer.start()
    time.sleep(0.15)  # allow CapturePump to enter 3.0s blocked read()
    t0 = time.monotonic()
    pacer.stop(timeout_s=2.0)
    elapsed_s = time.monotonic() - t0
    assert elapsed_s < 0.5
    assert source.is_open is False


@pytest.mark.parametrize(
    "target_mode",
    [PipelineMode.INVISIBLE, PipelineMode.DISINTEGRATING, PipelineMode.DISINTEGRATED],
)
def test_pacer_missing_clean_plate_syncs_state_machine_to_privacy_shutter(
    target_mode: PipelineMode,
) -> None:
    w, h = 64, 64
    shutter_ref = render_privacy_shutter_card(w, h)
    clock = FixedClock(initial_ns=1_000_000_000)
    # Intentionally construct sm with has_clean_plate=True while CleanPlateManager is empty
    sm = ModeStateMachine(clock=clock, has_clean_plate=True, effect_duration=0.2)
    empty_mgr = CleanPlateManager(clock=clock)
    sink = LoopbackVirtualCamSink(max_history=10)

    if target_mode == PipelineMode.INVISIBLE:
        sm.set_override(PipelineMode.INVISIBLE, clock.now_ns())
    elif target_mode == PipelineMode.DISINTEGRATING:
        assert sm.trigger_disintegration(clock.now_ns(), TriggerSource.UI) is True
    else:
        assert sm.trigger_disintegration(clock.now_ns(), TriggerSource.UI) is True
        clock.advance_ns(500_000_000)

    pacer = OutputPacer(
        state_machine=sm,
        clean_plate_manager=empty_mgr,
        sink=sink,
        width=w,
        height=h,
        clock=clock,
    )
    sink.open(w, h, 30)
    out = pacer.render_once()
    assert sm.has_clean_plate is False
    assert sm.mode == PipelineMode.PRIVACY_SHUTTER
    assert np.array_equal(out, shutter_ref)
    sink.close()


def test_frame_sequence_recorder_sink_skips_artifacts_when_inner_send_fails(
    tmp_path: Path,
) -> None:
    inner = LoopbackVirtualCamSink(max_history=10)
    out_dir = tmp_path / "rec_fail"
    rec = FrameSequenceRecorderSink(
        output_dir=out_dir,
        inner=inner,
        write_pngs=True,
        write_video=True,
    )
    assert rec.open(64, 64, 30) is True
    f0 = np.full((64, 64, 3), 100, dtype=np.uint8)
    f1 = np.full((64, 64, 3), 200, dtype=np.uint8)
    assert rec.send(f0, 1000) is True

    inner.simulate_disconnect("test_disconnect")
    assert rec.send(f1, 2000) is False
    assert rec.stats().is_open is False
    assert rec.stats().disconnect_count == 1
    assert rec.stats().frames_sent == 1
    rec.close()

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    pngs = sorted(out_dir.glob("frame_*.png"))
    assert manifest["frames_sent"] == 1
    assert len(manifest["frames"]) == 1
    assert len(pngs) == 1


def test_pacer_concurrent_render_once_produces_strictly_increasing_pts_ns() -> None:
    w, h = 64, 64
    clean = _generate_clean_room_plate(w, h, seed=71)
    sm = ModeStateMachine(has_clean_plate=True)
    clean_mgr = CleanPlateManager(state_machine=sm)
    clean_mgr.capture_from_frames([clean])
    sink = LoopbackVirtualCamSink(max_history=100)
    pacer = OutputPacer(
        state_machine=sm,
        clean_plate_manager=clean_mgr,
        sink=sink,
        width=w,
        height=h,
    )
    sink.open(w, h, 30)

    barrier = threading.Barrier(8)
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            barrier.wait(timeout=2.0)
            for _ in range(4):
                pacer.render_once(now_ns=5000)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    sink.close()

    assert not errors
    pts_list = [pts for pts, _ in sink.frames_with_pts()]
    assert len(pts_list) == 32
    assert all(pts_list[i] < pts_list[i + 1] for i in range(len(pts_list) - 1))


def test_clean_plate_matches_shape_rejects_4d_and_1d_arrays() -> None:
    plate = _generate_clean_room_plate(64, 64, seed=81)
    mgr = CleanPlateManager()
    mgr.capture_from_frames([plate])
    assert mgr.matches_shape(np.zeros((64, 64, 3), dtype=np.uint8)) is True
    assert mgr.matches_shape(np.zeros((64, 64), dtype=np.uint8)) is True
    assert mgr.matches_shape(np.zeros((64, 64, 3, 1), dtype=np.uint8)) is False
    assert mgr.matches_shape(np.zeros((1, 64, 64, 3), dtype=np.uint8)) is False
    assert mgr.matches_shape(np.zeros((64,), dtype=np.uint8)) is False
    assert mgr.matches_shape((64, 64, 3, 1)) is False


# ---------------------------------------------------------------------------
# 7. Iteration 3 Regression Tests (Restart Thread Lifecycle & Override Gate)
# ---------------------------------------------------------------------------


def test_pacer_restart_after_short_timeout_stop_does_not_leak_threads() -> None:
    w, h = 64, 64
    clean = _generate_clean_room_plate(w, h, seed=91)
    sm = ModeStateMachine(has_clean_plate=True)
    clean_mgr = CleanPlateManager(state_machine=sm)
    clean_mgr.capture_from_frames([clean])
    ring = FrameRingBuffer(capacity=2)
    ring.push(_make_frame(0, 1_000_000, (10, 200, 30), w=w, h=h))
    sink = LoopbackVirtualCamSink(max_history=200)

    entered_first = threading.Event()
    release_first = threading.Event()
    recording_active = threading.Event()
    lock = threading.Lock()
    first_thread_ids: list[int] = []
    post_restart_calls: dict[int, int] = {}

    def blocking_then_fast_renderer(ctx: RenderContext) -> np.ndarray:
        tid = threading.get_ident()
        is_first = False
        with lock:
            if not first_thread_ids:
                first_thread_ids.append(tid)
                is_first = True
        if recording_active.is_set():
            with lock:
                post_restart_calls[tid] = post_restart_calls.get(tid, 0) + 1
        if is_first:
            entered_first.set()
            release_first.wait(timeout=2.0)
        return clean.copy() if ctx.clean_rgb is not None else np.zeros((h, w, 3), dtype=np.uint8)

    pacer = OutputPacer(
        state_machine=sm,
        clean_plate_manager=clean_mgr,
        sink=sink,
        ring_buffer=ring,
        width=w,
        height=h,
        target_fps=20.0,
        renderer=blocking_then_fast_renderer,
    )
    pacer.start()
    try:
        assert entered_first.wait(timeout=2.0) is True
        # Stop with a short timeout while the first thread is blocked inside the renderer.
        pacer.stop(timeout_s=0.05)
        assert pacer.is_running is False
        assert pacer.stats().is_running is False

        # Immediately restart before releasing the first thread's blocked renderer call.
        pacer.start()
        assert pacer.is_running is True
        assert pacer.stats().is_running is True

        recording_active.set()
        release_first.set()
        time.sleep(0.35)
    finally:
        release_first.set()
        pacer.stop(timeout_s=2.0)

    assert pacer.is_running is False
    assert pacer.stats().is_running is False
    assert len(first_thread_ids) == 1
    assert len(post_restart_calls) == 1
    new_tid, new_count = next(iter(post_restart_calls.items()))
    assert new_tid != first_thread_ids[0]
    assert new_count >= 4

    pts_list = [pts for pts, _ in sink.frames_with_pts()]
    assert all(pts_list[i] < pts_list[i + 1] for i in range(len(pts_list) - 1))


@pytest.mark.parametrize(
    "override_mode",
    [PipelineMode.PRIVACY_SHUTTER, PipelineMode.INVISIBLE],
)
def test_pacer_disintegrated_post_override_gate_blocks_stale_frame(
    override_mode: PipelineMode,
) -> None:
    w, h = 64, 64
    clean = _generate_clean_room_plate(w, h, seed=92)
    shutter_ref = render_privacy_shutter_card(w, h)
    stale_particle_frame = np.full((h, w, 3), 123, dtype=np.uint8)

    clock = FixedClock(initial_ns=1_000_000_000)
    sm = ModeStateMachine(clock=clock, has_clean_plate=True, effect_duration=0.2)
    clean_mgr = CleanPlateManager(state_machine=sm, clock=clock)
    clean_mgr.capture_from_frames([clean])
    assert sm.trigger_disintegration(clock.now_ns(), TriggerSource.UI) is True
    clock.advance_ns(500_000_000)
    assert sm.step(clock.now_ns()) == PipelineMode.DISINTEGRATED

    sink = LoopbackVirtualCamSink(max_history=50)
    entered_render = threading.Event()
    proceed_render = threading.Event()

    def slow_disintegrated_renderer(_ctx: RenderContext) -> np.ndarray:
        entered_render.set()
        proceed_render.wait(timeout=2.0)
        return stale_particle_frame.copy()

    pacer = OutputPacer(
        state_machine=sm,
        clean_plate_manager=clean_mgr,
        sink=sink,
        width=w,
        height=h,
        target_fps=30.0,
        clock=clock,
        renderer=slow_disintegrated_renderer,
    )
    pacer.start()
    try:
        assert entered_render.wait(timeout=2.0) is True
        sm.set_override(override_mode, clock.now_ns())
        count_at_override = sink.stats().frames_sent
        proceed_render.set()

        deadline = time.monotonic() + 2.0
        while sink.stats().frames_sent < count_at_override + 2 and time.monotonic() < deadline:
            time.sleep(0.01)

        post_frames = sink.frames()[count_at_override:]
        assert len(post_frames) >= 2
        expected = shutter_ref if override_mode == PipelineMode.PRIVACY_SHUTTER else clean
        for frame in post_frames:
            assert np.array_equal(frame, expected)
            assert not np.array_equal(frame, stale_particle_frame)
    finally:
        proceed_render.set()
        pacer.stop(timeout_s=2.0)


def test_pacer_invisible_post_override_gate_switches_to_privacy_shutter() -> None:
    w, h = 64, 64
    clean = _generate_clean_room_plate(w, h, seed=93)
    shutter_ref = render_privacy_shutter_card(w, h)
    clock = FixedClock(initial_ns=1_000_000_000)
    sm = ModeStateMachine(clock=clock, has_clean_plate=True)

    class MidRenderOverrideCleanPlateManager(CleanPlateManager):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.trigger_mid_render = False

        def get_clean_plate(self, copy: bool = True) -> np.ndarray | None:
            plate = super().get_clean_plate(copy=copy)
            if self.trigger_mid_render:
                self.trigger_mid_render = False
                sm.set_override(PipelineMode.PRIVACY_SHUTTER, clock.now_ns())
            return plate

    clean_mgr = MidRenderOverrideCleanPlateManager(state_machine=sm, clock=clock)
    clean_mgr.capture_from_frames([clean])
    sm.set_override(PipelineMode.INVISIBLE, clock.now_ns())
    sm.consume_clear_particles()
    clean_mgr.trigger_mid_render = True

    sink = LoopbackVirtualCamSink(max_history=10)
    pacer = OutputPacer(
        state_machine=sm,
        clean_plate_manager=clean_mgr,
        sink=sink,
        width=w,
        height=h,
        clock=clock,
    )
    sink.open(w, h, 30)
    out = pacer.render_once()
    sink.close()

    assert np.array_equal(out, shutter_ref)
    assert pacer.stats().last_mode == PipelineMode.PRIVACY_SHUTTER
    sent = sink.frames()
    assert len(sent) == 1
    assert np.array_equal(sent[0], shutter_ref)
