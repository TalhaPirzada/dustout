# Copyright 2026 Dustout Contributors. All Rights Reserved.
"""Tier 2 opaque-box boundary, corner-case, and negative E2E tests (F01-F19)."""

from __future__ import annotations

import ctypes
import inspect
import json
import math
import re
import threading
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from .fixtures.audio_gen import generate_snap_samples
from .fixtures.video_gen import generate_clean_room_plate, generate_person_sequence
from .harness import GFEffectConfig, GFMetrics, DustoutE2EHarness, require_module
from .rubric_exporter import compute_clean_plate_metrics


# ---------------------------------------------------------------------------
# Local opaque-box test helpers (zero top-level dustout imports)
# ---------------------------------------------------------------------------


def _make_segmenter(e2e_harness: DustoutE2EHarness) -> Any:
    try:
        seg = e2e_harness.segmentation()
        fg_cls = getattr(seg, "ForegroundSegmenter", None)
        if (
            fg_cls is not None
            and not getattr(fg_cls, "_is_protocol", False)
            and not inspect.isabstract(fg_cls)
        ):
            return fg_cls()
        bg_cls = getattr(seg, "BackgroundRefSegmenter", None)
        if bg_cls is not None:
            return bg_cls()
    except pytest.skip.Exception:
        pass
    bg_cls = require_module("dustout.segmentation.background_ref", "BackgroundRefSegmenter")
    return bg_cls()


def _binary_iou(pred_u8: np.ndarray, gt_u8: np.ndarray) -> float:
    p = pred_u8 > 0
    g = gt_u8 > 0
    inter = int(np.count_nonzero(p & g))
    union = int(np.count_nonzero(p | g))
    return 1.0 if union == 0 else float(inter) / float(union)


def _dust_energy_stats(
    frame_rgb: np.ndarray,
    clean_rgb: np.ndarray,
    live_rgb: np.ndarray,
    cx_ref: float,
    cy_ref: float,
    threshold: float = 12.0,
) -> tuple[float, float, float, float]:
    f16 = frame_rgb.astype(np.int16)
    c16 = clean_rgb.astype(np.int16)
    l16 = live_rgb.astype(np.int16)
    d_clean = np.abs(f16 - c16).mean(axis=2)
    d_live = np.abs(f16 - l16).mean(axis=2)
    dust_mask = (d_clean > threshold) & (d_live > threshold)
    energy = np.where(dust_mask, d_clean, 0.0)
    total = float(energy.sum())
    if total <= 0.0:
        return 0.0, cx_ref, cy_ref, 0.0
    h, w = frame_rgb.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w]
    cx = float((energy * xs).sum() / total)
    cy = float((energy * ys).sum() / total)
    r2 = (xs - cx_ref) ** 2 + (ys - cy_ref) ** 2
    radial_rms = float(np.sqrt((energy * r2).sum() / total))
    return total, cx, cy, radial_rms


def _json_contains_audio_blob(obj: Any) -> bool:
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if any(tok in kl for tok in ("pcm", "samples", "raw_audio", "audio_buffer")):
                if isinstance(v, (list, bytes, bytearray)) and len(v) > 8:
                    return True
            if _json_contains_audio_blob(v):
                return True
    elif isinstance(obj, list):
        if len(obj) > 256 and all(isinstance(x, (int, float)) for x in obj[:16]):
            return True
        return any(_json_contains_audio_blob(item) for item in obj)
    return False


# ===========================================================================
# F01 Boundaries (5 tests)
# ===========================================================================


@pytest.mark.tier2
def test_f01_b1_slow_timeout_source_returns_none_cleanly(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    SourceCapabilities = require_module("dustout.pipeline", "SourceCapabilities")
    LoopbackVirtualCamSink = require_module("dustout.virtualcam", "LoopbackVirtualCamSink")

    class _TimeoutSource(pipe.FrameSource):
        def __init__(self) -> None:
            self._open = False

        @property
        def is_open(self) -> bool:
            return self._open

        def open(self, width: int = 640, height: int = 480, fps: int = 30) -> bool:
            del width, height, fps
            self._open = True
            return True

        def read(self, timeout_ms: int = 100) -> Any:
            del timeout_ms
            return None

        def close(self) -> None:
            self._open = False

        def capabilities(self) -> Any:
            return SourceCapabilities(width=160, height=120, fps=30.0, source_id="timeout")

    sm = core.ModeStateMachine(has_clean_plate=True)
    cm = pipe.CleanPlateManager(state_machine=sm)
    cm.capture_from_frames([generate_clean_room_plate(160, 120, seed=42)])
    sink = LoopbackVirtualCamSink()
    pacer = pipe.OutputPacer(
        sm, cm, sink, frame_source=_TimeoutSource(), width=160, height=120, target_fps=30.0
    )
    pacer.start()
    try:
        time.sleep(0.25)
    finally:
        pacer.stop(timeout_s=2.0)

    assert pacer.stats().error_count == 0
    assert sink.stats().frames_sent >= 4
    assert sink.stats().reopen_count == 0


@pytest.mark.tier2
def test_f01_b2_zero_frame_source_eof(e2e_harness: DustoutE2EHarness) -> None:
    e2e_harness.pipeline()
    FixtureFrameSource = require_module("dustout.pipeline", "FixtureFrameSource")

    src = FixtureFrameSource(seed=42, max_frames=0)
    assert src.open(160, 120, 30) is True
    assert src.read(10) is None
    assert src.read(10) is None
    src.close()
    src.close()
    assert src.is_open is False


@pytest.mark.tier2
def test_f01_b3_small_resolution_320x240(e2e_harness: DustoutE2EHarness) -> None:
    e2e_harness.pipeline()
    FixtureFrameSource = require_module("dustout.pipeline", "FixtureFrameSource")

    src = FixtureFrameSource(seed=42, max_frames=3)
    assert src.open(320, 240, 30) is True
    try:
        frm = src.read(100)
        caps = src.capabilities()
    finally:
        src.close()
    assert frm is not None
    assert frm.shape == (240, 320, 3) and frm.data.dtype == np.uint8
    assert caps.width == 320 and caps.height == 240


@pytest.mark.tier2
def test_f01_b4_rapid_open_close_churn(e2e_harness: DustoutE2EHarness) -> None:
    e2e_harness.pipeline()
    FixtureFrameSource = require_module("dustout.pipeline", "FixtureFrameSource")

    src = FixtureFrameSource(seed=42, max_frames=5)
    for _ in range(10):
        assert src.open(160, 120, 30) is True
        assert src.is_open is True
        frm = src.read(50)
        assert frm is not None
        src.close()
        assert src.is_open is False


@pytest.mark.tier2
def test_f01_b5_source_error_mid_stream_fallback(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    CapturePump = require_module("dustout.pipeline", "CapturePump")
    FrameRingBuffer = pipe.FrameRingBuffer or require_module("dustout.pipeline", "FrameRingBuffer")
    SourceCapabilities = require_module("dustout.pipeline", "SourceCapabilities")
    LoopbackVirtualCamSink = require_module("dustout.virtualcam", "LoopbackVirtualCamSink")
    Frame = core.Frame or require_module("dustout.core", "Frame")

    class _FailingSource(pipe.FrameSource):
        def __init__(self) -> None:
            self._open = False
            self._count = 0

        @property
        def is_open(self) -> bool:
            return self._open

        def open(self, width: int = 160, height: int = 120, fps: int = 30) -> bool:
            del width, height, fps
            self._open = True
            return True

        def read(self, timeout_ms: int = 100) -> Any:
            del timeout_ms
            self._count += 1
            if self._count > 2:
                raise RuntimeError("camera_usb_reset")
            return Frame(
                data=np.full((120, 160, 3), 90, dtype=np.uint8),
                timestamp_ns=self._count * 33_333_333,
                seq=self._count,
            )

        def close(self) -> None:
            self._open = False

        def capabilities(self) -> Any:
            return SourceCapabilities(width=160, height=120, fps=30.0, source_id="failing")

    sm = core.ModeStateMachine(has_clean_plate=True)
    cm = pipe.CleanPlateManager(state_machine=sm)
    cm.capture_from_frames([generate_clean_room_plate(160, 120, seed=42)])
    ring = FrameRingBuffer(capacity=4)
    src = _FailingSource()
    src.open(160, 120, 30)
    pump = CapturePump(src, ring, read_timeout_ms=20, idle_sleep_s=0.005)
    sink = LoopbackVirtualCamSink()
    pacer = pipe.OutputPacer(sm, cm, sink, ring_buffer=ring, width=160, height=120, target_fps=30.0)

    pump.start()
    pacer.start()
    try:
        time.sleep(0.25)
    finally:
        pacer.stop(timeout_s=2.0)
        pump.stop(timeout_s=2.0)
        src.close()

    assert pump.last_error == "camera_usb_reset"
    assert sink.stats().frames_sent >= 4
    assert sink.stats().reopen_count == 0
    assert sink.stats().disconnect_count == 0


# ===========================================================================
# F02 Boundaries (5 tests)
# ===========================================================================


@pytest.mark.tier2
def test_f02_b1_trigger_missing_clean_plate_enters_privacy_shutter(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    sm = core.ModeStateMachine(has_clean_plate=False)
    accepted = sm.trigger_disintegration(1000, core.TriggerSource.UI)
    assert accepted is False
    assert sm.mode == core.PipelineMode.PRIVACY_SHUTTER
    assert sm.allow_live_frame_read() is False


@pytest.mark.tier2
def test_f02_b2_single_frame_clean_plate_capture(
    e2e_harness: DustoutE2EHarness,
) -> None:
    pipe = e2e_harness.pipeline()
    plate = generate_clean_room_plate(160, 120, seed=42)
    mgr = pipe.CleanPlateManager()
    rec = mgr.capture_from_frames([plate])
    assert rec.frame_count == 1
    assert np.array_equal(mgr.get_clean_plate(), plate)


@pytest.mark.tier2
def test_f02_b3_resolution_mismatch_matches_shape_false(
    e2e_harness: DustoutE2EHarness,
) -> None:
    pipe = e2e_harness.pipeline()
    mgr = pipe.CleanPlateManager()
    assert mgr.matches_shape(np.zeros((240, 320, 3), dtype=np.uint8)) is False

    mgr.capture_from_frames([generate_clean_room_plate(320, 240, seed=42)])
    assert mgr.matches_shape(np.zeros((480, 640, 3), dtype=np.uint8)) is False
    assert mgr.matches_shape(np.zeros((240, 320, 4), dtype=np.uint8)) is False
    assert mgr.matches_shape(np.zeros((100,), dtype=np.uint8)) is False


@pytest.mark.tier2
def test_f02_b4_empty_capture_raises_value_error(
    e2e_harness: DustoutE2EHarness,
) -> None:
    pipe = e2e_harness.pipeline()
    mgr = pipe.CleanPlateManager()
    with pytest.raises(ValueError):
        mgr.capture_from_frames([])


@pytest.mark.tier2
def test_f02_b5_corrupted_float_nan_frame_rejected(
    e2e_harness: DustoutE2EHarness,
) -> None:
    pipe = e2e_harness.pipeline()
    mgr = pipe.CleanPlateManager()
    nan_frame = np.full((64, 64, 3), np.nan, dtype=np.float32)
    with pytest.raises(ValueError):
        mgr.capture_from_frames([nan_frame])

    a = generate_clean_room_plate(160, 120, seed=42)
    b = generate_clean_room_plate(320, 240, seed=42)
    with pytest.raises(ValueError):
        mgr.capture_from_frames([a, b])


# ===========================================================================
# F03 Boundaries (5 tests)
# ===========================================================================


@pytest.mark.tier2
def test_f03_b1_wrong_shape_frame_rejected_safely(
    e2e_harness: DustoutE2EHarness,
) -> None:
    e2e_harness.pipeline()
    LoopbackVirtualCamSink = require_module("dustout.virtualcam", "LoopbackVirtualCamSink")

    sink = LoopbackVirtualCamSink()
    assert sink.open(160, 120, 30) is True
    try:
        with pytest.raises(ValueError):
            sink.send(np.zeros((64, 64, 3), dtype=np.uint8), 100)
        assert sink.stats().is_open is True
        assert sink.stats().frames_sent == 0
    finally:
        sink.close()


@pytest.mark.tier2
def test_f03_b2_send_before_open_returns_false(
    e2e_harness: DustoutE2EHarness,
) -> None:
    e2e_harness.pipeline()
    LoopbackVirtualCamSink = require_module("dustout.virtualcam", "LoopbackVirtualCamSink")

    sink = LoopbackVirtualCamSink()
    ok = sink.send(np.zeros((120, 160, 3), dtype=np.uint8), 100)
    assert ok is False
    assert sink.stats().dropped_frames == 1
    assert sink.stats().frames_sent == 0


@pytest.mark.tier2
def test_f03_b3_high_fps_burst_zero_reopen(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    LoopbackVirtualCamSink = require_module("dustout.virtualcam", "LoopbackVirtualCamSink")

    sm = core.ModeStateMachine(has_clean_plate=True)
    cm = pipe.CleanPlateManager(state_machine=sm)
    cm.capture_from_frames([generate_clean_room_plate(160, 120, seed=42)])
    sink = LoopbackVirtualCamSink(max_history=300)
    pacer = pipe.OutputPacer(sm, cm, sink, width=160, height=120, target_fps=120.0)

    pacer.start()
    try:
        time.sleep(0.32)
    finally:
        pacer.stop(timeout_s=2.0)

    st = sink.stats()
    assert st.frames_sent >= 25
    assert st.reopen_count == 0
    assert st.disconnect_count == 0


@pytest.mark.tier2
def test_f03_b4_rapid_mode_switches_zero_disconnect(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    LoopbackVirtualCamSink = require_module("dustout.virtualcam", "LoopbackVirtualCamSink")

    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, effect_duration=0.5, has_clean_plate=True)
    cm = pipe.CleanPlateManager(state_machine=sm, clock=clock)
    cm.capture_from_frames([generate_clean_room_plate(160, 120, seed=42)])
    sink = LoopbackVirtualCamSink(max_history=200)
    assert sink.open(160, 120, 30) is True
    pacer = pipe.OutputPacer(sm, cm, sink, width=160, height=120, target_fps=30.0, clock=clock)

    try:
        for _ in range(5):
            sm.set_override(core.PipelineMode.INVISIBLE, clock.now_ns())
            pacer.render_once()
            clock.advance_ns(10_000_000)
            sm.set_override(core.PipelineMode.PRIVACY_SHUTTER, clock.now_ns())
            pacer.render_once()
            clock.advance_ns(10_000_000)
            sm.set_override(None, clock.now_ns())
            pacer.render_once()
            clock.advance_ns(10_000_000)
            sm.trigger_disintegration(clock.now_ns(), core.TriggerSource.UI)
            pacer.render_once()
            clock.advance_ns(10_000_000)
            sm.interrupt_restore(clock.now_ns())
            pacer.render_once()
            clock.advance_ns(10_000_000)

        st = sink.stats()
        assert st.frames_sent == 25
        assert st.reopen_count == 0
        assert st.disconnect_count == 0
    finally:
        sink.close()


@pytest.mark.tier2
def test_f03_b5_idempotent_close(e2e_harness: DustoutE2EHarness) -> None:
    e2e_harness.pipeline()
    LoopbackVirtualCamSink = require_module("dustout.virtualcam", "LoopbackVirtualCamSink")

    sink = LoopbackVirtualCamSink()
    assert sink.open(160, 120, 30) is True
    sink.close()
    sink.close()
    sink.close()
    assert sink.stats().is_open is False


# ===========================================================================
# F04 Boundaries (5 tests)
# ===========================================================================


@pytest.mark.tier2
def test_f04_b1_clean_plate_none_fallback_segmentation(
    e2e_harness: DustoutE2EHarness,
    person_sequence_vga: tuple[np.ndarray, list[np.ndarray], list[np.ndarray]],
) -> None:
    core = e2e_harness.core()
    _, frames, _ = person_sequence_vga
    segmenter = _make_segmenter(e2e_harness)

    res = segmenter.segment(frames[10], clean_plate_rgb=None, quality_tier=core.QualityTier.HIGH)
    assert res.soft_mask.shape == (480, 640) and res.soft_mask.dtype == np.float32
    assert res.binary_mask.shape == (480, 640) and res.binary_mask.dtype == np.uint8
    assert np.all(np.isfinite(res.soft_mask))
    assert np.all(np.isfinite(res.edge_distance))


@pytest.mark.tier2
def test_f04_b2_illumination_drift_segmentation(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    clean, frames, gt_masks = generate_person_sequence(
        320, 240, num_frames=45, fps=30, illumination_drift=0.15, seed=42
    )
    segmenter = _make_segmenter(e2e_harness)

    res = segmenter.segment(frames[15], clean, core.QualityTier.HIGH)
    assert _binary_iou(res.binary_mask, gt_masks[15]) >= 0.65


@pytest.mark.tier2
def test_f04_b3_clipped_edge_of_frame_person(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    clean, frames, _ = generate_person_sequence(320, 240, num_frames=5, fps=30, seed=42)
    shifted = clean.copy()
    # Shift foreground to left frame edge so subject is clipped at x=0
    shifted[:, :180] = frames[0][:, 140:320]
    segmenter = _make_segmenter(e2e_harness)

    res = segmenter.segment(shifted, clean, core.QualityTier.HIGH)
    assert np.all(np.isfinite(res.soft_mask))
    assert 0.0 <= float(res.soft_mask.min()) <= float(res.soft_mask.max()) <= 1.0
    assert np.all(np.isfinite(res.edge_distance))
    cx, cy = res.centroid_xy
    assert 0.0 <= cx <= 320.0 and 0.0 <= cy <= 240.0


@pytest.mark.tier2
def test_f04_b4_completely_static_person(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    clean, frames, gt_masks = generate_person_sequence(
        320, 240, num_frames=10, fps=30, motion_mode="static", seed=42
    )
    segmenter = _make_segmenter(e2e_harness)
    for i in range(5):
        res = segmenter.segment(frames[i], clean, core.QualityTier.HIGH)
        assert _binary_iou(res.binary_mask, gt_masks[i]) >= 0.70


@pytest.mark.tier2
def test_f04_b5_tiny_occluded_foreground(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    clean = generate_clean_room_plate(320, 240, seed=42)
    occluded = clean.copy()
    occluded[108:132, 148:172] = np.array([20, 220, 80], dtype=np.uint8)
    segmenter = _make_segmenter(e2e_harness)

    res = segmenter.segment(occluded, clean, core.QualityTier.HIGH)
    assert np.all(np.isfinite(res.edge_distance))
    assert int(np.count_nonzero(res.binary_mask)) > 0
    cx, cy = res.centroid_xy
    assert 0.0 <= cx <= 320.0 and 0.0 <= cy <= 240.0


# ===========================================================================
# F05 Boundaries (5 tests)
# ===========================================================================


@pytest.mark.tier2
def test_f05_b1_min_effect_duration_0_5s(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    clean, frames, _ = generate_person_sequence(320, 240, num_frames=45, fps=30, seed=42)
    cfg = core.EffectConfig(effect_duration=0.5, fade_duration=0.3)

    res = e2e_harness.run_sequence(
        clean, frames, fps=30, trigger_idx=5, effect_config=cfg, seed=42
    )
    assert res.modes[22] == core.PipelineMode.DISINTEGRATED
    mae, _ = compute_clean_plate_metrics(res.output_frames[-1], clean)
    assert mae <= 1.5


@pytest.mark.tier2
def test_f05_b2_max_effect_duration_8_0s(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    clean, frames, _ = generate_person_sequence(160, 120, num_frames=70, fps=30, seed=42)
    cfg = core.EffectConfig(effect_duration=8.0, fade_duration=1.5)

    res = e2e_harness.run_sequence(
        clean, frames, fps=30, trigger_idx=5, effect_config=cfg, seed=42
    )
    assert res.modes[65] == core.PipelineMode.DISINTEGRATING


@pytest.mark.tier2
def test_f05_b3_fade_duration_exceeds_effect_duration(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    clean, frames, _ = generate_person_sequence(320, 240, num_frames=75, fps=30, seed=42)
    cfg = core.EffectConfig(effect_duration=0.6, fade_duration=4.5)

    res = e2e_harness.run_sequence(
        clean, frames, fps=30, trigger_idx=5, effect_config=cfg, seed=42
    )
    assert res.modes[24] == core.PipelineMode.DISINTEGRATED
    # Dust still fading over clean plate after completion without reading live frame
    assert res.metrics[24].active_particles > 0


@pytest.mark.tier2
def test_f05_b4_duplicate_trigger_ignored_while_disintegrating_or_disintegrated(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, effect_duration=0.5, has_clean_plate=True)

    assert sm.trigger_disintegration(clock.now_ns(), core.TriggerSource.UI) is True
    first_trigger_ns = sm.t_trigger_ns
    clock.advance_s(0.2)
    assert sm.trigger_disintegration(clock.now_ns(), core.TriggerSource.HOTKEY) is False
    assert sm.t_trigger_ns == first_trigger_ns
    assert sm.last_event is not None and sm.last_event.reason == "already_disintegrating"

    clock.advance_s(0.4)
    assert sm.step(clock.now_ns()) == core.PipelineMode.DISINTEGRATED
    assert sm.trigger_disintegration(clock.now_ns(), core.TriggerSource.SNAP) is False
    assert sm.last_event is not None and sm.last_event.reason == "already_disintegrated"


@pytest.mark.tier2
def test_f05_b5_trigger_during_invisible_override_ignored(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    sm = core.ModeStateMachine(has_clean_plate=True)

    sm.set_override(core.PipelineMode.INVISIBLE, 1000)
    assert sm.trigger_disintegration(2000, core.TriggerSource.UI) is False
    assert sm.mode == core.PipelineMode.INVISIBLE
    assert sm.last_event is not None and sm.last_event.reason == "override_active"

    sm.set_override(core.PipelineMode.PRIVACY_SHUTTER, 3000)
    assert sm.trigger_disintegration(4000, core.TriggerSource.HOTKEY) is False
    assert sm.mode == core.PipelineMode.PRIVACY_SHUTTER
    assert sm.last_event is not None and sm.last_event.reason == "override_active"


# ===========================================================================
# F06 Boundaries (5 tests)
# ===========================================================================


@pytest.mark.tier2
def test_f06_b1_invalid_style_string_rejected(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    with pytest.raises(ValueError):
        core.EffectConfig(style="diagonal_warp")
    with pytest.raises(TypeError):
        core.EffectConfig(style=123)


@pytest.mark.tier2
def test_f06_b2_style_switch_updates_wind_vector(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    cfg = core.EffectConfig(style=core.DisintegrationStyle.WIND_RIGHT)
    assert cfg.wind_direction == 0.0
    cfg.style = core.DisintegrationStyle.WIND_LEFT
    assert cfg.wind_direction == 180.0

    clean, frames, _ = generate_person_sequence(320, 240, num_frames=60, fps=30, seed=42)
    r_right = e2e_harness.run_sequence(
        clean,
        frames,
        fps=30,
        trigger_idx=5,
        effect_config=core.EffectConfig(style=core.DisintegrationStyle.WIND_RIGHT),
        seed=42,
    )
    r_left = e2e_harness.run_sequence(
        clean, frames, fps=30, trigger_idx=5, effect_config=cfg, seed=42
    )
    _, cx_r, _, _ = _dust_energy_stats(r_right.output_frames[35], clean, frames[35], 160.0, 120.0)
    _, cx_l, _, _ = _dust_energy_stats(r_left.output_frames[35], clean, frames[35], 160.0, 120.0)
    assert cx_r > 160.0 > cx_l


@pytest.mark.tier2
def test_f06_b3_wind_direction_wrap_0_vs_360(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    clean, frames, _ = generate_person_sequence(320, 240, num_frames=60, fps=30, seed=42)

    r_0 = e2e_harness.run_sequence(
        clean,
        frames,
        fps=30,
        trigger_idx=5,
        effect_config=core.EffectConfig(style=core.DisintegrationStyle.WIND_RIGHT, wind_direction=0.0),
        seed=42,
    )
    r_360 = e2e_harness.run_sequence(
        clean,
        frames,
        fps=30,
        trigger_idx=5,
        effect_config=core.EffectConfig(style=core.DisintegrationStyle.WIND_RIGHT, wind_direction=360.0),
        seed=42,
    )
    _, cx_0, _, _ = _dust_energy_stats(r_0.output_frames[32], clean, frames[32], 160.0, 120.0)
    _, cx_360, _, _ = _dust_energy_stats(r_360.output_frames[32], clean, frames[32], 160.0, 120.0)
    assert abs(cx_0 - cx_360) <= 5.0


@pytest.mark.tier2
def test_f06_b4_wind_intensity_zero_with_directional_style(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    clean, frames, _ = generate_person_sequence(320, 240, num_frames=60, fps=30, seed=42)

    r_zero = e2e_harness.run_sequence(
        clean,
        frames,
        fps=30,
        trigger_idx=5,
        effect_config=core.EffectConfig(style=core.DisintegrationStyle.WIND_RIGHT, wind_intensity=0.0),
        seed=42,
    )
    r_strong = e2e_harness.run_sequence(
        clean,
        frames,
        fps=30,
        trigger_idx=5,
        effect_config=core.EffectConfig(style=core.DisintegrationStyle.WIND_RIGHT, wind_intensity=1.8),
        seed=42,
    )
    _, cx_z, _, _ = _dust_energy_stats(r_zero.output_frames[32], clean, frames[32], 160.0, 120.0)
    _, cx_s, _, _ = _dust_energy_stats(r_strong.output_frames[32], clean, frames[32], 160.0, 120.0)
    assert abs(cx_z - 160.0) < abs(cx_s - 160.0)


@pytest.mark.tier2
def test_f06_b5_turbulence_zero_vs_2_0_spread_variance(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    clean, frames, _ = generate_person_sequence(320, 240, num_frames=60, fps=30, seed=42)

    r_0 = e2e_harness.run_sequence(
        clean,
        frames,
        fps=30,
        trigger_idx=5,
        effect_config=core.EffectConfig(turbulence=0.0),
        seed=42,
    )
    r_2 = e2e_harness.run_sequence(
        clean,
        frames,
        fps=30,
        trigger_idx=5,
        effect_config=core.EffectConfig(turbulence=2.0),
        seed=42,
    )
    _, _, _, rms_0 = _dust_energy_stats(r_0.output_frames[32], clean, frames[32], 160.0, 120.0)
    _, _, _, rms_2 = _dust_energy_stats(r_2.output_frames[32], clean, frames[32], 160.0, 120.0)
    assert not math.isclose(rms_0, rms_2, abs_tol=0.1)


# ===========================================================================
# F07 Boundaries (5 tests)
# ===========================================================================


@pytest.mark.tier2
def test_f07_b1_all_zero_mask_emits_zero_particles(
    e2e_harness: DustoutE2EHarness,
) -> None:
    part = e2e_harness.particles()
    clean = generate_clean_room_plate(160, 120, seed=42)
    engine = part.ParticleEngine(width=160, height=120, seed=42)
    engine.trigger(0.0)

    zeros = np.zeros((120, 160), dtype=np.float32)
    _, metrics = engine.step_and_render(
        live_rgb=clean,
        clean_rgb=clean,
        soft_mask=zeros,
        edge_dist=zeros,
        dt=1.0 / 30.0,
        elapsed=0.2,
        allow_live_read=True,
    )
    assert metrics.emitted_this_frame == 0
    assert metrics.active_particles == 0
    assert metrics.outside_mask_spawn_count == 0


@pytest.mark.tier2
def test_f07_b2_all_ones_full_frame_mask_respects_cap(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    part = e2e_harness.particles()
    clean = generate_clean_room_plate(1280, 720, seed=42)
    live = np.full((720, 1280, 3), 180, dtype=np.uint8)
    engine = part.ParticleEngine(width=1280, height=720, seed=42)
    engine.set_config(core.EffectConfig(particle_density=1.0))
    engine.trigger(0.0)

    ones = np.ones((720, 1280), dtype=np.float32)
    edge = np.full((720, 1280), 0.5, dtype=np.float32)
    out, metrics = engine.step_and_render(
        live_rgb=live,
        clean_rgb=clean,
        soft_mask=ones,
        edge_dist=edge,
        dt=1.0 / 30.0,
        elapsed=0.3,
        allow_live_read=True,
    )
    assert out.shape == (720, 1280, 3)
    assert metrics.outside_mask_spawn_count == 0
    assert 0 <= metrics.active_particles <= 500_000


@pytest.mark.tier2
def test_f07_b3_density_min_0_1_vs_max_1_0(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    clean, frames, _ = generate_person_sequence(320, 240, num_frames=40, fps=30, seed=42)

    r_min = e2e_harness.run_sequence(
        clean,
        frames,
        fps=30,
        trigger_idx=5,
        effect_config=core.EffectConfig(particle_density=0.1),
        seed=42,
    )
    r_max = e2e_harness.run_sequence(
        clean,
        frames,
        fps=30,
        trigger_idx=5,
        effect_config=core.EffectConfig(particle_density=1.0),
        seed=42,
    )
    sum_min = sum(m.emitted_this_frame for m in r_min.metrics)
    sum_max = sum(m.emitted_this_frame for m in r_max.metrics)
    assert sum_min > 0
    assert sum_max >= 3 * sum_min


@pytest.mark.tier2
def test_f07_b4_size_min_1_0_vs_max_12_0(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    clean, frames, masks = generate_person_sequence(320, 240, num_frames=45, fps=30, seed=42)

    r_min = e2e_harness.run_sequence(
        clean,
        frames,
        fps=30,
        trigger_idx=5,
        effect_config=core.EffectConfig(
            style=core.DisintegrationStyle.WIND_RIGHT,
            particle_size=1.0,
            particle_density=0.5,
        ),
        seed=42,
    )
    r_max = e2e_harness.run_sequence(
        clean,
        frames,
        fps=30,
        trigger_idx=5,
        effect_config=core.EffectConfig(
            style=core.DisintegrationStyle.WIND_RIGHT,
            particle_size=12.0,
            particle_density=0.5,
        ),
        seed=42,
    )
    ext = ~(masks[28] > 0)
    d_min = np.abs(r_min.output_frames[28].astype(np.int16) - clean.astype(np.int16)).mean(axis=2)
    d_max = np.abs(r_max.output_frames[28].astype(np.int16) - clean.astype(np.int16)).mean(axis=2)
    assert int(np.count_nonzero((d_max > 12.0) & ext)) > int(
        np.count_nonzero((d_min > 12.0) & ext)
    )


@pytest.mark.tier2
def test_f07_b5_dt_zero_step_safety(e2e_harness: DustoutE2EHarness) -> None:
    lib = e2e_harness.load_native_engine()
    engine = lib.gf_engine_create(64, 64, 3, 42)
    assert engine
    try:
        assert lib.gf_engine_trigger(engine, 0.0) == 0
        live = np.full((64, 64, 3), 180, dtype=np.uint8)
        clean = np.full((64, 64, 3), 40, dtype=np.uint8)
        soft = np.ones((64, 64), dtype=np.float32)
        edge = np.full((64, 64), 0.5, dtype=np.float32)
        out = np.zeros_like(clean)
        metrics = GFMetrics()
        rc = lib.gf_engine_step_and_render(
            engine,
            live.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            clean.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            soft.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            edge.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            0.0,
            0.0,
            1,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(metrics),
        )
        assert rc == 0
        assert math.isfinite(metrics.render_ms) and metrics.render_ms >= 0.0
    finally:
        lib.gf_engine_destroy(engine)


# ===========================================================================
# F08 Boundaries (5 tests)
# ===========================================================================


@pytest.mark.tier2
def test_f08_b1_sustained_over_50ms_forces_low(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    part = e2e_harness.particles()
    MonitorCls = part.HardwareDegradationMonitor or require_module(
        "dustout.particles", "HardwareDegradationMonitor"
    )
    mon = MonitorCls()
    tier = core.QualityTier.HIGH
    for _ in range(30):
        tier = mon.record_frame_time(55.0)
    assert tier == core.QualityTier.LOW


@pytest.mark.tier2
def test_f08_b2_oscillating_frame_times_avoid_thrashing(
    e2e_harness: DustoutE2EHarness,
) -> None:
    part = e2e_harness.particles()
    MonitorCls = part.HardwareDegradationMonitor or require_module(
        "dustout.particles", "HardwareDegradationMonitor"
    )
    mon = MonitorCls()
    tiers = []
    for i in range(20):
        sample = 10.0 if i % 2 == 0 else 45.0
        tiers.append(mon.record_frame_time(sample))
    switches = sum(1 for a, b in zip(tiers, tiers[1:]) if a != b)
    assert switches <= 2


@pytest.mark.tier2
def test_f08_b3_invalid_tier_rejected(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    lib = e2e_harness.load_native_engine()
    engine = lib.gf_engine_create(64, 64, 3, 42)
    assert engine
    try:
        assert lib.gf_engine_force_tier(engine, 99) == -2
        assert lib.gf_engine_force_tier(engine, -1) == -2
    finally:
        lib.gf_engine_destroy(engine)

    with pytest.raises(ValueError):
        core.QualityTier.from_c_tier(99)


@pytest.mark.tier2
def test_f08_b4_degradation_keeps_outside_mask_spawn_zero(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    part = e2e_harness.particles()
    segmenter = _make_segmenter(e2e_harness)
    clean, frames, _ = generate_person_sequence(320, 240, num_frames=30, fps=30, seed=42)

    engine = part.ParticleEngine(width=320, height=240, seed=42)
    engine.trigger(0.0)
    for i, tier in enumerate(
        [core.QualityTier.HIGH] * 10 + [core.QualityTier.MEDIUM] * 10 + [core.QualityTier.LOW] * 10
    ):
        engine.force_tier(tier)
        m = segmenter.segment(frames[i], clean, tier)
        _, st = engine.step_and_render(
            live_rgb=frames[i],
            clean_rgb=clean,
            soft_mask=m.soft_mask,
            edge_dist=m.edge_distance,
            dt=1.0 / 30.0,
            elapsed=float(i) / 30.0,
            allow_live_read=True,
        )
        assert st.outside_mask_spawn_count == 0


@pytest.mark.tier2
def test_f08_b5_degradation_does_not_stall_pacer(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    part = e2e_harness.particles()
    LoopbackVirtualCamSink = require_module("dustout.virtualcam", "LoopbackVirtualCamSink")

    clean = generate_clean_room_plate(160, 120, seed=42)
    sm = core.ModeStateMachine(has_clean_plate=True)
    cm = pipe.CleanPlateManager(state_machine=sm)
    cm.capture_from_frames([clean])
    sink = LoopbackVirtualCamSink()
    eng = part.ParticleEngine(width=160, height=120, seed=42)
    eng.force_tier(core.QualityTier.LOW)
    pacer = pipe.OutputPacer(
        sm,
        cm,
        sink,
        width=160,
        height=120,
        target_fps=30.0,
        renderer=lambda ctx: eng.step_and_render(
            live_rgb=ctx.live_rgb,
            clean_rgb=ctx.clean_rgb,
            soft_mask=None,
            edge_dist=None,
            dt=ctx.dt_s,
            elapsed=ctx.elapsed_s,
            allow_live_read=ctx.allow_live_read,
        )[0],
    )
    pacer.start()
    try:
        time.sleep(0.25)
    finally:
        pacer.stop(timeout_s=2.0)

    assert sink.stats().frames_sent >= 5
    assert sink.stats().reopen_count == 0
    assert sink.stats().disconnect_count == 0


# ===========================================================================
# F09 Boundaries (5 tests)
# ===========================================================================


@pytest.mark.tier2
def test_f09_b1_gpu_init_failure_auto_cpu_fallback(
    e2e_harness: DustoutE2EHarness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    part = e2e_harness.particles()
    monkeypatch.setenv("DUSTOUT_FORCE_CPU", "1")
    engine = part.ParticleEngine(width=160, height=120, preferred_backend="metal", seed=42)
    clean = generate_clean_room_plate(160, 120, seed=42)
    out, metrics = engine.step_and_render(
        live_rgb=clean,
        clean_rgb=clean,
        soft_mask=np.zeros((120, 160), dtype=np.float32),
        edge_dist=np.zeros((120, 160), dtype=np.float32),
        dt=1.0 / 30.0,
        elapsed=0.0,
        allow_live_read=True,
    )
    assert out.shape == (120, 160, 3)
    assert str(metrics.active_backend).lower() in {"cpu", "metal", "opengl", "gl"}


@pytest.mark.tier2
def test_f09_b2_mid_session_backend_switch_keeps_sink_open(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    part = e2e_harness.particles()
    LoopbackVirtualCamSink = require_module("dustout.virtualcam", "LoopbackVirtualCamSink")
    CpuCls = part.CpuFallbackParticleEngine or part.ParticleEngine

    clean = generate_clean_room_plate(160, 120, seed=42)
    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, effect_duration=1.0, has_clean_plate=True)
    cm = pipe.CleanPlateManager(state_machine=sm, clock=clock)
    cm.capture_from_frames([clean])
    sink = LoopbackVirtualCamSink()
    assert sink.open(160, 120, 30) is True

    primary = part.ParticleEngine(width=160, height=120, seed=42)
    fallback = CpuCls(width=160, height=120, seed=42) if CpuCls is not part.ParticleEngine else part.ParticleEngine(width=160, height=120, preferred_backend="cpu", seed=42)
    pacer = pipe.OutputPacer(
        sm,
        cm,
        sink,
        width=160,
        height=120,
        target_fps=30.0,
        clock=clock,
        renderer=lambda ctx: primary.step_and_render(
            ctx.live_rgb, ctx.clean_rgb, None, None, ctx.dt_s, ctx.elapsed_s, ctx.allow_live_read
        )[0],
    )
    try:
        for _ in range(5):
            pacer.render_once()
            clock.advance_ns(33_333_333)
        pacer.set_renderer(
            lambda ctx: fallback.step_and_render(
                ctx.live_rgb, ctx.clean_rgb, None, None, ctx.dt_s, ctx.elapsed_s, ctx.allow_live_read
            )[0]
        )
        for _ in range(5):
            pacer.render_once()
            clock.advance_ns(33_333_333)
        st = sink.stats()
        assert st.frames_sent == 10
        assert st.reopen_count == 0
        assert st.disconnect_count == 0
    finally:
        sink.close()


@pytest.mark.tier2
def test_f09_b3_cpu_fallback_at_1280x720(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    part = e2e_harness.particles()
    segmenter = _make_segmenter(e2e_harness)
    clean, frames, _ = generate_person_sequence(1280, 720, num_frames=45, fps=30, seed=42)
    cfg = core.EffectConfig(effect_duration=0.7, fade_duration=0.4)

    engine = part.ParticleEngine(width=1280, height=720, preferred_backend="cpu", seed=42)
    engine.set_config(cfg)
    engine.trigger(0.0)
    out = None
    for i, frm in enumerate(frames):
        elapsed = float(i) / 30.0
        allow = elapsed < cfg.effect_duration
        m = segmenter.segment(frm, clean, core.QualityTier.LOW) if allow else None
        out, _ = engine.step_and_render(
            live_rgb=frm if allow else None,
            clean_rgb=clean,
            soft_mask=m.soft_mask if m is not None else None,
            edge_dist=m.edge_distance if m is not None else None,
            dt=1.0 / 30.0,
            elapsed=elapsed,
            allow_live_read=allow,
        )
    assert out is not None and out.shape == (720, 1280, 3)
    mae, _ = compute_clean_plate_metrics(out, clean)
    assert mae <= 1.5


@pytest.mark.tier2
def test_f09_b4_invalid_preferred_backend_rejected(
    e2e_harness: DustoutE2EHarness,
) -> None:
    lib = e2e_harness.load_native_engine()
    assert not lib.gf_engine_create(64, 64, 99, 42)
    assert not lib.gf_engine_create(0, 64, 3, 42)


@pytest.mark.tier2
def test_f09_b5_gf_engine_destroy_null_safe_noop(
    e2e_harness: DustoutE2EHarness,
) -> None:
    lib = e2e_harness.load_native_engine()
    lib.gf_engine_destroy(None)
    assert lib.gf_engine_reset(None) == -1


# ===========================================================================
# F10 Boundaries (5 tests)
# ===========================================================================


@pytest.mark.tier2
def test_f10_b1_adversarial_bright_flash_zero_leakage(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    Frame = core.Frame or require_module("dustout.core", "Frame")
    FrameRingBuffer = pipe.FrameRingBuffer or require_module("dustout.pipeline", "FrameRingBuffer")
    LoopbackVirtualCamSink = require_module("dustout.virtualcam", "LoopbackVirtualCamSink")

    clean = generate_clean_room_plate(160, 120, seed=42)
    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, effect_duration=0.5, has_clean_plate=True)
    cm = pipe.CleanPlateManager(state_machine=sm, clock=clock)
    cm.capture_from_frames([clean])
    ring = FrameRingBuffer(capacity=4)
    sink = LoopbackVirtualCamSink()
    assert sink.open(160, 120, 30) is True
    pacer = pipe.OutputPacer(
        sm, cm, sink, ring_buffer=ring, width=160, height=120, target_fps=30.0, clock=clock
    )

    try:
        assert sm.trigger_disintegration(clock.now_ns(), core.TriggerSource.UI) is True
        clock.advance_s(0.6)
        assert sm.step(clock.now_ns()) == core.PipelineMode.DISINTEGRATED

        red = np.tile(np.array([255, 0, 0], dtype=np.uint8), (120, 160, 1))
        white = np.full((120, 160, 3), 255, dtype=np.uint8)
        for seq, flash in enumerate((red, white, red, white)):
            ring.push(Frame(data=flash, timestamp_ns=clock.now_ns(), seq=seq))
            out = pacer.render_once()
            assert compute_clean_plate_metrics(out, clean) == (0.0, 0)
            clock.advance_ns(33_333_333)
    finally:
        sink.close()


@pytest.mark.tier2
def test_f10_b2_clock_jump_keeps_allow_live_false(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, effect_duration=0.5, has_clean_plate=True)

    assert sm.trigger_disintegration(clock.now_ns(), core.TriggerSource.UI) is True
    clock.advance_s(1.0)
    assert sm.step(clock.now_ns()) == core.PipelineMode.DISINTEGRATED

    clock.advance_s(3600.0)
    assert sm.allow_live_frame_read() is False
    assert sm.allow_live_frame_read(10**15) is False
    with pytest.raises(ValueError):
        sm.allow_live_frame_read(-1)


@pytest.mark.tier2
def test_f10_b3_c_abi_allow_live_zero_ignores_null_or_garbage_live(
    e2e_harness: DustoutE2EHarness,
) -> None:
    lib = e2e_harness.load_native_engine()
    engine = lib.gf_engine_create(64, 64, 3, 42)
    assert engine
    try:
        clean = np.full((64, 64, 3), 55, dtype=np.uint8)
        soft = np.ones((64, 64), dtype=np.float32)
        edge = np.full((64, 64), 0.5, dtype=np.float32)
        out = np.zeros_like(clean)
        metrics = GFMetrics()
        null_u8 = ctypes.POINTER(ctypes.c_uint8)()

        rc = lib.gf_engine_step_and_render(
            engine,
            null_u8,
            clean.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            soft.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            edge.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            1.0 / 30.0,
            2.0,
            0,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(metrics),
        )
        assert rc == 0
        assert np.array_equal(out, clean)
    finally:
        lib.gf_engine_destroy(engine)


@pytest.mark.tier2
def test_f10_b4_rapid_state_toggles_never_leak_live_in_locked_states(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    Frame = core.Frame or require_module("dustout.core", "Frame")
    FrameRingBuffer = pipe.FrameRingBuffer or require_module("dustout.pipeline", "FrameRingBuffer")
    LoopbackVirtualCamSink = require_module("dustout.virtualcam", "LoopbackVirtualCamSink")

    clean = generate_clean_room_plate(160, 120, seed=42)
    live = np.full((120, 160, 3), 210, dtype=np.uint8)
    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, effect_duration=0.5, has_clean_plate=True)
    cm = pipe.CleanPlateManager(state_machine=sm, clock=clock)
    cm.capture_from_frames([clean])
    ring = FrameRingBuffer(capacity=4)
    sink = LoopbackVirtualCamSink()
    assert sink.open(160, 120, 30) is True
    pacer = pipe.OutputPacer(
        sm, cm, sink, ring_buffer=ring, width=160, height=120, target_fps=30.0, clock=clock
    )

    try:
        seq = 0
        for _ in range(3):
            ring.push(Frame(data=live, timestamp_ns=clock.now_ns(), seq=seq))
            seq += 1
            assert np.array_equal(pacer.render_once(), live)

            assert sm.trigger_disintegration(clock.now_ns(), core.TriggerSource.UI) is True
            clock.advance_s(0.6)
            assert sm.step(clock.now_ns()) == core.PipelineMode.DISINTEGRATED
            assert sm.allow_live_frame_read() is False
            ring.push(Frame(data=live, timestamp_ns=clock.now_ns(), seq=seq))
            seq += 1
            assert np.array_equal(pacer.render_once(), clean)

            sm.set_override(core.PipelineMode.INVISIBLE, clock.now_ns())
            assert sm.allow_live_frame_read() is False
            assert np.array_equal(pacer.render_once(), clean)

            sm.set_override(core.PipelineMode.PRIVACY_SHUTTER, clock.now_ns())
            assert sm.allow_live_frame_read() is False
            shutter_out = pacer.render_once()
            assert not np.array_equal(shutter_out, live)

            sm.interrupt_restore(clock.now_ns())
            clock.advance_ns(33_333_333)
    finally:
        sink.close()


@pytest.mark.tier2
def test_f10_b5_invisible_blocks_live_read_pre_trigger(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    Frame = core.Frame or require_module("dustout.core", "Frame")
    FrameRingBuffer = pipe.FrameRingBuffer or require_module("dustout.pipeline", "FrameRingBuffer")
    LoopbackVirtualCamSink = require_module("dustout.virtualcam", "LoopbackVirtualCamSink")

    clean = generate_clean_room_plate(160, 120, seed=42)
    live = np.full((120, 160, 3), 240, dtype=np.uint8)
    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, has_clean_plate=True)
    cm = pipe.CleanPlateManager(state_machine=sm, clock=clock)
    cm.capture_from_frames([clean])
    ring = FrameRingBuffer(capacity=4)
    ring.push(Frame(data=live, timestamp_ns=clock.now_ns(), seq=0))
    sink = LoopbackVirtualCamSink()
    assert sink.open(160, 120, 30) is True
    pacer = pipe.OutputPacer(
        sm, cm, sink, ring_buffer=ring, width=160, height=120, target_fps=30.0, clock=clock
    )

    try:
        sm.set_override(core.PipelineMode.INVISIBLE, clock.now_ns())
        assert sm.allow_live_frame_read() is False
        assert np.array_equal(pacer.render_once(), clean)
    finally:
        sink.close()


# ===========================================================================
# F11 Boundaries (5 tests)
# ===========================================================================


@pytest.mark.tier2
def test_f11_b1_keyboard_typing_wav_zero_false_triggers(
    e2e_harness: DustoutE2EHarness,
    typing_wav_path: Path,
) -> None:
    audio = e2e_harness.audio_triggers()
    FixtureAudioInputStream = audio.FixtureAudioInputStream or require_module(
        "dustout.audio", "FixtureAudioInputStream"
    )
    det = audio.SnapDetector()
    det.set_sensitivity(0.5)
    events = []
    stream = FixtureAudioInputStream(typing_wav_path, chunk_frames=1024)
    done = threading.Event()
    chunks: list[tuple[np.ndarray, int]] = []
    stream.start(lambda s, ts: chunks.append((s.copy(), ts)))
    time.sleep(0.2)
    stream.stop()
    del done
    for samples, ts in chunks:
        if (ev := det.process_chunk(samples, 48000, ts)) is not None:
            events.append(ev)
    assert len(events) == 0


@pytest.mark.tier2
def test_f11_b2_steady_fan_noise_wav_zero_false_triggers(
    e2e_harness: DustoutE2EHarness,
    fan_wav_path: Path,
) -> None:
    audio = e2e_harness.audio_triggers()
    FixtureAudioInputStream = audio.FixtureAudioInputStream or require_module(
        "dustout.audio", "FixtureAudioInputStream"
    )
    det = audio.SnapDetector()
    det.set_sensitivity(0.5)
    chunks: list[tuple[np.ndarray, int]] = []
    stream = FixtureAudioInputStream(fan_wav_path, chunk_frames=1024)
    stream.start(lambda s, ts: chunks.append((s.copy(), ts)))
    time.sleep(0.2)
    stream.stop()
    events = [
        ev
        for samples, ts in chunks
        if (ev := det.process_chunk(samples, 48000, ts)) is not None
    ]
    assert len(events) == 0


@pytest.mark.tier2
def test_f11_b3_speech_wav_zero_false_triggers(
    e2e_harness: DustoutE2EHarness,
    speech_wav_path: Path,
) -> None:
    audio = e2e_harness.audio_triggers()
    FixtureAudioInputStream = audio.FixtureAudioInputStream or require_module(
        "dustout.audio", "FixtureAudioInputStream"
    )
    det = audio.SnapDetector()
    det.set_sensitivity(0.5)
    chunks: list[tuple[np.ndarray, int]] = []
    stream = FixtureAudioInputStream(speech_wav_path, chunk_frames=1024)
    stream.start(lambda s, ts: chunks.append((s.copy(), ts)))
    time.sleep(0.2)
    stream.stop()
    events = [
        ev
        for samples, ts in chunks
        if (ev := det.process_chunk(samples, 48000, ts)) is not None
    ]
    assert len(events) == 0


@pytest.mark.tier2
def test_f11_b4_sensitivity_0_vs_1_threshold_contrast(
    e2e_harness: DustoutE2EHarness,
) -> None:
    audio = e2e_harness.audio_triggers()
    sr = 48000
    samples = generate_snap_samples(
        sample_rate=sr, duration_s=1.5, snap_times_s=(0.5,), amplitude=0.15, seed=42
    )
    det_min = audio.SnapDetector()
    det_min.set_sensitivity(0.0)
    det_max = audio.SnapDetector()
    det_max.set_sensitivity(1.0)

    ev_min, ev_max = [], []
    for start in range(0, len(samples), 1024):
        ts = int(start / sr * 1_000_000_000)
        chunk = samples[start : start + 1024]
        if (e0 := det_min.process_chunk(chunk, sr, ts)) is not None:
            ev_min.append(e0)
        if (e1 := det_max.process_chunk(chunk, sr, ts)) is not None:
            ev_max.append(e1)
    assert len(ev_min) == 0
    assert len(ev_max) >= 1


@pytest.mark.tier2
def test_f11_b5_double_snap_within_cooldown_triggers_once(
    e2e_harness: DustoutE2EHarness,
) -> None:
    audio = e2e_harness.audio_triggers()
    sr = 48000
    close_snaps = generate_snap_samples(
        sample_rate=sr, duration_s=1.5, snap_times_s=(0.50, 0.62), amplitude=0.85, seed=42
    )
    spaced_snaps = generate_snap_samples(
        sample_rate=sr, duration_s=2.5, snap_times_s=(0.50, 2.00), amplitude=0.85, seed=42
    )

    det1 = audio.SnapDetector()
    hits_close = [
        ev
        for s in range(0, len(close_snaps), 1024)
        if (ev := det1.process_chunk(close_snaps[s : s + 1024], sr, int(s / sr * 1e9))) is not None
    ]
    det2 = audio.SnapDetector()
    hits_spaced = [
        ev
        for s in range(0, len(spaced_snaps), 1024)
        if (ev := det2.process_chunk(spaced_snaps[s : s + 1024], sr, int(s / sr * 1e9))) is not None
    ]
    assert len(hits_close) == 1
    assert len(hits_spaced) == 2


# ===========================================================================
# F12 Boundaries (5 tests)
# ===========================================================================


@pytest.mark.tier2
def test_f12_b1_invalid_empty_shortcut_returns_false(
    e2e_harness: DustoutE2EHarness,
) -> None:
    del e2e_harness
    HotkeyManager = require_module("dustout.triggers", "HotkeyManager")
    mgr = HotkeyManager(backend="mock")

    for bad_shortcut in ("", "Invalid+Key+!!!", "ctrl+shift"):
        rejected = False
        try:
            ok = mgr.register("disintegrate", bad_shortcut, lambda _ts: None)
            rejected = ok is False
        except ValueError:
            rejected = True
        assert rejected is True
    assert mgr.status().registered_actions == {}


@pytest.mark.tier2
def test_f12_b2_duplicate_shortcut_conflict_handled(
    e2e_harness: DustoutE2EHarness,
) -> None:
    del e2e_harness
    WinHotkeyManager = require_module("dustout.triggers", "WinHotkeyManager")

    claimed: set[tuple[int, int]] = set()

    def _register(_hwnd: Any, _id: int, mods: int, vk: int) -> bool:
        key = (mods, vk)
        if key in claimed:
            return False
        claimed.add(key)
        return True

    fake_user32 = types.SimpleNamespace(
        RegisterHotKey=_register,
        UnregisterHotKey=lambda _hwnd, _id: True,
    )
    mgr = WinHotkeyManager(user32=fake_user32)
    assert mgr.register("disintegrate", "ctrl+shift+d", lambda _ts: None) is True
    assert mgr.register("restore", "ctrl+shift+d", lambda _ts: None) is False
    assert mgr.status().last_error is not None
    mgr.unregister_all()


@pytest.mark.tier2
def test_f12_b3_unregister_all_stops_triggers(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    HotkeyManager = require_module("dustout.triggers", "HotkeyManager")
    clock = core.FixedClock(1_000_000_000)
    mgr = HotkeyManager(backend="mock", clock=clock)
    hits: list[int] = []
    assert mgr.register("disintegrate", "Ctrl+Shift+D", lambda ts: hits.append(ts)) is True
    mgr.unregister_all()

    assert mgr.simulate_hotkey("disintegrate") is False
    assert mgr.simulate_hotkey("Ctrl+Shift+D") is False
    assert hits == []


@pytest.mark.tier2
def test_f12_b4_hotkey_burst_10_presses_in_100ms_stable(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    HotkeyManager = require_module("dustout.triggers", "HotkeyManager")
    TriggerBus = require_module("dustout.triggers", "TriggerBus")

    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, effect_duration=2.5, has_clean_plate=True)
    bus = TriggerBus(state_machine=sm, clock=clock)
    mgr = HotkeyManager(backend="mock", clock=clock)
    assert mgr.register(
        "disintegrate",
        "Ctrl+Shift+D",
        lambda ts: bus.emit_trigger(core.TriggerSource.HOTKEY, ts),
    ) is True

    for _ in range(10):
        assert mgr.simulate_hotkey("disintegrate") is True
        clock.advance_ns(10_000_000)

    history = bus.history()
    assert len(history) == 10
    assert sum(1 for ev in history if ev.accepted) == 1
    assert sum(1 for ev in history if not ev.accepted and ev.reason == "already_disintegrating") == 9
    assert sm.mode == core.PipelineMode.DISINTEGRATING


@pytest.mark.tier2
def test_f12_b5_unavailable_platform_hotkey_degrades_gracefully(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    WinHotkeyManager = require_module("dustout.triggers", "WinHotkeyManager")
    TriggerBus = require_module("dustout.triggers", "TriggerBus")

    # On macOS/Linux without injected user32, WinHotkeyManager reports unavailable gracefully
    mgr = WinHotkeyManager(user32=None)
    st = mgr.status()
    assert st.supported is False
    assert st.limitation_message and len(st.limitation_message) > 10
    assert mgr.register("disintegrate", "ctrl+shift+d", lambda _ts: None) is False

    sm = core.ModeStateMachine(has_clean_plate=True)
    bus = TriggerBus(state_machine=sm)
    ev = bus.emit_trigger(core.TriggerSource.UI, 1000)
    assert ev.accepted is True
    assert sm.mode == core.PipelineMode.DISINTEGRATING


# ===========================================================================
# F13 Boundaries (5 tests)
# ===========================================================================


@pytest.mark.tier2
def test_f13_b1_malformed_post_config_returns_422(
    e2e_harness: DustoutE2EHarness,
) -> None:
    client = e2e_harness.app_client()
    r1 = client.post("/api/config", json={"effect_duration": 99.0})
    r2 = client.post("/api/config", json={"nonexistent_control": 1.0})
    r3 = client.post("/api/config", content="{bad json", headers={"Content-Type": "application/json"})
    assert r1.status_code in (400, 422)
    assert r2.status_code in (400, 422)
    assert r3.status_code in (400, 422)


@pytest.mark.tier2
def test_f13_b2_invalid_override_mode_returns_4xx(
    e2e_harness: DustoutE2EHarness,
) -> None:
    client = e2e_harness.app_client()
    r = client.post("/api/override", json={"mode": "nonexistent_mode"})
    assert 400 <= r.status_code < 500


@pytest.mark.tier2
def test_f13_b3_concurrent_trigger_restore_consistent_state(
    e2e_harness: DustoutE2EHarness,
) -> None:
    client = e2e_harness.app_client()
    assert client.post("/api/clean-plate").status_code == 200
    codes: list[int] = []

    def _worker(idx: int) -> None:
        ep = "/api/trigger" if idx % 2 == 0 else "/api/restore"
        codes.append(client.post(ep).status_code)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert len(codes) == 10 and all(c == 200 for c in codes)
    state = client.get("/api/state").json()
    assert state["mode"] in {"live", "disintegrating", "disintegrated"}


@pytest.mark.tier2
def test_f13_b4_trigger_without_clean_plate_falls_back_to_shutter(
    e2e_harness: DustoutE2EHarness,
) -> None:
    client = e2e_harness.app_client()
    client.post("/api/trigger")
    st = client.get("/api/state").json()
    if not st.get("has_clean_plate", False):
        assert st["mode"] == "privacy_shutter"
    else:
        assert st["mode"] in {"disintegrating", "disintegrated"}


@pytest.mark.tier2
def test_f13_b5_ws_disconnect_does_not_crash_pacer(
    e2e_harness: DustoutE2EHarness,
) -> None:
    client = e2e_harness.app_client()
    with client.websocket_connect("/ws/preview"):
        pass
    assert client.get("/api/state").status_code == 200
    assert client.post("/api/clean-plate").status_code == 200
    assert client.post("/api/trigger").status_code == 200


# ===========================================================================
# F14 Boundaries (5 tests)
# ===========================================================================


@pytest.mark.tier2
def test_f14_b1_camera_and_mic_denied_allows_ui_shutter(
    e2e_harness: DustoutE2EHarness,
) -> None:
    client = e2e_harness.app_client()
    assert client.get("/api/state").status_code == 200
    assert client.post("/api/override", json={"mode": "privacy_shutter"}).status_code == 200
    assert client.get("/api/state").json()["mode"] == "privacy_shutter"
    assert client.post("/api/restore").status_code == 200


@pytest.mark.tier2
def test_f14_b2_permission_schema_valid_across_enums(
    e2e_harness: DustoutE2EHarness,
) -> None:
    del e2e_harness
    PermissionStatus = require_module("dustout.triggers", "PermissionStatus")
    PermissionStatusProvider = require_module("dustout.triggers", "PermissionStatusProvider")

    for status_enum in list(PermissionStatus):
        prov = PermissionStatusProvider(
            probe_fn=lambda s=status_enum.value: {
                "microphone": s,
                "hotkey": s,
                "camera": s,
                "mic_device_available": int(s == "granted"),
                "cam_device_available": int(s == "granted"),
            }
        )
        report = prov.check_all()
        payload = report.to_dict()
        assert payload["microphone"]["status"] == status_enum.value
        assert payload["hotkey"]["status"] == status_enum.value
        assert payload["camera"]["status"] == status_enum.value


@pytest.mark.tier2
def test_f14_b3_api_state_exposes_zero_raw_audio_samples(
    e2e_harness: DustoutE2EHarness,
) -> None:
    client = e2e_harness.app_client()
    data = client.get("/api/state").json()
    assert _json_contains_audio_blob(data) is False


@pytest.mark.tier2
def test_f14_b4_denied_mic_non_empty_warning_text(
    e2e_harness: DustoutE2EHarness,
) -> None:
    del e2e_harness
    PermissionStatusProvider = require_module("dustout.triggers", "PermissionStatusProvider")
    prov = PermissionStatusProvider(probe_fn=lambda: {"microphone": "denied"})
    perm = prov.microphone_status()
    assert len(perm.limitation_message.strip()) > 10
    assert len(perm.remediation.strip()) > 10


@pytest.mark.tier2
def test_f14_b5_missing_audio_device_index_handled_cleanly(
    e2e_harness: DustoutE2EHarness,
) -> None:
    audio = e2e_harness.audio_triggers()
    PermissionStatus = audio.PermissionStatus or require_module("dustout.triggers", "PermissionStatus")
    stream = audio.AudioInputStream(device_index=-1)
    assert stream.start(lambda _s, _ts: None) is False
    assert stream.permission_status() in {PermissionStatus.UNAVAILABLE, PermissionStatus.DENIED}
    stream.stop()


# ===========================================================================
# F15 Boundaries (5 tests)
# ===========================================================================


@pytest.mark.tier2
def test_f15_b1_out_of_bounds_low_rejected_all_9_controls(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    CONTROL_BOUNDS = require_module("dustout.core.config", "CONTROL_BOUNDS")

    assert len(CONTROL_BOUNDS) == 9
    for field_name, (lo, _hi) in CONTROL_BOUNDS.items():
        with pytest.raises(ValueError):
            core.EffectConfig(**{field_name: lo - 0.01})
        with pytest.raises(ValueError):
            core.EffectConfig(**{field_name: float("nan")})
        with pytest.raises(ValueError):
            core.EffectConfig(**{field_name: float("-inf")})


@pytest.mark.tier2
def test_f15_b2_out_of_bounds_high_rejected_all_9_controls(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    CONTROL_BOUNDS = require_module("dustout.core.config", "CONTROL_BOUNDS")

    assert len(CONTROL_BOUNDS) == 9
    for field_name, (_lo, hi) in CONTROL_BOUNDS.items():
        with pytest.raises(ValueError):
            core.EffectConfig(**{field_name: hi + 0.01})
        with pytest.raises(ValueError):
            core.EffectConfig(**{field_name: float("inf")})


@pytest.mark.tier2
def test_f15_b3_exact_min_and_max_bounds_accepted(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    CONTROL_BOUNDS = require_module("dustout.core.config", "CONTROL_BOUNDS")

    min_kwargs = {k: lo for k, (lo, _hi) in CONTROL_BOUNDS.items()}
    max_kwargs = {k: hi for k, (_lo, hi) in CONTROL_BOUNDS.items()}
    for kwargs in (min_kwargs, max_kwargs):
        cfg = core.EffectConfig(**kwargs)
        restored = core.EffectConfig.from_dict(cfg.to_dict(include_overrides=True))
        assert restored.to_dict(include_overrides=True) == cfg.to_dict(include_overrides=True)


@pytest.mark.tier2
def test_f15_b4_partial_config_patch_preserves_untouched_fields(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    base = core.EffectConfig(
        style=core.DisintegrationStyle.RISING_UPWARD,
        effect_duration=3.1,
        particle_density=0.82,
        snap_enabled=False,
    )
    patched = base.with_updates(particle_size=10.0)
    assert patched.particle_size == 10.0
    assert patched.style == base.style
    assert patched.effect_duration == base.effect_duration
    assert patched.particle_density == base.particle_density
    assert patched.wind_direction == base.wind_direction
    assert patched.snap_enabled is False


@pytest.mark.tier2
def test_f15_b5_non_boolean_snap_enabled_and_bool_float_rejected(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    with pytest.raises(TypeError):
        core.EffectConfig(snap_enabled="yes")
    with pytest.raises(TypeError):
        core.EffectConfig(snap_enabled=1)
    with pytest.raises(TypeError):
        core.EffectConfig(effect_duration=True)


# ===========================================================================
# F16 Boundaries (5 tests)
# ===========================================================================


@pytest.mark.tier2
def test_f16_b1_interrupt_at_t0_same_frame_as_trigger(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    sm = core.ModeStateMachine(has_clean_plate=True)
    assert sm.trigger_disintegration(1000, core.TriggerSource.UI) is True
    sm.interrupt_restore(1000)
    assert sm.mode == core.PipelineMode.LIVE
    assert sm.allow_live_frame_read(1000) is True


@pytest.mark.tier2
def test_f16_b2_interrupt_at_99_percent_progress(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, effect_duration=2.0, has_clean_plate=True)

    assert sm.trigger_disintegration(clock.now_ns(), core.TriggerSource.UI) is True
    clock.advance_s(1.98)
    assert sm.step(clock.now_ns()) == core.PipelineMode.DISINTEGRATING
    sm.interrupt_restore(clock.now_ns())
    assert sm.mode == core.PipelineMode.LIVE
    assert sm.clear_particles is True


@pytest.mark.tier2
def test_f16_b3_interrupt_while_already_live_safe_noop(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    sm = core.ModeStateMachine(has_clean_plate=True)
    assert sm.mode == core.PipelineMode.LIVE
    sm.interrupt_restore(1000)
    assert sm.mode == core.PipelineMode.LIVE
    assert sm.allow_live_frame_read(1000) is True


@pytest.mark.tier2
def test_f16_b4_interrupt_clears_overrides(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    sm = core.ModeStateMachine(has_clean_plate=True)

    for override in (core.PipelineMode.INVISIBLE, core.PipelineMode.PRIVACY_SHUTTER):
        sm.set_override(override, 1000)
        assert sm.mode == override
        sm.interrupt_restore(2000)
        assert sm.mode == core.PipelineMode.LIVE
        assert sm.allow_live_frame_read(2000) is True


@pytest.mark.tier2
def test_f16_b5_interrupt_during_cpu_fallback_clears_particles(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    part = e2e_harness.particles()
    segmenter = _make_segmenter(e2e_harness)
    clean, frames, _ = generate_person_sequence(160, 120, num_frames=30, fps=30, seed=42)

    engine = part.ParticleEngine(width=160, height=120, preferred_backend="cpu", seed=42)
    engine.trigger(0.0)
    for i in range(12):
        m = segmenter.segment(frames[i], clean, core.QualityTier.HIGH)
        _, st = engine.step_and_render(
            frames[i], clean, m.soft_mask, m.edge_distance, 1.0 / 30.0, float(i) / 30.0, True
        )
    assert st.active_particles > 0

    engine.reset()
    out, st_after = engine.step_and_render(
        frames[12], clean, None, None, 1.0 / 30.0, 0.0, True
    )
    assert st_after.active_particles == 0
    assert compute_clean_plate_metrics(out, frames[12])[0] <= 1.5


# ===========================================================================
# F17 Boundaries (5 tests)
# ===========================================================================


@pytest.mark.tier2
def test_f17_b1_invisible_shutter_invisible_keeps_sink_open(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    render_shutter = require_module("dustout.pipeline", "render_privacy_shutter_card")
    LoopbackVirtualCamSink = require_module("dustout.virtualcam", "LoopbackVirtualCamSink")

    clean = generate_clean_room_plate(160, 120, seed=42)
    shutter = render_shutter(160, 120)
    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, has_clean_plate=True)
    cm = pipe.CleanPlateManager(state_machine=sm, clock=clock)
    cm.capture_from_frames([clean])
    sink = LoopbackVirtualCamSink()
    assert sink.open(160, 120, 30) is True
    pacer = pipe.OutputPacer(sm, cm, sink, width=160, height=120, target_fps=30.0, clock=clock)

    try:
        sm.set_override(core.PipelineMode.INVISIBLE, clock.now_ns())
        assert np.array_equal(pacer.render_once(), clean)
        clock.advance_ns(33_333_333)
        sm.set_override(core.PipelineMode.PRIVACY_SHUTTER, clock.now_ns())
        assert np.array_equal(pacer.render_once(), shutter)
        clock.advance_ns(33_333_333)
        sm.set_override(core.PipelineMode.INVISIBLE, clock.now_ns())
        assert np.array_equal(pacer.render_once(), clean)
        assert sink.stats().reopen_count == 0
        assert sink.stats().disconnect_count == 0
    finally:
        sink.close()


@pytest.mark.tier2
def test_f17_b2_privacy_shutter_works_with_stalled_camera(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    render_shutter = require_module("dustout.pipeline", "render_privacy_shutter_card")
    FrameRingBuffer = pipe.FrameRingBuffer or require_module("dustout.pipeline", "FrameRingBuffer")
    LoopbackVirtualCamSink = require_module("dustout.virtualcam", "LoopbackVirtualCamSink")

    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, has_clean_plate=False)
    cm = pipe.CleanPlateManager(state_machine=sm, clock=clock)
    ring = FrameRingBuffer(capacity=4)  # empty / stalled camera
    sink = LoopbackVirtualCamSink()
    assert sink.open(160, 120, 30) is True
    pacer = pipe.OutputPacer(
        sm, cm, sink, ring_buffer=ring, width=160, height=120, target_fps=30.0, clock=clock
    )
    expected = render_shutter(160, 120)

    try:
        sm.set_override(core.PipelineMode.PRIVACY_SHUTTER, clock.now_ns())
        for _ in range(5):
            assert np.array_equal(pacer.render_once(), expected)
            clock.advance_ns(33_333_333)
    finally:
        sink.close()


@pytest.mark.tier2
def test_f17_b3_on_effect_error_mid_disintegration_clears_particles(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    sm = core.ModeStateMachine(has_clean_plate=True)
    assert sm.trigger_disintegration(1000, core.TriggerSource.UI) is True
    assert sm.mode == core.PipelineMode.DISINTEGRATING

    target = sm.on_effect_error("gl_context_lost", t_ns=2000)
    assert target == core.PipelineMode.INVISIBLE
    assert sm.clear_particles is True
    assert sm.allow_live_frame_read() is False


@pytest.mark.tier2
def test_f17_b4_invalid_override_rejected(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    sm = core.ModeStateMachine(has_clean_plate=True)
    with pytest.raises(ValueError):
        sm.set_override(core.PipelineMode.DISINTEGRATED)
    with pytest.raises(ValueError):
        sm.set_override("bogus_mode")  # type: ignore[arg-type]


@pytest.mark.tier2
def test_f17_b5_exiting_override_returns_to_clean_live(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    sm = core.ModeStateMachine(has_clean_plate=True)
    sm.set_override(core.PipelineMode.PRIVACY_SHUTTER, 1000)
    assert sm.set_override(None, 2000) == core.PipelineMode.LIVE
    assert sm.clear_particles is True
    assert sm.allow_live_frame_read(2000) is True
    assert sm.set_override(None, 3000) == core.PipelineMode.LIVE


# ===========================================================================
# F18 Boundaries (5 tests)
# ===========================================================================


@pytest.mark.tier2
def test_f18_b1_distinct_seeds_produce_distinct_trajectories(
    e2e_harness: DustoutE2EHarness,
) -> None:
    clean, frames, _ = generate_person_sequence(320, 240, num_frames=45, fps=30, seed=42)
    r1 = e2e_harness.run_sequence(clean, frames, fps=30, trigger_idx=5, seed=42)
    r2 = e2e_harness.run_sequence(clean, frames, fps=30, trigger_idx=5, seed=99)
    assert not np.array_equal(r1.output_frames[20], r2.output_frames[20])


@pytest.mark.tier2
def test_f18_b2_fixed_clock_rejects_negative_delta(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    with pytest.raises(ValueError):
        core.FixedClock(initial_ns=-1)
    c = core.FixedClock(0)
    with pytest.raises(ValueError):
        c.advance_ns(-1)
    with pytest.raises(ValueError):
        c.advance_s(-0.1)
    with pytest.raises(ValueError):
        c.advance_s(math.nan)


@pytest.mark.tier2
def test_f18_b3_missing_fixture_path_raises_file_not_found(
    e2e_harness: DustoutE2EHarness,
    tmp_path: Path,
) -> None:
    e2e_harness.pipeline()
    FixtureFrameSource = require_module("dustout.pipeline", "FixtureFrameSource")
    with pytest.raises(FileNotFoundError):
        FixtureFrameSource(path=tmp_path / "does_not_exist.mp4")


@pytest.mark.tier2
def test_f18_b4_hd_1280x720_deterministic_replay(
    e2e_harness: DustoutE2EHarness,
) -> None:
    clean, frames, _ = generate_person_sequence(1280, 720, num_frames=30, fps=30, seed=42)
    r1 = e2e_harness.run_sequence(clean, frames, fps=30, trigger_idx=5, seed=42)
    r2 = e2e_harness.run_sequence(clean, frames, fps=30, trigger_idx=5, seed=42)
    assert len(r1.output_frames) == len(r2.output_frames) == 30
    assert all(np.array_equal(a, b) for a, b in zip(r1.output_frames, r2.output_frames))


@pytest.mark.tier2
def test_f18_b5_seeded_rng_does_not_mutate_global_np_random(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    np.random.seed(12345)
    before = np.random.get_state()

    rng = core.SeededRNG(seed=42)
    for _ in range(100):
        _ = rng.uniform(size=16)
        _ = rng.normal(size=16)
        _ = rng.integers(0, 100, size=8)

    after = np.random.get_state()
    assert before[0] == after[0]
    assert np.array_equal(before[1], after[1])
    assert before[2:] == after[2:]


# ===========================================================================
# F19 Boundaries (5 tests)
# ===========================================================================


@pytest.mark.tier2
def test_f19_b1_gf_engine_header_free_of_objc_metal_types(
    e2e_harness: DustoutE2EHarness,
) -> None:
    engine_h = e2e_harness.repo_root / "native" / "engine" / "include" / "gf_engine.h"
    assert engine_h.is_file()
    raw = engine_h.read_text(encoding="utf-8")
    stripped = re.sub(r"/\*.*?\*/", "", raw, flags=re.DOTALL)
    stripped = re.sub(r"//[^\n]*", "", stripped)
    forbidden = re.compile(r"\b(?:MTL\w*|NS[A-Z]\w*|CGImageRef|HWND|DWORD|HMODULE)\b|id\s*<")
    assert forbidden.search(stripped) is None


@pytest.mark.tier2
def test_f19_b2_windows_mock_adapters_reject_invalid_handles_and_params(
    e2e_harness: DustoutE2EHarness,
) -> None:
    del e2e_harness
    WinVirtualCamSink = require_module("dustout.virtualcam", "WinVirtualCamSink")
    probe_win = require_module("dustout.virtualcam", "probe_win_vcam_status")

    status_unready = probe_win(
        platform="win32",
        registry_probe=lambda _clsid: False,
        pyvirtualcam_module=None,
    )
    assert status_unready.ready is False
    assert status_unready.limitation_reason and len(status_unready.limitation_reason) > 0

    sink = WinVirtualCamSink(pyvirtualcam_module=None, status_prober=lambda: status_unready)
    with pytest.raises(ValueError):
        sink.open(0, 480, 30)
    assert sink.open(64, 48, 30) is False
    assert sink.send(np.zeros((48, 64, 3), dtype=np.uint8), 100) is False


@pytest.mark.tier2
def test_f19_b3_config_json_roundtrip_identical(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    for style in list(core.DisintegrationStyle):
        cfg = core.EffectConfig(
            style=style,
            effect_duration=3.25,
            particle_density=0.72,
            particle_size=4.5,
            wind_intensity=1.1,
            turbulence=0.8,
            snap_sensitivity=0.65,
            snap_enabled=False,
        )
        raw_json = json.dumps(cfg.to_dict(include_overrides=True))
        roundtripped = core.EffectConfig.from_dict(json.loads(raw_json))
        assert roundtripped.to_dict(include_overrides=True) == cfg.to_dict(include_overrides=True)


@pytest.mark.tier2
def test_f19_b4_missing_vision_onnx_falls_back_to_background_ref(
    e2e_harness: DustoutE2EHarness,
    person_sequence_vga: tuple[np.ndarray, list[np.ndarray], list[np.ndarray]],
) -> None:
    core = e2e_harness.core()
    SegmenterBackend = require_module("dustout.segmentation.base", "SegmenterBackend")
    assert SegmenterBackend.BACKGROUND_REF.value == "background_ref"

    clean, frames, gt_masks = person_sequence_vga
    segmenter = _make_segmenter(e2e_harness)
    res = segmenter.segment(frames[10], clean, core.QualityTier.HIGH)
    assert _binary_iou(res.binary_mask, gt_masks[10]) >= 0.70


@pytest.mark.tier2
def test_f19_b5_windows_docs_cover_wasapi_hotkeys_virtualcam(
    e2e_harness: DustoutE2EHarness,
) -> None:
    win_doc = e2e_harness.repo_root / "docs" / "WINDOWS_SETUP.md"
    if not win_doc.is_file():
        pytest.skip("docs/WINDOWS_SETUP.md not yet authored (M6)")

    text = win_doc.read_text(encoding="utf-8").lower()
    assert "wasapi" in text
    assert "registerhotkey" in text
    assert ("directshow" in text) or ("virtualcam" in text) or ("obs" in text)
    assert ("mediafoundation" in text) or ("media foundation" in text)
    assert "opengl" in text
