# Copyright 2026 Dustout Contributors. All Rights Reserved.
"""Tier 1 opaque-box E2E tests for core pipeline features (F01-F04, F10, F15-F18)."""

from __future__ import annotations

import ctypes
import inspect
import math
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from .fixtures.audio_gen import generate_snap_samples
from .fixtures.video_gen import (
    generate_clean_room_plate,
    generate_person_sequence,
    write_video_file,
)
from .harness import GFEffectConfig, GFMetrics, DustoutE2EHarness, require_module
from .rubric_exporter import compute_clean_plate_metrics


# ---------------------------------------------------------------------------
# Local opaque-box test helpers (zero top-level dustout imports)
# ---------------------------------------------------------------------------


def _make_segmenter(e2e_harness: DustoutE2EHarness) -> Any:
    """Resolve an instantiable segmenter cleanly across M3/M4 transitions."""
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


def _resolve_mask_result_cls(e2e_harness: DustoutE2EHarness) -> Any:
    try:
        seg = e2e_harness.segmentation()
        return seg.MaskResult
    except pytest.skip.Exception:
        return require_module("dustout.core", "MaskResult")


def _binary_iou(pred_u8: np.ndarray, gt_u8: np.ndarray) -> float:
    p = pred_u8 > 0
    g = gt_u8 > 0
    inter = int(np.count_nonzero(p & g))
    union = int(np.count_nonzero(p | g))
    return 1.0 if union == 0 else float(inter) / float(union)


def _mask_bbox(mask_u8: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask_u8 > 0)
    assert len(xs) > 0 and len(ys) > 0, "Expected non-empty ground-truth mask"
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _erode_binary(mask_bool: np.ndarray, radius: int) -> np.ndarray:
    h, w = mask_bool.shape
    padded = np.pad(mask_bool, radius, mode="constant", constant_values=False)
    out = np.ones((h, w), dtype=bool)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            out &= padded[dy : dy + h, dx : dx + w]
    return out


def _dust_energy_centroid(
    frame_rgb: np.ndarray,
    clean_rgb: np.ndarray,
    live_rgb: np.ndarray,
    threshold: float = 12.0,
) -> tuple[float, float, float]:
    """Return (total_dust_energy, cx, cy) for pixels differing from both clean and live."""
    f16 = frame_rgb.astype(np.int16)
    c16 = clean_rgb.astype(np.int16)
    l16 = live_rgb.astype(np.int16)
    d_clean = np.abs(f16 - c16).mean(axis=2)
    d_live = np.abs(f16 - l16).mean(axis=2)
    dust_mask = (d_clean > threshold) & (d_live > threshold)
    energy = np.where(dust_mask, d_clean, 0.0)
    total = float(energy.sum())
    if total <= 0.0:
        h, w = frame_rgb.shape[:2]
        return 0.0, float(w) * 0.5, float(h) * 0.5
    ys, xs = np.mgrid[0 : frame_rgb.shape[0], 0 : frame_rgb.shape[1]]
    cx = float((energy * xs).sum() / total)
    cy = float((energy * ys).sum() / total)
    return total, cx, cy


# ===========================================================================
# F01 — Live Camera Ingestion & Non-Blocking Frame Pump (5 tests)
# ===========================================================================


@pytest.mark.tier1
def test_f01_frame_source_open_read_close(e2e_harness: DustoutE2EHarness) -> None:
    e2e_harness.pipeline()
    FixtureFrameSource = require_module("dustout.pipeline", "FixtureFrameSource")

    src = FixtureFrameSource(seed=42, max_frames=5)
    assert src.is_open is False
    opened = src.open(width=320, height=240, fps=30)
    try:
        assert opened is True
        assert src.is_open is True
        frames = [src.read(100) for _ in range(3)]
        assert all(f is not None for f in frames)
        for idx, frame in enumerate(frames):
            assert frame is not None
            assert frame.shape == (240, 320, 3)
            assert frame.data.dtype == np.uint8
            assert frame.seq == idx
    finally:
        src.close()
    assert src.is_open is False


@pytest.mark.tier1
def test_f01_non_blocking_pacer_under_slow_source(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    FixtureFrameSource = require_module("dustout.pipeline", "FixtureFrameSource")
    LoopbackVirtualCamSink = require_module("dustout.virtualcam", "LoopbackVirtualCamSink")

    clean = generate_clean_room_plate(160, 120, seed=42)
    src = FixtureFrameSource(seed=42, read_delay_s=0.12)
    sm = core.ModeStateMachine(has_clean_plate=True)
    cm = pipe.CleanPlateManager(state_machine=sm)
    cm.capture_from_frames([clean])
    sink = LoopbackVirtualCamSink(max_history=100)
    pacer = pipe.OutputPacer(
        sm,
        cm,
        sink,
        frame_source=src,
        width=160,
        height=120,
        target_fps=30.0,
    )

    pacer.start()
    try:
        time.sleep(0.55)
    finally:
        pacer.stop(timeout_s=2.0)

    sink_stats = sink.stats()
    pacer_stats = pacer.stats()
    assert sink_stats.measured_fps >= 24.0
    assert pacer_stats.measured_fps >= 24.0
    assert sink_stats.frames_sent >= 12
    assert sink_stats.reopen_count == 0
    assert sink_stats.disconnect_count == 0


@pytest.mark.tier1
def test_f01_ring_buffer_delivers_latest_frame(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    FrameRingBuffer = pipe.FrameRingBuffer
    if FrameRingBuffer is None:
        FrameRingBuffer = require_module("dustout.pipeline", "FrameRingBuffer")
    Frame = core.Frame or require_module("dustout.core", "Frame")

    buf = FrameRingBuffer(capacity=3)
    for i in range(8):
        img = np.full((32, 32, 3), i * 20, dtype=np.uint8)
        assert buf.push(Frame(data=img, timestamp_ns=(i + 1) * 1_000_000, seq=i)) is True

    stats_before = buf.stats()
    assert stats_before.size == 3
    assert stats_before.total_pushed == 8
    assert stats_before.total_dropped == 5

    latest = buf.pop_latest(timeout_ms=0)
    stats_after = buf.stats()
    assert latest is not None
    assert latest.seq == 7
    assert int(latest.data[0, 0, 0]) == 140
    assert len(buf) == 0
    assert stats_after.total_popped == 1


@pytest.mark.tier1
def test_f01_source_capabilities_contract(e2e_harness: DustoutE2EHarness) -> None:
    e2e_harness.pipeline()
    FixtureFrameSource = require_module("dustout.pipeline", "FixtureFrameSource")
    SourceCapabilities = require_module("dustout.pipeline", "SourceCapabilities")

    src = FixtureFrameSource(seed=42, max_frames=12)
    assert src.open(width=640, height=480, fps=30) is True
    try:
        caps = src.capabilities()
    finally:
        src.close()

    assert isinstance(caps, SourceCapabilities)
    assert caps.width == 640
    assert caps.height == 480
    assert caps.fps == 30.0
    assert caps.is_live is False
    assert caps.frame_count == 12
    assert isinstance(caps.source_id, str) and len(caps.source_id) > 0
    assert isinstance(caps.backend, str) and len(caps.backend) > 0


@pytest.mark.tier1
def test_f01_multi_resolution_ingestion(e2e_harness: DustoutE2EHarness) -> None:
    e2e_harness.pipeline()
    FixtureFrameSource = require_module("dustout.pipeline", "FixtureFrameSource")

    for w, h in ((640, 480), (1280, 720)):
        src = FixtureFrameSource(seed=42, max_frames=3)
        assert src.open(width=w, height=h, fps=30) is True
        try:
            f0 = src.read(100)
            f1 = src.read(100)
            caps = src.capabilities()
        finally:
            src.close()

        assert f0 is not None and f1 is not None
        assert f0.shape == (h, w, 3) and f0.data.dtype == np.uint8
        assert f1.shape == (h, w, 3) and f1.data.dtype == np.uint8
        assert caps.width == w and caps.height == h
        assert float(f0.data.std()) > 5.0


# ===========================================================================
# F02 — Empty-Room Background ("Clean Plate") Capture (5 tests)
# ===========================================================================


@pytest.mark.tier1
def test_f02_multi_frame_clean_plate_averaging(e2e_harness: DustoutE2EHarness) -> None:
    pipe = e2e_harness.pipeline()
    gt = generate_clean_room_plate(320, 240, seed=42)
    rng = np.random.default_rng(42)
    noisy_frames = [
        np.clip(
            np.rint(gt.astype(np.float32) + rng.normal(0.0, 2.5, size=gt.shape)),
            0.0,
            255.0,
        ).astype(np.uint8)
        for _ in range(8)
    ]

    mgr = pipe.CleanPlateManager()
    record = mgr.capture_from_frames(noisy_frames)
    plate = mgr.get_clean_plate()

    assert record.frame_count == 8
    assert plate is not None
    mae, _ = compute_clean_plate_metrics(plate, gt)
    assert mae <= 2.0


@pytest.mark.tier1
def test_f02_get_clean_plate_shape_dtype(e2e_harness: DustoutE2EHarness) -> None:
    pipe = e2e_harness.pipeline()
    plate = generate_clean_room_plate(320, 240, seed=42)

    mgr = pipe.CleanPlateManager()
    assert mgr.has_clean_plate is False
    assert mgr.get_clean_plate() is None

    mgr.capture_from_frames([plate])
    out = mgr.get_clean_plate()
    assert out is not None
    assert out.shape == (240, 320, 3)
    assert out.dtype == np.uint8
    assert mgr.has_clean_plate is True
    assert np.array_equal(out, plate)


@pytest.mark.tier1
def test_f02_matches_shape_true_and_false(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    Frame = core.Frame or require_module("dustout.core", "Frame")

    mgr = pipe.CleanPlateManager()
    mgr.capture_from_frames([generate_clean_room_plate(320, 240, seed=42)])

    assert mgr.matches_shape(np.zeros((240, 320, 3), dtype=np.uint8)) is True
    assert mgr.matches_shape(Frame(data=np.zeros((240, 320, 3), dtype=np.uint8), timestamp_ns=0)) is True
    assert mgr.matches_shape((240, 320)) is True
    assert mgr.matches_shape(np.zeros((480, 640, 3), dtype=np.uint8)) is False
    assert mgr.matches_shape((480, 640, 3)) is False


@pytest.mark.tier1
def test_f02_recapture_overwrites_previous_plate(e2e_harness: DustoutE2EHarness) -> None:
    pipe = e2e_harness.pipeline()
    p1 = generate_clean_room_plate(320, 240, seed=42)
    p2 = generate_clean_room_plate(320, 240, seed=99)

    mgr = pipe.CleanPlateManager()
    mgr.capture_from_frames([p1])
    first = mgr.get_clean_plate()
    mgr.capture_from_frames([p2])
    second = mgr.get_clean_plate()

    assert first is not None and second is not None
    assert np.array_equal(first, p1)
    assert np.array_equal(second, p2)
    assert not np.array_equal(first, second)


@pytest.mark.tier1
def test_f02_clean_plate_persists_across_triggers(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    plate = generate_clean_room_plate(160, 120, seed=42)
    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, effect_duration=0.5, has_clean_plate=False)
    mgr = pipe.CleanPlateManager(state_machine=sm, clock=clock)
    mgr.capture_from_frames([plate])
    assert sm.has_clean_plate is True

    for _ in range(2):
        assert sm.trigger_disintegration(clock.now_ns(), core.TriggerSource.UI) is True
        clock.advance_s(0.6)
        assert sm.step(clock.now_ns()) == core.PipelineMode.DISINTEGRATED
        assert mgr.has_clean_plate is True
        assert np.array_equal(mgr.get_clean_plate(), plate)
        sm.interrupt_restore(clock.now_ns())
        assert sm.mode == core.PipelineMode.LIVE
        assert np.array_equal(mgr.get_clean_plate(), plate)


# ===========================================================================
# F03 — Continuous Virtual Camera Output Sink (5 tests)
# ===========================================================================


@pytest.mark.tier1
def test_f03_sink_open_send_close_lifecycle(e2e_harness: DustoutE2EHarness) -> None:
    e2e_harness.pipeline()
    LoopbackVirtualCamSink = require_module("dustout.virtualcam", "LoopbackVirtualCamSink")

    sink = LoopbackVirtualCamSink()
    frame = generate_clean_room_plate(160, 120, seed=42)
    assert sink.stats().is_open is False

    assert sink.open(160, 120, 30) is True
    assert sink.stats().is_open is True
    for pts in (100, 200, 300):
        assert sink.send(frame, pts) is True

    st = sink.stats()
    assert st.frames_sent == 3
    assert st.reopen_count == 0
    assert st.disconnect_count == 0
    assert st.last_pts_ns == 300

    sink.close()
    assert sink.stats().is_open is False


@pytest.mark.tier1
def test_f03_zero_reopen_disconnect_across_disintegration(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    LoopbackVirtualCamSink = require_module("dustout.virtualcam", "LoopbackVirtualCamSink")

    clean = generate_clean_room_plate(160, 120, seed=42)
    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, effect_duration=0.5, has_clean_plate=True)
    cm = pipe.CleanPlateManager(state_machine=sm, clock=clock)
    cm.capture_from_frames([clean])
    sink = LoopbackVirtualCamSink(max_history=100)
    assert sink.open(160, 120, 30) is True
    pacer = pipe.OutputPacer(
        sm, cm, sink, width=160, height=120, target_fps=30.0, clock=clock
    )

    try:
        for _ in range(5):
            pacer.render_once()
            clock.advance_ns(33_333_333)
        assert sm.trigger_disintegration(clock.now_ns(), core.TriggerSource.UI) is True
        for _ in range(20):
            pacer.render_once()
            clock.advance_ns(33_333_333)

        st = sink.stats()
        assert st.frames_sent == 25
        assert st.reopen_count == 0
        assert st.disconnect_count == 0
        assert st.is_open is True
        assert sm.mode == core.PipelineMode.DISINTEGRATED
    finally:
        sink.close()


@pytest.mark.tier1
def test_f03_zero_reopen_disconnect_across_interrupt_restore(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    LoopbackVirtualCamSink = require_module("dustout.virtualcam", "LoopbackVirtualCamSink")

    clean = generate_clean_room_plate(160, 120, seed=42)
    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, effect_duration=1.0, has_clean_plate=True)
    cm = pipe.CleanPlateManager(state_machine=sm, clock=clock)
    cm.capture_from_frames([clean])
    sink = LoopbackVirtualCamSink(max_history=100)
    assert sink.open(160, 120, 30) is True
    pacer = pipe.OutputPacer(
        sm, cm, sink, width=160, height=120, target_fps=30.0, clock=clock
    )

    try:
        for _ in range(3):
            pacer.render_once()
            clock.advance_ns(33_333_333)
        assert sm.trigger_disintegration(clock.now_ns(), core.TriggerSource.UI) is True
        for _ in range(5):
            pacer.render_once()
            clock.advance_ns(33_333_333)
        sm.interrupt_restore(clock.now_ns())
        for _ in range(5):
            pacer.render_once()
            clock.advance_ns(33_333_333)

        st = sink.stats()
        assert st.frames_sent == 13
        assert st.reopen_count == 0
        assert st.disconnect_count == 0
        assert sm.mode == core.PipelineMode.LIVE
    finally:
        sink.close()


@pytest.mark.tier1
def test_f03_zero_reopen_disconnect_across_overrides(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    LoopbackVirtualCamSink = require_module("dustout.virtualcam", "LoopbackVirtualCamSink")

    clean = generate_clean_room_plate(160, 120, seed=42)
    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, effect_duration=1.0, has_clean_plate=True)
    cm = pipe.CleanPlateManager(state_machine=sm, clock=clock)
    cm.capture_from_frames([clean])
    sink = LoopbackVirtualCamSink(max_history=100)
    assert sink.open(160, 120, 30) is True
    pacer = pipe.OutputPacer(
        sm, cm, sink, width=160, height=120, target_fps=30.0, clock=clock
    )

    try:
        for override in (
            None,
            core.PipelineMode.INVISIBLE,
            core.PipelineMode.PRIVACY_SHUTTER,
            None,
        ):
            sm.set_override(override, clock.now_ns())
            for _ in range(3):
                pacer.render_once()
                clock.advance_ns(33_333_333)

        st = sink.stats()
        assert st.frames_sent == 12
        assert st.reopen_count == 0
        assert st.disconnect_count == 0
        assert st.is_open is True
    finally:
        sink.close()


@pytest.mark.tier1
def test_f03_monotonic_pts_and_frame_counter(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    LoopbackVirtualCamSink = require_module("dustout.virtualcam", "LoopbackVirtualCamSink")

    clean = generate_clean_room_plate(160, 120, seed=42)
    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, has_clean_plate=True)
    cm = pipe.CleanPlateManager(state_machine=sm, clock=clock)
    cm.capture_from_frames([clean])
    sink = LoopbackVirtualCamSink(max_history=100)
    assert sink.open(160, 120, 30) is True
    pacer = pipe.OutputPacer(
        sm, cm, sink, width=160, height=120, target_fps=30.0, clock=clock
    )

    try:
        for _ in range(15):
            pacer.render_once()
            clock.advance_ns(33_333_333)
        pts_list = [pts for pts, _ in sink.frames_with_pts()]
        assert len(pts_list) == 15
        assert all(b > a for a, b in zip(pts_list, pts_list[1:]))
        assert sink.stats().frames_sent == 15
    finally:
        sink.close()


# ===========================================================================
# F04 — Real-Time Foreground Person Segmentation (5 tests)
# ===========================================================================


@pytest.mark.tier1
def test_f04_person_segmentation_iou_against_gt(
    e2e_harness: DustoutE2EHarness,
    person_sequence_vga: tuple[np.ndarray, list[np.ndarray], list[np.ndarray]],
) -> None:
    core = e2e_harness.core()
    clean, frames, gt_masks = person_sequence_vga
    segmenter = _make_segmenter(e2e_harness)

    for idx in (0, 15, 30, 45, 60):
        res = segmenter.segment(frames[idx], clean, core.QualityTier.HIGH)
        iou = _binary_iou(res.binary_mask, gt_masks[idx])
        assert iou >= 0.70, f"Frame {idx} segmentation IoU {iou:.3f} < 0.70"


@pytest.mark.tier1
def test_f04_mask_result_schema_and_dtypes(
    e2e_harness: DustoutE2EHarness,
    person_sequence_vga: tuple[np.ndarray, list[np.ndarray], list[np.ndarray]],
) -> None:
    core = e2e_harness.core()
    mask_result_cls = _resolve_mask_result_cls(e2e_harness)
    clean, frames, _ = person_sequence_vga
    segmenter = _make_segmenter(e2e_harness)

    res = segmenter.segment(frames[10], clean, core.QualityTier.HIGH)
    assert isinstance(res, mask_result_cls)
    assert res.soft_mask.shape == (480, 640)
    assert res.soft_mask.dtype == np.float32
    assert 0.0 <= float(res.soft_mask.min()) <= float(res.soft_mask.max()) <= 1.0

    assert res.binary_mask.shape == (480, 640)
    assert res.binary_mask.dtype == np.uint8
    assert set(np.unique(res.binary_mask).tolist()).issubset({0, 1})

    assert res.edge_distance.shape == (480, 640)
    assert res.edge_distance.dtype == np.float32
    assert 0.0 <= float(res.edge_distance.min()) <= float(res.edge_distance.max()) <= 1.0

    assert isinstance(res.centroid_xy, tuple) and len(res.centroid_xy) == 2
    assert isinstance(res.backend, str) and len(res.backend) > 0


@pytest.mark.tier1
def test_f04_centroid_within_person_bbox(
    e2e_harness: DustoutE2EHarness,
    person_sequence_vga: tuple[np.ndarray, list[np.ndarray], list[np.ndarray]],
) -> None:
    core = e2e_harness.core()
    clean, frames, gt_masks = person_sequence_vga
    segmenter = _make_segmenter(e2e_harness)

    res = segmenter.segment(frames[15], clean, core.QualityTier.HIGH)
    xmin, ymin, xmax, ymax = _mask_bbox(gt_masks[15])
    cx, cy = res.centroid_xy
    assert xmin <= cx <= xmax
    assert ymin <= cy <= ymax


@pytest.mark.tier1
def test_f04_empty_room_produces_near_zero_foreground(
    e2e_harness: DustoutE2EHarness,
    clean_room_plate_vga: np.ndarray,
) -> None:
    core = e2e_harness.core()
    segmenter = _make_segmenter(e2e_harness)

    res = segmenter.segment(clean_room_plate_vga.copy(), clean_room_plate_vga, core.QualityTier.HIGH)
    fg_frac = float(np.mean(res.binary_mask > 0))
    assert fg_frac < 0.01


@pytest.mark.tier1
def test_f04_temporal_smoothing_across_swaying_frames(
    e2e_harness: DustoutE2EHarness,
    person_sequence_vga: tuple[np.ndarray, list[np.ndarray], list[np.ndarray]],
) -> None:
    core = e2e_harness.core()
    clean, frames, _ = person_sequence_vga
    segmenter = _make_segmenter(e2e_harness)

    masks = [
        segmenter.segment(frames[i], clean, core.QualityTier.HIGH).binary_mask
        for i in range(10)
    ]
    for i in range(len(masks) - 1):
        iou = _binary_iou(masks[i], masks[i + 1])
        assert iou >= 0.90, f"Adjacent frame {i}->{i + 1} IoU {iou:.3f} < 0.90"


# ===========================================================================
# F10 — Zero-Leakage Clean-Plate Lock (5 tests)
# ===========================================================================


@pytest.mark.tier1
def test_f10_allow_live_frame_read_true_in_live_and_disintegrating(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, effect_duration=2.0, has_clean_plate=True)

    assert sm.mode == core.PipelineMode.LIVE
    assert sm.allow_live_frame_read() is True

    assert sm.trigger_disintegration(clock.now_ns(), core.TriggerSource.UI) is True
    assert sm.mode == core.PipelineMode.DISINTEGRATING
    assert sm.allow_live_frame_read() is True

    clock.advance_s(1.0)
    assert sm.step(clock.now_ns()) == core.PipelineMode.DISINTEGRATING
    assert sm.allow_live_frame_read() is True


@pytest.mark.tier1
def test_f10_allow_live_frame_read_false_in_disintegrated(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, effect_duration=1.5, has_clean_plate=True)

    assert sm.trigger_disintegration(clock.now_ns(), core.TriggerSource.UI) is True
    clock.advance_s(1.5)
    assert sm.step(clock.now_ns()) == core.PipelineMode.DISINTEGRATED
    assert sm.allow_live_frame_read() is False

    clock.advance_s(10.0)
    assert sm.step(clock.now_ns()) == core.PipelineMode.DISINTEGRATED
    assert sm.allow_live_frame_read() is False


@pytest.mark.tier1
def test_f10_allow_live_frame_read_false_in_overrides(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, has_clean_plate=True)

    sm.set_override(core.PipelineMode.INVISIBLE, clock.now_ns())
    assert sm.allow_live_frame_read() is False

    sm.set_override(core.PipelineMode.PRIVACY_SHUTTER, clock.now_ns())
    assert sm.allow_live_frame_read() is False


@pytest.mark.tier1
def test_f10_post_completion_output_ignores_radically_changed_live_feed(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    Frame = core.Frame or require_module("dustout.core", "Frame")
    FrameRingBuffer = pipe.FrameRingBuffer or require_module("dustout.pipeline", "FrameRingBuffer")
    LoopbackVirtualCamSink = require_module("dustout.virtualcam", "LoopbackVirtualCamSink")

    clean = generate_clean_room_plate(160, 120, seed=42)
    live_person = np.full((120, 160, 3), 100, dtype=np.uint8)
    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, effect_duration=0.5, has_clean_plate=True)
    cm = pipe.CleanPlateManager(state_machine=sm, clock=clock)
    cm.capture_from_frames([clean])
    ring = FrameRingBuffer(capacity=4)
    sink = LoopbackVirtualCamSink(max_history=50)
    assert sink.open(160, 120, 30) is True
    pacer = pipe.OutputPacer(
        sm, cm, sink, ring_buffer=ring, width=160, height=120, target_fps=30.0, clock=clock
    )

    try:
        ring.push(Frame(data=live_person, timestamp_ns=clock.now_ns(), seq=0))
        live_out = pacer.render_once()
        assert np.array_equal(live_out, live_person)

        assert sm.trigger_disintegration(clock.now_ns(), core.TriggerSource.UI) is True
        clock.advance_s(0.6)
        assert sm.step(clock.now_ns()) == core.PipelineMode.DISINTEGRATED

        popped_before = ring.stats().total_popped
        magenta = np.tile(np.array([255, 0, 255], dtype=np.uint8), (120, 160, 1))
        for seq in range(1, 6):
            ring.push(Frame(data=magenta, timestamp_ns=clock.now_ns(), seq=seq))
            out = pacer.render_once()
            mae, max_diff = compute_clean_plate_metrics(out, clean)
            assert mae <= 1.5 and max_diff <= 15
            assert mae == 0.0 and max_diff == 0
            clock.advance_ns(33_333_333)
        assert ring.stats().total_popped == popped_before
    finally:
        sink.close()


@pytest.mark.tier1
def test_f10_c_abi_respects_allow_live_read_zero(e2e_harness: DustoutE2EHarness) -> None:
    lib = e2e_harness.load_native_engine()
    engine = lib.gf_engine_create(64, 64, 3, 42)
    assert engine
    try:
        cfg = GFEffectConfig(
            style=0,
            effect_duration=2.0,
            particle_density=0.65,
            particle_size=3.5,
            wind_direction=340.0,
            wind_intensity=0.6,
            turbulence=0.5,
            disintegration_spread=0.5,
            fade_duration=1.5,
        )
        assert lib.gf_engine_set_config(engine, ctypes.byref(cfg)) == 0
        assert lib.gf_engine_trigger(engine, 0.0) == 0

        clean = np.full((64, 64, 3), 40, dtype=np.uint8)
        live = np.full((64, 64, 3), 240, dtype=np.uint8)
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
            1.0 / 30.0,
            3.0,
            0,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(metrics),
        )
        assert rc == 0
        assert np.array_equal(out, clean)
        assert metrics.outside_mask_spawn_count == 0
    finally:
        lib.gf_engine_destroy(engine)


# ===========================================================================
# F15 — 10-Parameter Effect & Trigger Control Suite (5 tests)
# ===========================================================================


@pytest.mark.tier1
def test_f15_effect_config_defaults_and_all_10_fields(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    cfg = core.EffectConfig()

    assert cfg.style == core.DisintegrationStyle.SLOW_CINEMATIC_DRIFT
    assert cfg.effect_duration == 2.5
    assert cfg.particle_density == 0.65
    assert cfg.particle_size == 3.5
    assert cfg.wind_direction == 340.0
    assert cfg.wind_intensity == 0.6
    assert cfg.turbulence == 0.5
    assert cfg.disintegration_spread == 0.5
    assert cfg.fade_duration == 1.5
    assert cfg.snap_sensitivity == 0.5
    assert cfg.snap_enabled is True


@pytest.mark.tier1
def test_f15_api_post_config_updates_all_10_controls(
    e2e_harness: DustoutE2EHarness,
) -> None:
    client = e2e_harness.app_client()
    payload = {
        "style": "wind_right",
        "effect_duration": 3.2,
        "particle_density": 0.8,
        "particle_size": 5.0,
        "wind_direction": 15.0,
        "wind_intensity": 1.4,
        "turbulence": 0.9,
        "disintegration_spread": 0.75,
        "fade_duration": 2.1,
        "snap_sensitivity": 0.85,
        "snap_enabled": False,
    }
    resp = client.post("/api/config", json=payload)
    assert resp.status_code == 200
    state = client.get("/api/state").json()
    cfg_view = state.get("config", state)
    assert cfg_view["style"] == "wind_right"
    for key in (
        "effect_duration",
        "particle_density",
        "particle_size",
        "wind_direction",
        "wind_intensity",
        "turbulence",
        "disintegration_spread",
        "fade_duration",
        "snap_sensitivity",
    ):
        assert math.isclose(float(cfg_view[key]), float(payload[key]), rel_tol=1e-5, abs_tol=1e-5)
    assert cfg_view["snap_enabled"] is False


@pytest.mark.tier1
def test_f15_duration_and_fade_alter_timing(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    clean, frames, _ = generate_person_sequence(320, 240, num_frames=160, fps=30, seed=42)

    short_cfg = core.EffectConfig(effect_duration=0.8, fade_duration=0.4)
    long_cfg = core.EffectConfig(effect_duration=3.5, fade_duration=2.5)
    res_short = e2e_harness.run_sequence(
        clean, frames, fps=30, trigger_idx=5, effect_config=short_cfg, seed=42
    )
    res_long = e2e_harness.run_sequence(
        clean, frames, fps=30, trigger_idx=5, effect_config=long_cfg, seed=42
    )

    assert res_short.modes[32] == core.PipelineMode.DISINTEGRATED
    assert compute_clean_plate_metrics(res_short.output_frames[45], clean)[0] <= 1.5
    assert res_long.modes[45] == core.PipelineMode.DISINTEGRATING
    assert compute_clean_plate_metrics(res_long.output_frames[45], clean)[0] > 3.0

    # Fade duration variation with fixed effect_duration=1.5
    short_fade = e2e_harness.run_sequence(
        clean,
        frames,
        fps=30,
        trigger_idx=5,
        effect_config=core.EffectConfig(effect_duration=1.5, fade_duration=0.4),
        seed=42,
    )
    long_fade = e2e_harness.run_sequence(
        clean,
        frames,
        fps=30,
        trigger_idx=5,
        effect_config=core.EffectConfig(effect_duration=1.5, fade_duration=3.0),
        seed=42,
    )
    # At frame 70 (~2.17s post trigger = 0.67s after effect completion), longer fade retains more dust
    assert long_fade.metrics[70].active_particles > short_fade.metrics[70].active_particles


@pytest.mark.tier1
def test_f15_density_and_size_alter_particle_emission(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    clean, frames, _ = generate_person_sequence(320, 240, num_frames=45, fps=30, seed=42)

    low_cfg = core.EffectConfig(particle_density=0.2, particle_size=1.5)
    high_cfg = core.EffectConfig(particle_density=0.95, particle_size=9.0)
    res_low = e2e_harness.run_sequence(
        clean, frames, fps=30, trigger_idx=5, effect_config=low_cfg, seed=42
    )
    res_high = e2e_harness.run_sequence(
        clean, frames, fps=30, trigger_idx=5, effect_config=high_cfg, seed=42
    )

    peak_low = max(m.active_particles for m in res_low.metrics)
    peak_high = max(m.active_particles for m in res_high.metrics)
    assert peak_high > 2 * peak_low

    # Vary particle_size at fixed density=0.5 with WIND_RIGHT
    small_sz = e2e_harness.run_sequence(
        clean,
        frames,
        fps=30,
        trigger_idx=5,
        effect_config=core.EffectConfig(
            style=core.DisintegrationStyle.WIND_RIGHT,
            particle_density=0.5,
            particle_size=1.5,
        ),
        seed=42,
    )
    large_sz = e2e_harness.run_sequence(
        clean,
        frames,
        fps=30,
        trigger_idx=5,
        effect_config=core.EffectConfig(
            style=core.DisintegrationStyle.WIND_RIGHT,
            particle_density=0.5,
            particle_size=9.0,
        ),
        seed=42,
    )
    d_small = np.abs(small_sz.output_frames[28].astype(np.int16) - clean.astype(np.int16)).mean(axis=2)
    d_large = np.abs(large_sz.output_frames[28].astype(np.int16) - clean.astype(np.int16)).mean(axis=2)
    assert int(np.count_nonzero(d_large > 12.0)) > int(np.count_nonzero(d_small > 12.0))


@pytest.mark.tier1
def test_f15_wind_turbulence_spread_sensitivity_alter_behavior(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    audio = e2e_harness.audio_triggers()
    clean, frames, masks = generate_person_sequence(320, 240, num_frames=60, fps=30, seed=42)

    # 1. wind_direction 0 vs 180
    r_east = e2e_harness.run_sequence(
        clean,
        frames,
        fps=30,
        trigger_idx=5,
        effect_config=core.EffectConfig(
            style=core.DisintegrationStyle.WIND_RIGHT,
            wind_direction=0.0,
            wind_intensity=1.8,
        ),
        seed=42,
    )
    r_west = e2e_harness.run_sequence(
        clean,
        frames,
        fps=30,
        trigger_idx=5,
        effect_config=core.EffectConfig(
            style=core.DisintegrationStyle.WIND_LEFT,
            wind_direction=180.0,
            wind_intensity=1.8,
        ),
        seed=42,
    )
    _, cx_east, _ = _dust_energy_centroid(r_east.output_frames[30], clean, frames[30])
    _, cx_west, _ = _dust_energy_centroid(r_west.output_frames[30], clean, frames[30])
    assert cx_east > cx_west + 10.0

    # 2. wind_intensity 0.1 vs 1.8
    r_calm = e2e_harness.run_sequence(
        clean,
        frames,
        fps=30,
        trigger_idx=5,
        effect_config=core.EffectConfig(
            style=core.DisintegrationStyle.WIND_RIGHT,
            wind_direction=0.0,
            wind_intensity=0.1,
        ),
        seed=42,
    )
    _, cx_calm, _ = _dust_energy_centroid(r_calm.output_frames[30], clean, frames[30])
    assert cx_east > cx_calm + 5.0

    # 3. turbulence 0.0 vs 1.8
    r_lam = e2e_harness.run_sequence(
        clean,
        frames,
        fps=30,
        trigger_idx=5,
        effect_config=core.EffectConfig(turbulence=0.0),
        seed=42,
    )
    r_turb = e2e_harness.run_sequence(
        clean,
        frames,
        fps=30,
        trigger_idx=5,
        effect_config=core.EffectConfig(turbulence=1.8),
        seed=42,
    )
    assert not np.array_equal(r_lam.output_frames[30], r_turb.output_frames[30])

    # 4. disintegration_spread 0.1 vs 1.0
    r_tight = e2e_harness.run_sequence(
        clean,
        frames,
        fps=30,
        trigger_idx=5,
        effect_config=core.EffectConfig(disintegration_spread=0.1, effect_duration=2.0),
        seed=42,
    )
    r_wide = e2e_harness.run_sequence(
        clean,
        frames,
        fps=30,
        trigger_idx=5,
        effect_config=core.EffectConfig(disintegration_spread=1.0, effect_duration=2.0),
        seed=42,
    )
    fg = masks[23] > 0
    eroded_tight = float(
        (np.abs(r_tight.output_frames[23].astype(np.int16) - frames[23].astype(np.int16)).mean(axis=2)[fg] > 15.0).mean()
    )
    eroded_wide = float(
        (np.abs(r_wide.output_frames[23].astype(np.int16) - frames[23].astype(np.int16)).mean(axis=2)[fg] > 15.0).mean()
    )
    assert abs(eroded_wide - eroded_tight) > 0.03

    # 5. snap_sensitivity 0.05 vs 0.95
    sr = 48000
    soft_snap = generate_snap_samples(
        sample_rate=sr, duration_s=1.5, snap_times_s=(0.5,), amplitude=0.18, seed=42
    )
    det_low = audio.SnapDetector()
    det_low.set_sensitivity(0.05)
    det_high = audio.SnapDetector()
    det_high.set_sensitivity(0.95)
    hits_low, hits_high = [], []
    for start in range(0, len(soft_snap), 1024):
        chunk = soft_snap[start : start + 1024]
        ts = int(start / sr * 1_000_000_000)
        if (ev_l := det_low.process_chunk(chunk, sr, ts)) is not None:
            hits_low.append(ev_l)
        if (ev_h := det_high.process_chunk(chunk, sr, ts)) is not None:
            hits_high.append(ev_h)
    assert len(hits_high) >= 1 and len(hits_high) > len(hits_low)


# ===========================================================================
# F16 — Instant Interrupt-to-Live Recovery (5 tests)
# ===========================================================================


@pytest.mark.tier1
def test_f16_interrupt_early_disintegrating_restores_live(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, effect_duration=2.5, has_clean_plate=True)

    assert sm.trigger_disintegration(clock.now_ns(), core.TriggerSource.UI) is True
    clock.advance_s(0.1)
    assert sm.step(clock.now_ns()) == core.PipelineMode.DISINTEGRATING

    sm.interrupt_restore(clock.now_ns())
    assert sm.mode == core.PipelineMode.LIVE
    assert sm.allow_live_frame_read() is True
    assert sm.clear_particles is True


@pytest.mark.tier1
def test_f16_interrupt_mid_disintegrating_clears_particles(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    clean, frames, _ = generate_person_sequence(320, 240, num_frames=60, fps=30, seed=42)

    res = e2e_harness.run_sequence(
        clean, frames, fps=30, trigger_idx=5, interrupt_idx=30, seed=42
    )
    assert res.metrics[29].active_particles > 0
    assert res.modes[30] == core.PipelineMode.LIVE
    assert res.metrics[30].active_particles == 0
    mae, _ = compute_clean_plate_metrics(res.output_frames[30], frames[30])
    assert mae <= 1.5


@pytest.mark.tier1
def test_f16_interrupt_from_disintegrated_restores_live(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    e2e_harness.pipeline()
    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, effect_duration=0.5, has_clean_plate=True)

    assert sm.trigger_disintegration(clock.now_ns(), core.TriggerSource.UI) is True
    clock.advance_s(0.6)
    assert sm.step(clock.now_ns()) == core.PipelineMode.DISINTEGRATED
    assert sm.allow_live_frame_read() is False

    sm.interrupt_restore(clock.now_ns())
    assert sm.mode == core.PipelineMode.LIVE
    assert sm.allow_live_frame_read() is True
    assert sm.consume_clear_particles() is True


@pytest.mark.tier1
def test_f16_api_restore_interrupts_active_effect(
    e2e_harness: DustoutE2EHarness,
) -> None:
    client = e2e_harness.app_client()
    assert client.post("/api/clean-plate").status_code == 200
    assert client.post("/api/trigger").status_code == 200
    r = client.post("/api/restore")
    assert r.status_code == 200
    state = client.get("/api/state").json()
    assert state["mode"] == "live"


@pytest.mark.tier1
def test_f16_repeated_trigger_interrupt_retrigger_cycles(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    Frame = core.Frame or require_module("dustout.core", "Frame")
    FrameRingBuffer = pipe.FrameRingBuffer or require_module("dustout.pipeline", "FrameRingBuffer")
    LoopbackVirtualCamSink = require_module("dustout.virtualcam", "LoopbackVirtualCamSink")

    clean, frames, _ = generate_person_sequence(160, 120, num_frames=10, fps=30, seed=42)
    live_rgb = frames[0]
    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, effect_duration=0.5, has_clean_plate=True)
    cm = pipe.CleanPlateManager(state_machine=sm, clock=clock)
    cm.capture_from_frames([clean])
    ring = FrameRingBuffer(capacity=4)
    sink = LoopbackVirtualCamSink(max_history=200)
    assert sink.open(160, 120, 30) is True
    pacer = pipe.OutputPacer(
        sm, cm, sink, ring_buffer=ring, width=160, height=120, target_fps=30.0, clock=clock
    )

    seq = 0
    try:
        for _ in range(5):
            assert sm.trigger_disintegration(clock.now_ns(), core.TriggerSource.UI) is True
            for _ in range(5):
                ring.push(Frame(data=live_rgb, timestamp_ns=clock.now_ns(), seq=seq))
                seq += 1
                pacer.render_once()
                clock.advance_ns(33_333_333)
            sm.interrupt_restore(clock.now_ns())
            assert sm.mode == core.PipelineMode.LIVE
            for _ in range(2):
                ring.push(Frame(data=live_rgb, timestamp_ns=clock.now_ns(), seq=seq))
                seq += 1
                out = pacer.render_once()
                mae, _ = compute_clean_plate_metrics(out, live_rgb)
                assert mae <= 1.0
                clock.advance_ns(33_333_333)

        st = sink.stats()
        assert st.reopen_count == 0
        assert st.disconnect_count == 0
    finally:
        sink.close()


# ===========================================================================
# F17 — Instant Invisible Mode & Privacy Shutter Overrides (5 tests)
# ===========================================================================


@pytest.mark.tier1
def test_f17_set_override_invisible_outputs_clean_plate(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    LoopbackVirtualCamSink = require_module("dustout.virtualcam", "LoopbackVirtualCamSink")

    clean = generate_clean_room_plate(160, 120, seed=42)
    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, has_clean_plate=True)
    cm = pipe.CleanPlateManager(state_machine=sm, clock=clock)
    cm.capture_from_frames([clean])
    sink = LoopbackVirtualCamSink()
    assert sink.open(160, 120, 30) is True
    pacer = pipe.OutputPacer(
        sm, cm, sink, width=160, height=120, target_fps=30.0, clock=clock
    )

    try:
        sm.set_override(core.PipelineMode.INVISIBLE, clock.now_ns())
        out = pacer.render_once()
        assert sm.mode == core.PipelineMode.INVISIBLE
        assert compute_clean_plate_metrics(out, clean) == (0.0, 0)
    finally:
        sink.close()


@pytest.mark.tier1
def test_f17_set_override_privacy_shutter_outputs_shutter_card(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    render_shutter = require_module("dustout.pipeline", "render_privacy_shutter_card")
    LoopbackVirtualCamSink = require_module("dustout.virtualcam", "LoopbackVirtualCamSink")

    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, has_clean_plate=False)
    cm = pipe.CleanPlateManager(state_machine=sm, clock=clock)
    sink = LoopbackVirtualCamSink()
    assert sink.open(160, 120, 30) is True
    pacer = pipe.OutputPacer(
        sm, cm, sink, width=160, height=120, target_fps=30.0, clock=clock
    )
    expected_card = render_shutter(160, 120)

    try:
        sm.set_override(core.PipelineMode.PRIVACY_SHUTTER, clock.now_ns())
        out = pacer.render_once()
        assert sm.mode == core.PipelineMode.PRIVACY_SHUTTER
        assert np.array_equal(out, expected_card)
    finally:
        sink.close()


@pytest.mark.tier1
def test_f17_clearing_override_returns_to_live(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    Frame = core.Frame or require_module("dustout.core", "Frame")
    FrameRingBuffer = pipe.FrameRingBuffer or require_module("dustout.pipeline", "FrameRingBuffer")
    LoopbackVirtualCamSink = require_module("dustout.virtualcam", "LoopbackVirtualCamSink")

    clean, frames, _ = generate_person_sequence(160, 120, num_frames=4, fps=30, seed=42)
    live_frame = Frame(data=frames[0], timestamp_ns=1_000_000_000, seq=0)
    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, has_clean_plate=True)
    cm = pipe.CleanPlateManager(state_machine=sm, clock=clock)
    cm.capture_from_frames([clean])
    ring = FrameRingBuffer(capacity=4)
    ring.push(live_frame)
    sink = LoopbackVirtualCamSink()
    assert sink.open(160, 120, 30) is True
    pacer = pipe.OutputPacer(
        sm, cm, sink, ring_buffer=ring, width=160, height=120, target_fps=30.0, clock=clock
    )

    try:
        sm.set_override(core.PipelineMode.INVISIBLE, clock.now_ns())
        assert np.array_equal(pacer.render_once(), clean)
        clock.advance_ns(33_333_333)
        sm.set_override(None, clock.now_ns())
        out = pacer.render_once()
        assert sm.mode == core.PipelineMode.LIVE
        assert sm.allow_live_frame_read() is True
        assert np.array_equal(out, live_frame.data)
    finally:
        sink.close()


@pytest.mark.tier1
def test_f17_on_effect_error_with_clean_plate_falls_back_to_invisible(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    sm = core.ModeStateMachine(has_clean_plate=True)
    assert sm.trigger_disintegration(1000, core.TriggerSource.UI) is True

    target = sm.on_effect_error("gpu_oom", t_ns=2000)
    assert target == core.PipelineMode.INVISIBLE
    assert sm.mode == core.PipelineMode.INVISIBLE
    assert sm.clear_particles is True
    assert sm.allow_live_frame_read() is False
    assert sm.last_error_reason == "gpu_oom"


@pytest.mark.tier1
def test_f17_on_effect_error_without_clean_plate_falls_back_to_shutter(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    sm = core.ModeStateMachine(has_clean_plate=False)

    target = sm.on_effect_error("shader_compile_failed", t_ns=2000)
    assert target == core.PipelineMode.PRIVACY_SHUTTER
    assert sm.mode == core.PipelineMode.PRIVACY_SHUTTER
    assert sm.clear_particles is True
    assert sm.allow_live_frame_read() is False
    assert sm.last_error_reason == "shader_compile_failed"


# ===========================================================================
# F18 — Deterministic Test Harness & Fixture Injection (5 tests)
# ===========================================================================


@pytest.mark.tier1
def test_f18_fixed_clock_advances_deterministically(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    clock = core.FixedClock(initial_ns=500_000_000)
    assert clock.now_ns() == 500_000_000
    assert clock.advance_ns(250_000_000) == 750_000_000
    assert clock.advance_s(0.5) == 1_250_000_000
    assert math.isclose(clock.now_s(), 1.25, rel_tol=1e-9, abs_tol=1e-9)


@pytest.mark.tier1
def test_f18_seeded_rng_reproducible_streams(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    r1 = core.SeededRNG(seed=42)
    r2 = core.SeededRNG(seed=42)

    assert np.array_equal(r1.uniform(size=64), r2.uniform(size=64))
    assert np.array_equal(r1.normal(size=64), r2.normal(size=64))
    assert np.array_equal(r1.integers(0, 1000, size=32), r2.integers(0, 1000, size=32))
    assert np.array_equal(
        r1.spawn_child(3).uniform(size=32),
        r2.spawn_child(3).uniform(size=32),
    )


@pytest.mark.tier1
def test_f18_identical_seed_and_clock_yields_identical_frames(
    e2e_harness: DustoutE2EHarness,
) -> None:
    clean, frames, _ = generate_person_sequence(320, 240, num_frames=45, fps=30, seed=42)
    r1 = e2e_harness.run_sequence(clean, frames, fps=30, trigger_idx=5, seed=42)
    r2 = e2e_harness.run_sequence(clean, frames, fps=30, trigger_idx=5, seed=42)

    assert len(r1.output_frames) == len(r2.output_frames) == 45
    assert all(np.array_equal(a, b) for a, b in zip(r1.output_frames, r2.output_frames))


@pytest.mark.tier1
def test_f18_fixture_frame_source_replays_video(
    e2e_harness: DustoutE2EHarness,
    tmp_path: Path,
) -> None:
    e2e_harness.pipeline()
    FixtureFrameSource = require_module("dustout.pipeline", "FixtureFrameSource")

    _, frames, _ = generate_person_sequence(160, 120, num_frames=10, fps=30, seed=42)
    vid = write_video_file(frames, tmp_path / "replay.avi", fps=30)

    src = FixtureFrameSource(path=vid, loop=False)
    assert src.open(160, 120, 30) is True
    try:
        read_frames = []
        for _ in range(10):
            frm = src.read(100)
            assert frm is not None
            assert frm.shape == (120, 160, 3) and frm.data.dtype == np.uint8
            read_frames.append(frm.data)
        assert src.read(50) is None
    finally:
        src.close()

    for idx, got in enumerate(read_frames):
        mae, _ = compute_clean_plate_metrics(got, frames[idx])
        assert mae <= 5.0


@pytest.mark.tier1
def test_f18_fixture_audio_stream_replays_wav_chunks(
    e2e_harness: DustoutE2EHarness,
    snap_wav_path: Path,
) -> None:
    audio = e2e_harness.audio_triggers()
    FixtureAudioInputStream = audio.FixtureAudioInputStream
    if FixtureAudioInputStream is None:
        FixtureAudioInputStream = require_module("dustout.audio", "FixtureAudioInputStream")

    with wave.open(str(snap_wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    expected_pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767.0

    received_chunks: list[np.ndarray] = []
    timestamps: list[int] = []
    stream = FixtureAudioInputStream(snap_wav_path, chunk_frames=1024)
    assert stream.start(lambda samples, ts_ns: (received_chunks.append(samples.copy()), timestamps.append(ts_ns))) is True
    deadline = time.perf_counter() + 5.0
    while sum(len(c) for c in received_chunks) < len(expected_pcm) and time.perf_counter() < deadline:
        time.sleep(0.01)
    stream.stop()

    joined = np.concatenate(received_chunks)
    assert len(joined) == len(expected_pcm)
    assert float(np.max(np.abs(joined - expected_pcm))) <= 1e-5
    assert all(b > a for a, b in zip(timestamps, timestamps[1:]))
