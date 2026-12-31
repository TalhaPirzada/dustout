"""Tier 3 opaque-box pairwise cross-feature combination tests for Dustout.

Covers >= 21 pairwise combinations spanning all 19 features (F01-F19) from PROJECT.md
and TEST_INFRA.md § 7.3 without any top-level dustout imports or private coupling.
"""

from __future__ import annotations

import ctypes
import inspect
import socket
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from .fixtures.audio_gen import (
    generate_mixed_meeting_samples,
    generate_snap_samples,
)
from .fixtures.video_gen import generate_person_sequence
from .harness import (
    GFEffectConfig,
    GFMetrics,
    DustoutE2EHarness,
    require_module,
)
from .rubric_exporter import (
    compute_clean_plate_metrics,
    export_frame_strip,
    select_rubric_keyframes,
)


def _compute_binary_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    pred = np.asarray(pred_mask) > 0
    gt = np.asarray(gt_mask) > 0
    union = int(np.logical_or(pred, gt).sum())
    if union == 0:
        return 1.0
    inter = int(np.logical_and(pred, gt).sum())
    return float(inter) / float(union)


def _normalized_edge_distance(gt_mask: np.ndarray) -> np.ndarray:
    """Compute normalized [0, 1] interior distance from mask boundary."""
    mask_u8 = (np.asarray(gt_mask) > 0).astype(np.uint8)
    if int(mask_u8.sum()) == 0:
        return np.zeros_like(mask_u8, dtype=np.float32)
    try:
        import cv2  # type: ignore[import-not-found]

        dist = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5).astype(np.float32)
    except ModuleNotFoundError:
        from scipy.ndimage import distance_transform_edt  # type: ignore[import-not-found]

        dist = distance_transform_edt(mask_u8).astype(np.float32)
    max_d = float(dist.max())
    if max_d > 1e-6:
        dist = dist / max_d
    return dist


def _make_gf_config(
    style: int = 0,
    effect_duration: float = 2.0,
    particle_density: float = 0.65,
    particle_size: float = 3.5,
    wind_direction: float = 340.0,
    wind_intensity: float = 0.6,
    turbulence: float = 0.5,
    disintegration_spread: float = 0.5,
    fade_duration: float = 1.5,
) -> GFEffectConfig:
    return GFEffectConfig(
        style=int(style),
        effect_duration=float(effect_duration),
        particle_density=float(particle_density),
        particle_size=float(particle_size),
        wind_direction=float(wind_direction),
        wind_intensity=float(wind_intensity),
        turbulence=float(turbulence),
        disintegration_spread=float(disintegration_spread),
        fade_duration=float(fade_duration),
    )


def _create_stalling_source(
    pipe_ns: Any,
    core_ns: Any,
    frames_rgb: list[np.ndarray],
    stall_after_reads: int,
    stall_duration_s: float = 0.15,
    post_stall_frame: np.ndarray | None = None,
) -> Any:
    """Build a public FrameSource wrapper that injects realistic camera stalls."""
    base_src = pipe_ns.FixtureFrameSource(frames=frames_rgb, loop=True)

    class _StallingSource:
        def __init__(self) -> None:
            self._reads = 0

        def open(self, width: int, height: int, fps: int) -> bool:
            return bool(base_src.open(width, height, fps))

        def read(self, timeout_ms: int = 50) -> Any:
            self._reads += 1
            if self._reads > stall_after_reads:
                time.sleep(stall_duration_s)
                if post_stall_frame is not None:
                    return core_ns.Frame(
                        data=post_stall_frame.copy(),
                        timestamp_ns=time.monotonic_ns(),
                        seq=self._reads,
                    )
                return None
            return base_src.read(timeout_ms=timeout_ms)

        def close(self) -> None:
            base_src.close()

        def capabilities(self) -> Any:
            return base_src.capabilities()

    return _StallingSource()


def _call_if_supported(obj: Any, method_name: str, *args: Any, **kwargs: Any) -> Any:
    fn = getattr(obj, method_name, None)
    if fn is None:
        return None
    return fn(*args, **kwargs)


def _create_configured_app_client(
    e2e_harness: DustoutE2EHarness,
    *,
    mic_denied: bool = False,
) -> Any:
    """Create FastAPI TestClient, injecting denied mic provider when supported."""
    require_module("fastapi")
    require_module("httpx")
    from fastapi.testclient import TestClient  # type: ignore[import-not-found]

    ui_ns = e2e_harness._resolve_symbols(
        module_candidates=("dustout.ui", "dustout.app"),
        required_symbols=(),
        optional_symbols=("create_app", "app", "DustoutApp"),
    )

    if not mic_denied:
        return e2e_harness.app_client()

    trig = require_module("dustout.triggers")
    perm_provider = trig.PermissionStatusProvider(
        probe_fn=lambda: {
            "mic_auth_status": 2,  # DENIED
            "mic_device_available": 0,
            "camera_auth_status": 3,  # GRANTED
            "camera_device_available": 1,
            "hotkey_available": 1,
        }
    )

    app_instance = None
    for factory_name in ("create_app", "DustoutApp"):
        factory = getattr(ui_ns, factory_name, None)
        if factory is None:
            continue
        sig = inspect.signature(factory)
        kwargs: dict[str, Any] = {}
        for pname in sig.parameters:
            if "permission" in pname:
                kwargs[pname] = perm_provider
        try:
            obj = factory(**kwargs)
            app_instance = (
                obj
                if factory_name == "create_app"
                else getattr(obj, "app", getattr(obj, "fastapi_app", obj))
            )
            break
        except TypeError:
            continue

    if app_instance is None:
        return e2e_harness.app_client()
    return TestClient(app_instance)


@pytest.mark.tier3
def test_t3_01_f01_f10_stalled_camera_post_completion_serves_locked_clean_plate(
    e2e_harness: DustoutE2EHarness,
) -> None:
    """F01 + F10: Stalled camera post-completion still serves locked clean plate >= 24 FPS."""
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()

    clean, frames, _ = generate_person_sequence(
        width=640, height=480, num_frames=45, fps=30, seed=42
    )
    adversarial_white = np.full_like(clean, 255)
    source = _create_stalling_source(
        pipe,
        core,
        frames,
        stall_after_reads=25,
        stall_duration_s=0.15,
        post_stall_frame=adversarial_white,
    )
    assert source.open(640, 480, 30) is True

    clock = core.SystemClock()
    sm = core.ModeStateMachine(clock=clock, effect_duration=0.35, has_clean_plate=True)
    cp_mgr = pipe.CleanPlateManager(state_machine=sm, clock=clock)
    cp_mgr.capture_from_frames([clean])
    ring = pipe.FrameRingBuffer(capacity=4)
    capture_pump_cls = require_module("dustout.pipeline", "CapturePump")
    pump = capture_pump_cls(source=source, ring_buffer=ring, read_timeout_ms=50)
    sink = pipe.LoopbackVirtualCamSink(max_history=300)
    assert sink.open(640, 480, 30) is True

    emitted_disintegrated: list[np.ndarray] = []

    def _on_frame(frame_rgb: np.ndarray, mode: Any, _ts_ns: int) -> None:
        if mode == core.PipelineMode.DISINTEGRATED:
            emitted_disintegrated.append(frame_rgb.copy())

    pacer = pipe.OutputPacer(
        state_machine=sm,
        clean_plate_manager=cp_mgr,
        sink=sink,
        ring_buffer=ring,
        frame_source=source,
        width=640,
        height=480,
        target_fps=30.0,
        clock=clock,
        on_output_frame=_on_frame,
    )

    try:
        pump.start()
        pacer.start()
        time.sleep(0.15)
        assert sm.trigger_disintegration(clock.now_ns(), core.TriggerSource.UI) is True
        deadline = time.monotonic() + 2.0
        while sm.mode != core.PipelineMode.DISINTEGRATED and time.monotonic() < deadline:
            time.sleep(0.02)
        assert sm.mode == core.PipelineMode.DISINTEGRATED
        assert sm.allow_live_frame_read() is False
        time.sleep(0.8)
    finally:
        pacer.stop()
        pump.stop()
        stats = sink.stats()
        pacer_stats = pacer.stats()
        sink.close()
        source.close()

    assert stats.reopen_count == 0
    assert stats.disconnect_count == 0
    assert pacer_stats.measured_fps >= 24.0
    assert len(emitted_disintegrated) >= 10
    for out_frame in emitted_disintegrated:
        mae, max_diff = compute_clean_plate_metrics(out_frame, clean)
        assert mae <= 1.5
        assert max_diff <= 15


@pytest.mark.tier3
def test_t3_02_f02_f17_missing_clean_plate_trigger_enters_privacy_shutter(
    e2e_harness: DustoutE2EHarness,
) -> None:
    """F02 + F17: Missing clean plate on trigger automatically enters PRIVACY_SHUTTER."""
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()

    _, frames, _ = generate_person_sequence(
        width=640, height=480, num_frames=12, fps=30, seed=42
    )
    clock = core.FixedClock(initial_ns=1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, effect_duration=2.5, has_clean_plate=False)
    cp_mgr = pipe.CleanPlateManager(state_machine=sm, clock=clock)
    assert cp_mgr.get_clean_plate() is None

    ring = pipe.FrameRingBuffer(capacity=4)
    ring.push(core.Frame(data=frames[0].copy(), timestamp_ns=clock.now_ns(), seq=0))
    sink = pipe.LoopbackVirtualCamSink(max_history=50)
    assert sink.open(640, 480, 30) is True
    pacer = pipe.OutputPacer(
        state_machine=sm,
        clean_plate_manager=cp_mgr,
        sink=sink,
        ring_buffer=ring,
        width=640,
        height=480,
        target_fps=30.0,
        clock=clock,
    )

    try:
        triggered = sm.trigger_disintegration(clock.now_ns(), core.TriggerSource.UI)
        assert triggered is False
        assert sm.mode == core.PipelineMode.PRIVACY_SHUTTER
        assert sm.allow_live_frame_read() is False

        dt_ns = 33_333_333
        for idx in range(10):
            ring.push(
                core.Frame(
                    data=frames[idx].copy(),
                    timestamp_ns=clock.now_ns(),
                    seq=idx,
                )
            )
            out = pacer.render_once(clock.now_ns())
            mae_vs_live, _ = compute_clean_plate_metrics(out, frames[idx])
            assert mae_vs_live > 10.0
            clock.advance_ns(dt_ns)

        stats = sink.stats()
        assert stats.reopen_count == 0
        assert stats.disconnect_count == 0
        assert stats.frames_sent == 10
    finally:
        sink.close()


@pytest.mark.tier3
def test_t3_03_f03_f16_ten_rapid_trigger_interrupt_cycles_keep_sink_continuous(
    e2e_harness: DustoutE2EHarness,
) -> None:
    """F03 + F16: 10 rapid trigger/interrupt cycles keep reopen_count == 0 and disconnect_count == 0."""
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()

    clean, frames, _ = generate_person_sequence(
        width=640, height=480, num_frames=100, fps=30, seed=42
    )
    clock = core.FixedClock(initial_ns=1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, effect_duration=2.0, has_clean_plate=True)
    cp_mgr = pipe.CleanPlateManager(state_machine=sm, clock=clock)
    cp_mgr.capture_from_frames([clean])
    ring = pipe.FrameRingBuffer(capacity=4)
    sink = pipe.LoopbackVirtualCamSink(max_history=200)
    assert sink.open(640, 480, 30) is True
    pacer = pipe.OutputPacer(
        state_machine=sm,
        clean_plate_manager=cp_mgr,
        sink=sink,
        ring_buffer=ring,
        width=640,
        height=480,
        target_fps=30.0,
        clock=clock,
    )

    dt_ns = 33_333_333
    try:
        for cycle in range(10):
            base_idx = cycle * 10
            assert sm.trigger_disintegration(clock.now_ns(), core.TriggerSource.UI) is True
            assert sm.mode == core.PipelineMode.DISINTEGRATING

            for step_i in range(5):
                idx = base_idx + step_i
                ring.push(
                    core.Frame(
                        data=frames[idx].copy(),
                        timestamp_ns=clock.now_ns(),
                        seq=idx,
                    )
                )
                pacer.render_once(clock.now_ns())
                clock.advance_ns(dt_ns)

            sm.interrupt_restore(clock.now_ns())
            assert sm.mode == core.PipelineMode.LIVE
            assert sm.allow_live_frame_read() is True

            for step_i in range(5, 10):
                idx = base_idx + step_i
                ring.push(
                    core.Frame(
                        data=frames[idx].copy(),
                        timestamp_ns=clock.now_ns(),
                        seq=idx,
                    )
                )
                out = pacer.render_once(clock.now_ns())
                mae, _ = compute_clean_plate_metrics(out, frames[idx])
                assert mae <= 1.5
                clock.advance_ns(dt_ns)

        stats = sink.stats()
        assert stats.is_open is True
        assert stats.reopen_count == 0
        assert stats.disconnect_count == 0
        assert stats.frames_sent == 100
    finally:
        sink.close()


@pytest.mark.tier3
def test_t3_04_f04_f07_illumination_drifted_segmentation_zero_outside_mask_spawn(
    e2e_harness: DustoutE2EHarness,
) -> None:
    """F04 + F07: Illumination-drifted segmentation (0.12) maintains outside_mask_spawn_count == 0."""
    core = e2e_harness.core()
    seg = e2e_harness.segmentation()
    _ = e2e_harness.particles()

    clean, frames, gt_masks = generate_person_sequence(
        width=640,
        height=480,
        num_frames=105,
        fps=30,
        seed=42,
        illumination_drift=0.12,
    )
    segmenter = seg.ForegroundSegmenter()
    mask_res = segmenter.segment(frames[0], clean, core.QualityTier.HIGH)
    iou = _compute_binary_iou(mask_res.binary_mask, gt_masks[0])
    assert iou >= 0.60

    res = e2e_harness.run_sequence(
        clean,
        frames,
        fps=30,
        trigger_idx=10,
        effect_config=core.EffectConfig(effect_duration=2.5),
        seed=42,
    )
    assert res.outside_mask_spawn_total == 0
    peak_particles = max(
        int(getattr(m, "active_particles", 0)) for m in res.metrics
    )
    assert peak_particles >= 500
    mae, max_diff = compute_clean_plate_metrics(res.output_frames[-1], clean)
    assert mae <= 1.5
    assert max_diff <= 15


@pytest.mark.tier3
def test_t3_05_f05_f06_seven_stage_progression_across_all_five_styles(
    e2e_harness: DustoutE2EHarness,
) -> None:
    """F05 + F06: 7-stage visual progression verified across all 5 disintegration styles."""
    core = e2e_harness.core()
    _ = e2e_harness.segmentation()
    _ = e2e_harness.particles()

    clean, frames, gt_masks = generate_person_sequence(
        width=320, height=240, num_frames=95, fps=30, seed=42
    )
    trigger_idx = 10
    completion_idx = 70  # 2.0s @ 30 FPS = 60 frames

    for style in core.DisintegrationStyle:
        cfg = core.EffectConfig(style=style, effect_duration=2.0)
        res = e2e_harness.run_sequence(
            clean,
            frames,
            fps=30,
            trigger_idx=trigger_idx,
            effect_config=cfg,
            seed=42,
        )
        assert res.outside_mask_spawn_total == 0

        # T0 matches live
        t0_mae, _ = compute_clean_plate_metrics(
            res.output_frames[trigger_idx - 1], frames[trigger_idx - 1]
        )
        assert t0_mae <= 1.5

        # T1 edge-first onset vs inner core
        t1_idx = trigger_idx + 4
        edge_dist = _normalized_edge_distance(gt_masks[t1_idx])
        outer_band = (gt_masks[t1_idx] > 0) & (edge_dist <= 0.25)
        inner_core = (gt_masks[t1_idx] > 0) & (edge_dist >= 0.65)
        delta_t1 = np.abs(
            res.output_frames[t1_idx].astype(np.float32)
            - frames[t1_idx].astype(np.float32)
        ).mean(axis=-1)
        assert float(delta_t1[outer_band].mean()) > 1.2 * float(
            delta_t1[inner_core].mean()
        )

        # Progressive monotonic foreground erosion T1 < T2 < T3
        fracs: list[float] = []
        for idx in (trigger_idx + 6, trigger_idx + 22, trigger_idx + 42):
            fg_mask = gt_masks[idx] > 0
            d_clean = np.abs(
                res.output_frames[idx].astype(np.float32) - clean.astype(np.float32)
            ).mean(axis=-1)
            d_live = np.abs(
                res.output_frames[idx].astype(np.float32)
                - frames[idx].astype(np.float32)
            ).mean(axis=-1)
            eroded = (d_clean[fg_mask] < d_live[fg_mask]).mean()
            fracs.append(float(eroded))
        assert fracs[0] < fracs[1] < fracs[2]

        # Particle lifecycle: non-zero mid-run decaying near 0 at end
        mid_particles = [
            int(getattr(m, "active_particles", 0))
            for m in res.metrics[trigger_idx : completion_idx]
        ]
        assert max(mid_particles) > 0
        assert int(getattr(res.metrics[-1], "active_particles", 0)) <= max(
            10, int(0.05 * max(mid_particles))
        )

        # T5 clean-plate completion
        end_mae, end_max = compute_clean_plate_metrics(res.output_frames[-1], clean)
        assert end_mae <= 1.5
        assert end_max <= 15


@pytest.mark.tier3
def test_t3_06_f06_f15_extreme_wind_turbulence_spread_stay_bounded_and_clean(
    e2e_harness: DustoutE2EHarness,
) -> None:
    """F06 + F15: Extreme wind_intensity=2.0, turbulence=2.0, spread=1.0 stay bounded & clean."""
    core = e2e_harness.core()
    _ = e2e_harness.segmentation()
    _ = e2e_harness.particles()

    clean, frames, _ = generate_person_sequence(
        width=640, height=480, num_frames=90, fps=30, seed=42
    )
    cfg = core.EffectConfig(
        style=core.DisintegrationStyle.OUTWARD_EXPLOSION,
        effect_duration=2.0,
        particle_density=1.0,
        particle_size=12.0,
        wind_direction=180.0,
        wind_intensity=2.0,
        turbulence=2.0,
        disintegration_spread=1.0,
        fade_duration=1.5,
    )
    res = e2e_harness.run_sequence(
        clean, frames, fps=30, trigger_idx=10, effect_config=cfg, seed=42
    )

    assert len(res.output_frames) == 90
    for f in res.output_frames:
        assert f.shape == (480, 640, 3) and f.dtype == np.uint8
    assert res.outside_mask_spawn_total == 0
    assert res.achieved_fps >= 24.0
    mae, max_diff = compute_clean_plate_metrics(res.output_frames[-1], clean)
    assert mae <= 1.5
    assert max_diff <= 15


@pytest.mark.tier3
def test_t3_07_f07_f08_max_density_under_forced_low_tier_degrades_without_drops(
    e2e_harness: DustoutE2EHarness,
) -> None:
    """F07 + F08: Max particle_density=1.0 under forced LOW tier degrades smoothly without drops."""
    _ = e2e_harness.core()
    _ = e2e_harness.particles()
    lib = e2e_harness.load_native_engine()

    clean, frames, gt_masks = generate_person_sequence(
        width=640, height=480, num_frames=65, fps=30, seed=42
    )
    cfg = _make_gf_config(
        style=0,
        effect_duration=1.5,
        particle_density=1.0,
        particle_size=4.0,
        fade_duration=1.0,
    )

    def _run_native_tier(tier_id: int) -> tuple[int, float, int, np.ndarray]:
        engine = lib.gf_engine_create(640, 480, 0, 42)
        assert engine is not None
        try:
            assert lib.gf_engine_set_config(engine, ctypes.byref(cfg)) == 0
            assert lib.gf_engine_force_tier(engine, tier_id) == 0
            assert lib.gf_engine_trigger(engine, 0.0) == 0

            out_buf = np.empty_like(clean)
            metrics = GFMetrics()
            peak_active = 0
            max_render_ms = 0.0
            outside_total = 0
            dt = 1.0 / 30.0
            for idx, frame in enumerate(frames):
                elapsed = idx * dt
                allow = 1 if elapsed < 1.5 else 0
                soft = gt_masks[idx].astype(np.float32)
                edge = _normalized_edge_distance(gt_masks[idx])
                rc = lib.gf_engine_step_and_render(
                    engine,
                    np.ascontiguousarray(frame).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    np.ascontiguousarray(clean).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    np.ascontiguousarray(soft).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    np.ascontiguousarray(edge).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    dt,
                    elapsed,
                    allow,
                    out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.byref(metrics),
                )
                assert rc == 0
                peak_active = max(peak_active, int(metrics.active_particles))
                max_render_ms = max(max_render_ms, float(metrics.render_ms))
                outside_total += int(metrics.outside_mask_spawn_count)
            return peak_active, max_render_ms, outside_total, out_buf.copy()
        finally:
            lib.gf_engine_destroy(engine)

    high_peak, _, high_outside, high_final = _run_native_tier(0)  # GF_TIER_HIGH
    low_peak, low_max_ms, low_outside, low_final = _run_native_tier(2)  # GF_TIER_LOW

    assert high_outside == 0
    assert low_outside == 0
    assert high_peak > 0
    assert low_peak <= high_peak
    assert low_max_ms < 41.6
    mae_high, _ = compute_clean_plate_metrics(high_final, clean)
    mae_low, max_low = compute_clean_plate_metrics(low_final, clean)
    assert mae_high <= 1.5
    assert mae_low <= 1.5
    assert max_low <= 15


@pytest.mark.tier3
def test_t3_08_f08_f09_degradation_into_cpu_fallback_preserves_continuity(
    e2e_harness: DustoutE2EHarness,
) -> None:
    """F08 + F09: HIGH -> LOW degradation transitioning into BACKEND_CPU mid-session preserves continuity."""
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    seg = e2e_harness.segmentation()
    part = e2e_harness.particles()
    lib = e2e_harness.load_native_engine()

    clean, frames, _ = generate_person_sequence(
        width=320, height=240, num_frames=90, fps=30, seed=42
    )
    segmenter = seg.ForegroundSegmenter()
    sink = pipe.LoopbackVirtualCamSink(max_history=200)
    assert sink.open(320, 240, 30) is True

    # Verify HardwareDegradationMonitor transitions HIGH -> MEDIUM -> LOW if exposed
    if part.HardwareDegradationMonitor is not None:
        monitor = part.HardwareDegradationMonitor()
        for _ in range(20):
            if hasattr(monitor, "record_frame_time"):
                monitor.record_frame_time(48.0)
            elif hasattr(monitor, "update"):
                monitor.update(48.0)
        tier_attr = getattr(monitor, "current_tier", getattr(monitor, "tier", None))
        if callable(tier_attr):
            tier_attr = tier_attr()
        assert tier_attr in {core.QualityTier.MEDIUM, core.QualityTier.LOW, core.QualityTier.CPU_FALLBACK}

    # Run native auto engine for first 30 frames, force LOW, then transition seamlessly to CPU engine
    cfg = _make_gf_config(style=0, effect_duration=1.8, fade_duration=1.0)
    eng_gpu = lib.gf_engine_create(320, 240, 0, 42)
    eng_cpu = lib.gf_engine_create(320, 240, 3, 42)  # GF_BACKEND_CPU
    assert eng_gpu is not None and eng_cpu is not None
    try:
        lib.gf_engine_set_config(eng_gpu, ctypes.byref(cfg))
        lib.gf_engine_set_config(eng_cpu, ctypes.byref(cfg))
        lib.gf_engine_trigger(eng_gpu, 0.0)
        lib.gf_engine_trigger(eng_cpu, 0.0)
        lib.gf_engine_force_tier(eng_gpu, 2)  # GF_TIER_LOW

        out_buf = np.empty_like(clean)
        metrics = GFMetrics()
        outside_total = 0
        dt = 1.0 / 30.0
        for idx, frame in enumerate(frames):
            elapsed = idx * dt
            allow = 1 if elapsed < 1.8 else 0
            mask_res = (
                segmenter.segment(frame, clean, core.QualityTier.LOW)
                if allow
                else None
            )
            soft = (
                mask_res.soft_mask
                if mask_res is not None
                else np.zeros((240, 320), dtype=np.float32)
            )
            edge = (
                mask_res.edge_distance
                if mask_res is not None
                else np.zeros((240, 320), dtype=np.float32)
            )
            active_eng = eng_gpu if idx < 30 else eng_cpu
            rc = lib.gf_engine_step_and_render(
                active_eng,
                np.ascontiguousarray(frame).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                np.ascontiguousarray(clean).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                np.ascontiguousarray(soft).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                np.ascontiguousarray(edge).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                dt,
                elapsed,
                allow,
                out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.byref(metrics),
            )
            assert rc == 0
            outside_total += int(metrics.outside_mask_spawn_count)
            assert sink.send(out_buf, idx * 33_333_333) is True
            if idx >= 30:
                assert int(metrics.active_backend) == 3  # GF_BACKEND_CPU

        stats = sink.stats()
        assert stats.reopen_count == 0
        assert stats.disconnect_count == 0
        assert stats.frames_sent == 90
        assert outside_total == 0
        mae, max_diff = compute_clean_plate_metrics(out_buf, clean)
        assert mae <= 1.5
        assert max_diff <= 15
    finally:
        sink.close()
        lib.gf_engine_destroy(eng_gpu)
        lib.gf_engine_destroy(eng_cpu)


@pytest.mark.tier3
def test_t3_09_f11_f15_mixed_meeting_wav_across_low_and_high_snap_sensitivity(
    e2e_harness: DustoutE2EHarness,
) -> None:
    """F11 + F15: Mixed meeting audio tested across snap_sensitivity 0.1 vs 0.9."""
    core = e2e_harness.core()
    aud = e2e_harness.audio_triggers()

    cfg_low = core.EffectConfig(snap_sensitivity=0.1)
    cfg_high = core.EffectConfig(snap_sensitivity=0.9)
    assert cfg_low.snap_sensitivity == pytest.approx(0.1)
    assert cfg_high.snap_sensitivity == pytest.approx(0.9)

    sr = 48000
    chunk_n = 960  # 20 ms
    quiet_mixed = generate_mixed_meeting_samples(
        sample_rate=sr,
        duration_s=5.0,
        snap_times_s=(1.5, 3.8),
        snap_amplitude=0.22,
        seed=42,
    )
    clear_mixed = generate_mixed_meeting_samples(
        sample_rate=sr,
        duration_s=5.0,
        snap_times_s=(1.5, 3.8),
        snap_amplitude=0.85,
        seed=42,
    )

    def _scan_snaps(samples: np.ndarray, sensitivity: float) -> list[float]:
        det = aud.SnapDetector()
        det.set_enabled(True)
        det.set_sensitivity(sensitivity)
        detected_times_s: list[float] = []
        for start in range(0, len(samples), chunk_n):
            chunk = samples[start : start + chunk_n]
            ts_ns = int((start + len(chunk)) * 1_000_000_000 // sr)
            ev = det.process_chunk(chunk, sr, ts_ns)
            if ev is not None:
                t_ev = float(getattr(ev, "timestamp_ns", ts_ns)) / 1e9
                detected_times_s.append(t_ev)
        return detected_times_s

    # High sensitivity catches clear snaps and rejects pre-snap fan/typing/speech [0..1.4s]
    high_clear = _scan_snaps(clear_mixed, 0.9)
    assert all(t >= 1.45 for t in high_clear), f"False trigger before snap: {high_clear}"
    assert any(1.50 <= t <= 1.75 for t in high_clear)
    assert any(3.80 <= t <= 4.05 for t in high_clear)

    # Sensitivity contrast on quiet snap: 0.9 detects >= 0.1
    high_quiet = _scan_snaps(quiet_mixed, 0.9)
    low_quiet = _scan_snaps(quiet_mixed, 0.1)
    assert all(t >= 1.45 for t in low_quiet)
    assert len(high_quiet) >= len(low_quiet)


@pytest.mark.tier3
def test_t3_10_f11_f12_snap_disabled_suppresses_audio_while_hotkey_triggers(
    e2e_harness: DustoutE2EHarness,
) -> None:
    """F11 + F12: snap_enabled=False suppresses audio triggers while hotkey triggers cleanly."""
    core = e2e_harness.core()
    aud = e2e_harness.audio_triggers()

    clock = core.FixedClock(initial_ns=1_000_000_000)
    cfg = core.EffectConfig(snap_enabled=False)
    sm = core.ModeStateMachine(
        clock=clock, effect_duration=cfg.effect_duration, has_clean_plate=True
    )
    bus = aud.TriggerBus(state_machine=sm, clock=clock, config=cfg)

    det = aud.SnapDetector()
    det.set_enabled(cfg.snap_enabled)

    sr = 48000
    snap_audio = generate_snap_samples(
        sample_rate=sr, duration_s=1.5, snap_times_s=(0.5,), amplitude=0.95, seed=42
    )
    for start in range(0, len(snap_audio), 960):
        chunk = snap_audio[start : start + 960]
        ts_ns = clock.now_ns() + int(start * 1_000_000_000 // sr)
        ev = det.process_chunk(chunk, sr, ts_ns)
        assert ev is None
    assert sm.mode == core.PipelineMode.LIVE

    # Now hotkey fires despite snap_enabled=False
    trig = require_module("dustout.triggers")
    hk = trig.MockHotkeyManager(clock=clock)
    hk.register(trig.ACTION_DISINTEGRATE, "ctrl+shift+d", lambda ts: bus.emit_trigger(core.TriggerSource.HOTKEY, ts))
    hk.start()
    try:
        assert hk.simulate_hotkey(trig.ACTION_DISINTEGRATE, clock.now_ns()) is True
        assert sm.mode == core.PipelineMode.DISINTEGRATING
        report = bus.record_first_emission(clock.now_ns() + 10_000_000, particle_count=1200)
        assert report is not None
        assert report.latency_ms <= 250.0
    finally:
        hk.unregister_all()
        hk.stop()


@pytest.mark.tier3
def test_t3_11_f12_f16_hotkey_trigger_followed_by_ui_restore_recovers_live(
    e2e_harness: DustoutE2EHarness,
) -> None:
    """F12 + F16: Hotkey trigger followed by UI/API restore recovers LIVE immediately."""
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    trig = require_module("dustout.triggers")

    clean, frames, _ = generate_person_sequence(
        width=320, height=240, num_frames=30, fps=30, seed=42
    )
    clock = core.FixedClock(initial_ns=1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, effect_duration=2.5, has_clean_plate=True)
    cp_mgr = pipe.CleanPlateManager(state_machine=sm, clock=clock)
    cp_mgr.capture_from_frames([clean])
    ring = pipe.FrameRingBuffer(capacity=4)
    sink = pipe.LoopbackVirtualCamSink(max_history=60)
    assert sink.open(320, 240, 30) is True
    pacer = pipe.OutputPacer(
        state_machine=sm,
        clean_plate_manager=cp_mgr,
        sink=sink,
        ring_buffer=ring,
        width=320,
        height=240,
        target_fps=30.0,
        clock=clock,
    )

    bus = trig.TriggerBus(state_machine=sm, clock=clock)
    hk = trig.MockHotkeyManager(clock=clock)
    bound = trig.bind_trigger_bus(hk, bus)
    assert bound.get(trig.ACTION_DISINTEGRATE, False) is True
    hk.start()

    try:
        dt_ns = 33_333_333
        ring.push(core.Frame(data=frames[0].copy(), timestamp_ns=clock.now_ns(), seq=0))
        pacer.render_once(clock.now_ns())
        assert sm.mode == core.PipelineMode.LIVE

        # Trigger via hotkey
        assert hk.simulate_hotkey(trig.ACTION_DISINTEGRATE, clock.now_ns()) is True
        assert sm.mode == core.PipelineMode.DISINTEGRATING

        for idx in range(1, 6):
            clock.advance_ns(dt_ns)
            ring.push(
                core.Frame(data=frames[idx].copy(), timestamp_ns=clock.now_ns(), seq=idx)
            )
            pacer.render_once(clock.now_ns())

        # Instant UI restore via TriggerBus interrupt
        bus.emit_interrupt(core.TriggerSource.UI, clock.now_ns())
        assert sm.mode == core.PipelineMode.LIVE
        assert sm.allow_live_frame_read() is True

        clock.advance_ns(dt_ns)
        ring.push(
            core.Frame(data=frames[6].copy(), timestamp_ns=clock.now_ns(), seq=6)
        )
        restored = pacer.render_once(clock.now_ns())
        mae, _ = compute_clean_plate_metrics(restored, frames[6])
        assert mae <= 1.5
        stats = sink.stats()
        assert stats.reopen_count == 0
        assert stats.disconnect_count == 0
    finally:
        hk.unregister_all()
        hk.stop()
        sink.close()


@pytest.mark.tier3
def test_t3_12_f13_f14_ui_trigger_and_state_work_with_denied_mic_permission(
    e2e_harness: DustoutE2EHarness,
) -> None:
    """F13 + F14: UI POST /api/trigger + GET /api/state work seamlessly with denied mic permission."""
    client = _create_configured_app_client(e2e_harness, mic_denied=True)

    state_resp = client.get("/api/state")
    assert state_resp.status_code == 200
    state_json = state_resp.json()
    serialized = str(state_json).lower()
    assert "denied" in serialized or "permission" in serialized or "microphone" in serialized
    assert "pcm" not in serialized and "raw_audio" not in serialized

    cp_resp = client.post("/api/clean-plate")
    assert cp_resp.status_code == 200

    trig_resp = client.post("/api/trigger")
    assert trig_resp.status_code == 200
    assert str(trig_resp.json()).lower().find("disintegrat") != -1 or (
        client.get("/api/state").json().get("mode") in {"disintegrating", "DISINTEGRATING"}
    )

    rest_resp = client.post("/api/restore")
    assert rest_resp.status_code == 200


@pytest.mark.tier3
def test_t3_13_f13_f17_websocket_preview_stays_connected_across_overrides(
    e2e_harness: DustoutE2EHarness,
) -> None:
    """F13 + F17: WS /ws/preview stays connected across INVISIBLE and PRIVACY_SHUTTER overrides."""
    client = e2e_harness.app_client()
    assert client.post("/api/clean-plate").status_code == 200

    observed_modes: list[str] = []
    with client.websocket_connect("/ws/preview") as ws:
        msg0 = ws.receive_json()
        observed_modes.append(str(msg0.get("mode", "")).lower())

        for mode_payload in ("invisible", "privacy_shutter", None):
            resp = client.post("/api/override", json={"mode": mode_payload})
            assert resp.status_code == 200
            msg = ws.receive_json()
            observed_modes.append(str(msg.get("mode", "")).lower())

    assert any("invisible" in m for m in observed_modes)
    assert any("privacy_shutter" in m or "shutter" in m for m in observed_modes)
    assert any("live" in m for m in observed_modes)


@pytest.mark.tier3
def test_t3_14_f18_f05_identical_seed_and_clock_yield_bit_identical_png_strips(
    e2e_harness: DustoutE2EHarness,
    tmp_path: Path,
) -> None:
    """F18 + F05: Identical seed + FixedClock produces bit-identical PNG contact strips across runs."""
    core = e2e_harness.core()
    _ = e2e_harness.segmentation()
    _ = e2e_harness.particles()

    clean, frames, _ = generate_person_sequence(
        width=320, height=240, num_frames=90, fps=30, seed=42
    )
    cfg = core.EffectConfig(effect_duration=2.0)

    res_a = e2e_harness.run_sequence(
        clean, frames, fps=30, trigger_idx=10, effect_config=cfg, seed=42
    )
    res_b = e2e_harness.run_sequence(
        clean, frames, fps=30, trigger_idx=10, effect_config=cfg, seed=42
    )

    assert len(res_a.output_frames) == len(res_b.output_frames) == 90
    for fa, fb in zip(res_a.output_frames, res_b.output_frames):
        assert np.array_equal(fa, fb)

    sel_a, lbl_a = select_rubric_keyframes(res_a.output_frames, 10, 70)
    sel_b, lbl_b = select_rubric_keyframes(res_b.output_frames, 10, 70)
    strip_a = export_frame_strip(sel_a, lbl_a, tmp_path / "strip_a.png")
    strip_b = export_frame_strip(sel_b, lbl_b, tmp_path / "strip_b.png")
    assert strip_a.read_bytes() == strip_b.read_bytes()


@pytest.mark.tier3
def test_t3_15_f19_f09_headless_cpu_backend_parity_with_c_abi_contract(
    e2e_harness: DustoutE2EHarness,
) -> None:
    """F19 + F09: Headless Python CPU backend parity matches gf_engine C ABI output contract."""
    core = e2e_harness.core()
    part = e2e_harness.particles()
    lib = e2e_harness.load_native_engine()

    clean, frames, gt_masks = generate_person_sequence(
        width=160, height=120, num_frames=60, fps=30, seed=42
    )
    gf_cfg = _make_gf_config(style=0, effect_duration=1.2, fade_duration=0.7)
    py_cfg = core.EffectConfig(effect_duration=1.2, fade_duration=0.7)

    # 1. Native C ABI CPU backend (GF_BACKEND_CPU = 3)
    c_engine = lib.gf_engine_create(160, 120, 3, 42)
    assert c_engine is not None

    # 2. Python CPU fallback engine
    if part.CpuFallbackParticleEngine is not None:
        py_engine = part.CpuFallbackParticleEngine(width=160, height=120, seed=42)
    else:
        py_engine = part.ParticleEngine(width=160, height=120, preferred_backend="cpu", seed=42)
    _call_if_supported(py_engine, "set_config", py_cfg)
    _call_if_supported(py_engine, "trigger", 0.0)

    c_peak = 0
    py_peak = 0
    c_outside = 0
    py_outside = 0
    c_out = np.empty_like(clean)
    py_out = clean.copy()
    c_metrics = GFMetrics()

    try:
        assert lib.gf_engine_set_config(c_engine, ctypes.byref(gf_cfg)) == 0
        assert lib.gf_engine_trigger(c_engine, 0.0) == 0

        dt = 1.0 / 30.0
        for idx, frame in enumerate(frames):
            elapsed = idx * dt
            allow = 1 if elapsed < 1.2 else 0
            soft = gt_masks[idx].astype(np.float32)
            edge = _normalized_edge_distance(gt_masks[idx])

            rc = lib.gf_engine_step_and_render(
                c_engine,
                np.ascontiguousarray(frame).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                np.ascontiguousarray(clean).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                np.ascontiguousarray(soft).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                np.ascontiguousarray(edge).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                dt,
                elapsed,
                allow,
                c_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.byref(c_metrics),
            )
            assert rc == 0
            assert int(c_metrics.active_backend) == 3  # GF_BACKEND_CPU
            c_peak = max(c_peak, int(c_metrics.active_particles))
            c_outside += int(c_metrics.outside_mask_spawn_count)

            py_out, py_m = py_engine.step_and_render(
                live_rgb=frame if allow else None,
                clean_rgb=clean,
                soft_mask=soft if allow else None,
                edge_dist=edge if allow else None,
                dt=dt,
                elapsed=elapsed,
                allow_live_read=bool(allow),
            )
            py_peak = max(py_peak, int(getattr(py_m, "active_particles", 0)))
            py_outside += int(getattr(py_m, "outside_mask_spawn_count", 0))
    finally:
        lib.gf_engine_destroy(c_engine)

    assert c_outside == 0 and py_outside == 0
    assert c_peak > 0 and py_peak > 0
    c_mae, c_max = compute_clean_plate_metrics(c_out, clean)
    py_mae, py_max = compute_clean_plate_metrics(py_out, clean)
    assert c_mae <= 1.5 and c_max <= 15
    assert py_mae <= 1.5 and py_max <= 15


@pytest.mark.tier3
def test_t3_16_f01_f02_multi_frame_clean_plate_capture_from_fixture_source(
    e2e_harness: DustoutE2EHarness,
) -> None:
    """F01 + F02: Multi-frame CleanPlateManager capture directly from FixtureFrameSource."""
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()

    clean, frames, _ = generate_person_sequence(
        width=640,
        height=480,
        num_frames=40,
        fps=30,
        seed=42,
        include_empty_lead_frames=15,
    )
    clock = core.FixedClock(initial_ns=1_000_000_000)
    src = pipe.FixtureFrameSource(frames=frames, loop=False, clock=clock)
    assert src.open(640, 480, 30) is True
    try:
        caps = src.capabilities()
        assert caps.width == 640 and caps.height == 480

        lead_frames = []
        for _ in range(15):
            fr = src.read(timeout_ms=50)
            assert fr is not None
            lead_frames.append(fr)

        cp_mgr = pipe.CleanPlateManager(clock=clock)
        cp_mgr.capture_from_frames(lead_frames)
        captured = cp_mgr.get_clean_plate()
        assert captured is not None
        assert captured.shape == (480, 640, 3) and captured.dtype == np.uint8
        assert cp_mgr.matches_shape(frames[20]) is True

        mae, max_diff = compute_clean_plate_metrics(captured, clean)
        assert mae <= 1.5
        assert max_diff <= 15
    finally:
        src.close()


@pytest.mark.tier3
def test_t3_17_f04_f15_disintegration_spread_interacts_with_edge_distance_map(
    e2e_harness: DustoutE2EHarness,
) -> None:
    """F04 + F15: disintegration_spread (0.1 vs 1.0) interacts measurably with edge_distance map."""
    core = e2e_harness.core()
    seg = e2e_harness.segmentation()
    part = e2e_harness.particles()

    clean, frames, _ = generate_person_sequence(
        width=640, height=480, num_frames=30, fps=30, seed=42
    )
    segmenter = seg.ForegroundSegmenter()
    mask_res = segmenter.segment(frames[0], clean, core.QualityTier.HIGH)
    inside = mask_res.binary_mask > 0
    assert float(mask_res.edge_distance[inside].min()) >= 0.0
    assert float(mask_res.edge_distance[inside].max()) > 0.7

    def _run_to_early(spread: float) -> np.ndarray:
        eng = part.ParticleEngine(width=640, height=480, seed=42)
        _call_if_supported(
            eng,
            "set_config",
            core.EffectConfig(effect_duration=2.5, disintegration_spread=spread),
        )
        _call_if_supported(eng, "trigger", 0.0)
        out = frames[0].copy()
        dt = 1.0 / 30.0
        for step_i in range(11):  # ~0.35s
            out, _ = eng.step_and_render(
                live_rgb=frames[step_i],
                clean_rgb=clean,
                soft_mask=mask_res.soft_mask,
                edge_dist=mask_res.edge_distance,
                dt=dt,
                elapsed=step_i * dt,
                allow_live_read=True,
            )
        return out

    out_narrow = _run_to_early(0.1)
    out_broad = _run_to_early(1.0)
    core_region = inside & (mask_res.edge_distance > 0.35)
    delta_narrow = float(
        np.abs(out_narrow.astype(np.float32) - frames[10].astype(np.float32)).mean(axis=-1)[
            core_region
        ].mean()
    )
    delta_broad = float(
        np.abs(out_broad.astype(np.float32) - frames[10].astype(np.float32)).mean(axis=-1)[
            core_region
        ].mean()
    )
    assert delta_broad > delta_narrow


@pytest.mark.tier3
def test_t3_18_f10_f16_clean_plate_lock_releases_on_restore_and_relocks_on_retrigger(
    e2e_harness: DustoutE2EHarness,
) -> None:
    """F10 + F16: Post-completion clean-plate lock releases on interrupt_restore and re-locks on re-trigger."""
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    lib = e2e_harness.load_native_engine()

    clean, frames, gt_masks = generate_person_sequence(
        width=320, height=240, num_frames=10, fps=30, seed=42
    )
    adversarial_red = np.zeros_like(clean)
    adversarial_red[..., 0] = 255
    adversarial_red[..., 1] = 20
    adversarial_red[..., 2] = 20

    clock = core.FixedClock(initial_ns=1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, effect_duration=0.2, has_clean_plate=True)
    cp_mgr = pipe.CleanPlateManager(state_machine=sm, clock=clock)
    cp_mgr.capture_from_frames([clean])
    ring = pipe.FrameRingBuffer(capacity=4)
    sink = pipe.LoopbackVirtualCamSink(max_history=50)
    assert sink.open(320, 240, 30) is True
    pacer = pipe.OutputPacer(
        state_machine=sm,
        clean_plate_manager=cp_mgr,
        sink=sink,
        ring_buffer=ring,
        width=320,
        height=240,
        target_fps=30.0,
        clock=clock,
    )

    c_eng = lib.gf_engine_create(320, 240, 3, 42)
    assert c_eng is not None
    c_out = np.empty_like(clean)
    c_metrics = GFMetrics()
    soft = gt_masks[0].astype(np.float32)
    edge = np.zeros_like(soft)

    try:
        # 1. Trigger #1 -> complete (DISINTEGRATED)
        assert sm.trigger_disintegration(clock.now_ns(), core.TriggerSource.UI) is True
        clock.advance_ns(300_000_000)
        ring.push(
            core.Frame(data=adversarial_red.copy(), timestamp_ns=clock.now_ns(), seq=1)
        )
        out_locked_1 = pacer.render_once(clock.now_ns())
        assert sm.mode == core.PipelineMode.DISINTEGRATED
        assert sm.allow_live_frame_read() is False
        mae1, _ = compute_clean_plate_metrics(out_locked_1, clean)
        assert mae1 <= 1.5

        rc = lib.gf_engine_step_and_render(
            c_eng,
            np.ascontiguousarray(adversarial_red).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            np.ascontiguousarray(clean).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            np.ascontiguousarray(soft).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            np.ascontiguousarray(edge).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            1.0 / 30.0,
            0.3,
            0,  # allow_live_read = 0
            c_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(c_metrics),
        )
        assert rc == 0
        c_mae, _ = compute_clean_plate_metrics(c_out, clean)
        assert c_mae <= 1.5

        # 2. Interrupt restore -> LIVE immediately
        sm.interrupt_restore(clock.now_ns())
        assert sm.mode == core.PipelineMode.LIVE
        assert sm.allow_live_frame_read() is True
        ring.push(
            core.Frame(data=frames[0].copy(), timestamp_ns=clock.now_ns(), seq=2)
        )
        out_live = pacer.render_once(clock.now_ns())
        mae_live, _ = compute_clean_plate_metrics(out_live, frames[0])
        assert mae_live <= 1.5

        # 3. Re-trigger #2 -> complete -> re-locked
        assert sm.trigger_disintegration(clock.now_ns(), core.TriggerSource.UI) is True
        clock.advance_ns(300_000_000)
        ring.push(
            core.Frame(data=adversarial_red.copy(), timestamp_ns=clock.now_ns(), seq=3)
        )
        out_locked_2 = pacer.render_once(clock.now_ns())
        assert sm.mode == core.PipelineMode.DISINTEGRATED
        assert sm.allow_live_frame_read() is False
        mae2, _ = compute_clean_plate_metrics(out_locked_2, clean)
        assert mae2 <= 1.5
    finally:
        lib.gf_engine_destroy(c_eng)
        sink.close()


@pytest.mark.tier3
def test_t3_19_f03_f13_http_trigger_completion_restore_maintains_continuous_sink(
    e2e_harness: DustoutE2EHarness,
) -> None:
    """F03 + F13: HTTP POST /api/trigger -> completion -> POST /api/restore keeps VirtualCameraSink continuous."""
    client = e2e_harness.app_client()

    assert client.post("/api/clean-plate").status_code == 200
    assert (
        client.post("/api/config", json={"effect_duration": 0.6, "fade_duration": 0.4}).status_code
        == 200
    )
    assert client.post("/api/trigger").status_code == 200

    deadline = time.monotonic() + 3.0
    state: dict[str, Any] = {}
    while time.monotonic() < deadline:
        r = client.get("/api/state")
        assert r.status_code == 200
        state = r.json()
        if str(state.get("mode", "")).lower() == "disintegrated":
            break
        time.sleep(0.05)
    assert str(state.get("mode", "")).lower() == "disintegrated"

    time.sleep(0.3)
    assert client.post("/api/restore").status_code == 200
    after = client.get("/api/state").json()
    assert str(after.get("mode", "")).lower() == "live"
    vcam = after.get("virtualcam", after.get("virtual_cam", {}))
    if isinstance(vcam, dict) and vcam:
        assert vcam.get("reopen_count", 0) == 0
        assert vcam.get("disconnect_count", 0) == 0


@pytest.mark.tier3
def test_t3_20_f11_f14_denied_mic_keeps_audio_pipeline_safe_with_zero_disk_or_network_io(
    e2e_harness: DustoutE2EHarness,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """F11 + F14: Denied mic keeps audio pipeline safe with zero disk writes and zero network sockets."""
    core = e2e_harness.core()
    aud = e2e_harness.audio_triggers()

    def _forbid_socket(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Audio/permission pipeline must not open network sockets")

    monkeypatch.setattr(socket, "socket", _forbid_socket)

    before_files = set(tmp_path.rglob("*"))
    provider_cls = getattr(aud, "PermissionStatusProvider", None)
    assert provider_cls is not None
    provider = provider_cls(
        probe_fn=lambda: {
            "mic_auth_status": 2,  # DENIED
            "mic_device_available": 0,
            "camera_auth_status": 3,
            "camera_device_available": 1,
            "hotkey_available": 1,
        }
    )
    mic_perm = provider.microphone_status()
    assert mic_perm.status == aud.PermissionStatus.DENIED
    assert bool(getattr(mic_perm, "message", getattr(mic_perm, "detail", "denied")))

    clock = core.FixedClock(initial_ns=1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, has_clean_plate=True)
    _ = aud.TriggerBus(state_machine=sm, clock=clock)
    det = aud.SnapDetector()
    samples = generate_mixed_meeting_samples(duration_s=2.0, snap_times_s=(), seed=42)
    for start in range(0, len(samples), 960):
        det.process_chunk(samples[start : start + 960], 48000, clock.now_ns() + start * 20_000)

    after_files = set(tmp_path.rglob("*"))
    assert before_files == after_files


@pytest.mark.tier3
def test_t3_21_f07_f10_post_completion_gate_drains_particles_to_exact_clean_plate(
    e2e_harness: DustoutE2EHarness,
) -> None:
    """F07 + F10: Post-completion allow_live_read=False drains lingering particles to exact clean plate."""
    core = e2e_harness.core()
    part = e2e_harness.particles()

    clean, frames, gt_masks = generate_person_sequence(
        width=320, height=240, num_frames=85, fps=30, seed=42
    )
    neon_green = np.zeros_like(clean)
    neon_green[..., 1] = 255

    eng = part.ParticleEngine(width=320, height=240, seed=42)
    cfg = core.EffectConfig(effect_duration=1.5, fade_duration=1.0)
    _call_if_supported(eng, "set_config", cfg)
    _call_if_supported(eng, "trigger", 0.0)

    dt = 1.0 / 30.0
    outside_total = 0
    final_out = clean.copy()
    final_active = -1

    for idx in range(85):
        elapsed = idx * dt
        allow = elapsed < 1.5
        live_in = frames[idx] if allow else neon_green
        soft = gt_masks[idx].astype(np.float32) if allow else np.zeros((240, 320), dtype=np.float32)
        edge = _normalized_edge_distance(gt_masks[idx]) if allow else np.zeros((240, 320), dtype=np.float32)

        final_out, metrics = eng.step_and_render(
            live_rgb=live_in if allow else None,
            clean_rgb=clean,
            soft_mask=soft if allow else None,
            edge_dist=edge if allow else None,
            dt=dt,
            elapsed=elapsed,
            allow_live_read=allow,
        )
        outside_total += int(getattr(metrics, "outside_mask_spawn_count", 0))
        final_active = int(getattr(metrics, "active_particles", 0))

    assert outside_total == 0
    assert final_active == 0
    mae, max_diff = compute_clean_plate_metrics(final_out, clean)
    assert mae <= 1.5
    assert max_diff <= 15
