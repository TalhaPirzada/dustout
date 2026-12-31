"""Tier 4 real-world multi-second E2E scenarios (S1-S9) and visual rubric exporters.

Targets ONLY public PROJECT.md § Interface Contracts and tests/e2e/ infrastructure.
"""

from __future__ import annotations

import ctypes
import inspect
import os
import socket
import struct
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
    RUBRIC_STAGE_LABELS,
    compute_clean_plate_metrics,
    export_frame_strip,
    select_rubric_keyframes,
)


def _export_scenario_strip(
    e2e_harness: DustoutE2EHarness,
    rubric_artifacts_dir: Path,
    filename: str,
    frames: list[np.ndarray],
    trigger_idx: int,
    completion_idx: int,
) -> Path:
    """Export 6-panel PNG contact sheet and validate PNG structure & dimensions."""
    selected, labels = select_rubric_keyframes(frames, trigger_idx, completion_idx)
    assert tuple(labels) == RUBRIC_STAGE_LABELS

    primary_path = rubric_artifacts_dir / filename
    export_frame_strip(selected, labels, primary_path)

    if not os.environ.get("DUSTOUT_E2E_ARTIFACTS"):
        repo_strip = e2e_harness.repo_root / "artifacts" / "e2e_strips" / filename
        if repo_strip.resolve() != primary_path.resolve():
            export_frame_strip(selected, labels, repo_strip)

    assert primary_path.exists()
    assert primary_path.stat().st_size > 5000
    header = primary_path.read_bytes()[:24]
    assert header[:8] == b"\x89PNG\r\n\x1a\n"
    chunk_len, chunk_type = struct.unpack(">I4s", header[8:16])
    assert chunk_len == 13 and chunk_type == b"IHDR"
    return primary_path


def _normalized_edge_distance(gt_mask: np.ndarray) -> np.ndarray:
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


def _assert_edge_first_and_image_derived(
    output_frames: list[np.ndarray],
    live_frames: list[np.ndarray],
    gt_masks: list[np.ndarray],
    clean_plate: np.ndarray,
    trigger_idx: int,
    completion_idx: int,
) -> None:
    """Verify R1-R7 quantitative visual quality invariants across stages."""
    # R1: T0 pre-trigger matches live frame cleanly
    t0_idx = max(0, trigger_idx - 1)
    t0_mae, _ = compute_clean_plate_metrics(output_frames[t0_idx], live_frames[t0_idx])
    assert t0_mae <= 1.5

    # R2: T1 edge-first onset (outer band erodes faster than inner core)
    span = max(1, completion_idx - trigger_idx)
    t1_idx = min(len(output_frames) - 1, trigger_idx + max(2, int(round(0.08 * span))))
    edge_dist = _normalized_edge_distance(gt_masks[t1_idx])
    outer_band = (gt_masks[t1_idx] > 0) & (edge_dist <= 0.25)
    inner_core = (gt_masks[t1_idx] > 0) & (edge_dist >= 0.65)
    delta_t1 = np.abs(
        output_frames[t1_idx].astype(np.float32) - live_frames[t1_idx].astype(np.float32)
    ).mean(axis=-1)
    assert float(delta_t1[outer_band].mean()) > 1.2 * float(delta_t1[inner_core].mean())

    # R5: Progressive non-uniform spread (eroded fraction increases T1 < T2 < T3 < T4)
    stage_offsets = (
        max(1, int(round(0.08 * span))),
        max(2, int(round(0.25 * span))),
        max(3, int(round(0.55 * span))),
        max(4, int(round(0.85 * span))),
    )
    eroded_fracs: list[float] = []
    for off in stage_offsets:
        idx = min(len(output_frames) - 1, trigger_idx + off)
        fg = gt_masks[idx] > 0
        d_clean = np.abs(
            output_frames[idx].astype(np.float32) - clean_plate.astype(np.float32)
        ).mean(axis=-1)
        d_live = np.abs(
            output_frames[idx].astype(np.float32) - live_frames[idx].astype(np.float32)
        ).mean(axis=-1)
        eroded_fracs.append(float((d_clean[fg] < d_live[fg]).mean()))
    assert eroded_fracs[0] < eroded_fracs[1] < eroded_fracs[2] < eroded_fracs[3]

    # R4: Image-derived dust color fidelity at T2_early_dust (chromatic variance > monochrome)
    t2_idx = min(len(output_frames) - 1, trigger_idx + max(2, int(round(0.22 * span))))
    diff_t2 = np.abs(
        output_frames[t2_idx].astype(np.float32) - clean_plate.astype(np.float32)
    )
    dust_mask = diff_t2.sum(axis=-1) > 25.0
    assert int(dust_mask.sum()) > 100
    dust_rgb = output_frames[t2_idx][dust_mask].astype(np.float32)
    channel_spread = dust_rgb.max(axis=-1) - dust_rgb.min(axis=-1)
    assert float(channel_spread.mean()) > 8.0


def _measure_dust_centroid_and_spread(
    frame_rgb: np.ndarray,
    clean_plate_rgb: np.ndarray,
    origin_xy: tuple[float, float],
) -> tuple[float, float, float]:
    """Compute weighted centroid (cx, cy) and radial RMS spread of dust/foreground delta."""
    diff = np.abs(frame_rgb.astype(np.float32) - clean_plate_rgb.astype(np.float32)).sum(
        axis=-1
    )
    weights = np.where(diff > 20.0, diff, 0.0)
    total_w = float(weights.sum())
    if total_w <= 1e-6:
        return origin_xy[0], origin_xy[1], 0.0
    h, w = weights.shape
    xs = np.arange(w, dtype=np.float32)[None, :]
    ys = np.arange(h, dtype=np.float32)[:, None]
    cx = float((weights * xs).sum() / total_w)
    cy = float((weights * ys).sum() / total_w)
    r2 = (xs - origin_xy[0]) ** 2 + (ys - origin_xy[1]) ** 2
    rms = float(np.sqrt((weights * r2).sum() / total_w))
    return cx, cy, rms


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
            "mic_auth_status": 2,
            "mic_device_available": 0,
            "camera_auth_status": 3,
            "camera_device_available": 1,
            "hotkey_available": 1,
        }
    )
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
            return TestClient(app_instance)
        except TypeError:
            continue
    return e2e_harness.app_client()


@pytest.mark.tier4
@pytest.mark.visual_rubric
@pytest.mark.slow
def test_s1_default_slow_cinematic_drift_snap_exit_and_hold(
    e2e_harness: DustoutE2EHarness,
    rubric_artifacts_dir: Path,
) -> None:
    """S1: 30s (900 frames) default slow_cinematic_drift snap exit, adversarial hold, and strip."""
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    seg = e2e_harness.segmentation()
    part = e2e_harness.particles()
    aud = e2e_harness.audio_triggers()

    fps = 30
    num_frames = 900  # 30.0s @ 30 FPS
    clean, frames, gt_masks = generate_person_sequence(
        width=640,
        height=480,
        num_frames=num_frames,
        fps=fps,
        seed=42,
        motion_mode="sway",
    )
    sr = 48000
    snap_audio = generate_snap_samples(
        sample_rate=sr, duration_s=30.0, snap_times_s=(5.0,), amplitude=0.85, seed=42
    )

    clock = core.FixedClock(initial_ns=1_000_000_000)
    cfg = core.EffectConfig()
    assert cfg.style == core.DisintegrationStyle.SLOW_CINEMATIC_DRIFT

    sm = core.ModeStateMachine(
        clock=clock, effect_duration=cfg.effect_duration, has_clean_plate=True
    )
    cp_mgr = pipe.CleanPlateManager(state_machine=sm, clock=clock)
    cp_mgr.capture_from_frames([clean])
    segmenter = seg.ForegroundSegmenter()
    engine = part.ParticleEngine(width=640, height=480, seed=42)
    _call_if_supported(engine, "set_config", cfg)

    sink = pipe.LoopbackVirtualCamSink(max_history=1200)
    assert sink.open(640, 480, fps) is True

    bus = aud.TriggerBus(state_machine=sm, clock=clock, config=cfg)
    det = aud.SnapDetector()
    det.set_enabled(True)
    det.set_sensitivity(cfg.snap_sensitivity)

    dt_s = 1.0 / float(fps)
    dt_ns = int(round(1_000_000_000.0 * dt_s))
    samples_per_frame = sr // fps  # 1600 samples per 33.3 ms video frame
    sub_chunk = 800

    output_frames: list[np.ndarray] = []
    trigger_ns: int | None = None
    first_emission_ns: int | None = None
    outside_total = 0
    snap_trigger_frame: int | None = None

    t_wall0 = time.perf_counter()
    try:
        for idx in range(num_frames):
            now_ns = clock.now_ns()
            # Feed audio corresponding to this frame
            a0 = idx * samples_per_frame
            for sub in (0, sub_chunk):
                chunk = snap_audio[a0 + sub : a0 + sub + sub_chunk]
                chunk_ns = now_ns + int((sub * 1_000_000_000) // sr)
                ev = det.process_chunk(chunk, sr, chunk_ns)
                if ev is not None:
                    assert idx >= int(4.9 * fps), f"False snap trigger at frame {idx}"
                    if sm.mode == core.PipelineMode.LIVE:
                        bus.emit_trigger(core.TriggerSource.SNAP, chunk_ns)
                        trigger_ns = chunk_ns
                        snap_trigger_frame = idx
                        _call_if_supported(engine, "trigger", float(chunk_ns) / 1e9)

            sm.step(now_ns)
            allow_read = sm.allow_live_frame_read()
            live_input = frames[idx]
            if idx == 600:
                live_input = np.full_like(clean, 255)  # Adversarial white flash during hold

            mask_res = (
                segmenter.segment(live_input, clean, core.QualityTier.HIGH)
                if allow_read
                else None
            )
            elapsed_s = float(now_ns - trigger_ns) / 1e9 if trigger_ns is not None else 0.0
            out_rgb, metrics = engine.step_and_render(
                live_rgb=live_input if allow_read else None,
                clean_rgb=clean,
                soft_mask=mask_res.soft_mask if mask_res is not None else None,
                edge_dist=mask_res.edge_distance if mask_res is not None else None,
                dt=dt_s,
                elapsed=elapsed_s,
                allow_live_read=allow_read,
            )
            assert sink.send(out_rgb, now_ns) is True
            outside_total += int(getattr(metrics, "outside_mask_spawn_count", 0))
            if (
                trigger_ns is not None
                and first_emission_ns is None
                and int(getattr(metrics, "emitted_this_frame", 0)) > 0
            ):
                first_emission_ns = int(
                    getattr(metrics, "first_emission_timestamp_ns", now_ns) or now_ns
                )
                bus.record_first_emission(
                    first_emission_ns,
                    particle_count=int(getattr(metrics, "active_particles", 0)),
                )
            output_frames.append(out_rgb)
            clock.advance_ns(dt_ns)
    finally:
        stats = sink.stats()
        sink.close()

    achieved_fps = float(num_frames) / max(time.perf_counter() - t_wall0, 1e-6)
    assert achieved_fps >= 24.0
    assert stats.frames_sent == 900
    assert stats.reopen_count == 0
    assert stats.disconnect_count == 0
    assert outside_total == 0
    assert snap_trigger_frame is not None and 149 <= snap_trigger_frame <= 157
    assert first_emission_ns is not None and trigger_ns is not None
    assert float(first_emission_ns - trigger_ns) / 1e6 <= 250.0

    completion_idx = snap_trigger_frame + int(round(cfg.effect_duration * fps))
    _assert_edge_first_and_image_derived(
        output_frames, frames, gt_masks, clean, snap_trigger_frame, completion_idx
    )

    hold_start = completion_idx + int(round(cfg.fade_duration * fps))
    for idx in range(hold_start, num_frames):
        mae, max_diff = compute_clean_plate_metrics(output_frames[idx], clean)
        assert mae <= 1.5, f"Leakage/residual at hold frame {idx}: MAE={mae}"
        assert max_diff <= 15, f"Residual peak at hold frame {idx}: max_diff={max_diff}"

    _export_scenario_strip(
        e2e_harness,
        rubric_artifacts_dir,
        "s1_default_snap_exit.png",
        output_frames,
        snap_trigger_frame,
        completion_idx,
    )


@pytest.mark.tier4
@pytest.mark.visual_rubric
@pytest.mark.slow
def test_s2_noisy_meeting_rejection_and_true_snap_trigger(
    e2e_harness: DustoutE2EHarness,
    rubric_artifacts_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """S2: 20s noisy meeting (fan+typing+speech+2 snaps) rejects noise & catches both snaps."""
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    seg = e2e_harness.segmentation()
    part = e2e_harness.particles()
    aud = e2e_harness.audio_triggers()

    def _forbid_socket(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("SnapDetector must never open network sockets")

    monkeypatch.setattr(socket, "socket", _forbid_socket)
    before_tmp = set(tmp_path.rglob("*"))

    fps = 30
    num_frames = 600  # 20s @ 30 FPS
    clean, frames, gt_masks = generate_person_sequence(
        width=640, height=480, num_frames=num_frames, fps=fps, seed=42
    )
    sr = 48000
    mixed_audio = generate_mixed_meeting_samples(
        sample_rate=sr,
        duration_s=20.0,
        snap_times_s=(8.0, 15.0),
        seed=42,
    )

    clock = core.FixedClock(initial_ns=1_000_000_000)
    cfg = core.EffectConfig(effect_duration=2.5, fade_duration=1.2)
    sm = core.ModeStateMachine(
        clock=clock, effect_duration=cfg.effect_duration, has_clean_plate=True
    )
    cp_mgr = pipe.CleanPlateManager(state_machine=sm, clock=clock)
    cp_mgr.capture_from_frames([clean])
    segmenter = seg.ForegroundSegmenter()
    engine = part.ParticleEngine(width=640, height=480, seed=42)
    _call_if_supported(engine, "set_config", cfg)

    sink = pipe.LoopbackVirtualCamSink(max_history=800)
    assert sink.open(640, 480, fps) is True

    bus = aud.TriggerBus(state_machine=sm, clock=clock, config=cfg)
    det = aud.SnapDetector()
    det.set_enabled(True)
    det.set_sensitivity(cfg.snap_sensitivity)

    dt_s = 1.0 / float(fps)
    dt_ns = int(round(1_000_000_000.0 * dt_s))
    samples_per_frame = sr // fps

    output_frames: list[np.ndarray] = []
    snap_frames: list[int] = []
    latencies_ms: list[float] = []
    trigger_ns: int | None = None
    awaiting_emission = False
    outside_total = 0

    t_wall0 = time.perf_counter()
    try:
        for idx in range(num_frames):
            now_ns = clock.now_ns()
            if idx == 390:  # 13.0s restore before Snap #2 at 15.0s
                bus.emit_interrupt(core.TriggerSource.UI, now_ns)
                _call_if_supported(engine, "reset")
                trigger_ns = None
                awaiting_emission = False

            a0 = idx * samples_per_frame
            for sub in (0, 800):
                chunk = mixed_audio[a0 + sub : a0 + sub + 800]
                chunk_ns = now_ns + int((sub * 1_000_000_000) // sr)
                ev = det.process_chunk(chunk, sr, chunk_ns)
                if ev is not None:
                    t_s = float(idx) / float(fps)
                    assert not (t_s < 7.8 or (13.1 < t_s < 14.8)), (
                        f"False snap trigger during noise/typing/speech at t={t_s:.2f}s"
                    )
                    if sm.mode == core.PipelineMode.LIVE:
                        bus.emit_trigger(core.TriggerSource.SNAP, chunk_ns)
                        trigger_ns = chunk_ns
                        awaiting_emission = True
                        snap_frames.append(idx)
                        _call_if_supported(engine, "trigger", float(chunk_ns) / 1e9)

            sm.step(now_ns)
            allow_read = sm.allow_live_frame_read()
            mask_res = (
                segmenter.segment(frames[idx], clean, core.QualityTier.HIGH)
                if allow_read
                else None
            )
            elapsed_s = float(now_ns - trigger_ns) / 1e9 if trigger_ns is not None else 0.0
            out_rgb, metrics = engine.step_and_render(
                live_rgb=frames[idx] if allow_read else None,
                clean_rgb=clean,
                soft_mask=mask_res.soft_mask if mask_res is not None else None,
                edge_dist=mask_res.edge_distance if mask_res is not None else None,
                dt=dt_s,
                elapsed=elapsed_s,
                allow_live_read=allow_read,
            )
            assert sink.send(out_rgb, now_ns) is True
            outside_total += int(getattr(metrics, "outside_mask_spawn_count", 0))
            if awaiting_emission and int(getattr(metrics, "emitted_this_frame", 0)) > 0:
                em_ns = int(
                    getattr(metrics, "first_emission_timestamp_ns", now_ns) or now_ns
                )
                if trigger_ns is not None:
                    latencies_ms.append(float(em_ns - trigger_ns) / 1e6)
                awaiting_emission = False
            output_frames.append(out_rgb)
            clock.advance_ns(dt_ns)
    finally:
        stats = sink.stats()
        sink.close()

    achieved_fps = float(num_frames) / max(time.perf_counter() - t_wall0, 1e-6)
    assert set(tmp_path.rglob("*")) == before_tmp
    assert achieved_fps >= 24.0
    assert stats.reopen_count == 0
    assert stats.disconnect_count == 0
    assert outside_total == 0
    assert len(snap_frames) == 2
    assert len(latencies_ms) == 2 and all(lat <= 250.0 for lat in latencies_ms)

    for idx in range(565, num_frames):
        mae, max_diff = compute_clean_plate_metrics(output_frames[idx], clean)
        assert mae <= 1.5
        assert max_diff <= 15

    trig1 = snap_frames[0]
    _export_scenario_strip(
        e2e_harness,
        rubric_artifacts_dir,
        "s2_noisy_meeting.png",
        output_frames,
        trig1,
        trig1 + int(round(cfg.effect_duration * fps)),
    )


@pytest.mark.tier4
@pytest.mark.visual_rubric
@pytest.mark.slow
def test_s3_five_disintegration_styles_visual_showcase(
    e2e_harness: DustoutE2EHarness,
    rubric_artifacts_dir: Path,
) -> None:
    """S3: All 5 disintegration styles produce distinct directional centroids & clean exits."""
    core = e2e_harness.core()
    seg = e2e_harness.segmentation()
    _ = e2e_harness.particles()

    fps = 30
    num_frames = 150  # 5.0s @ 30 FPS
    trigger_idx = 15
    effect_duration = 2.5
    completion_idx = trigger_idx + int(round(effect_duration * fps))  # 90

    clean, frames, gt_masks = generate_person_sequence(
        width=640, height=480, num_frames=num_frames, fps=fps, seed=42
    )
    segmenter = seg.ForegroundSegmenter()
    origin_xy = segmenter.segment(frames[trigger_idx], clean, core.QualityTier.HIGH).centroid_xy

    style_centroids: dict[Any, tuple[float, float, float]] = {}

    for style in core.DisintegrationStyle:
        cfg = core.EffectConfig(
            style=style, effect_duration=effect_duration, fade_duration=1.2
        )
        res = e2e_harness.run_sequence(
            clean,
            frames,
            fps=fps,
            trigger_idx=trigger_idx,
            effect_config=cfg,
            seed=42,
        )
        assert res.achieved_fps >= 24.0
        assert res.outside_mask_spawn_total == 0
        if res.trigger_latency_ms is not None:
            assert res.trigger_latency_ms <= 250.0
        if res.virtualcam_stats is not None:
            assert res.virtualcam_stats.reopen_count == 0
            assert res.virtualcam_stats.disconnect_count == 0

        _assert_edge_first_and_image_derived(
            res.output_frames, frames, gt_masks, clean, trigger_idx, completion_idx
        )

        # Measure dust centroid & radial dispersion during mid-drift (T2-T3 window)
        cxs: list[float] = []
        cys: list[float] = []
        rmss: list[float] = []
        for idx in range(trigger_idx + 20, trigger_idx + 45):
            cx, cy, rms = _measure_dust_centroid_and_spread(
                res.output_frames[idx], clean, origin_xy
            )
            cxs.append(cx)
            cys.append(cy)
            rmss.append(rms)
        style_centroids[style] = (
            float(np.mean(cxs)),
            float(np.mean(cys)),
            float(np.mean(rmss)),
        )

        mae, max_diff = compute_clean_plate_metrics(res.output_frames[-1], clean)
        assert mae <= 1.5
        assert max_diff <= 15

        _export_scenario_strip(
            e2e_harness,
            rubric_artifacts_dir,
            f"s3_style_{style.value}.png",
            res.output_frames,
            trigger_idx,
            completion_idx,
        )

    ox, oy = origin_xy
    cx_right, _, _ = style_centroids[core.DisintegrationStyle.WIND_RIGHT]
    cx_left, _, _ = style_centroids[core.DisintegrationStyle.WIND_LEFT]
    _, cy_up, _ = style_centroids[core.DisintegrationStyle.RISING_UPWARD]
    _, _, rms_expl = style_centroids[core.DisintegrationStyle.OUTWARD_EXPLOSION]
    cx_drift, cy_drift, rms_drift = style_centroids[
        core.DisintegrationStyle.SLOW_CINEMATIC_DRIFT
    ]

    assert cx_right - ox > 8.0, f"WIND_RIGHT failed rightward shift: {cx_right} vs {ox}"
    assert ox - cx_left > 8.0, f"WIND_LEFT failed leftward shift: {cx_left} vs {ox}"
    assert oy - cy_up > 8.0, f"RISING_UPWARD failed upward shift: {cy_up} vs {oy}"
    assert rms_expl >= 1.15 * rms_drift, (
        f"OUTWARD_EXPLOSION spread {rms_expl:.2f} did not exceed drift {rms_drift:.2f}"
    )
    assert abs(cx_drift - ox) > 1.0 or (oy - cy_drift) > 1.0


@pytest.mark.tier4
@pytest.mark.visual_rubric
def test_s4_mid_disintegration_emergency_interrupt_and_retrigger(
    e2e_harness: DustoutE2EHarness,
    rubric_artifacts_dir: Path,
) -> None:
    """S4: 450 frames mid-disintegration emergency interrupt -> instant live -> re-trigger."""
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    seg = e2e_harness.segmentation()
    part = e2e_harness.particles()
    trig = require_module("dustout.triggers")

    fps = 30
    num_frames = 450  # 15s @ 30 FPS
    clean, frames, _ = generate_person_sequence(
        width=640, height=480, num_frames=num_frames, fps=fps, seed=42
    )
    clock = core.FixedClock(initial_ns=1_000_000_000)
    cfg = core.EffectConfig(effect_duration=2.5, fade_duration=1.2)
    sm = core.ModeStateMachine(
        clock=clock, effect_duration=cfg.effect_duration, has_clean_plate=True
    )
    cp_mgr = pipe.CleanPlateManager(state_machine=sm, clock=clock)
    cp_mgr.capture_from_frames([clean])
    segmenter = seg.ForegroundSegmenter()
    engine = part.ParticleEngine(width=640, height=480, seed=42)
    _call_if_supported(engine, "set_config", cfg)

    sink = pipe.LoopbackVirtualCamSink(max_history=600)
    assert sink.open(640, 480, fps) is True

    bus = trig.TriggerBus(state_machine=sm, clock=clock, config=cfg)
    hk = trig.MockHotkeyManager(clock=clock)
    trig.bind_trigger_bus(hk, bus)
    hk.start()

    dt_s = 1.0 / float(fps)
    dt_ns = int(round(1_000_000_000.0 * dt_s))
    output_frames: list[np.ndarray] = []
    trigger_ns: int | None = None
    awaiting_em = False
    latencies_ms: list[float] = []
    outside_total = 0

    t_wall0 = time.perf_counter()
    try:
        for idx in range(num_frames):
            now_ns = clock.now_ns()
            if idx == 30:
                assert hk.simulate_hotkey(trig.ACTION_DISINTEGRATE, now_ns) is True
                trigger_ns = now_ns
                awaiting_em = True
                _call_if_supported(engine, "trigger", float(now_ns) / 1e9)
            elif idx == 64:  # ~45% into 2.5s effect
                bus.emit_interrupt(core.TriggerSource.UI, now_ns)
                trigger_ns = None
                awaiting_em = False
                _call_if_supported(engine, "reset")
            elif idx == 150:
                assert hk.simulate_hotkey(trig.ACTION_DISINTEGRATE, now_ns) is True
                trigger_ns = now_ns
                awaiting_em = True
                _call_if_supported(engine, "trigger", float(now_ns) / 1e9)

            sm.step(now_ns)
            allow_read = sm.allow_live_frame_read()
            mask_res = (
                segmenter.segment(frames[idx], clean, core.QualityTier.HIGH)
                if allow_read
                else None
            )
            elapsed_s = float(now_ns - trigger_ns) / 1e9 if trigger_ns is not None else 0.0
            out_rgb, metrics = engine.step_and_render(
                live_rgb=frames[idx] if allow_read else None,
                clean_rgb=clean,
                soft_mask=mask_res.soft_mask if mask_res is not None else None,
                edge_dist=mask_res.edge_distance if mask_res is not None else None,
                dt=dt_s,
                elapsed=elapsed_s,
                allow_live_read=allow_read,
            )
            assert sink.send(out_rgb, now_ns) is True
            outside_total += int(getattr(metrics, "outside_mask_spawn_count", 0))
            if awaiting_em and int(getattr(metrics, "emitted_this_frame", 0)) > 0:
                em_ns = int(
                    getattr(metrics, "first_emission_timestamp_ns", now_ns) or now_ns
                )
                if trigger_ns is not None:
                    latencies_ms.append(float(em_ns - trigger_ns) / 1e6)
                awaiting_em = False

            if idx == 65:
                assert sm.mode == core.PipelineMode.LIVE
                assert int(getattr(metrics, "active_particles", 0)) == 0
                mae_restored, _ = compute_clean_plate_metrics(out_rgb, frames[65])
                assert mae_restored <= 1.5

            output_frames.append(out_rgb)
            clock.advance_ns(dt_ns)
    finally:
        hk.unregister_all()
        hk.stop()
        stats = sink.stats()
        sink.close()

    achieved_fps = float(num_frames) / max(time.perf_counter() - t_wall0, 1e-6)
    assert achieved_fps >= 24.0
    assert stats.frames_sent == 450
    assert stats.reopen_count == 0
    assert stats.disconnect_count == 0
    assert outside_total == 0
    assert len(latencies_ms) == 2 and all(lat <= 250.0 for lat in latencies_ms)

    for idx in range(265, num_frames):
        mae, max_diff = compute_clean_plate_metrics(output_frames[idx], clean)
        assert mae <= 1.5
        assert max_diff <= 15

    _export_scenario_strip(
        e2e_harness,
        rubric_artifacts_dir,
        "s4_interrupt_restore.png",
        output_frames,
        150,
        225,
    )


@pytest.mark.tier4
def test_s5_mic_denied_snap_disabled_hotkey_and_ui_fallback(
    e2e_harness: DustoutE2EHarness,
) -> None:
    """S5: Denied mic + snap_enabled=False leaves hotkey and UI triggers 100% operational."""
    core = e2e_harness.core()
    aud = e2e_harness.audio_triggers()
    client = _create_configured_app_client(e2e_harness, mic_denied=True)

    # 1. Verify /api/state exposes denied mic limitation clearly with zero raw audio
    state_resp = client.get("/api/state")
    assert state_resp.status_code == 200
    state_text = str(state_resp.json()).lower()
    assert "denied" in state_text or "microphone" in state_text or "permission" in state_text
    assert "raw_audio" not in state_text

    # 2. Configure snap_enabled=False and capture clean plate via API
    assert (
        client.post(
            "/api/config",
            json={"snap_enabled": False, "effect_duration": 0.6, "fade_duration": 0.4},
        ).status_code
        == 200
    )
    assert client.post("/api/clean-plate").status_code == 200

    # 3. Verify snap audio is ignored when snap_enabled=False
    det = aud.SnapDetector()
    det.set_enabled(False)
    snap_samples = generate_snap_samples(duration_s=2.0, snap_times_s=(0.5,), amplitude=0.95)
    for start in range(0, len(snap_samples), 960):
        assert det.process_chunk(snap_samples[start : start + 960], 48000, start * 20_000) is None

    # 4. Hotkey fallback flow
    trig = require_module("dustout.triggers")
    clock = core.FixedClock(initial_ns=1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, has_clean_plate=True)
    bus = aud.TriggerBus(state_machine=sm, clock=clock)
    hk = trig.MockHotkeyManager(clock=clock)
    trig.bind_trigger_bus(hk, bus)
    hk.start()
    try:
        assert hk.simulate_hotkey(trig.ACTION_DISINTEGRATE, clock.now_ns()) is True
        assert sm.mode == core.PipelineMode.DISINTEGRATING
        rep = bus.record_first_emission(clock.now_ns() + 15_000_000, particle_count=800)
        assert rep is not None and rep.latency_ms <= 250.0
        assert hk.simulate_hotkey(trig.ACTION_RESTORE, clock.now_ns() + 30_000_000) is True
        assert sm.mode == core.PipelineMode.LIVE
    finally:
        hk.unregister_all()
        hk.stop()

    # 5. UI API trigger -> completion -> clean state
    assert client.post("/api/trigger").status_code == 200
    deadline = time.monotonic() + 3.0
    final_state: dict[str, Any] = {}
    while time.monotonic() < deadline:
        final_state = client.get("/api/state").json()
        if str(final_state.get("mode", "")).lower() == "disintegrated":
            break
        time.sleep(0.05)
    assert str(final_state.get("mode", "")).lower() == "disintegrated"
    vcam = final_state.get("virtualcam", final_state.get("virtual_cam", {}))
    if isinstance(vcam, dict) and vcam:
        assert vcam.get("reopen_count", 0) == 0
        assert vcam.get("disconnect_count", 0) == 0


@pytest.mark.tier4
@pytest.mark.visual_rubric
def test_s6_hardware_degradation_and_cpu_fallback_completion(
    e2e_harness: DustoutE2EHarness,
    rubric_artifacts_dir: Path,
) -> None:
    """S6: Sustained frame pressure degrades HIGH -> MEDIUM -> LOW, then CPU fallback completes cleanly."""
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    seg = e2e_harness.segmentation()
    part = e2e_harness.particles()
    lib = e2e_harness.load_native_engine()

    fps = 30
    num_frames = 180  # 6.0s @ 30 FPS
    trigger_idx = 15
    completion_idx = 90  # 2.5s effect
    clean, frames, _ = generate_person_sequence(
        width=640, height=480, num_frames=num_frames, fps=fps, seed=42
    )
    segmenter = seg.ForegroundSegmenter()
    sink = pipe.LoopbackVirtualCamSink(max_history=300)
    assert sink.open(640, 480, fps) is True

    if part.HardwareDegradationMonitor is not None:
        mon = part.HardwareDegradationMonitor()
        observed_tiers: list[Any] = []
        for _ in range(30):
            if hasattr(mon, "record_frame_time"):
                mon.record_frame_time(55.0)
            elif hasattr(mon, "update"):
                mon.update(55.0)
            t_cur = getattr(mon, "current_tier", getattr(mon, "tier", None))
            if callable(t_cur):
                t_cur = t_cur()
            observed_tiers.append(t_cur)
        assert core.QualityTier.LOW in observed_tiers or core.QualityTier.CPU_FALLBACK in observed_tiers

    gf_cfg = GFEffectConfig(
        style=0,
        effect_duration=2.5,
        particle_density=0.75,
        particle_size=3.5,
        wind_direction=340.0,
        wind_intensity=0.6,
        turbulence=0.5,
        disintegration_spread=0.5,
        fade_duration=1.5,
    )
    eng_auto = lib.gf_engine_create(640, 480, 0, 42)
    eng_cpu = lib.gf_engine_create(640, 480, 3, 42)  # GF_BACKEND_CPU
    assert eng_auto is not None and eng_cpu is not None

    output_frames: list[np.ndarray] = []
    outside_total = 0
    dt = 1.0 / float(fps)

    try:
        assert lib.gf_engine_set_config(eng_auto, ctypes.byref(gf_cfg)) == 0
        assert lib.gf_engine_set_config(eng_cpu, ctypes.byref(gf_cfg)) == 0

        out_buf = np.empty_like(clean)
        metrics = GFMetrics()
        for idx, frame in enumerate(frames):
            if idx == trigger_idx:
                assert lib.gf_engine_trigger(eng_auto, idx * dt) == 0
                assert lib.gf_engine_trigger(eng_cpu, idx * dt) == 0
            elif idx == 25:
                assert lib.gf_engine_force_tier(eng_auto, 1) == 0  # MEDIUM
            elif idx == 40:
                assert lib.gf_engine_force_tier(eng_auto, 2) == 0  # LOW

            elapsed = max(0.0, (idx - trigger_idx) * dt) if idx >= trigger_idx else 0.0
            allow = 1 if (idx < trigger_idx or elapsed < 2.5) else 0
            mask_res = (
                segmenter.segment(frame, clean, core.QualityTier.LOW)
                if allow
                else None
            )
            soft = (
                mask_res.soft_mask
                if mask_res is not None
                else np.zeros((480, 640), dtype=np.float32)
            )
            edge = (
                mask_res.edge_distance
                if mask_res is not None
                else np.zeros((480, 640), dtype=np.float32)
            )

            active_eng = eng_auto if idx < 50 else eng_cpu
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
            if idx >= 50:
                assert int(metrics.active_backend) == 3  # CPU fallback
            outside_total += int(metrics.outside_mask_spawn_count)
            rendered = out_buf.copy()
            assert sink.send(rendered, idx * 33_333_333) is True
            output_frames.append(rendered)

        stats = sink.stats()
        assert stats.reopen_count == 0
        assert stats.disconnect_count == 0
        assert stats.frames_sent == num_frames
        assert outside_total == 0

        for idx in range(145, num_frames):
            mae, max_diff = compute_clean_plate_metrics(output_frames[idx], clean)
            assert mae <= 1.5
            assert max_diff <= 15

        _export_scenario_strip(
            e2e_harness,
            rubric_artifacts_dir,
            "s6_cpu_fallback.png",
            output_frames,
            trigger_idx,
            completion_idx,
        )
    finally:
        sink.close()
        lib.gf_engine_destroy(eng_auto)
        lib.gf_engine_destroy(eng_cpu)


@pytest.mark.tier4
@pytest.mark.slow
def test_s7_hd_720p_sustained_stream_and_camera_stall_resilience(
    e2e_harness: DustoutE2EHarness,
) -> None:
    """S7: HD 1280x720 sustained stream sustains >= 24 FPS despite 150ms camera source stalls."""
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()
    seg = e2e_harness.segmentation()
    part = e2e_harness.particles()

    fps = 30
    clean, hd_frames, _ = generate_person_sequence(
        width=1280, height=720, num_frames=60, fps=fps, seed=42
    )
    base_src = pipe.FixtureFrameSource(frames=hd_frames, loop=True)

    class _IntermittentStallSource:
        def __init__(self) -> None:
            self._reads = 0

        def open(self, width: int, height: int, fps: int) -> bool:
            return bool(base_src.open(width, height, fps))

        def read(self, timeout_ms: int = 50) -> Any:
            self._reads += 1
            if self._reads % 15 == 0:
                time.sleep(0.15)  # 150 ms camera stall
            return base_src.read(timeout_ms=timeout_ms)

        def close(self) -> None:
            base_src.close()

        def capabilities(self) -> Any:
            return base_src.capabilities()

    source = _IntermittentStallSource()
    assert source.open(1280, 720, fps) is True

    clock = core.SystemClock()
    cfg = core.EffectConfig(effect_duration=2.0, fade_duration=1.0)
    sm = core.ModeStateMachine(
        clock=clock, effect_duration=cfg.effect_duration, has_clean_plate=True
    )
    cp_mgr = pipe.CleanPlateManager(state_machine=sm, clock=clock)
    cp_mgr.capture_from_frames([clean])
    ring = pipe.FrameRingBuffer(capacity=4)
    capture_pump_cls = require_module("dustout.pipeline", "CapturePump")
    pump = capture_pump_cls(source=source, ring_buffer=ring, read_timeout_ms=50)
    sink = pipe.LoopbackVirtualCamSink(max_history=300)
    assert sink.open(1280, 720, fps) is True

    segmenter = seg.ForegroundSegmenter()
    engine = part.ParticleEngine(width=1280, height=720, seed=42)
    _call_if_supported(engine, "set_config", cfg)

    outside_total = 0
    trigger_ns_box: list[int | None] = [None]
    first_em_ns_box: list[int | None] = [None]
    last_disintegrated_frames: list[np.ndarray] = []

    def _renderer(ctx: Any) -> np.ndarray:
        nonlocal outside_total
        if ctx.clear_particles:
            _call_if_supported(engine, "reset")
        mask_res = (
            segmenter.segment(ctx.live_rgb, ctx.clean_rgb, core.QualityTier.HIGH)
            if (ctx.allow_live_read and ctx.live_rgb is not None)
            else None
        )
        out_rgb, m = engine.step_and_render(
            live_rgb=ctx.live_rgb if ctx.allow_live_read else None,
            clean_rgb=ctx.clean_rgb,
            soft_mask=mask_res.soft_mask if mask_res is not None else None,
            edge_dist=mask_res.edge_distance if mask_res is not None else None,
            dt=ctx.dt_s,
            elapsed=ctx.elapsed_s,
            allow_live_read=ctx.allow_live_read,
        )
        outside_total += int(getattr(m, "outside_mask_spawn_count", 0))
        if (
            trigger_ns_box[0] is not None
            and first_em_ns_box[0] is None
            and int(getattr(m, "emitted_this_frame", 0)) > 0
        ):
            first_em_ns_box[0] = int(
                getattr(m, "first_emission_timestamp_ns", ctx.timestamp_ns)
                or ctx.timestamp_ns
            )
        if ctx.mode == core.PipelineMode.DISINTEGRATED:
            last_disintegrated_frames.append(out_rgb.copy())
        return out_rgb

    pacer = pipe.OutputPacer(
        state_machine=sm,
        clean_plate_manager=cp_mgr,
        sink=sink,
        ring_buffer=ring,
        frame_source=source,
        width=1280,
        height=720,
        target_fps=float(fps),
        clock=clock,
        effect_config=cfg,
        renderer=_renderer,
    )

    try:
        pump.start()
        pacer.start()
        time.sleep(0.8)
        t_trig = clock.now_ns()
        trigger_ns_box[0] = t_trig
        _call_if_supported(engine, "trigger", float(t_trig) / 1e9)
        assert sm.trigger_disintegration(t_trig, core.TriggerSource.UI) is True
        time.sleep(3.5)
    finally:
        pacer.stop()
        pump.stop()
        pacer_stats = pacer.stats()
        sink_stats = sink.stats()
        sink.close()
        source.close()

    assert pacer_stats.measured_fps >= 24.0
    assert sink_stats.reopen_count == 0
    assert sink_stats.disconnect_count == 0
    assert outside_total == 0
    if first_em_ns_box[0] is not None and trigger_ns_box[0] is not None:
        assert float(first_em_ns_box[0] - trigger_ns_box[0]) / 1e6 <= 250.0
    assert len(last_disintegrated_frames) >= 10
    mae, max_diff = compute_clean_plate_metrics(last_disintegrated_frames[-1], clean)
    assert mae <= 1.5
    assert max_diff <= 15


@pytest.mark.tier4
def test_s8_instant_invisible_privacy_shutter_and_error_recovery(
    e2e_harness: DustoutE2EHarness,
) -> None:
    """S8: Instant INVISIBLE / PRIVACY_SHUTTER overrides & on_effect_error() recovery with zero leakage."""
    core = e2e_harness.core()
    pipe = e2e_harness.pipeline()

    fps = 30
    num_frames = 240  # 8.0s @ 30 FPS
    clean, frames, _ = generate_person_sequence(
        width=640, height=480, num_frames=num_frames, fps=fps, seed=42
    )
    shutter_fn = require_module("dustout.pipeline", "render_privacy_shutter_card")
    shutter_ref = shutter_fn(640, 480)

    clock = core.FixedClock(initial_ns=1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, effect_duration=2.5, has_clean_plate=True)
    cp_mgr = pipe.CleanPlateManager(state_machine=sm, clock=clock)
    cp_mgr.capture_from_frames([clean])
    ring = pipe.FrameRingBuffer(capacity=4)
    sink = pipe.LoopbackVirtualCamSink(max_history=300)
    assert sink.open(640, 480, fps) is True

    pacer = pipe.OutputPacer(
        state_machine=sm,
        clean_plate_manager=cp_mgr,
        sink=sink,
        ring_buffer=ring,
        width=640,
        height=480,
        target_fps=float(fps),
        clock=clock,
    )

    dt_ns = 33_333_333
    t_wall0 = time.perf_counter()
    try:
        for idx in range(num_frames):
            now_ns = clock.now_ns()
            ring.push(
                core.Frame(data=frames[idx].copy(), timestamp_ns=now_ns, seq=idx)
            )
            if idx == 30:
                sm.set_override(core.PipelineMode.INVISIBLE, now_ns)
            elif idx == 60:
                sm.set_override(core.PipelineMode.PRIVACY_SHUTTER, now_ns)
            elif idx == 90:
                sm.set_override(None, now_ns)
            elif idx == 120:
                assert sm.trigger_disintegration(now_ns, core.TriggerSource.UI) is True
            elif idx == 155:
                fallback = sm.on_effect_error("gpu_fault", now_ns)
                assert fallback == core.PipelineMode.INVISIBLE
                assert sm.consume_clear_particles() is True

            out_rgb = pacer.render_once(now_ns)

            if idx < 30 or 90 <= idx < 120:
                assert sm.allow_live_frame_read() is True
                mae, _ = compute_clean_plate_metrics(out_rgb, frames[idx])
                assert mae <= 1.5
            elif 30 <= idx < 60 or idx >= 155:
                assert sm.allow_live_frame_read() is False
                mae, max_diff = compute_clean_plate_metrics(out_rgb, clean)
                assert mae <= 1.5 and max_diff <= 15
            elif 60 <= idx < 90:
                assert sm.allow_live_frame_read() is False
                mae_s, _ = compute_clean_plate_metrics(out_rgb, shutter_ref)
                assert mae_s <= 1.5

            clock.advance_ns(dt_ns)

        stats = sink.stats()
        achieved_fps = float(num_frames) / max(time.perf_counter() - t_wall0, 1e-6)
        assert achieved_fps >= 24.0
        assert stats.frames_sent == num_frames
        assert stats.reopen_count == 0
        assert stats.disconnect_count == 0
    finally:
        sink.close()

    # Sub-check: on_effect_error without clean plate switches immediately to PRIVACY_SHUTTER
    sm_no_cp = core.ModeStateMachine(clock=clock, effect_duration=2.5, has_clean_plate=False)
    err_mode = sm_no_cp.on_effect_error("gpu_init_failed", clock.now_ns())
    assert err_mode == core.PipelineMode.PRIVACY_SHUTTER
    assert sm_no_cp.allow_live_frame_read() is False


@pytest.mark.tier4
@pytest.mark.visual_rubric
def test_s9_full_fastapi_websocket_control_plane_session(
    e2e_harness: DustoutE2EHarness,
    rubric_artifacts_dir: Path,
) -> None:
    """S9: Full FastAPI + WebSocket control-plane session across all endpoints and 10 controls."""
    _ = e2e_harness.core()
    _ = e2e_harness.pipeline()
    client = e2e_harness.app_client()

    init_state = client.get("/api/state")
    assert init_state.status_code == 200
    assert client.post("/api/clean-plate").status_code == 200

    all_10_cfg = {
        "style": "wind_right",
        "effect_duration": 0.8,
        "particle_density": 0.75,
        "particle_size": 4.0,
        "wind_direction": 0.0,
        "wind_intensity": 1.1,
        "turbulence": 0.6,
        "disintegration_spread": 0.6,
        "fade_duration": 0.5,
        "snap_sensitivity": 0.65,
        "snap_enabled": True,
    }
    cfg_resp = client.post("/api/config", json=all_10_cfg)
    assert cfg_resp.status_code == 200

    state_after_cfg = client.get("/api/state").json()
    serialized = str(state_after_cfg).lower()
    assert "wind_right" in serialized

    ws_messages: list[dict[str, Any]] = []
    with client.websocket_connect("/ws/preview") as ws:
        ws_messages.append(ws.receive_json())
        assert client.post("/api/trigger").status_code == 200

        deadline = time.monotonic() + 3.0
        saw_disintegrated = False
        while time.monotonic() < deadline and len(ws_messages) < 60:
            msg = ws.receive_json()
            ws_messages.append(msg)
            if str(msg.get("mode", "")).lower() == "disintegrated":
                saw_disintegrated = True
                break
        assert saw_disintegrated

        for ov in ("invisible", "privacy_shutter", None):
            assert client.post("/api/override", json={"mode": ov}).status_code == 200
            ws_messages.append(ws.receive_json())

        assert client.post("/api/restore").status_code == 200
        ws_messages.append(ws.receive_json())

    final_state = client.get("/api/state").json()
    assert str(final_state.get("mode", "")).lower() == "live"
    vcam = final_state.get("virtualcam", final_state.get("virtual_cam", {}))
    if isinstance(vcam, dict) and vcam:
        assert vcam.get("reopen_count", 0) == 0
        assert vcam.get("disconnect_count", 0) == 0

    # If WS messages carry decoded RGB frames, export s9_full_app_session.png
    decoded_frames: list[np.ndarray] = []
    for msg in ws_messages:
        arr = msg.get("frame_rgb") or msg.get("frame")
        if isinstance(arr, list):
            np_arr = np.asarray(arr, dtype=np.uint8)
            if np_arr.ndim == 3 and np_arr.shape[2] == 3:
                decoded_frames.append(np_arr)
    if len(decoded_frames) >= 6:
        _export_scenario_strip(
            e2e_harness,
            rubric_artifacts_dir,
            "s9_full_app_session.png",
            decoded_frames,
            1,
            len(decoded_frames) - 1,
        )
