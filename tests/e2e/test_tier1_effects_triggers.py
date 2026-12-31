# Copyright 2026 Dustout Contributors. All Rights Reserved.
"""Tier 1 opaque-box E2E tests for effects, particles, triggers, UI, and platform parity."""

from __future__ import annotations

import builtins
import ctypes
import re
import shutil
import socket
import subprocess
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from .fixtures.audio_gen import generate_mixed_meeting_samples, generate_snap_samples
from .fixtures.video_gen import generate_clean_room_plate, generate_person_sequence
from .harness import GFEffectConfig, GFMetrics, GFVersionInfo, DustoutE2EHarness, require_module
from .rubric_exporter import (
    compute_clean_plate_metrics,
    export_frame_strip,
    select_rubric_keyframes,
)


# ---------------------------------------------------------------------------
# Local opaque-box test helpers (zero top-level dustout imports)
# ---------------------------------------------------------------------------


def _erode_binary(mask_bool: np.ndarray, radius: int) -> np.ndarray:
    h, w = mask_bool.shape
    padded = np.pad(mask_bool, radius, mode="constant", constant_values=False)
    out = np.ones((h, w), dtype=bool)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            out &= padded[dy : dy + h, dx : dx + w]
    return out


def _dust_energy_stats(
    frame_rgb: np.ndarray,
    clean_rgb: np.ndarray,
    live_rgb: np.ndarray,
    cx_ref: float,
    cy_ref: float,
    threshold: float = 12.0,
) -> tuple[float, float, float, float, float, float]:
    """Compute (total_energy, cx_dust, cy_dust, radial_rms, left_energy, right_energy)."""
    f16 = frame_rgb.astype(np.int16)
    c16 = clean_rgb.astype(np.int16)
    l16 = live_rgb.astype(np.int16)
    d_clean = np.abs(f16 - c16).mean(axis=2)
    d_live = np.abs(f16 - l16).mean(axis=2)
    dust_mask = (d_clean > threshold) & (d_live > threshold)
    energy = np.where(dust_mask, d_clean, 0.0)
    total = float(energy.sum())
    if total <= 0.0:
        return 0.0, cx_ref, cy_ref, 0.0, 0.0, 0.0
    h, w = frame_rgb.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w]
    cx = float((energy * xs).sum() / total)
    cy = float((energy * ys).sum() / total)
    r2 = (xs - cx_ref) ** 2 + (ys - cy_ref) ** 2
    radial_rms = float(np.sqrt((energy * r2).sum() / total))
    left_e = float(energy[xs < cx_ref].sum())
    right_e = float(energy[xs > cx_ref].sum())
    return total, cx, cy, radial_rms, left_e, right_e


def _make_segmenter(e2e_harness: DustoutE2EHarness) -> Any:
    try:
        seg = e2e_harness.segmentation()
        if getattr(seg, "BackgroundRefSegmenter", None) is not None:
            return seg.BackgroundRefSegmenter()
        return seg.ForegroundSegmenter()
    except pytest.skip.Exception:
        bg_cls = require_module("dustout.segmentation.background_ref", "BackgroundRefSegmenter")
        return bg_cls()


def _strip_c_comments(header_text: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", "", header_text, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", no_block)


# ===========================================================================
# F05 — 7-Stage Snap-to-Dust Visual Sequence (5 tests)
# ===========================================================================


@pytest.mark.tier1
def test_f05_pre_trigger_matches_live_frame(e2e_harness: DustoutE2EHarness) -> None:
    clean, frames, _ = generate_person_sequence(320, 240, num_frames=40, fps=30, seed=42)
    res = e2e_harness.run_sequence(clean, frames, fps=30, trigger_idx=10, seed=42)

    for idx in range(10):
        mae, _ = compute_clean_plate_metrics(res.output_frames[idx], frames[idx])
        assert mae <= 1.0
        assert res.metrics[idx].active_particles == 0


@pytest.mark.tier1
def test_f05_edge_first_onset_before_core(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    clean, frames, masks = generate_person_sequence(320, 240, num_frames=90, fps=30, seed=42)
    cfg = core.EffectConfig(effect_duration=2.5)

    res = e2e_harness.run_sequence(
        clean, frames, fps=30, trigger_idx=5, effect_config=cfg, seed=42
    )
    idx = 16  # ~15% progress
    fg = masks[idx].astype(bool)
    core_region = _erode_binary(fg, radius=14)
    edge_band = fg & (~_erode_binary(fg, radius=6))
    assert np.any(core_region) and np.any(edge_band)

    diff_live = np.abs(
        res.output_frames[idx].astype(np.int16) - frames[idx].astype(np.int16)
    ).mean(axis=2)
    edge_eroded_frac = float((diff_live[edge_band] > 15.0).mean())
    core_eroded_frac = float((diff_live[core_region] > 15.0).mean())
    core_intact_frac = float((diff_live[core_region] <= 15.0).mean())

    assert edge_eroded_frac > core_eroded_frac
    assert core_intact_frac >= 0.65


@pytest.mark.tier1
def test_f05_progressive_non_uniform_spread(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    clean, frames, masks = generate_person_sequence(320, 240, num_frames=90, fps=30, seed=42)
    cfg = core.EffectConfig(effect_duration=2.0)

    res = e2e_harness.run_sequence(
        clean, frames, fps=30, trigger_idx=5, effect_config=cfg, seed=42
    )

    def _eroded_frac(idx: int) -> float:
        fg = masks[idx].astype(bool)
        diff = np.abs(res.output_frames[idx].astype(np.int16) - frames[idx].astype(np.int16)).mean(axis=2)
        intact = float((diff[fg] <= 15.0).mean())
        return 1.0 - intact

    e20 = _eroded_frac(17)
    e50 = _eroded_frac(35)
    e85 = _eroded_frac(56)
    assert e20 < e50 < e85
    assert 0.05 < e20 < 0.70
    assert e85 >= 0.65


@pytest.mark.tier1
def test_f05_multi_thousand_particle_emission_and_dissipation(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    clean, frames, _ = generate_person_sequence(640, 480, num_frames=135, fps=30, seed=42)
    cfg = core.EffectConfig(effect_duration=2.0, fade_duration=1.2, particle_density=0.75)

    res = e2e_harness.run_sequence(
        clean, frames, fps=30, trigger_idx=5, effect_config=cfg, seed=42
    )
    peak_particles = max(m.active_particles for m in res.metrics)
    assert peak_particles >= 1000
    assert res.metrics[-1].active_particles <= 10


@pytest.mark.tier1
@pytest.mark.visual_rubric
def test_f05_completion_leaves_clean_room_and_exports_strip(
    e2e_harness: DustoutE2EHarness,
    rubric_artifacts_dir: Path,
) -> None:
    core = e2e_harness.core()
    clean, frames, _ = generate_person_sequence(320, 240, num_frames=135, fps=30, seed=42)
    cfg = core.EffectConfig(effect_duration=2.0, fade_duration=1.2)

    res = e2e_harness.run_sequence(
        clean, frames, fps=30, trigger_idx=5, effect_config=cfg, seed=42
    )
    keyframes, labels = select_rubric_keyframes(
        res.output_frames, trigger_idx=5, completion_idx=110
    )
    strip_path = export_frame_strip(
        keyframes, labels, rubric_artifacts_dir / "f05_tier1_7stage_strip.png"
    )
    assert strip_path.exists() and strip_path.stat().st_size > 1000

    mae, max_diff = compute_clean_plate_metrics(res.output_frames[-1], clean)
    assert mae <= 1.5 and max_diff <= 15


# ===========================================================================
# F06 — Five Disintegration Styles & Default Preset (5 tests)
# ===========================================================================


@pytest.mark.tier1
def test_f06_default_style_is_slow_cinematic_drift(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    cfg = core.EffectConfig()
    assert cfg.style == core.DisintegrationStyle.SLOW_CINEMATIC_DRIFT

    clean, frames, _ = generate_person_sequence(320, 240, num_frames=135, fps=30, seed=42)
    res = e2e_harness.run_sequence(
        clean, frames, fps=30, trigger_idx=5, effect_config=cfg, seed=42
    )
    total_e, cx, cy, _, _, _ = _dust_energy_stats(
        res.output_frames[40], clean, frames[40], cx_ref=160.0, cy_ref=120.0
    )
    assert total_e > 0.0
    assert cy <= 124.0
    assert cx >= 156.0
    mae, _ = compute_clean_plate_metrics(res.output_frames[-1], clean)
    assert mae <= 1.5


@pytest.mark.tier1
def test_f06_wind_right_shifts_dust_rightward(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    clean, frames, masks = generate_person_sequence(320, 240, num_frames=110, fps=30, seed=42)
    cfg = core.EffectConfig(
        style=core.DisintegrationStyle.WIND_RIGHT,
        effect_duration=2.0,
        fade_duration=1.4,
    )
    res = e2e_harness.run_sequence(
        clean, frames, fps=30, trigger_idx=5, effect_config=cfg, seed=42
    )
    cx_ref = 160.0
    exterior = ~(masks[42] > 0)
    d_clean = np.abs(res.output_frames[42].astype(np.int16) - clean.astype(np.int16)).mean(axis=2)
    xs = np.arange(320)[None, :]
    right_ext = float(d_clean[(exterior) & (xs > cx_ref)].sum())
    left_ext = float(d_clean[(exterior) & (xs < cx_ref)].sum())
    _, cx_dust, _, _, _, _ = _dust_energy_stats(
        res.output_frames[42], clean, frames[42], cx_ref=cx_ref, cy_ref=120.0
    )
    assert cx_dust > cx_ref + 8.0
    assert right_ext > 1.5 * max(left_ext, 1e-6)


@pytest.mark.tier1
def test_f06_wind_left_shifts_dust_leftward(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    clean, frames, masks = generate_person_sequence(320, 240, num_frames=110, fps=30, seed=42)
    cfg = core.EffectConfig(
        style=core.DisintegrationStyle.WIND_LEFT,
        effect_duration=2.0,
        fade_duration=1.4,
    )
    res = e2e_harness.run_sequence(
        clean, frames, fps=30, trigger_idx=5, effect_config=cfg, seed=42
    )
    cx_ref = 160.0
    exterior = ~(masks[42] > 0)
    d_clean = np.abs(res.output_frames[42].astype(np.int16) - clean.astype(np.int16)).mean(axis=2)
    xs = np.arange(320)[None, :]
    left_ext = float(d_clean[(exterior) & (xs < cx_ref)].sum())
    right_ext = float(d_clean[(exterior) & (xs > cx_ref)].sum())
    _, cx_dust, _, _, _, _ = _dust_energy_stats(
        res.output_frames[42], clean, frames[42], cx_ref=cx_ref, cy_ref=120.0
    )
    assert cx_dust < cx_ref - 8.0
    assert left_ext > 1.5 * max(right_ext, 1e-6)


@pytest.mark.tier1
def test_f06_rising_upward_shifts_dust_upward(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    clean, frames, _ = generate_person_sequence(320, 240, num_frames=110, fps=30, seed=42)
    cfg = core.EffectConfig(
        style=core.DisintegrationStyle.RISING_UPWARD,
        effect_duration=2.0,
        fade_duration=1.4,
    )
    res = e2e_harness.run_sequence(
        clean, frames, fps=30, trigger_idx=5, effect_config=cfg, seed=42
    )
    _, _, cy_early, _, _, _ = _dust_energy_stats(
        res.output_frames[20], clean, frames[20], cx_ref=160.0, cy_ref=120.0
    )
    _, _, cy_late, _, _, _ = _dust_energy_stats(
        res.output_frames[50], clean, frames[50], cx_ref=160.0, cy_ref=120.0
    )
    assert cy_late < cy_early - 5.0


@pytest.mark.tier1
def test_f06_outward_explosion_expands_radially(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    clean, frames, _ = generate_person_sequence(320, 240, num_frames=90, fps=30, seed=42)

    cfg_exp = core.EffectConfig(
        style=core.DisintegrationStyle.OUTWARD_EXPLOSION,
        effect_duration=1.5,
        fade_duration=1.0,
    )
    cfg_drift = core.EffectConfig(
        style=core.DisintegrationStyle.SLOW_CINEMATIC_DRIFT,
        effect_duration=1.5,
        fade_duration=1.0,
    )
    r_exp = e2e_harness.run_sequence(
        clean, frames, fps=30, trigger_idx=5, effect_config=cfg_exp, seed=42
    )
    r_drift = e2e_harness.run_sequence(
        clean, frames, fps=30, trigger_idx=5, effect_config=cfg_drift, seed=42
    )

    _, _, _, rms_exp, left_e, right_e = _dust_energy_stats(
        r_exp.output_frames[25], clean, frames[25], cx_ref=160.0, cy_ref=120.0
    )
    _, _, _, rms_drift, _, _ = _dust_energy_stats(
        r_drift.output_frames[25], clean, frames[25], cx_ref=160.0, cy_ref=120.0
    )
    assert rms_exp > rms_drift
    assert left_e > 0.0 and right_e > 0.0


# ===========================================================================
# F07 — GPU Image-Derived Particle Engine (5 tests)
# ===========================================================================


@pytest.mark.tier1
def test_f07_zero_particles_outside_mask_at_start(
    e2e_harness: DustoutE2EHarness,
) -> None:
    clean, frames, masks = generate_person_sequence(320, 240, num_frames=45, fps=30, seed=42)
    res = e2e_harness.run_sequence(clean, frames, fps=30, trigger_idx=5, seed=42)

    assert res.outside_mask_spawn_total == 0
    assert all(m.outside_mask_spawn_count == 0 for m in res.metrics)

    # At onset frame (idx=6), exterior > 6 px outside mask has zero stray dust
    padded = np.pad(masks[6].astype(bool), 6, mode="constant", constant_values=False)
    dilated = np.zeros_like(masks[6], dtype=bool)
    h, w = dilated.shape
    for dy in range(13):
        for dx in range(13):
            dilated |= padded[dy : dy + h, dx : dx + w]
    exterior = ~dilated
    ext_diff = np.abs(res.output_frames[6].astype(np.int16) - clean.astype(np.int16))[exterior]
    assert int(ext_diff.max()) <= 2


@pytest.mark.tier1
def test_f07_particle_colors_match_foreground_shirt_skin(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    clean, frames, masks = generate_person_sequence(320, 240, num_frames=60, fps=30, seed=42)
    cfg = core.EffectConfig(
        style=core.DisintegrationStyle.WIND_RIGHT,
        wind_intensity=1.5,
        effect_duration=1.5,
    )
    res = e2e_harness.run_sequence(
        clean, frames, fps=30, trigger_idx=5, effect_config=cfg, seed=42
    )
    idx = 30
    out = res.output_frames[idx]
    ext_right = (~(masks[idx] > 0)) & (np.arange(320)[None, :] > int(0.68 * 320))
    delta = np.abs(out.astype(np.int16) - clean.astype(np.int16)).mean(axis=2)
    dust_pts = out[ext_right & (delta > 15.0)]
    assert len(dust_pts) > 20
    # Image-derived particles preserve chromatic variation (not flat white/gray dots)
    assert float(dust_pts.std()) > 12.0


@pytest.mark.tier1
def test_f07_particle_size_config_changes_rendered_footprint(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    clean, frames, masks = generate_person_sequence(320, 240, num_frames=45, fps=30, seed=42)

    r_small = e2e_harness.run_sequence(
        clean,
        frames,
        fps=30,
        trigger_idx=5,
        effect_config=core.EffectConfig(
            style=core.DisintegrationStyle.WIND_RIGHT,
            particle_density=0.5,
            particle_size=2.0,
        ),
        seed=42,
    )
    r_large = e2e_harness.run_sequence(
        clean,
        frames,
        fps=30,
        trigger_idx=5,
        effect_config=core.EffectConfig(
            style=core.DisintegrationStyle.WIND_RIGHT,
            particle_density=0.5,
            particle_size=8.0,
        ),
        seed=42,
    )
    ext = ~(masks[28] > 0)
    d_small = np.abs(r_small.output_frames[28].astype(np.int16) - clean.astype(np.int16)).mean(axis=2)
    d_large = np.abs(r_large.output_frames[28].astype(np.int16) - clean.astype(np.int16)).mean(axis=2)
    assert int(np.count_nonzero((d_large > 12.0) & ext)) > int(
        np.count_nonzero((d_small > 12.0) & ext)
    )


@pytest.mark.tier1
def test_f07_native_c_abi_lifecycle(e2e_harness: DustoutE2EHarness) -> None:
    lib = e2e_harness.load_native_engine()
    if hasattr(lib, "gf_engine_abi_version"):
        assert (lib.gf_engine_abi_version() >> 16) == 1
    if hasattr(lib, "gf_engine_version_info"):
        vinfo = GFVersionInfo()
        assert lib.gf_engine_version_info(ctypes.byref(vinfo)) == 0
        assert vinfo.struct_size_config == ctypes.sizeof(GFEffectConfig)
        assert vinfo.struct_size_metrics == ctypes.sizeof(GFMetrics)

    w, h = 128, 96
    engine = lib.gf_engine_create(w, h, 0, 42)  # GF_BACKEND_AUTO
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

        live = np.full((h, w, 3), 180, dtype=np.uint8)
        clean = np.full((h, w, 3), 40, dtype=np.uint8)
        soft = np.ones((h, w), dtype=np.float32)
        edge = np.full((h, w), 0.5, dtype=np.float32)
        out = np.zeros_like(clean)
        metrics = GFMetrics()

        for step in range(5):
            rc = lib.gf_engine_step_and_render(
                engine,
                live.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                clean.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                soft.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                edge.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                1.0 / 30.0,
                float(step + 1) / 30.0,
                1,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.byref(metrics),
            )
            assert rc == 0
            assert metrics.render_ms >= 0.0
            assert metrics.outside_mask_spawn_count == 0
            assert metrics.active_backend in (1, 2, 3)

        assert lib.gf_engine_reset(engine) == 0
    finally:
        lib.gf_engine_destroy(engine)


@pytest.mark.tier1
def test_f07_gpu_or_gl_backend_renders_non_empty_dust(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    part = e2e_harness.particles()
    segmenter = _make_segmenter(e2e_harness)
    clean, frames, _ = generate_person_sequence(320, 240, num_frames=30, fps=30, seed=42)

    engine = part.ParticleEngine(width=320, height=240, preferred_backend="auto", seed=42)
    engine.set_config(core.EffectConfig(effect_duration=1.5, particle_density=0.75))
    engine.trigger(0.0)

    metrics = None
    out_rgb = None
    for i in range(15):
        mask = segmenter.segment(frames[i], clean, core.QualityTier.HIGH)
        out_rgb, metrics = engine.step_and_render(
            live_rgb=frames[i],
            clean_rgb=clean,
            soft_mask=mask.soft_mask,
            edge_dist=mask.edge_distance,
            dt=1.0 / 30.0,
            elapsed=float(i) / 30.0,
            allow_live_read=True,
        )

    assert metrics is not None and out_rgb is not None
    assert str(metrics.active_backend).lower() in {"metal", "opengl", "gl", "cpu"}
    assert metrics.active_particles > 0
    assert compute_clean_plate_metrics(out_rgb, clean)[0] > 2.0
    assert compute_clean_plate_metrics(out_rgb, frames[14])[0] > 2.0


# ===========================================================================
# F08 — Hardware Degradation Strategy (5 tests)
# ===========================================================================


@pytest.mark.tier1
def test_f08_default_tier_is_high_under_fast_frames(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    part = e2e_harness.particles()
    MonitorCls = part.HardwareDegradationMonitor
    if MonitorCls is None:
        MonitorCls = require_module("dustout.particles", "HardwareDegradationMonitor")

    mon = MonitorCls()
    for _ in range(15):
        tier = mon.record_frame_time(8.0)
    assert tier == core.QualityTier.HIGH


@pytest.mark.tier1
def test_f08_ewma_frame_pressure_degrades_high_to_medium_to_low(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    part = e2e_harness.particles()
    MonitorCls = part.HardwareDegradationMonitor
    if MonitorCls is None:
        MonitorCls = require_module("dustout.particles", "HardwareDegradationMonitor")

    mon = MonitorCls()
    observed = []
    for _ in range(25):
        observed.append(mon.record_frame_time(36.0))
    assert core.QualityTier.MEDIUM in observed

    for _ in range(30):
        observed.append(mon.record_frame_time(65.0))
    assert observed[-1] == core.QualityTier.LOW


@pytest.mark.tier1
def test_f08_force_tier_switches_active_tier(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    lib = e2e_harness.load_native_engine()
    engine = lib.gf_engine_create(64, 64, 0, 42)
    assert engine
    try:
        live = np.full((64, 64, 3), 150, dtype=np.uint8)
        clean = np.full((64, 64, 3), 40, dtype=np.uint8)
        soft = np.ones((64, 64), dtype=np.float32)
        edge = np.full((64, 64), 0.5, dtype=np.float32)
        out = np.zeros_like(clean)
        metrics = GFMetrics()

        for tier_enum in (
            core.QualityTier.HIGH,
            core.QualityTier.MEDIUM,
            core.QualityTier.LOW,
            core.QualityTier.CPU_FALLBACK,
        ):
            c_tier = tier_enum.to_c_tier()
            assert lib.gf_engine_force_tier(engine, c_tier) == 0
            rc = lib.gf_engine_step_and_render(
                engine,
                live.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                clean.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                soft.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                edge.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                1.0 / 30.0,
                0.1,
                1,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.byref(metrics),
            )
            assert rc == 0
            assert metrics.degradation_tier == c_tier
    finally:
        lib.gf_engine_destroy(engine)


@pytest.mark.tier1
def test_f08_degraded_tier_reduces_particle_budget(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    part = e2e_harness.particles()
    segmenter = _make_segmenter(e2e_harness)
    clean, frames, _ = generate_person_sequence(320, 240, num_frames=30, fps=30, seed=42)
    cfg = core.EffectConfig(particle_density=1.0, effect_duration=2.0)

    def _run_forced(tier: Any) -> int:
        eng = part.ParticleEngine(width=320, height=240, seed=42)
        eng.set_config(cfg)
        eng.force_tier(tier)
        eng.trigger(0.0)
        peak = 0
        for i in range(20):
            m = segmenter.segment(frames[i], clean, core.QualityTier.HIGH)
            _, st = eng.step_and_render(
                live_rgb=frames[i],
                clean_rgb=clean,
                soft_mask=m.soft_mask,
                edge_dist=m.edge_distance,
                dt=1.0 / 30.0,
                elapsed=float(i) / 30.0,
                allow_live_read=True,
            )
            peak = max(peak, int(st.active_particles))
        return peak

    peak_high = _run_forced(core.QualityTier.HIGH)
    peak_low = _run_forced(core.QualityTier.LOW)
    assert peak_high > 0
    assert peak_low < peak_high


@pytest.mark.tier1
def test_f08_degradation_recovers_when_frame_times_improve(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    part = e2e_harness.particles()
    MonitorCls = part.HardwareDegradationMonitor
    if MonitorCls is None:
        MonitorCls = require_module("dustout.particles", "HardwareDegradationMonitor")

    mon = MonitorCls()
    for _ in range(30):
        mon.record_frame_time(60.0)
    assert mon.record_frame_time(60.0) == core.QualityTier.LOW

    recovered = core.QualityTier.LOW
    for _ in range(60):
        recovered = mon.record_frame_time(6.0)
    assert recovered in {core.QualityTier.MEDIUM, core.QualityTier.HIGH}


# ===========================================================================
# F09 — Non-GPU Fallback Transition (5 tests)
# ===========================================================================


@pytest.mark.tier1
def test_f09_forced_cpu_backend_initializes(e2e_harness: DustoutE2EHarness) -> None:
    lib = e2e_harness.load_native_engine()
    engine = lib.gf_engine_create(64, 64, 3, 42)  # GF_BACKEND_CPU = 3
    assert engine
    try:
        live = np.full((64, 64, 3), 120, dtype=np.uint8)
        clean = np.full((64, 64, 3), 30, dtype=np.uint8)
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
            0.0,
            1,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(metrics),
        )
        assert rc == 0
        assert metrics.active_backend == 3
    finally:
        lib.gf_engine_destroy(engine)


@pytest.mark.tier1
def test_f09_auto_fallback_when_gpu_unavailable(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    part = e2e_harness.particles()
    clean, frames, masks = generate_person_sequence(160, 120, num_frames=5, fps=30, seed=42)

    engine = part.ParticleEngine(width=160, height=120, preferred_backend="cpu", seed=42)
    engine.trigger(0.0)
    out, metrics = engine.step_and_render(
        live_rgb=frames[0],
        clean_rgb=clean,
        soft_mask=masks[0].astype(np.float32),
        edge_dist=np.full((120, 160), 0.5, dtype=np.float32),
        dt=1.0 / 30.0,
        elapsed=0.1,
        allow_live_read=True,
    )
    assert out.shape == (120, 160, 3) and out.dtype == np.uint8
    assert str(metrics.active_backend).lower() == "cpu"
    assert metrics.degradation_tier in {core.QualityTier.CPU_FALLBACK, core.QualityTier.HIGH}


@pytest.mark.tier1
def test_f09_cpu_fallback_completes_full_7_stage_sequence(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    part = e2e_harness.particles()
    segmenter = _make_segmenter(e2e_harness)
    clean, frames, _ = generate_person_sequence(320, 240, num_frames=105, fps=30, seed=42)
    cfg = core.EffectConfig(effect_duration=1.8, fade_duration=1.0)

    engine = part.ParticleEngine(width=320, height=240, preferred_backend="cpu", seed=42)
    engine.set_config(cfg)

    outputs = []
    metrics_list = []
    for idx, frame in enumerate(frames):
        if idx == 5:
            engine.trigger(5.0 / 30.0)
        elapsed = max(0.0, float(idx - 5) / 30.0) if idx >= 5 else 0.0
        allow_read = (idx < 5) or (elapsed < cfg.effect_duration)
        mask = segmenter.segment(frame, clean, core.QualityTier.HIGH) if allow_read else None
        out, st = engine.step_and_render(
            live_rgb=frame if allow_read else None,
            clean_rgb=clean,
            soft_mask=mask.soft_mask if mask is not None else None,
            edge_dist=mask.edge_distance if mask is not None else None,
            dt=1.0 / 30.0,
            elapsed=elapsed,
            allow_live_read=allow_read,
        )
        outputs.append(out)
        metrics_list.append(st)

    assert compute_clean_plate_metrics(outputs[4], frames[4])[0] <= 1.0
    assert metrics_list[25].active_particles > 100
    assert compute_clean_plate_metrics(outputs[25], clean)[0] > 2.0
    assert metrics_list[-1].active_particles == 0


@pytest.mark.tier1
def test_f09_cpu_fallback_enforces_zero_outside_mask_spawn(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    part = e2e_harness.particles()
    segmenter = _make_segmenter(e2e_harness)
    clean, frames, _ = generate_person_sequence(320, 240, num_frames=40, fps=30, seed=42)

    engine = part.ParticleEngine(width=320, height=240, preferred_backend="cpu", seed=42)
    engine.trigger(0.0)
    outside_total = 0
    for idx, frame in enumerate(frames):
        mask = segmenter.segment(frame, clean, core.QualityTier.HIGH)
        _, st = engine.step_and_render(
            live_rgb=frame,
            clean_rgb=clean,
            soft_mask=mask.soft_mask,
            edge_dist=mask.edge_distance,
            dt=1.0 / 30.0,
            elapsed=float(idx) / 30.0,
            allow_live_read=True,
        )
        outside_total += int(st.outside_mask_spawn_count)
    assert outside_total == 0


@pytest.mark.tier1
def test_f09_cpu_fallback_clean_plate_completion(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    part = e2e_harness.particles()
    segmenter = _make_segmenter(e2e_harness)
    clean, frames, _ = generate_person_sequence(320, 240, num_frames=90, fps=30, seed=42)
    cfg = core.EffectConfig(effect_duration=1.5, fade_duration=0.8)

    engine = part.ParticleEngine(width=320, height=240, preferred_backend="cpu", seed=42)
    engine.set_config(cfg)
    engine.trigger(0.0)

    out_last = None
    for idx, frame in enumerate(frames):
        elapsed = float(idx) / 30.0
        allow_read = elapsed < cfg.effect_duration
        mask = segmenter.segment(frame, clean, core.QualityTier.HIGH) if allow_read else None
        out_last, _ = engine.step_and_render(
            live_rgb=frame if allow_read else None,
            clean_rgb=clean,
            soft_mask=mask.soft_mask if mask is not None else None,
            edge_dist=mask.edge_distance if mask is not None else None,
            dt=1.0 / 30.0,
            elapsed=elapsed,
            allow_live_read=allow_read,
        )

    assert out_last is not None
    mae, max_diff = compute_clean_plate_metrics(out_last, clean)
    assert mae <= 1.5 and max_diff <= 15


# ===========================================================================
# F11 — Privacy-Friendly Local Audio Snap Detector (5 tests)
# ===========================================================================


@pytest.mark.tier1
def test_f11_detects_clean_snap_within_250ms(e2e_harness: DustoutE2EHarness) -> None:
    audio = e2e_harness.audio_triggers()
    sr = 48000
    samples = generate_snap_samples(
        sample_rate=sr, duration_s=1.5, snap_times_s=(0.5,), amplitude=0.85, seed=42
    )
    det = audio.SnapDetector()
    events = []
    for start in range(0, len(samples), 1024):
        ts_ns = int(start / sr * 1_000_000_000)
        ev = det.process_chunk(samples[start : start + 1024], sr, ts_ns)
        if ev is not None:
            events.append(ev)

    assert len(events) == 1
    latency_s = (float(events[0].timestamp_ns) / 1e9) - 0.5
    assert -0.02 <= latency_s <= 0.250


@pytest.mark.tier1
def test_f11_detects_snap_in_mixed_meeting_audio(e2e_harness: DustoutE2EHarness) -> None:
    audio = e2e_harness.audio_triggers()
    sr = 48000
    samples = generate_mixed_meeting_samples(
        sample_rate=sr, duration_s=5.0, snap_times_s=(1.5, 3.8), seed=42
    )
    det = audio.SnapDetector()
    events = []
    for start in range(0, len(samples), 1024):
        ts_ns = int(start / sr * 1_000_000_000)
        ev = det.process_chunk(samples[start : start + 1024], sr, ts_ns)
        if ev is not None:
            events.append(ev)

    assert len(events) >= 2
    times = [float(ev.timestamp_ns) / 1e9 for ev in events]
    assert any(1.45 <= t <= 1.75 for t in times)
    assert any(3.75 <= t <= 4.05 for t in times)
    assert all((1.45 <= t <= 1.75) or (3.75 <= t <= 4.05) for t in times)


@pytest.mark.tier1
def test_f11_zero_disk_files_written_during_audio_processing(
    e2e_harness: DustoutE2EHarness,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    audio = e2e_harness.audio_triggers()
    sr = 48000
    samples = generate_snap_samples(
        sample_rate=sr, duration_s=2.0, snap_times_s=(0.5,), amplitude=0.85, seed=42
    )
    det = audio.SnapDetector()

    orig_open = builtins.open

    def _guarded_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if any(flag in str(mode) for flag in ("w", "a", "x", "+")):
            raise AssertionError(f"Disk write forbidden during audio processing: {file!r} ({mode})")
        return orig_open(file, mode, *args, **kwargs)

    before_tmp = set(tmp_path.iterdir())
    monkeypatch.setattr(builtins, "open", _guarded_open)
    for start in range(0, len(samples), 1024):
        det.process_chunk(samples[start : start + 1024], sr, int(start / sr * 1_000_000_000))
    assert set(tmp_path.iterdir()) == before_tmp


@pytest.mark.tier1
def test_f11_zero_network_sockets_opened_during_audio_processing(
    e2e_harness: DustoutE2EHarness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    audio = e2e_harness.audio_triggers()
    sr = 48000
    samples = generate_mixed_meeting_samples(
        sample_rate=sr, duration_s=5.0, snap_times_s=(1.5, 3.8), seed=42
    )
    det = audio.SnapDetector()

    def _forbid_socket(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Network socket creation is forbidden during audio processing")

    monkeypatch.setattr(socket, "socket", _forbid_socket)
    events = []
    for start in range(0, len(samples), 1024):
        ev = det.process_chunk(samples[start : start + 1024], sr, int(start / sr * 1_000_000_000))
        if ev is not None:
            events.append(ev)
    assert len(events) >= 2


@pytest.mark.tier1
def test_f11_snap_enabled_false_suppresses_triggers(
    e2e_harness: DustoutE2EHarness,
) -> None:
    audio = e2e_harness.audio_triggers()
    sr = 48000
    samples = generate_snap_samples(
        sample_rate=sr, duration_s=1.5, snap_times_s=(0.5,), amplitude=0.95, seed=42
    )
    det = audio.SnapDetector()
    det.set_enabled(False)
    events = []
    for start in range(0, len(samples), 1024):
        ev = det.process_chunk(samples[start : start + 1024], sr, int(start / sr * 1_000_000_000))
        if ev is not None:
            events.append(ev)
    assert len(events) == 0


# ===========================================================================
# F12 — Independent Global Hotkey Triggering (5 tests)
# ===========================================================================


@pytest.mark.tier1
def test_f12_register_and_trigger_hotkey_callback(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    HotkeyManager = require_module("dustout.triggers", "HotkeyManager")

    clock = core.FixedClock(1_000_000_000)
    mgr = HotkeyManager(backend="mock", clock=clock)
    hits: list[int] = []
    assert mgr.register("disintegrate", "Ctrl+Shift+D", lambda ts: hits.append(ts)) is True
    assert mgr.simulate_hotkey("disintegrate") is True
    mgr.unregister_all()

    assert hits == [1_000_000_000]
    assert mgr.status().registered_actions == {}


@pytest.mark.tier1
def test_f12_hotkey_starts_disintegration_from_live(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    HotkeyManager = require_module("dustout.triggers", "HotkeyManager")
    TriggerBus = require_module("dustout.triggers", "TriggerBus")

    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, has_clean_plate=True)
    bus = TriggerBus(state_machine=sm, clock=clock)
    mgr = HotkeyManager(backend="mock", clock=clock)
    assert mgr.register(
        "disintegrate",
        "Ctrl+Shift+D",
        lambda ts: bus.emit_trigger(core.TriggerSource.HOTKEY, ts),
    ) is True

    assert mgr.simulate_hotkey("Ctrl+Shift+D") is True
    assert sm.mode == core.PipelineMode.DISINTEGRATING
    assert sm.last_trigger_source == core.TriggerSource.HOTKEY


@pytest.mark.tier1
def test_f12_hotkey_triggers_instant_restore(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    HotkeyManager = require_module("dustout.triggers", "HotkeyManager")
    TriggerBus = require_module("dustout.triggers", "TriggerBus")

    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, effect_duration=0.5, has_clean_plate=True)
    bus = TriggerBus(state_machine=sm, clock=clock)
    mgr = HotkeyManager(backend="mock", clock=clock)
    assert mgr.register(
        "restore",
        "Ctrl+Shift+R",
        lambda ts: bus.emit_interrupt(core.TriggerSource.HOTKEY, ts),
    ) is True

    # Restore from DISINTEGRATING
    assert bus.emit_trigger(core.TriggerSource.UI, clock.now_ns()).accepted is True
    assert sm.mode == core.PipelineMode.DISINTEGRATING
    assert mgr.simulate_hotkey("restore") is True
    assert sm.mode == core.PipelineMode.LIVE
    assert sm.allow_live_frame_read() is True

    # Restore from DISINTEGRATED
    assert bus.emit_trigger(core.TriggerSource.UI, clock.now_ns()).accepted is True
    clock.advance_s(0.6)
    assert sm.step(clock.now_ns()) == core.PipelineMode.DISINTEGRATED
    assert mgr.simulate_hotkey("restore") is True
    assert sm.mode == core.PipelineMode.LIVE
    assert sm.allow_live_frame_read() is True


@pytest.mark.tier1
def test_f12_hotkey_works_when_snap_disabled(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    HotkeyManager = require_module("dustout.triggers", "HotkeyManager")
    TriggerBus = require_module("dustout.triggers", "TriggerBus")
    bind_trigger_bus = require_module("dustout.triggers", "bind_trigger_bus")

    clock = core.FixedClock(1_000_000_000)
    cfg = core.EffectConfig(snap_enabled=False)
    sm = core.ModeStateMachine(clock=clock, has_clean_plate=True)
    bus = TriggerBus(state_machine=sm, clock=clock, config=cfg)
    mgr = HotkeyManager(backend="mock", clock=clock)
    bound = bind_trigger_bus(mgr, bus)
    assert all(bound.values())

    # Snap trigger is suppressed, while hotkey trigger remains operational
    snap_ev = bus.emit_trigger(core.TriggerSource.SNAP, clock.now_ns())
    assert snap_ev.accepted is False
    assert sm.mode == core.PipelineMode.LIVE

    assert mgr.simulate_hotkey("trigger_disintegration") is True
    assert sm.mode == core.PipelineMode.DISINTEGRATING
    report = bus.record_first_emission(clock.now_ns() + 10_000_000, particle_count=200)
    assert report is not None and report.latency_ms <= 250.0


@pytest.mark.tier1
def test_f12_hotkey_works_when_mic_permission_denied(
    e2e_harness: DustoutE2EHarness,
) -> None:
    core = e2e_harness.core()
    HotkeyManager = require_module("dustout.triggers", "HotkeyManager")
    TriggerBus = require_module("dustout.triggers", "TriggerBus")
    PermissionStatusProvider = require_module("dustout.triggers", "PermissionStatusProvider")
    PermissionStatus = require_module("dustout.triggers", "PermissionStatus")
    bind_trigger_bus = require_module("dustout.triggers", "bind_trigger_bus")

    perm_provider = PermissionStatusProvider(probe_fn=lambda: {"microphone": "denied"})
    assert perm_provider.microphone_status().status == PermissionStatus.DENIED

    clock = core.FixedClock(1_000_000_000)
    sm = core.ModeStateMachine(clock=clock, has_clean_plate=True)
    bus = TriggerBus(state_machine=sm, clock=clock)
    mgr = HotkeyManager(backend="mock", clock=clock)
    bind_trigger_bus(mgr, bus)

    assert mgr.simulate_hotkey("trigger_disintegration") is True
    assert sm.mode == core.PipelineMode.DISINTEGRATING


# ===========================================================================
# F13 — Independent UI Button Triggers (5 tests)
# ===========================================================================


@pytest.mark.tier1
def test_f13_api_post_trigger_starts_disintegration(
    e2e_harness: DustoutE2EHarness,
) -> None:
    client = e2e_harness.app_client()
    assert client.post("/api/clean-plate").status_code == 200
    r = client.post("/api/trigger")
    assert r.status_code == 200
    st = client.get("/api/state").json()
    assert st["mode"] in ("disintegrating", "disintegrated")


@pytest.mark.tier1
def test_f13_api_post_restore_restores_live(e2e_harness: DustoutE2EHarness) -> None:
    client = e2e_harness.app_client()
    assert client.post("/api/clean-plate").status_code == 200
    assert client.post("/api/trigger").status_code == 200
    r = client.post("/api/restore")
    assert r.status_code == 200
    st = client.get("/api/state").json()
    assert st["mode"] == "live"


@pytest.mark.tier1
def test_f13_api_post_clean_plate_captures_reference(
    e2e_harness: DustoutE2EHarness,
) -> None:
    client = e2e_harness.app_client()
    r = client.post("/api/clean-plate")
    assert r.status_code == 200
    st = client.get("/api/state").json()
    assert st["has_clean_plate"] is True


@pytest.mark.tier1
def test_f13_api_post_override_switches_invisible_and_shutter(
    e2e_harness: DustoutE2EHarness,
) -> None:
    client = e2e_harness.app_client()
    assert client.post("/api/clean-plate").status_code == 200

    assert client.post("/api/override", json={"mode": "invisible"}).status_code == 200
    assert client.get("/api/state").json()["mode"] == "invisible"

    assert client.post("/api/override", json={"mode": "privacy_shutter"}).status_code == 200
    assert client.get("/api/state").json()["mode"] == "privacy_shutter"

    assert client.post("/api/override", json={"mode": None}).status_code == 200
    assert client.get("/api/state").json()["mode"] == "live"


@pytest.mark.tier1
def test_f13_websocket_preview_streams_state_and_frames(
    e2e_harness: DustoutE2EHarness,
) -> None:
    client = e2e_harness.app_client()
    assert client.post("/api/clean-plate").status_code == 200

    with client.websocket_connect("/ws/preview") as ws:
        initial = ws.receive_json()
        assert isinstance(initial, dict) and len(initial) > 0
        assert client.post("/api/trigger").status_code == 200
        seen_modes = []
        for _ in range(5):
            msg = ws.receive_json()
            if "mode" in msg:
                seen_modes.append(msg["mode"])
            if any(m in ("disintegrating", "disintegrated") for m in seen_modes):
                break
        assert any(m in ("disintegrating", "disintegrated") for m in seen_modes)


# ===========================================================================
# F14 — Microphone Permission & Status Diagnostics (5 tests)
# ===========================================================================


@pytest.mark.tier1
def test_f14_permission_status_reports_granted_denied_unavailable(
    e2e_harness: DustoutE2EHarness,
) -> None:
    del e2e_harness
    PermissionStatus = require_module("dustout.triggers", "PermissionStatus")
    PermissionStatusProvider = require_module("dustout.triggers", "PermissionStatusProvider")

    for expected_str, payload in (
        ("granted", {"microphone": "granted", "mic_device_available": 1}),
        ("denied", {"microphone": "denied", "mic_device_available": 0}),
        ("unavailable", {"microphone": "unavailable", "mic_device_available": 0}),
    ):
        prov = PermissionStatusProvider(probe_fn=lambda p=payload: p)
        perm = prov.microphone_status()
        assert isinstance(perm.status, PermissionStatus)
        assert str(perm.status) == expected_str
        assert perm.resource == "microphone"
        if expected_str != "granted":
            assert len(perm.limitation_message) > 0
            assert len(perm.remediation) > 0


@pytest.mark.tier1
def test_f14_api_state_exposes_mic_camera_virtualcam_status(
    e2e_harness: DustoutE2EHarness,
) -> None:
    client = e2e_harness.app_client()
    data = client.get("/api/state").json()
    joined_keys = " ".join(str(k).lower() for k in data.keys())
    assert "permission" in joined_keys or "mic" in joined_keys
    assert "camera" in joined_keys or "permission" in joined_keys


@pytest.mark.tier1
def test_f14_denied_mic_surfaces_clear_limitation_message(
    e2e_harness: DustoutE2EHarness,
) -> None:
    del e2e_harness
    PermissionStatusProvider = require_module("dustout.triggers", "PermissionStatusProvider")
    prov = PermissionStatusProvider(probe_fn=lambda: {"microphone": "denied"})
    report = prov.check_all()

    msg = report.microphone.limitation_message
    assert len(msg) >= 15
    assert "microphone" in msg.lower()
    assert "hotkey" in msg.lower() or "ui" in msg.lower()
    assert report.microphone.can_fallback is True
    assert msg in report.summary_messages()


@pytest.mark.tier1
def test_f14_denied_mic_does_not_crash_app_startup(
    e2e_harness: DustoutE2EHarness,
) -> None:
    client = e2e_harness.app_client()
    assert client.get("/api/state").status_code == 200
    assert client.post("/api/override", json={"mode": "privacy_shutter"}).status_code == 200
    assert client.post("/api/restore").status_code == 200


@pytest.mark.tier1
def test_f14_permission_status_updates_on_refresh(
    e2e_harness: DustoutE2EHarness,
) -> None:
    del e2e_harness
    PermissionStatusProvider = require_module("dustout.triggers", "PermissionStatusProvider")
    PermissionStatus = require_module("dustout.triggers", "PermissionStatus")

    state = {"mic": "denied", "avail": 0}
    prov = PermissionStatusProvider(
        probe_fn=lambda: {"microphone": state["mic"], "mic_device_available": state["avail"]}
    )

    first = prov.microphone_status()
    assert first.status == PermissionStatus.DENIED
    assert first.available is False

    state["mic"] = "granted"
    state["avail"] = 1
    second = prov.microphone_status()
    assert second.status == PermissionStatus.GRANTED
    assert second.available is True


# ===========================================================================
# F19 — Cross-Platform OS Abstraction & Windows Docs (5 tests)
# ===========================================================================


@pytest.mark.tier1
def test_f19_windows_setup_and_architecture_docs_exist(
    e2e_harness: DustoutE2EHarness,
) -> None:
    win_doc = e2e_harness.repo_root / "docs" / "WINDOWS_SETUP.md"
    arch_doc = e2e_harness.repo_root / "docs" / "ARCHITECTURE.md"
    if not win_doc.is_file() or not arch_doc.is_file():
        pytest.skip("M6 documentation (docs/WINDOWS_SETUP.md, docs/ARCHITECTURE.md) not yet authored")

    win_text = win_doc.read_text(encoding="utf-8")
    arch_text = arch_doc.read_text(encoding="utf-8")
    assert len(win_text) >= 500
    assert len(arch_text) >= 500
    win_lower = win_text.lower()
    assert ("directshow" in win_lower) or ("obs" in win_lower)
    assert "wasapi" in win_lower
    assert "registerhotkey" in win_lower
    assert "opengl" in win_lower


@pytest.mark.tier1
def test_f19_platform_headers_define_portable_c_abi(
    e2e_harness: DustoutE2EHarness,
) -> None:
    engine_h = e2e_harness.repo_root / "native" / "engine" / "include" / "gf_engine.h"
    triggers_h = (
        e2e_harness.repo_root / "native" / "platform" / "triggers" / "include" / "gf_triggers.h"
    )
    platform_h = e2e_harness.repo_root / "native" / "platform" / "include" / "gf_platform.h"

    assert engine_h.is_file()
    headers = [engine_h]
    if triggers_h.is_file():
        headers.append(triggers_h)
    if platform_h.is_file():
        headers.append(platform_h)

    forbidden = re.compile(r"\b(?:MTL\w*|NS[A-Z]\w*|CGImageRef|HWND|HMODULE|DWORD)\b|id\s*<")
    compiler = shutil.which("clang") or shutil.which("cc")
    for hdr in headers:
        stripped = _strip_c_comments(hdr.read_text(encoding="utf-8"))
        assert forbidden.search(stripped) is None, f"OS-private type found in {hdr}"
        if compiler is not None:
            proc = subprocess.run(
                [compiler, "-fsyntax-only", "-std=c11", "-x", "c", str(hdr)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"C syntax check failed for {hdr}: {proc.stderr}"


@pytest.mark.tier1
def test_f19_platform_abstraction_reports_os_capabilities(
    e2e_harness: DustoutE2EHarness,
) -> None:
    del e2e_harness
    probe_obs = require_module("dustout.virtualcam", "probe_obs_mac_status")
    probe_win = require_module("dustout.virtualcam", "probe_win_vcam_status")
    probe_cam = require_module("dustout.pipeline", "probe_camera_permission")
    VirtualCamDeviceStatus = require_module("dustout.virtualcam", "VirtualCamDeviceStatus")
    CameraPermissionStatus = require_module("dustout.pipeline", "CameraPermissionStatus")

    mac_st = probe_obs()
    win_st = probe_win()
    cam_st = probe_cam()

    assert isinstance(mac_st, VirtualCamDeviceStatus) and bool(mac_st.backend)
    assert isinstance(win_st, VirtualCamDeviceStatus) and bool(win_st.backend)
    assert isinstance(cam_st, CameraPermissionStatus) and bool(cam_st.state)


@pytest.mark.tier1
def test_f19_windows_mock_adapters_satisfy_contracts(
    e2e_harness: DustoutE2EHarness,
) -> None:
    del e2e_harness
    WinVirtualCamSink = require_module("dustout.virtualcam", "WinVirtualCamSink")
    probe_win = require_module("dustout.virtualcam", "probe_win_vcam_status")
    WinHotkeyManager = require_module("dustout.triggers", "WinHotkeyManager")

    sent_frames: list[np.ndarray] = []

    class _FakeCam:
        def send(self, frame: np.ndarray) -> None:
            sent_frames.append(frame.copy())

        def close(self) -> None:
            pass

    fake_pvc = types.SimpleNamespace(
        PixelFormat=types.SimpleNamespace(RGB="rgb"),
        Camera=lambda **_kw: _FakeCam(),
    )
    status = probe_win(
        platform="win32",
        registry_probe=lambda _clsid: True,
        pyvirtualcam_module=fake_pvc,
    )
    assert status.ready is True

    sink = WinVirtualCamSink(pyvirtualcam_module=fake_pvc, status_prober=lambda: status)
    assert sink.open(64, 48, 30) is True
    assert sink.send(np.zeros((48, 64, 3), dtype=np.uint8), 1000) is True
    assert sink.stats().frames_sent == 1
    assert sink.stats().reopen_count == 0
    assert len(sent_frames) == 1
    sink.close()

    # Also verify WinHotkeyManager mock injection
    registered: list[tuple[int, int, int]] = []
    fake_user32 = types.SimpleNamespace(
        RegisterHotKey=lambda _h, hk_id, mods, vk: registered.append((hk_id, mods, vk)) or True,
        UnregisterHotKey=lambda _h, _id: True,
    )
    win_hk = WinHotkeyManager(user32=fake_user32)
    assert win_hk.register("disintegrate", "ctrl+shift+d", lambda _ts: None) is True
    assert len(registered) == 1
    assert win_hk.status().backend == "win32_register_hotkey"
    win_hk.unregister_all()


@pytest.mark.tier1
def test_f19_build_scripts_present_and_valid(e2e_harness: DustoutE2EHarness) -> None:
    mac_sh = e2e_harness.repo_root / "scripts" / "build_native.sh"
    win_ps = e2e_harness.repo_root / "scripts" / "build_windows.ps1"

    assert mac_sh.is_file()
    proc = subprocess.run(["bash", "-n", str(mac_sh)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"bash -n failed: {proc.stderr}"

    if not win_ps.is_file():
        pytest.skip("scripts/build_windows.ps1 not yet created (M6)")

    ps_text = win_ps.read_text(encoding="utf-8").lower()
    assert "cmake" in ps_text
    assert "gf_engine" in ps_text
