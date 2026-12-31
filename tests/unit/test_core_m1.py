"""Unit tests for Dustout — Milestone M1 deliverables."""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
import threading

import numpy as np
import pytest

from dustout.core import (
    CONTROL_BOUNDS,
    EXPECTED_ABI_VERSION,
    STYLE_PRESETS,
    AudioChunk,
    CGfEffectConfig,
    CGfMetrics,
    Clock,
    DegradationTier,
    DisintegrationStyle,
    EffectConfig,
    FixedClock,
    Frame,
    MaskResult,
    ModeStateMachine,
    NativeBackend,
    NativeEngineBridge,
    NativeEngineError,
    NativeLibraryNotFoundError,
    NativeStatus,
    ParticleMetrics,
    PipelineMode,
    QualityTier,
    SeededRNG,
    SystemClock,
    TriggerEvent,
    TriggerSource,
    find_native_library,
)


# ---------------------------------------------------------------------------
# 1. Core Types & DTOs
# ---------------------------------------------------------------------------


def test_quality_tier_c_roundtrip_and_validation() -> None:
    for idx, tier in enumerate(
        (QualityTier.HIGH, QualityTier.MEDIUM, QualityTier.LOW, QualityTier.CPU_FALLBACK)
    ):
        assert tier.to_c_tier() == idx
        assert QualityTier.from_c_tier(idx) is tier

    with pytest.raises(ValueError):
        QualityTier.from_c_tier(99)
    with pytest.raises(TypeError):
        QualityTier.from_c_tier(True)  # type: ignore[arg-type]


def test_disintegration_style_c_roundtrip_and_validation() -> None:
    expected = [
        DisintegrationStyle.SLOW_CINEMATIC_DRIFT,
        DisintegrationStyle.WIND_RIGHT,
        DisintegrationStyle.WIND_LEFT,
        DisintegrationStyle.RISING_UPWARD,
        DisintegrationStyle.OUTWARD_EXPLOSION,
    ]
    for idx, style in enumerate(expected):
        assert style.to_c_style() == idx
        assert DisintegrationStyle.from_c_style(idx) is style

    with pytest.raises(ValueError):
        DisintegrationStyle.from_c_style(-1)
    with pytest.raises(TypeError):
        DisintegrationStyle.from_c_style(False)  # type: ignore[arg-type]


def test_frame_mask_audio_dtos_validation() -> None:
    rgb = np.zeros((48, 64, 3), dtype=np.uint8)
    frame = Frame(data=rgb, timestamp_ns=1_000, seq=1)
    assert frame.height == 48
    assert frame.width == 64
    assert frame.shape == (48, 64, 3)

    with pytest.raises(ValueError):
        Frame(data=np.zeros((48, 64, 4), dtype=np.uint8), timestamp_ns=0)
    with pytest.raises(ValueError):
        Frame(data=np.zeros((48, 64, 3), dtype=np.float32), timestamp_ns=0)
    with pytest.raises(ValueError):
        Frame(data=rgb, timestamp_ns=-1)

    mask = MaskResult(
        soft_mask=np.zeros((48, 64), dtype=np.float32),
        binary_mask=np.zeros((48, 64), dtype=np.uint8),
        edge_distance=np.zeros((48, 64), dtype=np.float32),
        centroid_xy=(32.0, 24.0),
        backend="background_ref",
    )
    assert mask.soft_mask.shape == (48, 64)

    with pytest.raises(ValueError):
        MaskResult(
            soft_mask=np.zeros((48, 64), dtype=np.float32),
            binary_mask=np.zeros((32, 32), dtype=np.uint8),
            edge_distance=np.zeros((48, 64), dtype=np.float32),
            centroid_xy=(32.0, 24.0),
            backend="background_ref",
        )

    chunk = AudioChunk(
        samples=np.zeros(1024, dtype=np.float32),
        sample_rate=48_000,
        timestamp_ns=500,
    )
    assert chunk.channels == 1
    with pytest.raises(ValueError):
        AudioChunk(
            samples=np.zeros((1024, 2), dtype=np.float32),
            sample_rate=48_000,
            timestamp_ns=500,
        )

    ev = TriggerEvent(source=TriggerSource.SNAP, timestamp_ns=123)
    assert ev.accepted is True
    metrics = ParticleMetrics()
    assert metrics.outside_mask_spawn_count == 0


# ---------------------------------------------------------------------------
# 2. EffectConfig, Bounds & Style Presets
# ---------------------------------------------------------------------------


def test_effect_config_defaults_and_presets() -> None:
    cfg = EffectConfig()
    assert cfg.style is DisintegrationStyle.SLOW_CINEMATIC_DRIFT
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
    assert cfg.overridden_fields == set()

    for style, preset in STYLE_PRESETS.items():
        s_cfg = EffectConfig(style=style)
        assert s_cfg.style is style
        assert s_cfg.overridden_fields == set()
        for field_name, expected_val in preset.items():
            assert getattr(s_cfg, field_name) == pytest.approx(expected_val)


def test_effect_config_override_preservation_and_reset() -> None:
    cfg = EffectConfig(style=DisintegrationStyle.WIND_RIGHT)
    assert cfg.wind_direction == 0.0
    assert cfg.overridden_fields == set()

    # Switching style updates non-overridden preset fields
    cfg2 = cfg.with_updates(style=DisintegrationStyle.WIND_LEFT)
    assert cfg2.wind_direction == 180.0
    assert cfg2.overridden_fields == set()
    # Original unchanged (pure copy-on-write)
    assert cfg.style is DisintegrationStyle.WIND_RIGHT
    assert cfg.wind_direction == 0.0

    # Explicit override is preserved across subsequent style changes
    cfg3 = cfg2.with_updates(wind_direction=45.0)
    assert "wind_direction" in cfg3.overridden_fields
    cfg4 = cfg3.with_updates(style=DisintegrationStyle.RISING_UPWARD, effect_duration=4.0)
    assert cfg4.wind_direction == 45.0
    assert cfg4.wind_intensity == STYLE_PRESETS[DisintegrationStyle.RISING_UPWARD]["wind_intensity"]
    assert cfg4.effect_duration == 4.0

    # Resetting style overrides restores active style's preset
    cfg5 = cfg4.reset_style_overrides()
    assert cfg5.overridden_fields == set()
    assert cfg5.wind_direction == STYLE_PRESETS[DisintegrationStyle.RISING_UPWARD]["wind_direction"]
    assert cfg5.effect_duration == 4.0

    # In-place update is atomic on error
    with pytest.raises(ValueError):
        cfg5.update(effect_duration=3.0, particle_size=999.0)
    assert cfg5.effect_duration == 4.0


@pytest.mark.parametrize("field_name,bounds", list(CONTROL_BOUNDS.items()))
def test_effect_config_all_float_control_bounds(
    field_name: str, bounds: tuple[float, float]
) -> None:
    min_v, max_v = bounds
    # Inclusive min and max succeed
    cfg_min = EffectConfig(**{field_name: min_v})
    assert getattr(cfg_min, field_name) == pytest.approx(min_v)
    cfg_max = EffectConfig(**{field_name: max_v})
    assert getattr(cfg_max, field_name) == pytest.approx(max_v)

    # Below min / above max / NaN / Inf / bool fail
    with pytest.raises(ValueError):
        EffectConfig(**{field_name: min_v - 0.001})
    with pytest.raises(ValueError):
        EffectConfig(**{field_name: max_v + 0.001})
    for bad_float in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            EffectConfig(**{field_name: bad_float})
    with pytest.raises(TypeError):
        EffectConfig(**{field_name: True})


def test_effect_config_snap_enabled_and_serialization() -> None:
    cfg = EffectConfig(snap_enabled=False)
    assert cfg.snap_enabled is False
    with pytest.raises(TypeError):
        EffectConfig(snap_enabled=1)  # type: ignore[arg-type]

    payload = cfg.with_updates(style="wind_left", wind_direction=210.0).to_dict(
        include_overrides=True
    )
    restored = EffectConfig.from_dict(payload)
    assert restored.style is DisintegrationStyle.WIND_LEFT
    assert restored.wind_direction == 210.0
    assert restored.snap_enabled is False
    assert restored.overridden_fields == {"wind_direction"}

    # Without explicit overridden_fields, preset-matching values do not lock overrides
    plain_dict = EffectConfig(style=DisintegrationStyle.WIND_LEFT).to_dict()
    reloaded = EffectConfig.from_dict(plain_dict)
    assert reloaded.overridden_fields == set()
    assert reloaded.with_updates(style=DisintegrationStyle.RISING_UPWARD).wind_direction == 270.0


# ---------------------------------------------------------------------------
# 3. ModeStateMachine & Zero-Leakage Invariants
# ---------------------------------------------------------------------------


def test_state_machine_disintegration_lifecycle_and_zero_leakage() -> None:
    clock = FixedClock(initial_ns=1_000_000_000)
    sm = ModeStateMachine(clock=clock, effect_duration=2.0, has_clean_plate=True)

    assert sm.mode is PipelineMode.LIVE
    assert sm.allow_live_frame_read() is True
    assert sm.t_trigger_ns is None

    # Trigger LIVE -> DISINTEGRATING
    accepted = sm.trigger_disintegration(clock.now_ns(), TriggerSource.SNAP)
    assert accepted is True
    assert sm.mode is PipelineMode.DISINTEGRATING
    assert sm.t_trigger_ns == 1_000_000_000
    assert sm.last_trigger_source is TriggerSource.SNAP
    assert sm.allow_live_frame_read() is True

    # Duplicate trigger during DISINTEGRATING must not reset t_trigger_ns
    clock.advance_s(0.5)
    assert sm.trigger_disintegration(clock.now_ns(), TriggerSource.UI) is False
    assert sm.t_trigger_ns == 1_000_000_000
    assert sm.step(clock.now_ns()) is PipelineMode.DISINTEGRATING
    assert sm.allow_live_frame_read() is True

    # Exact completion timestamp: allow_live_frame_read MUST already be False even pre-step
    clock.advance_s(1.5)  # total elapsed = 2.0s == effect_duration
    assert sm.allow_live_frame_read() is False
    assert sm.step(clock.now_ns()) is PipelineMode.DISINTEGRATED
    assert sm.allow_live_frame_read() is False
    # Particles must NOT be cleared on transition to DISINTEGRATED
    assert sm.clear_particles is False

    # Re-trigger while DISINTEGRATED must be rejected and never leak live frames
    assert sm.trigger_disintegration(clock.now_ns(), TriggerSource.HOTKEY) is False
    assert sm.mode is PipelineMode.DISINTEGRATED
    assert sm.allow_live_frame_read() is False


def test_state_machine_missing_clean_plate_and_error_fallbacks() -> None:
    clock = FixedClock(initial_ns=0)
    sm = ModeStateMachine(clock=clock, effect_duration=2.5, has_clean_plate=False)

    # Trigger without clean plate -> immediate PRIVACY_SHUTTER fallback
    accepted = sm.trigger_disintegration(clock.now_ns(), TriggerSource.UI)
    assert accepted is False
    assert sm.mode is PipelineMode.PRIVACY_SHUTTER
    assert sm.allow_live_frame_read() is False
    assert sm.last_error_reason == "missing_clean_plate"
    assert sm.consume_clear_particles() is True
    assert sm.consume_clear_particles() is False

    # Recover to LIVE and test on_effect_error with and without clean plate
    sm.interrupt_restore(clock.now_ns())
    assert sm.mode is PipelineMode.LIVE
    assert sm.consume_clear_particles() is True

    assert sm.on_effect_error("gpu_timeout") is PipelineMode.PRIVACY_SHUTTER
    assert sm.last_error_reason == "gpu_timeout"
    assert sm.allow_live_frame_read() is False

    sm.interrupt_restore(clock.now_ns())
    sm.set_clean_plate_available(True)
    assert sm.on_effect_error("shader_compile_failed") is PipelineMode.INVISIBLE
    assert sm.allow_live_frame_read() is False

    # Losing clean plate while in INVISIBLE degrades immediately to PRIVACY_SHUTTER
    sm.set_clean_plate_available(False)
    assert sm.mode is PipelineMode.PRIVACY_SHUTTER
    assert sm.last_error_reason == "clean_plate_lost"
    assert sm.allow_live_frame_read() is False


def test_state_machine_interrupt_and_overrides_from_all_states() -> None:
    clock = FixedClock(initial_ns=10_000_000)
    sm = ModeStateMachine(clock=clock, effect_duration=1.0, has_clean_plate=True)

    # Interrupt from DISINTEGRATING
    assert sm.trigger_disintegration(clock.now_ns(), TriggerSource.HOTKEY) is True
    clock.advance_s(0.25)
    sm.interrupt_restore(clock.now_ns())
    assert sm.mode is PipelineMode.LIVE
    assert sm.t_trigger_ns is None
    assert sm.allow_live_frame_read() is True
    assert sm.consume_clear_particles() is True

    # Interrupt from DISINTEGRATED
    assert sm.trigger_disintegration(clock.now_ns(), TriggerSource.UI) is True
    clock.advance_s(1.5)
    assert sm.step(clock.now_ns()) is PipelineMode.DISINTEGRATED
    sm.interrupt_restore(clock.now_ns())
    assert sm.mode is PipelineMode.LIVE
    assert sm.consume_clear_particles() is True

    # Overrides INVISIBLE and PRIVACY_SHUTTER
    assert sm.set_override(PipelineMode.INVISIBLE, clock.now_ns()) is PipelineMode.INVISIBLE
    assert sm.allow_live_frame_read() is False
    assert sm.trigger_disintegration(clock.now_ns(), TriggerSource.SNAP) is False
    assert sm.mode is PipelineMode.INVISIBLE

    # Clearing override returns to LIVE
    assert sm.set_override(None, clock.now_ns()) is PipelineMode.LIVE
    assert sm.allow_live_frame_read() is True
    assert sm.consume_clear_particles() is True

    # set_override(None) while DISINTEGRATING is a safe no-op
    assert sm.trigger_disintegration(clock.now_ns(), TriggerSource.UI) is True
    assert sm.set_override(None, clock.now_ns()) is PipelineMode.DISINTEGRATING

    # Invalid override mode raises ValueError
    with pytest.raises(ValueError):
        sm.set_override(PipelineMode.DISINTEGRATED)  # type: ignore[arg-type]


def test_state_machine_thread_safety_smoke() -> None:
    clock = FixedClock(initial_ns=0)
    sm = ModeStateMachine(clock=clock, effect_duration=1.0, has_clean_plate=True)
    assert sm.trigger_disintegration(0, TriggerSource.API) is True

    errors: list[Exception] = []

    def worker() -> None:
        try:
            for i in range(200):
                sm.step(i * 10_000_000)
                _ = sm.allow_live_frame_read()
                _ = sm.mode
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert sm.mode is PipelineMode.DISINTEGRATED
    assert sm.allow_live_frame_read() is False


# ---------------------------------------------------------------------------
# 4. Determinism: Clock & SeededRNG
# ---------------------------------------------------------------------------


def test_clocks_and_seeded_rng_determinism() -> None:
    sys_clk = SystemClock()
    assert isinstance(sys_clk, Clock)
    t1 = sys_clk.now_ns()
    t2 = sys_clk.now_ns()
    assert t2 >= t1

    fixed = FixedClock(initial_ns=500)
    assert isinstance(fixed, Clock)
    assert fixed.now_ns() == 500
    assert fixed.advance_ns(250) == 750
    assert fixed.advance_s(1.25) == 1_250_000_750
    assert fixed.now_s() == pytest.approx(1.25000075)
    with pytest.raises(ValueError):
        fixed.advance_ns(-1)
    with pytest.raises(ValueError):
        fixed.advance_s(math.nan)

    rng_a = SeededRNG(seed=1337)
    rng_b = SeededRNG(seed=1337)
    rng_c = SeededRNG(seed=9999)

    arr_a = rng_a.uniform(-1.0, 1.0, size=(128,))
    arr_b = rng_b.uniform(-1.0, 1.0, size=(128,))
    arr_c = rng_c.uniform(-1.0, 1.0, size=(128,))
    assert np.array_equal(arr_a, arr_b)
    assert not np.array_equal(arr_a, arr_c)

    norm_a = rng_a.normal(0.0, 2.0, size=(64,))
    norm_b = rng_b.normal(0.0, 2.0, size=(64,))
    assert np.array_equal(norm_a, norm_b)

    # Reset reproduces identical stream from start
    rng_a.reset()
    assert np.array_equal(rng_a.uniform(-1.0, 1.0, size=(128,)), arr_a)

    # Child streams are deterministic and distinct across stream IDs
    c1_a = rng_a.spawn_child(1)
    c1_b = rng_b.spawn_child(1)
    c2 = rng_a.spawn_child(2)
    s1_a = c1_a.integers(0, 100_000, size=32)
    s1_b = c1_b.integers(0, 100_000, size=32)
    s2 = c2.integers(0, 100_000, size=32)
    assert np.array_equal(s1_a, s1_b)
    assert not np.array_equal(s1_a, s2)


# ---------------------------------------------------------------------------
# 5. Native C ABI & ctypes Bridge
# ---------------------------------------------------------------------------


def test_find_native_library_and_abi_handshake() -> None:
    lib_path = find_native_library()
    assert lib_path.is_file()
    assert lib_path.name == "libgf_engine.dylib"

    with pytest.raises(NativeLibraryNotFoundError):
        find_native_library(Path("/nonexistent/path/to/libgf_engine.dylib"))

    assert ctypes.sizeof(CGfEffectConfig) == 36
    assert ctypes.sizeof(CGfMetrics) == 32

    bridge = NativeEngineBridge(lib_path)
    info = bridge.version_info()
    assert info["abi_version"] == EXPECTED_ABI_VERSION
    assert info["abi_major"] == 1
    assert info["struct_size_config"] == 36
    assert info["struct_size_metrics"] == 32
    assert info["engine_name"] == "gf_engine"
    assert info["build_platform"] == "macos"


def test_native_engine_lifecycle_config_tiers_and_zero_leakage() -> None:
    bridge = NativeEngineBridge()

    with pytest.raises(ValueError):
        bridge.open_engine(0, 480)
    with pytest.raises(NativeEngineError):
        bridge.open_engine(99_999, 480)

    w, h = 64, 48
    live = np.full((h, w, 3), 210, dtype=np.uint8)
    clean = np.full((h, w, 3), 35, dtype=np.uint8)
    out = np.zeros((h, w, 3), dtype=np.uint8)
    soft_mask = np.ones((h, w), dtype=np.float32)
    edge_dist = np.ones((h, w), dtype=np.float32)

    with bridge.open_engine(w, h, preferred_backend=NativeBackend.AUTO, seed=42) as eng:
        assert not eng.is_closed

        # Config succeeds across all 5 styles
        for style in DisintegrationStyle:
            eng.set_config(EffectConfig(style=style))

        # Tier forcing across all 4 tiers (untriggered: pure live pass-through)
        for tier in QualityTier:
            eng.force_tier(tier)
            metrics = eng.step_and_render(
                live_rgb=live,
                clean_rgb=clean,
                soft_mask=soft_mask,
                edge_dist=edge_dist,
                dt=1.0 / 30.0,
                elapsed=0.5,
                allow_live_read=True,
                out_rgb=out,
            )
            assert metrics.degradation_tier is tier
            assert metrics.outside_mask_spawn_count == 0
            assert metrics.active_backend == "cpu"
            assert metrics.render_ms >= 0.0
            assert np.array_equal(out, live)

        # Once triggered (M4 particle engine) the silhouette starts dissolving into dust
        eng.force_tier(QualityTier.HIGH)
        eng.trigger(1.25)
        metrics = eng.step_and_render(
            live_rgb=live,
            clean_rgb=clean,
            soft_mask=soft_mask,
            edge_dist=edge_dist,
            dt=1.0 / 30.0,
            elapsed=0.5,
            allow_live_read=True,
            out_rgb=out,
        )
        assert metrics.emitted_this_frame > 0
        assert metrics.first_emission_timestamp_ns == 1_750_000_000
        assert not np.array_equal(out, live)

        # Strict zero-leakage: allow_live_read=False ignores live_rgb completely
        # (dust emitted at t=0.5 has fully faded by t=2.6)
        out.fill(0)
        metrics_locked = eng.step_and_render(
            live_rgb=live,
            clean_rgb=clean,
            dt=1.0 / 30.0,
            elapsed=2.6,
            allow_live_read=False,
            out_rgb=out,
        )
        assert metrics_locked.outside_mask_spawn_count == 0
        assert np.array_equal(out, clean)

        # Even with live_rgb=None (NULL pointer in C), allow_live_read=False succeeds!
        out.fill(0)
        eng.step_and_render(
            live_rgb=None,
            clean_rgb=clean,
            dt=1.0 / 30.0,
            elapsed=3.0,
            allow_live_read=False,
            out_rgb=out,
        )
        assert np.array_equal(out, clean)

        # With allow_live_read=True and live_rgb=None, C returns GF_ERR_NULL_POINTER
        with pytest.raises(NativeEngineError) as exc_info:
            eng.step_and_render(
                live_rgb=None,
                clean_rgb=clean,
                dt=1.0 / 30.0,
                elapsed=0.1,
                allow_live_read=True,
                out_rgb=out,
            )
        assert exc_info.value.status == NativeStatus.ERR_NULL_POINTER

        eng.reset()

    assert eng.is_closed
    # Idempotent close & closed-handle guard
    eng.close()
    with pytest.raises(NativeEngineError):
        eng.reset()


def test_native_c_abi_direct_error_and_null_guards() -> None:
    bridge = NativeEngineBridge()
    lib = bridge.raw_lib

    assert lib.gf_engine_abi_version() == EXPECTED_ABI_VERSION
    assert lib.gf_engine_version_info(None) == NativeStatus.ERR_NULL_POINTER
    assert lib.gf_engine_status_string(NativeStatus.OK) == b"GF_OK"
    assert lib.gf_engine_status_string(NativeStatus.ERR_INVALID_CONFIG) == b"GF_ERR_INVALID_CONFIG"
    assert lib.gf_engine_status_string(-999) == b"GF_ERR_UNKNOWN"

    # NULL engine checks
    assert lib.gf_engine_trigger(None, 0.0) == NativeStatus.ERR_NULL_POINTER
    assert lib.gf_engine_reset(None) == NativeStatus.ERR_NULL_POINTER
    assert lib.gf_engine_force_tier(None, 0) == NativeStatus.ERR_NULL_POINTER
    assert lib.gf_engine_set_config(None, None) == NativeStatus.ERR_NULL_POINTER

    ptr = lib.gf_engine_create(32, 32, int(NativeBackend.CPU), 7)
    assert ptr
    try:
        assert lib.gf_engine_set_config(ptr, None) == NativeStatus.ERR_NULL_POINTER
        assert lib.gf_engine_trigger(ptr, -0.5) == NativeStatus.ERR_INVALID_ARGUMENT
        assert lib.gf_engine_trigger(ptr, math.nan) == NativeStatus.ERR_INVALID_ARGUMENT
        assert lib.gf_engine_force_tier(ptr, 42) == NativeStatus.ERR_INVALID_ARGUMENT

        # Invalid config: out-of-range duration and NaN turbulence
        bad_cfg = CGfEffectConfig(
            style=0,
            effect_duration=20.0,
            particle_density=0.5,
            particle_size=3.0,
            wind_direction=0.0,
            wind_intensity=0.5,
            turbulence=0.5,
            disintegration_spread=0.5,
            fade_duration=1.0,
        )
        assert lib.gf_engine_set_config(ptr, ctypes.byref(bad_cfg)) == NativeStatus.ERR_INVALID_CONFIG

        bad_nan = CGfEffectConfig(
            style=0,
            effect_duration=2.0,
            particle_density=0.5,
            particle_size=3.0,
            wind_direction=0.0,
            wind_intensity=0.5,
            turbulence=math.nan,
            disintegration_spread=0.5,
            fade_duration=1.0,
        )
        assert lib.gf_engine_set_config(ptr, ctypes.byref(bad_nan)) == NativeStatus.ERR_INVALID_CONFIG

        # Null output/clean pointers in step_and_render
        metrics = CGfMetrics()
        assert (
            lib.gf_engine_step_and_render(
                ptr, None, None, None, None, 0.016, 0.0, 0, None, ctypes.byref(metrics)
            )
            == NativeStatus.ERR_NULL_POINTER
        )
    finally:
        lib.gf_engine_destroy(ptr)
