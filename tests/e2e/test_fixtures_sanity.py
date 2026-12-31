"""Unconditional deterministic sanity tests for E2E-M1 fixtures, exporter, and harness."""

from __future__ import annotations

import ctypes
import shutil
import struct
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

from .fixtures.audio_gen import (
    generate_fan_noise_samples,
    generate_fan_noise_wav,
    generate_keyboard_typing_samples,
    generate_keyboard_typing_wav,
    generate_mixed_meeting_samples,
    generate_mixed_meeting_wav,
    generate_snap_samples,
    generate_snap_wav,
    generate_speech_samples,
    generate_speech_wav,
)
from .fixtures.video_gen import (
    generate_clean_room_plate,
    generate_person_sequence,
    write_video_file,
)
from .harness import GFEffectConfig, GFMetrics, GFVersionInfo, DustoutE2EHarness, require_module
from .rubric_exporter import (
    RUBRIC_STAGE_LABELS,
    compute_clean_plate_metrics,
    export_frame_strip,
    select_rubric_keyframes,
)


def _read_wav_i16(path: Path) -> tuple[int, int, int, np.ndarray]:
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767.0
    return channels, sampwidth, sr, pcm


def _band_energy(samples: np.ndarray, sr: int, lo_hz: float, hi_hz: float) -> float:
    freqs = np.fft.rfftfreq(len(samples), d=1.0 / float(sr))
    mag2 = np.abs(np.fft.rfft(samples.astype(np.float64))) ** 2
    mask = (freqs >= lo_hz) & (freqs <= hi_hz)
    return float(mag2[mask].sum())


def _dilate_binary_mask(mask: np.ndarray, radius: int = 3) -> np.ndarray:
    """Pure-NumPy binary dilation by square radius (zero external deps)."""
    h, w = mask.shape
    padded = np.pad(mask.astype(bool), radius, mode="constant", constant_values=False)
    acc = np.zeros((h, w), dtype=bool)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            acc |= padded[dy : dy + h, dx : dx + w]
    return acc


def _parse_png_dimensions(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    chunk_len, chunk_type = struct.unpack(">I4s", data[8:16])
    assert chunk_type == b"IHDR" and chunk_len == 13
    width, height = struct.unpack(">II", data[16:24])
    return width, height


@pytest.mark.sanity
def test_video_determinism_and_resolutions() -> None:
    plate_a = generate_clean_room_plate(640, 480, seed=42)
    plate_b = generate_clean_room_plate(640, 480, seed=42)
    plate_c = generate_clean_room_plate(640, 480, seed=99)

    assert plate_a.shape == (480, 640, 3) and plate_a.dtype == np.uint8
    assert np.array_equal(plate_a, plate_b)
    assert not np.array_equal(plate_a, plate_c)
    assert float(plate_a.std()) > 10.0

    for w, h in ((320, 240), (640, 480), (1280, 720)):
        clean, frames, masks = generate_person_sequence(
            width=w, height=h, num_frames=6, fps=30, seed=42
        )
        assert clean.shape == (h, w, 3) and clean.dtype == np.uint8
        assert len(frames) == 6 and len(masks) == 6
        assert frames[0].shape == (h, w, 3) and frames[0].dtype == np.uint8
        assert masks[0].shape == (h, w) and masks[0].dtype == np.uint8
        assert set(np.unique(masks[0]).tolist()).issubset({0, 1})

    with pytest.raises(ValueError):
        generate_clean_room_plate(32, 32)


@pytest.mark.sanity
def test_person_sequence_mask_alignment_contrast_and_motion() -> None:
    clean, frames, masks = generate_person_sequence(
        width=640,
        height=480,
        num_frames=60,
        fps=30,
        seed=42,
        motion_mode="sway",
        include_empty_lead_frames=10,
    )

    # Empty lead frames match clean plate with all-zero masks
    for idx in range(10):
        assert int(masks[idx].sum()) == 0
        assert np.array_equal(frames[idx], clean)

    # Person frames have realistic foreground fraction, strong interior contrast, 0 exterior delta
    m = masks[15]
    area_frac = float(m.mean())
    assert 0.10 <= area_frac <= 0.65

    interior = m.astype(bool)
    diff = np.abs(frames[15].astype(np.int16) - clean.astype(np.int16))
    interior_mae = float(diff[interior].mean())
    assert interior_mae > 15.0

    dilated = _dilate_binary_mask(m, radius=3)
    exterior = ~dilated
    assert int(diff[exterior].max()) == 0

    # Person moves across sequence
    assert not np.array_equal(frames[15], frames[45])
    assert not np.array_equal(masks[15], masks[45])

    # Wave & lean modes also generate valid moving sequences
    _, w_frames, _ = generate_person_sequence(
        width=320, height=240, num_frames=15, fps=30, motion_mode="wave"
    )
    _, l_frames, _ = generate_person_sequence(
        width=320, height=240, num_frames=15, fps=30, motion_mode="lean"
    )
    assert not np.array_equal(w_frames[0], w_frames[10])
    assert not np.array_equal(l_frames[0], l_frames[10])


@pytest.mark.sanity
def test_write_video_file_mp4_and_avi(tmp_path: Path) -> None:
    _, frames, _ = generate_person_sequence(
        width=320, height=240, num_frames=12, fps=30, seed=42
    )
    ffmpeg_bin = shutil.which("ffmpeg") or (
        "/opt/homebrew/bin/ffmpeg" if Path("/opt/homebrew/bin/ffmpeg").exists() else None
    )

    mp4_path = write_video_file(frames, tmp_path / "person.mp4", fps=30)
    avi_path = write_video_file(frames, tmp_path / "person.avi", fps=30)

    assert mp4_path.exists() and mp4_path.stat().st_size > 1000
    assert avi_path.exists() and avi_path.stat().st_size > 1000

    if ffmpeg_bin is not None:
        for vid_path in (mp4_path, avi_path):
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-v",
                    "error",
                    "-i",
                    str(vid_path),
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-",
                ],
                capture_output=True,
                check=True,
            )
            frame_bytes = 320 * 240 * 3
            assert len(proc.stdout) == 12 * frame_bytes


@pytest.mark.sanity
def test_snap_audio_spectral_and_decay_invariants(tmp_path: Path) -> None:
    wav_path = generate_snap_wav(
        tmp_path / "snap.wav",
        sample_rate=48000,
        duration_s=2.0,
        snap_times_s=(0.5,),
        amplitude=0.85,
        seed=42,
    )
    ch, sw, sr, pcm = _read_wav_i16(wav_path)
    assert (ch, sw, sr) == (1, 2, 48000)
    assert len(pcm) == 96000

    peak_idx = int(np.argmax(np.abs(pcm)))
    assert abs((peak_idx / float(sr)) - 0.5) < 0.02

    peak = float(np.max(np.abs(pcm)))
    rms = float(np.sqrt(np.mean(pcm**2)))
    crest_factor = peak / max(rms, 1e-9)
    assert crest_factor >= 5.0

    # Rapid < 100 ms decay
    post_start = int(0.60 * sr)
    post_end = int(0.75 * sr)
    post_rms = float(np.sqrt(np.mean(pcm[post_start:post_end] ** 2)))
    assert post_rms < 0.08 * peak

    # Dominant 1.5-8 kHz energy over < 500 Hz
    e_hi = _band_energy(pcm, sr, 1500.0, 8000.0)
    e_lo = _band_energy(pcm, sr, 20.0, 500.0)
    assert e_hi > 4.0 * e_lo

    # Determinism check
    s1 = generate_snap_samples(seed=42)
    s2 = generate_snap_samples(seed=42)
    assert np.array_equal(s1, s2)


@pytest.mark.sanity
def test_keyboard_fan_speech_and_mixed_audio_invariants(tmp_path: Path) -> None:
    sr = 48000
    kb_wav = generate_keyboard_typing_wav(
        tmp_path / "typing.wav", sample_rate=sr, duration_s=3.0, key_rate_hz=6.0, seed=42
    )
    fan_wav = generate_fan_noise_wav(
        tmp_path / "fan.wav", sample_rate=sr, duration_s=3.0, seed=42
    )
    sp_wav = generate_speech_wav(
        tmp_path / "speech.wav", sample_rate=sr, duration_s=3.0, seed=42
    )
    mix_wav = generate_mixed_meeting_wav(
        tmp_path / "mixed.wav",
        sample_rate=sr,
        duration_s=5.0,
        snap_times_s=(1.5, 3.8),
        seed=42,
    )

    _, _, _, kb = _read_wav_i16(kb_wav)
    _, _, _, fan = _read_wav_i16(fan_wav)
    _, _, _, sp = _read_wav_i16(sp_wav)
    _, _, _, mix = _read_wav_i16(mix_wav)

    # Keyboard has higher crest factor than stationary fan noise and distinct bursts
    kb_crest = float(np.max(np.abs(kb))) / max(float(np.sqrt(np.mean(kb**2))), 1e-9)
    fan_crest = float(np.max(np.abs(fan))) / max(float(np.sqrt(np.mean(fan**2))), 1e-9)
    assert kb_crest > fan_crest

    # Fan noise is stationary across 0.5 s slices and 1/f weighted
    slice_rms = [
        float(np.sqrt(np.mean(fan[i * (sr // 2) : (i + 1) * (sr // 2)] ** 2)))
        for i in range(6)
    ]
    assert max(slice_rms) / min(slice_rms) < 2.0
    assert _band_energy(fan, sr, 40.0, 500.0) > _band_energy(fan, sr, 2000.0, 8000.0)

    # Speech has dominant energy in 100 Hz - 3 kHz and syllabic AM modulation
    e_speech = _band_energy(sp, sr, 100.0, 3000.0)
    e_above = _band_energy(sp, sr, 4000.0, 12000.0)
    assert e_speech > 5.0 * e_above
    win = int(0.05 * sr)
    env = np.array(
        [float(np.sqrt(np.mean(sp[k : k + win] ** 2))) for k in range(0, len(sp) - win, win)]
    )
    assert float(env.max()) > 2.5 * float(env.min() + 1e-6)

    # Mixed WAV contains snap peaks near 1.5s and 3.8s without hard-clipping
    assert float(np.max(np.abs(mix))) <= 1.0
    for t_snap in (1.5, 3.8):
        lo = int((t_snap - 0.03) * sr)
        hi = int((t_snap + 0.05) * sr)
        local_peak = float(np.max(np.abs(mix[lo:hi])))
        assert local_peak > 0.60


@pytest.mark.sanity
def test_clean_plate_metrics_and_rubric_exporter(tmp_path: Path) -> None:
    plate = generate_clean_room_plate(320, 240, seed=7)
    mae0, max0 = compute_clean_plate_metrics(plate, plate.copy())
    assert mae0 == 0.0 and max0 == 0

    # Verify exact int16 subtraction (no uint8 underflow wraparound) on safe [20, 235] region
    safe = np.full((64, 64, 3), 100, dtype=np.uint8)
    safe_up = np.full((64, 64, 3), 110, dtype=np.uint8)
    safe_dn = np.full((64, 64, 3), 90, dtype=np.uint8)
    assert compute_clean_plate_metrics(safe_up, safe) == (10.0, 10)
    assert compute_clean_plate_metrics(safe_dn, safe) == (10.0, 10)

    with pytest.raises(ValueError):
        compute_clean_plate_metrics(plate, np.zeros((10, 10, 3), dtype=np.uint8))

    # 1-panel & 6-panel PNG strip export
    one_png = export_frame_strip([plate], ["single_panel"], tmp_path / "one.png")
    w1, h1 = _parse_png_dimensions(one_png)
    assert w1 > 320 and h1 > 240

    _, frames, _ = generate_person_sequence(320, 240, num_frames=30, fps=30, seed=7)
    selected, labels = select_rubric_keyframes(frames, trigger_idx=5, completion_idx=25)
    assert len(selected) == 6 and tuple(labels) == RUBRIC_STAGE_LABELS
    six_png = export_frame_strip(selected, labels, tmp_path / "six.png")
    w6, h6 = _parse_png_dimensions(six_png)
    assert w6 > 900 and h6 > 480

    try:
        from PIL import Image  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        pass
    else:
        with Image.open(six_png) as im:
            assert im.mode == "RGB"
            assert im.size == (w6, h6)


@pytest.mark.sanity
def test_require_module_gating_behavior() -> None:
    np_mod = require_module("numpy")
    assert np_mod is np

    with pytest.raises(pytest.skip.Exception):
        require_module("dustout.__nonexistent_test_module__")

    with pytest.raises(ModuleNotFoundError):
        require_module("tests.e2e.__nonexistent_internal_test_mod__")


@pytest.mark.sanity
def test_require_module_dotted_optional_and_syntax_error_propagation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Dotted optional module skips cleanly when missing, or imports when installed
    monkeypatch.setitem(sys.modules, "PIL", None)
    monkeypatch.delitem(sys.modules, "PIL.Image", raising=False)
    with pytest.raises(pytest.skip.Exception):
        require_module("PIL.Image")

    # SyntaxError in a module must propagate loudly (never masked as pytest.skip)
    bad_mod_name = "_e2e_sanity_syntax_err_mod"
    (tmp_path / f"{bad_mod_name}.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, bad_mod_name, raising=False)
    with pytest.raises(SyntaxError):
        require_module(bad_mod_name)


@pytest.mark.sanity
def test_c_abi_structs_and_native_cpu_smoke(e2e_harness: DustoutE2EHarness) -> None:
    assert ctypes.sizeof(GFMetrics) == 32
    assert ctypes.sizeof(GFEffectConfig) == 36
    cfg_field_names = [name for name, _ in GFEffectConfig._fields_]
    assert "wind_direction" in cfg_field_names
    assert "wind_direction_deg" not in cfg_field_names

    lib = e2e_harness.load_native_engine()
    assert list(lib.gf_engine_step_and_render.argtypes[5:8]) == [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_uint8,
    ]

    if hasattr(lib, "gf_engine_abi_version"):
        abi_ver = lib.gf_engine_abi_version()
        assert (abi_ver >> 16) == 1
    if hasattr(lib, "gf_engine_version_info"):
        vinfo = GFVersionInfo()
        assert lib.gf_engine_version_info(ctypes.byref(vinfo)) == 0
        assert vinfo.struct_size_config == ctypes.sizeof(GFEffectConfig)
        assert vinfo.struct_size_metrics == ctypes.sizeof(GFMetrics)
    if hasattr(lib, "gf_engine_status_string"):
        status_msg = lib.gf_engine_status_string(0)
        assert isinstance(status_msg, bytes) and len(status_msg) > 0

    w, h = 64, 64
    engine = lib.gf_engine_create(w, h, 3, 42)  # GF_BACKEND_CPU == 3
    assert engine
    try:
        cfg = GFEffectConfig(
            style=0,
            effect_duration=2.5,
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

        live = np.full((h, w, 3), 120, dtype=np.uint8)
        clean = np.full((h, w, 3), 40, dtype=np.uint8)
        soft_mask = np.ones((h, w), dtype=np.float32)
        edge_dist = np.full((h, w), 0.5, dtype=np.float32)
        out_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        metrics = GFMetrics()

        rc = lib.gf_engine_step_and_render(
            engine,
            live.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            clean.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            soft_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            edge_dist.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            1.0 / 30.0,
            0.1,
            1,
            out_rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(metrics),
        )
        assert rc == 0
        assert metrics.active_backend == 3
        assert metrics.outside_mask_spawn_count == 0
        assert 0.0 <= metrics.render_ms < 5000.0
    finally:
        lib.gf_engine_destroy(engine)


@pytest.mark.sanity
def test_harness_core_clock_and_state_machine_smoke(e2e_harness: DustoutE2EHarness) -> None:
    core = e2e_harness.core()
    clock = core.FixedClock(initial_ns=1_000_000_000)
    assert clock.now_ns() == 1_000_000_000
    clock.advance_ns(250_000_000)
    assert clock.now_ns() == 1_250_000_000

    sm = core.ModeStateMachine(
        clock=clock,
        effect_duration=1.0,
        has_clean_plate=True,
    )
    assert sm.mode == core.PipelineMode.LIVE
    assert sm.allow_live_frame_read() is True

    assert sm.trigger_disintegration(clock.now_ns(), core.TriggerSource.UI) is True
    assert sm.mode == core.PipelineMode.DISINTEGRATING
    assert sm.allow_live_frame_read() is True

    clock.advance_ns(500_000_000)
    assert sm.step(clock.now_ns()) == core.PipelineMode.DISINTEGRATING
    assert sm.allow_live_frame_read() is True

    clock.advance_ns(600_000_000)
    assert sm.step(clock.now_ns()) == core.PipelineMode.DISINTEGRATED
    assert sm.allow_live_frame_read() is False

    sm.interrupt_restore(clock.now_ns())
    assert sm.mode == core.PipelineMode.LIVE
    assert sm.allow_live_frame_read() is True
