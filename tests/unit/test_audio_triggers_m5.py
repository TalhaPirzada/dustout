"""Unit tests for Dustout — Milestone M5 (Audio Snap, Hotkeys, Permissions & TriggerBus)."""

from __future__ import annotations

import ast
import builtins
import ctypes
import io
import math
import os
from pathlib import Path
import socket
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from dustout.audio import (
    AudioInputStream,
    FixtureAudioInputStream,
    MacCoreAudioStream,
    SnapDetector,
    SnapEvent,
    WinWasapiAudioStream,
    create_audio_stream,
)
from dustout.core import (
    EffectConfig,
    FixedClock,
    ModeStateMachine,
    PipelineMode,
    TriggerSource,
)
from dustout.triggers import (
    ACTION_DISINTEGRATE,
    ACTION_INVISIBLE,
    ACTION_PRIVACY_SHUTTER,
    ACTION_RESTORE,
    HotkeyManager,
    HotkeyStatus,
    LatencyReport,
    MacHotkeyManager,
    MockHotkeyManager,
    PermissionStatus,
    PermissionStatusProvider,
    TriggerBus,
    WinHotkeyManager,
    bind_trigger_bus,
)
from dustout.triggers._native import (
    NativeAuthStatus,
    NativeTriggersBridge,
    NativeTriggerStatus,
)
from tests.e2e.fixtures.audio_gen import (
    generate_fan_noise_samples,
    generate_keyboard_typing_samples,
    generate_mixed_meeting_samples,
    generate_snap_samples,
    generate_snap_wav,
    generate_speech_samples,
)


def _synth_flat_click(
    sample_rate: int = 48000,
    duration_s: float = 0.6,
    times_s: tuple[float, ...] = (0.2,),
    amplitude: float = 0.70,
    decay_s: float = 0.0015,
    low_hz: float = 1200.0,
    high_hz: float = 11000.0,
    seed: int = 123,
) -> np.ndarray:
    """Synthetic flat broadband click/clap distractor for adversarial rejection testing."""
    rng = np.random.default_rng(seed)
    n_total = int(round(duration_s * sample_rate))
    out = np.zeros(n_total, dtype=np.float64)
    win_len = int(round(0.08 * sample_rate))
    tau = np.arange(win_len, dtype=np.float64) / float(sample_rate)

    for t0 in times_s:
        start = int(round(t0 * sample_rate))
        if start < 0 or start >= n_total:
            continue
        end = min(n_total, start + win_len)
        m = end - start
        raw = rng.standard_normal(m)
        freqs = np.fft.rfftfreq(m, d=1.0 / float(sample_rate))
        spec = np.fft.rfft(raw)
        spec[(freqs < low_hz) | (freqs > high_hz)] = 0.0
        bp = np.fft.irfft(spec, n=m)
        sig = bp * np.exp(-tau[:m] / decay_s)
        pk = float(np.max(np.abs(sig)))
        if pk > 1e-8:
            sig *= amplitude / pk
        out[start:end] += sig

    return np.clip(out, -1.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Snap Latency & Multi-Rate Detection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sample_rate", [16000, 44100, 48000])
def test_snap_detection_latency_across_sample_rates(sample_rate: int) -> None:
    clock = FixedClock(initial_ns=1_000_000_000)
    sm = ModeStateMachine(clock=clock, has_clean_plate=True)
    cfg = EffectConfig(snap_sensitivity=0.5, snap_enabled=True)
    bus = TriggerBus(state_machine=sm, clock=clock, config=cfg, latency_budget_ms=250.0)
    detector = SnapDetector(config=cfg, clock=clock)

    snap_offset_s = 0.5
    t_snap_ns = 1_000_000_000 + round(snap_offset_s * 1_000_000_000)
    samples = generate_snap_samples(
        sample_rate=sample_rate,
        duration_s=1.5,
        snap_times_s=(snap_offset_s,),
        amplitude=0.85,
        seed=42,
    )

    detected: list[SnapEvent] = []

    def on_chunk(chunk: np.ndarray, sr: int, t_ns: int) -> None:
        ev = detector.process_chunk(chunk, sr, t_ns)
        if ev is not None:
            detected.append(ev)
            bus.emit_trigger(TriggerSource.SNAP, ev.timestamp_ns)
            bus.record_first_emission(ev.timestamp_ns + 16_000_000, particle_count=128)

    stream = FixtureAudioInputStream(
        samples=samples,
        sample_rate=sample_rate,
        chunk_duration_ms=20.0,
        realtime=False,
        clock=clock,
    )
    assert isinstance(stream, AudioInputStream)
    assert stream.start(on_chunk) is True

    assert len(detected) == 1
    ev = detected[0]
    assert ev.sample_rate == sample_rate
    total_detect_ms = (ev.timestamp_ns - t_snap_ns) / 1_000_000.0
    assert 0.0 <= total_detect_ms <= 250.0
    assert sm.mode == PipelineMode.DISINTEGRATING

    report = bus.last_latency_report()
    assert isinstance(report, LatencyReport)
    assert report.source == TriggerSource.SNAP
    assert report.within_budget is True
    assert report.latency_ms is not None and report.latency_ms <= 250.0


@pytest.mark.parametrize("sample_rate", [16000, 44100, 48000])
def test_mixed_meeting_snap_detection_and_noise_immunity(sample_rate: int) -> None:
    clock = FixedClock(initial_ns=0)
    detector = SnapDetector(sensitivity=0.5, clock=clock)
    samples = generate_mixed_meeting_samples(
        sample_rate=sample_rate,
        duration_s=5.0,
        snap_times_s=(1.5, 3.8),
        seed=42,
    )

    events: list[SnapEvent] = []
    stream = FixtureAudioInputStream(
        samples=samples,
        sample_rate=sample_rate,
        chunk_duration_ms=20.0,
        clock=clock,
    )
    stream.start(lambda chunk, sr, t_ns: events.extend(detector.process_chunk_all(chunk, sr, t_ns)))

    assert len(events) == 2
    assert abs(events[0].timestamp_ns / 1e9 - 1.5) <= 0.25
    assert abs(events[1].timestamp_ns / 1e9 - 3.8) <= 0.25


# ---------------------------------------------------------------------------
# 2. Zero Persistence & Zero Network I/O
# ---------------------------------------------------------------------------


def test_zero_files_or_sockets_opened_during_audio_dsp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snap_src = Path("src/dustout/audio/snap_detector.py").read_text(encoding="utf-8")
    tree = ast.parse(snap_src)
    imported_modules = {
        node.names[0].name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
    } | {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert "socket" not in imported_modules
    assert "urllib" not in imported_modules
    assert "http" not in imported_modules
    assert "wave" not in imported_modules

    clock = FixedClock(initial_ns=0)
    detector = SnapDetector(sensitivity=0.5, clock=clock)
    bus = TriggerBus(state_machine=ModeStateMachine(clock=clock, has_clean_plate=True), clock=clock)
    samples = generate_mixed_meeting_samples(sample_rate=48000, duration_s=5.0)
    stream = FixtureAudioInputStream(samples=samples, sample_rate=48000, clock=clock)

    def _forbid(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Forbidden disk or network I/O during audio DSP")

    monkeypatch.setattr(builtins, "open", _forbid)
    monkeypatch.setattr(io, "open", _forbid)
    monkeypatch.setattr(Path, "open", _forbid)
    monkeypatch.setattr(Path, "write_bytes", _forbid)
    monkeypatch.setattr(tempfile, "mkstemp", _forbid)
    monkeypatch.setattr(socket, "socket", _forbid)
    monkeypatch.setattr(socket, "create_connection", _forbid)

    detected: list[SnapEvent] = []
    stream.start(
        lambda c, sr, t: (
            (ev := detector.process_chunk(c, sr, t))
            and (detected.append(ev), bus.emit_trigger(TriggerSource.SNAP, ev.timestamp_ns))
        )
    )
    assert len(detected) == 2


def test_fd_count_and_workspace_unchanged(tmp_path: Path) -> None:
    detector = SnapDetector(sensitivity=0.5)
    samples = generate_mixed_meeting_samples(sample_rate=48000, duration_s=3.0)

    fd_dir = Path("/dev/fd")
    fds_before = len(list(fd_dir.iterdir())) if fd_dir.exists() else 0
    tmp_before = list(tmp_path.iterdir())

    events = detector.process_chunk_all(samples, 48000, 0)
    assert len(events) >= 1

    fds_after = len(list(fd_dir.iterdir())) if fd_dir.exists() else 0
    tmp_after = list(tmp_path.iterdir())
    assert fds_after <= fds_before
    assert tmp_after == tmp_before


# ---------------------------------------------------------------------------
# 3. Distractor Rejection
# ---------------------------------------------------------------------------


def test_rejects_keyboard_typing_bursts() -> None:
    for rate_hz, amp in ((6.0, 0.45), (10.0, 0.85)):
        detector = SnapDetector(sensitivity=0.95)
        kbd = generate_keyboard_typing_samples(
            sample_rate=48000,
            duration_s=3.0,
            key_rate_hz=rate_hz,
            amplitude=amp,
            seed=7,
        )
        assert detector.process_chunk_all(kbd, 48000, 0) == []


def test_rejects_synthetic_laptop_clicks_and_hand_claps() -> None:
    detector = SnapDetector(sensitivity=0.95)
    laptop_clicks = _synth_flat_click(
        sample_rate=48000,
        duration_s=2.0,
        times_s=tuple(0.15 + i * 0.125 for i in range(8)),
        amplitude=0.70,
        decay_s=0.0015,
        low_hz=1200.0,
        high_hz=11000.0,
        seed=11,
    )
    assert detector.process_chunk_all(laptop_clicks, 48000, 0) == []

    detector.reset()
    hand_clap = _synth_flat_click(
        sample_rate=48000,
        duration_s=1.0,
        times_s=(0.4,),
        amplitude=0.85,
        decay_s=0.015,
        low_hz=400.0,
        high_hz=10000.0,
        seed=19,
    )
    assert detector.process_chunk_all(hand_clap, 48000, 0) == []


def test_rejects_fan_noise_speech_and_steady_tone() -> None:
    detector = SnapDetector(sensitivity=0.95)
    for amp in (0.18, 0.60):
        detector.reset()
        fan = generate_fan_noise_samples(sample_rate=48000, duration_s=3.0, amplitude=amp, seed=5)
        assert detector.process_chunk_all(fan, 48000, 0) == []

    for amp in (0.35, 0.80):
        detector.reset()
        speech = generate_speech_samples(sample_rate=48000, duration_s=3.0, amplitude=amp, seed=9)
        assert detector.process_chunk_all(speech, 48000, 0) == []

    detector.reset()
    t = np.arange(int(2.0 * 48000), dtype=np.float64) / 48000.0
    whistle = (0.40 * np.sin(2.0 * math.pi * 3000.0 * t)).astype(np.float32)
    assert detector.process_chunk_all(whistle, 48000, 0) == []


# ---------------------------------------------------------------------------
# 4. Sensitivity Sweep, Validation, Disarm & Cooldown
# ---------------------------------------------------------------------------


def test_snap_sensitivity_monotonic_sweep() -> None:
    amplitudes = (0.10, 0.18, 0.30, 0.55, 0.85)
    sensitivities = (0.0, 0.25, 0.5, 0.75, 1.0)
    counts: list[int] = []

    for sens in sensitivities:
        total = 0
        for idx, amp in enumerate(amplitudes):
            det = SnapDetector(sensitivity=sens)
            sig = generate_snap_samples(
                sample_rate=48000,
                duration_s=1.0,
                snap_times_s=(0.35,),
                amplitude=amp,
                seed=42 + idx,
            )
            total += len(det.process_chunk_all(sig, 48000, 0))
        counts.append(total)

    for prev, curr in zip(counts, counts[1:]):
        assert curr >= prev
    assert counts[-1] > counts[0]


def test_snap_sensitivity_validation_bounds() -> None:
    det = SnapDetector()
    for bad in (-0.01, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            det.set_sensitivity(bad)
    for bad_type in (True, "0.5", None):
        with pytest.raises(TypeError):
            det.set_sensitivity(bad_type)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        det.set_enabled("yes")  # type: ignore[arg-type]


def test_snap_enabled_false_complete_silence() -> None:
    det = SnapDetector(sensitivity=0.9, enabled=False)
    sig = generate_snap_samples(sample_rate=48000, duration_s=1.5, snap_times_s=(0.5,), amplitude=0.9)
    assert det.process_chunk_all(sig, 48000, 0) == []

    # Mid-stream disarm cancels an in-flight candidate before the 50 ms decay check
    det2 = SnapDetector(sensitivity=0.8, enabled=True)
    stream = FixtureAudioInputStream(samples=sig, sample_rate=48000, chunk_duration_ms=20.0)
    saw_events: list[SnapEvent] = []
    for chunk_idx in range(30):
        if chunk_idx == 26:  # right around 520 ms (after onset at 500 ms, before +60 ms confirm)
            det2.set_enabled(False)
        stream.step_next(lambda c, sr, t: saw_events.extend(det2.process_chunk_all(c, sr, t)))
    assert saw_events == []

    # TriggerBus also enforces config.snap_enabled ONLY on TriggerSource.SNAP
    cfg = EffectConfig(snap_enabled=False)
    sm = ModeStateMachine(has_clean_plate=True)
    bus = TriggerBus(state_machine=sm, config=cfg)
    snap_ev = bus.emit_trigger(TriggerSource.SNAP, 100)
    assert snap_ev.accepted is False
    assert snap_ev.reason == "snap_disabled"
    assert sm.mode == PipelineMode.LIVE

    hk_ev = bus.emit_trigger(TriggerSource.HOTKEY, 200)
    assert hk_ev.accepted is True
    assert sm.mode == PipelineMode.DISINTEGRATING


def test_refractory_cooldown_suppresses_double_snap() -> None:
    det = SnapDetector(sensitivity=0.7, cooldown_ms=600.0)
    close_snaps = generate_snap_samples(
        sample_rate=48000,
        duration_s=2.0,
        snap_times_s=(0.40, 0.65),
        amplitude=0.85,
    )
    assert len(det.process_chunk_all(close_snaps, 48000, 0)) == 1

    det.reset()
    spaced_snaps = generate_snap_samples(
        sample_rate=48000,
        duration_s=2.5,
        snap_times_s=(0.40, 1.25),
        amplitude=0.85,
    )
    assert len(det.process_chunk_all(spaced_snaps, 48000, 0)) == 2


# ---------------------------------------------------------------------------
# 5. Permissions, Graceful Degradation & Native libgf_triggers.dylib ABI
# ---------------------------------------------------------------------------


def test_permission_provider_denied_restricted_and_unavailable_degradation() -> None:
    clk = FixedClock(initial_ns=123_456)

    denied_provider = PermissionStatusProvider(
        probe_fn=lambda: {
            "mic_auth_status": NativeAuthStatus.DENIED,
            "mic_device_available": 1,
            "cam_auth_status": NativeAuthStatus.NOT_DETERMINED,
            "cam_device_available": 1,
            "carbon_hotkeys_supported": 1,
            "listen_event_access": 0,
            "accessibility_trusted": 0,
            "native_loaded": True,
        },
        clock=clk,
        platform_name="darwin",
    )
    rep_denied = denied_provider.check_all()
    assert rep_denied.microphone.status == PermissionStatus.DENIED
    assert rep_denied.camera.status == PermissionStatus.DENIED
    assert rep_denied.hotkey.status == PermissionStatus.GRANTED
    assert rep_denied.microphone.can_fallback is True
    assert "hotkey" in rep_denied.microphone.limitation_message.lower()
    assert rep_denied.microphone.remediation
    assert len(rep_denied.summary_messages()) == 2
    assert rep_denied.to_dict()["timestamp_ns"] == 123_456

    unavail_provider = PermissionStatusProvider(
        probe_fn=lambda: {
            "mic_auth_status": NativeAuthStatus.AUTHORIZED,
            "mic_device_available": 0,
            "cam_auth_status": NativeAuthStatus.RESTRICTED,
            "cam_device_available": 0,
            "carbon_hotkeys_supported": 0,
            "native_loaded": True,
        },
        clock=clk,
        platform_name="darwin",
    )
    rep_unavail = unavail_provider.check_all()
    assert rep_unavail.microphone.status == PermissionStatus.UNAVAILABLE
    assert rep_unavail.camera.status == PermissionStatus.RESTRICTED
    assert rep_unavail.hotkey.status == PermissionStatus.UNAVAILABLE
    assert len(rep_unavail.summary_messages()) == 3


def test_mac_coreaudio_stream_denied_keeps_hotkeys_and_bus_operational() -> None:
    denied_provider = PermissionStatusProvider(
        probe_fn=lambda: {
            "mic_auth_status": NativeAuthStatus.DENIED,
            "mic_device_available": 0,
            "cam_auth_status": NativeAuthStatus.DENIED,
            "cam_device_available": 0,
            "carbon_hotkeys_supported": 1,
        },
        platform_name="darwin",
    )
    stream = MacCoreAudioStream(permission_provider=denied_provider)
    assert stream.permission_status() == PermissionStatus.DENIED
    assert stream.start(lambda _s, _sr: None) is False
    assert "hotkeys" in stream.status_detail.lower()
    stream.stop()

    clock = FixedClock(initial_ns=5_000_000_000)
    sm = ModeStateMachine(clock=clock, has_clean_plate=True)
    cfg = EffectConfig(snap_enabled=False)
    bus = TriggerBus(state_machine=sm, clock=clock, config=cfg)

    hk = HotkeyManager(backend="mock", clock=clock)
    bound = bind_trigger_bus(hk, bus)
    assert all(bound.values())

    assert hk.simulate_hotkey(ACTION_DISINTEGRATE, clock.now_ns()) is True
    assert sm.mode == PipelineMode.DISINTEGRATING
    report = bus.record_first_emission(clock.now_ns() + 20_000_000, particle_count=256)
    assert report is not None
    assert report.within_budget is True
    assert report.source == TriggerSource.HOTKEY

    assert hk.simulate_hotkey(ACTION_RESTORE, clock.now_ns() + 50_000_000) is True
    assert sm.mode == PipelineMode.LIVE

    assert hk.simulate_hotkey(ACTION_INVISIBLE, clock.now_ns() + 60_000_000) is True
    assert sm.mode == PipelineMode.INVISIBLE

    assert hk.simulate_hotkey(ACTION_PRIVACY_SHUTTER, clock.now_ns() + 70_000_000) is True
    assert sm.mode == PipelineMode.PRIVACY_SHUTTER


def test_native_libgf_triggers_abi_and_permission_probe() -> None:
    bridge = NativeTriggersBridge()
    vinfo = bridge.version_info()
    assert vinfo["engine_name"] == "gf_triggers"
    assert vinfo["abi_version"] == 0x10000

    probe = bridge.probe_permissions()
    assert set(probe.keys()) >= {
        "mic_auth_status",
        "mic_device_available",
        "cam_auth_status",
        "cam_device_available",
        "listen_event_access",
        "accessibility_trusted",
        "carbon_hotkeys_supported",
    }

    report = PermissionStatusProvider().check_all()
    assert report.microphone.status in set(PermissionStatus)
    assert report.hotkey.status in set(PermissionStatus)
    assert report.camera.status in set(PermissionStatus)

    # Native audio tap create/read/stop/destroy safety under sandbox TCC denial
    tap = bridge.raw_lib.gf_audio_tap_create(48000, 960, 48000)
    assert tap
    start_rc = int(bridge.raw_lib.gf_audio_tap_start(tap))
    if probe["mic_auth_status"] != NativeAuthStatus.AUTHORIZED:
        assert start_rc == NativeTriggerStatus.ERR_PERMISSION_DENIED
    assert bridge.raw_lib.gf_audio_tap_stop(tap) == NativeTriggerStatus.OK
    bridge.raw_lib.gf_audio_tap_destroy(tap)

    # MacHotkeyManager lifecycle (gracefully handles headless or Carbon GUI)
    mac_hk = MacHotkeyManager()
    st = mac_hk.status()
    assert isinstance(st, HotkeyStatus)
    assert st.backend == "macos_carbon"
    mac_hk.register(ACTION_DISINTEGRATE, "cmd+shift+d", lambda _t: None)
    mac_hk.start()
    mac_hk.stop()
    mac_hk.close()


# ---------------------------------------------------------------------------
# 6. Windows Parity Tests (Mocked COM / user32 on macOS)
# ---------------------------------------------------------------------------


def test_win_wasapi_shared_mode_mock_capture_and_access_denied() -> None:
    # 1. Denied endpoint -> PermissionStatus.DENIED and start() returns False
    denied_client = MagicMock()
    denied_client.get_mix_format.return_value = SimpleNamespace(nSamplesPerSec=48000, nChannels=2)
    denied_client.initialize.return_value = 0x80070005  # E_ACCESSDENIED
    denied_endpoint = MagicMock()
    denied_endpoint.activate_audio_client.return_value = denied_client
    denied_enum = MagicMock()
    denied_enum.get_default_audio_endpoint.return_value = denied_endpoint
    denied_com = MagicMock()
    denied_com.create_device_enumerator.return_value = denied_enum

    win_denied = WinWasapiAudioStream(com_backend=denied_com)
    assert win_denied.permission_status() == PermissionStatus.DENIED
    assert win_denied.start(lambda _s, _sr: None) is False

    # 2. Missing endpoint -> PermissionStatus.UNAVAILABLE
    missing_enum = MagicMock()
    missing_enum.get_default_audio_endpoint.return_value = None
    missing_com = MagicMock()
    missing_com.create_device_enumerator.return_value = missing_enum
    assert WinWasapiAudioStream(com_backend=missing_com).permission_status() == PermissionStatus.UNAVAILABLE

    # 3. Valid shared-mode capture -> verifies AUDCLNT_SHAREMODE_SHARED == 0 and SnapDetector detection
    snap = generate_snap_samples(sample_rate=48000, duration_s=1.0, snap_times_s=(0.4,), amplitude=0.85)
    stereo_i16 = np.rint(np.column_stack([snap, snap]) * 32767.0).astype(np.int16)
    packets = [stereo_i16[i : i + 960] for i in range(0, len(stereo_i16), 960)]

    class _FakeCaptureClient:
        def __init__(self, pkts: list[np.ndarray]) -> None:
            self._pkts = list(pkts)
            self.eof = False

        def get_next_packet_size(self) -> int:
            if not self._pkts:
                self.eof = True
                return 0
            return len(self._pkts[0])

        def get_buffer(self) -> tuple[np.ndarray, int, int]:
            pkt = self._pkts.pop(0)
            return pkt, len(pkt), 0

        def release_buffer(self, _n: int) -> None:
            return None

    cap_client = _FakeCaptureClient(packets)
    ok_client = MagicMock()
    ok_client.get_mix_format.return_value = SimpleNamespace(nSamplesPerSec=48000, nChannels=2)
    ok_client.initialize.return_value = 0
    ok_client.get_capture_client.return_value = cap_client
    ok_endpoint = MagicMock()
    ok_endpoint.activate_audio_client.return_value = ok_client
    ok_enum = MagicMock()
    ok_enum.get_default_audio_endpoint.return_value = ok_endpoint
    ok_com = MagicMock()
    ok_com.create_device_enumerator.return_value = ok_enum

    clock = FixedClock(initial_ns=0)
    detector = SnapDetector(sensitivity=0.6, clock=clock)
    found: list[SnapEvent] = []
    done = threading.Event()

    def _on_win_chunk(samples_f32: np.ndarray, sr: int, t_ns: int) -> None:
        ev = detector.process_chunk(samples_f32, sr, t_ns)
        if ev is not None:
            found.append(ev)
        clock.advance_ns(round(len(samples_f32) * 1_000_000_000 / sr))
        if not cap_client._pkts:
            done.set()

    win_ok = WinWasapiAudioStream(com_backend=ok_com, clock=clock)
    assert win_ok.permission_status() == PermissionStatus.GRANTED
    assert win_ok.start(_on_win_chunk) is True
    assert done.wait(timeout=2.0) is True
    win_ok.stop()

    init_args = ok_client.initialize.call_args[0]
    assert init_args[0] == WinWasapiAudioStream.AUDCLNT_SHAREMODE_SHARED == 0
    assert len(found) == 1


def test_win_register_hotkey_mock_dispatch_and_conflict() -> None:
    # Conflict return 0 -> register returns False cleanly
    conflict_u32 = MagicMock()
    conflict_u32.RegisterHotKey.return_value = 0
    mgr_conflict = WinHotkeyManager(user32=conflict_u32)
    assert mgr_conflict.register(ACTION_DISINTEGRATE, "ctrl+shift+d", lambda _t: None) is False
    assert mgr_conflict.status().last_error is not None

    # Mock successful registration + WM_HOTKEY dispatch to TriggerBus
    dispatched = threading.Event()
    u32 = MagicMock()
    u32.RegisterHotKey.return_value = 1
    u32.UnregisterHotKey.return_value = 1

    call_count = 0

    def fake_get_message(msg_ptr: Any, *_args: Any) -> int:
        nonlocal call_count
        call_count += 1
        msg = ctypes.cast(msg_ptr, ctypes.POINTER(type(msg_ptr._obj))).contents
        if call_count == 1:
            msg.message = 0x0312  # WM_HOTKEY
            msg.wParam = 1
            return 1
        dispatched.set()
        msg.message = 0x0012  # WM_QUIT
        return 0

    u32.GetMessageW.side_effect = fake_get_message
    k32 = MagicMock()
    k32.GetCurrentThreadId.return_value = 4242

    clock = FixedClock(initial_ns=777_000)
    sm = ModeStateMachine(clock=clock, has_clean_plate=True)
    bus = TriggerBus(state_machine=sm, clock=clock)
    mgr = HotkeyManager(backend="windows", user32=u32, kernel32=k32, clock=clock)
    assert mgr.register(
        ACTION_DISINTEGRATE,
        "ctrl+shift+d",
        lambda t: bus.emit_trigger(TriggerSource.HOTKEY, t),
    )
    assert mgr.start() is True
    assert dispatched.wait(timeout=2.0) is True
    mgr.stop()
    mgr.unregister_all()

    assert sm.mode == PipelineMode.DISINTEGRATING
    assert u32.RegisterHotKey.call_count == 1
    assert u32.UnregisterHotKey.call_count == 1


# ---------------------------------------------------------------------------
# 7. Fixture Stream Arity, WAV Roundtrip & TriggerBus Source Preservation
# ---------------------------------------------------------------------------


def test_fixture_stream_2arg_and_3arg_callbacks_and_wav_roundtrip(tmp_path: Path) -> None:
    wav_path = tmp_path / "snap.wav"
    generate_snap_wav(wav_path, sample_rate=44100, duration_s=1.0, snap_times_s=(0.4,))

    stream2 = FixtureAudioInputStream.from_wav(wav_path, chunk_duration_ms=20.0)
    chunks_2: list[tuple[int, int]] = []
    stream2.start(lambda samples, sr: chunks_2.append((len(samples), sr)))
    assert len(chunks_2) > 0
    assert all(sr == 44100 for _, sr in chunks_2)

    clock = FixedClock(initial_ns=100)
    stream3 = create_audio_stream(wav_path=wav_path, chunk_duration_ms=20.0, clock=clock)
    stamps_3: list[int] = []
    stream3.start(lambda _samples, _sr, t_ns: stamps_3.append(t_ns))
    assert stamps_3[0] == 100
    assert stamps_3 == sorted(stamps_3)

    # Lockstep step_next() and reset()
    assert isinstance(stream3, FixtureAudioInputStream)
    stream3.reset()
    stepped: list[int] = []
    assert stream3.step_next(lambda s, _sr, _t: stepped.append(len(s))) is True
    assert len(stepped) == 1

    # Realtime mode stop safety
    rt = FixtureAudioInputStream.from_wav(wav_path, realtime=True)
    rt_hits = []
    assert rt.start(lambda s, _sr: rt_hits.append(len(s))) is True
    time.sleep(0.05)
    rt.stop()
    assert rt.is_running is False


def test_trigger_bus_records_latency_and_all_sources() -> None:
    clock = FixedClock(initial_ns=1_000_000)
    sm = ModeStateMachine(clock=clock, has_clean_plate=True)
    recorded: list[object] = []
    bus = TriggerBus(
        state_machine=sm,
        clock=clock,
        latency_budget_ms=250.0,
        on_event=recorded.append,
    )

    ev_ui = bus.emit_trigger(TriggerSource.UI, 1_000_000)
    assert ev_ui.accepted is True
    assert ev_ui.source == TriggerSource.UI

    rep = bus.record_first_emission(30_000_000, particle_count=500)
    assert rep is not None
    assert rep.latency_ms == pytest.approx(29.0)
    assert rep.within_budget is True
    assert rep.particle_count == 500
    # Idempotent second call in same trigger cycle
    assert bus.record_first_emission(90_000_000, particle_count=999) == rep

    ev_int = bus.emit_interrupt(TriggerSource.HOTKEY, 40_000_000)
    assert ev_int.source == TriggerSource.HOTKEY
    assert ev_int.mode_after == PipelineMode.LIVE

    # Positional 2-arg call matching PROJECT.md contract
    ev_ovr1 = bus.emit_override(PipelineMode.INVISIBLE, 50_000_000)
    assert ev_ovr1.source == TriggerSource.API
    assert ev_ovr1.mode_after == PipelineMode.INVISIBLE

    ev_ovr2 = bus.emit_override(
        PipelineMode.PRIVACY_SHUTTER,
        60_000_000,
        source=TriggerSource.HOTKEY,
    )
    assert ev_ovr2.source == TriggerSource.HOTKEY
    assert ev_ovr2.mode_after == PipelineMode.PRIVACY_SHUTTER

    assert len(bus.history()) == 4
    assert len(recorded) == 4


# ---------------------------------------------------------------------------
# 8. Iteration 2 Regressions: Tonal Pings, HPF Clicks, Atomic Hotkeys & Validation
# ---------------------------------------------------------------------------


def test_rejects_short_tonal_pings_and_whistle_bursts_across_sensitivities() -> None:
    for sr in (48000, 16000):
        for freq_hz, dur_ms, amp in (
            (3200.0, 35.0, 0.55),
            (3000.0, 35.0, 0.55),
            (3500.0, 20.0, 0.55),
        ):
            sig = np.zeros(sr, dtype=np.float32)
            m = int(round((dur_ms / 1000.0) * sr))
            t = np.arange(m, dtype=np.float64) / float(sr)
            start = int(0.3 * sr)
            sig[start : start + m] = (
                amp
                * (1.0 - np.exp(-t / 0.001))
                * np.exp(-t / 0.010)
                * np.sin(2.0 * math.pi * freq_hz * t)
            ).astype(np.float32)
            for sens in (0.20, 0.50, 0.80, 0.95):
                det = SnapDetector(sensitivity=sens)
                assert det.process_chunk_all(sig, sr, 0) == []


def test_rejects_hpf_keystrokes_and_ringing_mouse_double_clicks() -> None:
    for sr in (48000, 16000):
        # 1. HPF keystrokes (no <600 Hz thock) with 1.8-5.5 kHz click + 2.4 kHz keycap resonance
        for ring_w, double_tap in ((0.7, False), (0.3, False), (0.5, True)):
            rng = np.random.default_rng(101)
            kbd_hpf = np.zeros(2 * sr, dtype=np.float32)
            for k in range(1, 7):
                start = int(0.25 * k * sr)
                m = int(0.05 * sr)
                t = np.arange(m, dtype=np.float64) / float(sr)
                raw = rng.standard_normal(m)
                freqs = np.fft.rfftfreq(m, d=1.0 / float(sr))
                spec = np.fft.rfft(raw)
                spec[(freqs < 1800.0) | (freqs > 5500.0)] = 0.0
                click = np.fft.irfft(spec, n=m) * np.exp(-t / 0.002)
                click /= np.max(np.abs(click)) + 1e-9
                res = ring_w * np.sin(2.0 * math.pi * 2400.0 * t) * np.exp(-t / 0.008)
                seg = 0.5 * click + res
                if double_tap:
                    off = int(0.010 * sr)
                    seg[off:] += 0.5 * click[: m - off]
                seg *= 0.65 / (float(np.max(np.abs(seg))) + 1e-9)
                kbd_hpf[start : start + m] += seg.astype(np.float32)

            for sens in (0.20, 0.50, 0.80, 0.95):
                assert SnapDetector(sensitivity=sens).process_chunk_all(kbd_hpf, sr, 0) == []

        # 2. High-pass-filtered audio_gen keyboard typing (omitting <600 Hz)
        raw_kbd = generate_keyboard_typing_samples(
            sample_rate=sr, duration_s=3.0, key_rate_hz=6.0, amplitude=0.75, seed=42
        )
        freqs_k = np.fft.rfftfreq(len(raw_kbd), d=1.0 / float(sr))
        spec_k = np.fft.rfft(raw_kbd.astype(np.float64))
        spec_k[freqs_k < 600.0] = 0.0
        hpf_kbd = np.fft.irfft(spec_k, n=len(raw_kbd)).astype(np.float32)
        for sens in (0.20, 0.50, 0.80, 0.95):
            assert SnapDetector(sensitivity=sens).process_chunk_all(hpf_kbd, sr, 0) == []

        # 3. Ringing microswitch double-click (2.9 kHz housing ring)
        for ring_w in (0.4, 0.8):
            rng_m = np.random.default_rng(202)
            mouse_dbl = np.zeros(sr, dtype=np.float32)
            for offset_s in (0.30, 0.42):
                start = int(offset_s * sr)
                m = int(0.04 * sr)
                t = np.arange(m, dtype=np.float64) / float(sr)
                raw = rng_m.standard_normal(m)
                freqs = np.fft.rfftfreq(m, d=1.0 / float(sr))
                spec = np.fft.rfft(raw)
                spec[(freqs < 1800.0) | (freqs > 6500.0)] = 0.0
                click = np.fft.irfft(spec, n=m) * np.exp(-t / 0.0015)
                click /= np.max(np.abs(click)) + 1e-9
                ring = ring_w * np.sin(2.0 * math.pi * 2900.0 * t) * np.exp(-t / 0.009)
                seg = 0.5 * click + ring
                seg *= 0.75 / (float(np.max(np.abs(seg))) + 1e-9)
                mouse_dbl[start : start + m] += seg.astype(np.float32)

            for sens in (0.20, 0.50, 0.80, 0.95):
                assert SnapDetector(sensitivity=sens).process_chunk_all(mouse_dbl, sr, 0) == []


def test_detects_bright_snap_and_pink_noise_and_offline_none_timestamps() -> None:
    for sr in (16000, 44100, 48000):
        rng = np.random.default_rng(77)
        sig = np.zeros(int(1.2 * sr), dtype=np.float32)
        start = int(0.3 * sr)
        m = int(0.11 * sr)
        t = np.arange(m, dtype=np.float64) / float(sr)
        raw = rng.standard_normal(m)
        freqs = np.fft.rfftfreq(m, d=1.0 / float(sr))
        spec = np.fft.rfft(raw)
        spec[(freqs < 1500.0) | (freqs > 11000.0)] = 0.0
        imp = np.fft.irfft(spec, n=m) * np.exp(-t / 0.0025)
        imp /= np.max(np.abs(imp)) + 1e-9
        pop = np.sin(2.0 * math.pi * 3100.0 * t) * (1.0 - np.exp(-t / 0.0003)) * np.exp(-t / 0.012)
        pop /= np.max(np.abs(pop)) + 1e-9
        seg = 0.60 * imp + 0.40 * pop
        seg *= 0.80 / float(np.max(np.abs(seg)))
        sig[start : start + m] = seg.astype(np.float32)

        for sens in (0.20, 0.50, 0.80, 0.95):
            evs = SnapDetector(sensitivity=sens).process_chunk_all(sig, sr, 0)
            assert len(evs) == 1
            assert evs[0].timestamp_ns / 1e6 - 300.0 <= 250.0

        # Snap in heavy pink noise
        pn = generate_fan_noise_samples(sr, 1.5, amplitude=0.30, seed=1)
        sn = generate_snap_samples(sr, 1.5, snap_times_s=(0.5,), amplitude=0.35, seed=42)
        noisy = (pn + sn).astype(np.float32)
        assert len(SnapDetector(sensitivity=0.6).process_chunk_all(noisy, sr, 0)) == 1

    # Tight offline loop with timestamp_ns=None preserves audio-sample cooldown spacing
    spaced = generate_snap_samples(48000, 1.8, snap_times_s=(0.25, 1.10), amplitude=0.70, seed=42)
    det_none = SnapDetector(sensitivity=0.5)
    evs_none: list[SnapEvent] = []
    for i in range(0, len(spaced), 960):
        evs_none.extend(det_none.process_chunk_all(spaced[i : i + 960], 48000))
    assert len(evs_none) == 2


def test_snap_detector_rejects_invalid_sample_rate() -> None:
    det = SnapDetector()
    for bad_sr in (0, -1, 1000, 4000, 7999):
        with pytest.raises(ValueError, match="8000"):
            det.process_chunk_all(np.zeros(400, dtype=np.float32), bad_sr, 0)
    with pytest.raises(ValueError, match="8000"):
        det.process_chunk_all(np.zeros(400, dtype=np.float32), True, 0)  # type: ignore[arg-type]


def test_hotkey_managers_atomic_on_reregistration_conflict() -> None:
    # 1. MacHotkeyManager atomic conflict preservation
    mac_hk = MacHotkeyManager()
    mac_hits: list[int] = []
    assert mac_hk.register(ACTION_DISINTEGRATE, "cmd+shift+d", lambda t: mac_hits.append(t)) is True
    assert mac_hk.register(ACTION_RESTORE, "cmd+shift+r", lambda _t: None) is True
    old_id = mac_hk._action_to_id[ACTION_DISINTEGRATE]

    assert mac_hk.register(ACTION_DISINTEGRATE, "cmd+shift+r", lambda _t: None) is False
    st = mac_hk.status()
    assert st.registered_actions == {
        ACTION_DISINTEGRATE: "cmd+shift+d",
        ACTION_RESTORE: "cmd+shift+r",
    }
    assert mac_hk._action_to_id[ACTION_DISINTEGRATE] == old_id
    assert old_id in mac_hk._callbacks
    mac_hk._callbacks[old_id](42)
    assert mac_hits == [42]

    # Re-registering same action & shortcut updates callback atomically
    mac_hits2: list[int] = []
    assert mac_hk.register(ACTION_DISINTEGRATE, "cmd+shift+d", lambda t: mac_hits2.append(t)) is True
    mac_hk._callbacks[mac_hk._action_to_id[ACTION_DISINTEGRATE]](77)
    assert mac_hits2 == [77]
    mac_hk.close()

    # 2. WinHotkeyManager atomic conflict preservation
    registered_native: dict[int, tuple[int, int]] = {}

    class _StatefulUser32:
        def RegisterHotKey(self, _hwnd: Any, hk_id: int, mods: int, vk: int) -> int:
            if (mods, vk) in registered_native.values():
                return 0
            registered_native[hk_id] = (mods, vk)
            return 1

        def UnregisterHotKey(self, _hwnd: Any, hk_id: int) -> int:
            registered_native.pop(hk_id, None)
            return 1

    win_hk = WinHotkeyManager(user32=_StatefulUser32())
    win_hits: list[int] = []
    assert win_hk.register(ACTION_DISINTEGRATE, "ctrl+shift+d", lambda t: win_hits.append(t)) is True
    assert win_hk.register(ACTION_RESTORE, "ctrl+shift+r", lambda _t: None) is True
    old_win_id = win_hk._action_to_id[ACTION_DISINTEGRATE]

    assert win_hk.register(ACTION_DISINTEGRATE, "ctrl+shift+r", lambda _t: None) is False
    assert win_hk.status().registered_actions == {
        ACTION_DISINTEGRATE: "ctrl+shift+d",
        ACTION_RESTORE: "ctrl+shift+r",
    }
    assert old_win_id in registered_native
    assert old_win_id in win_hk._callbacks
    win_hk._callbacks[old_win_id](88)
    assert win_hits == [88]

    # 3. MockHotkeyManager atomic conflict preservation
    mock_hk = MockHotkeyManager()
    mock_hits: list[int] = []
    assert mock_hk.register(ACTION_DISINTEGRATE, "cmd+shift+d", lambda t: mock_hits.append(t)) is True
    assert mock_hk.register(ACTION_RESTORE, "cmd+shift+r", lambda _t: None) is True
    assert mock_hk.register(ACTION_DISINTEGRATE, "cmd+shift+r", lambda _t: None) is False
    assert mock_hk.status().registered_actions == {
        ACTION_DISINTEGRATE: "cmd+shift+d",
        ACTION_RESTORE: "cmd+shift+r",
    }
    assert mock_hk.status().last_error is not None
    assert mock_hk.simulate_hotkey(ACTION_DISINTEGRATE, 555) is True
    assert mock_hits == [555]


def test_fixture_stream_positional_wav_and_chunk_frames(tmp_path: Path) -> None:
    wav_path = tmp_path / "snap_pos.wav"
    generate_snap_wav(wav_path, sample_rate=48000, duration_s=0.5, snap_times_s=(0.2,))

    stream = FixtureAudioInputStream(wav_path, chunk_frames=1024)
    assert stream.sample_rate == 48000
    assert stream.chunk_len == 1024
    chunks: list[int] = []
    assert stream.start(lambda s, _sr: chunks.append(len(s))) is True
    assert chunks[0] == 1024
    assert sum(chunks) == int(0.5 * 48000)
