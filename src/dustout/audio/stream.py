"""Cross-platform shared non-exclusive audio input streams and deterministic fixtures."""

from __future__ import annotations

import ctypes
import inspect
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable
import wave

import numpy as np

from dustout.core.clock import Clock, FixedClock
from dustout.triggers._native import (
    NativeAuthStatus,
    NativeTriggersBridge,
    NativeTriggerStatus,
    TriggersABIMismatchError,
    TriggersLibraryNotFoundError,
)
from dustout.triggers.permissions import PermissionStatus, PermissionStatusProvider

_E_ACCESSDENIED = 0x80070005
_E_ACCESSDENIED_SIGNED = -2147024891
_ERROR_NOT_FOUND = 0x80070490
_ERROR_NOT_FOUND_SIGNED = -2147023728
_AUDCLNT_SHAREMODE_SHARED = 0


# Two-argument callbacks are either ``(samples, sample_rate)`` or ``(samples, timestamp_ns)``;
# the second parameter's name decides which (e.g. ``ts``, ``t_ns``, ``timestamp_ns``).
_ARITY_SAMPLES_TIMESTAMP = 1
_TIMESTAMP_PARAM_TOKENS = frozenset({"ts", "t", "ns", "time", "timestamp"})


def _is_timestamp_param(name: str) -> bool:
    """True for names like ``ts``, ``_ts``, ``ts_ns``, ``t_ns`` or ``timestamp_ns``."""
    tokens = [tok for tok in name.lower().split("_") if tok]
    return bool(tokens) and any(tok in _TIMESTAMP_PARAM_TOKENS for tok in tokens)


def _resolve_callback_arity(callback: Callable[..., None]) -> int:
    """Return 3 for (samples, sr, t_ns), 2 for (samples, sr), 1 for (samples, t_ns)."""
    if not callable(callback):
        raise TypeError("callback must be callable")
    try:
        sig = inspect.signature(callback)
    except (ValueError, TypeError):
        return 2
    params = list(sig.parameters.values())
    if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
        return 3
    positional = [
        p
        for p in params
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    if len(positional) >= 3:
        return 3
    if len(positional) == 2 and _is_timestamp_param(positional[1].name):
        return _ARITY_SAMPLES_TIMESTAMP
    return 2


def _dispatch_callback(
    callback: Callable[..., None],
    arity: int,
    samples_f32: np.ndarray,
    sample_rate: int,
    timestamp_ns: int,
) -> None:
    if arity >= 3:
        callback(samples_f32, sample_rate, timestamp_ns)
    elif arity == _ARITY_SAMPLES_TIMESTAMP:
        callback(samples_f32, timestamp_ns)
    else:
        callback(samples_f32, sample_rate)


def _to_mono_float32(samples: np.ndarray) -> np.ndarray:
    """Convert 1D or (N, C) PCM array into contiguous 1D float32 in [-1.0, 1.0]."""
    arr = np.asarray(samples)
    src_dtype = arr.dtype
    if arr.ndim == 2:
        if arr.shape[1] < 1:
            raise ValueError(f"Audio array must have >= 1 channel, got shape {arr.shape}")
        # Average channels in float64 but keep the source integer scaling below.
        arr = arr.astype(np.float64).mean(axis=1)
    elif arr.ndim != 1:
        raise ValueError(f"Audio array must be 1D or 2D, got shape {arr.shape}")

    # Integer PCM uses the symmetric full-scale convention (x / max_positive), which makes
    # float -> int16 -> float round trips written as ``rint(x * 32767)`` exact. The single
    # most-negative code is clipped to -1.0.
    if src_dtype == np.int16:
        out = np.clip(arr.astype(np.float64) / 32767.0, -1.0, 1.0).astype(np.float32)
    elif src_dtype == np.int32:
        out = np.clip(arr.astype(np.float64) / 2147483647.0, -1.0, 1.0).astype(np.float32)
    elif src_dtype == np.uint8:
        out = np.clip((arr.astype(np.float64) - 128.0) / 127.0, -1.0, 1.0).astype(np.float32)
    elif src_dtype == np.int8:
        out = np.clip(arr.astype(np.float64) / 127.0, -1.0, 1.0).astype(np.float32)
    else:
        out = np.ascontiguousarray(arr, dtype=np.float32)

    if out.size > 0 and not np.all(np.isfinite(out)):
        raise ValueError("Audio samples contain NaN or Inf values")
    return np.ascontiguousarray(out, dtype=np.float32)


_AUDIO_STREAM_METHODS = ("start", "stop", "permission_status")


class _AudioInputStreamMeta(type):
    """Structural ``isinstance`` check, like a runtime-checkable Protocol."""

    def __instancecheck__(cls, instance: Any) -> bool:
        if type.__instancecheck__(cls, instance):
            return True
        return all(callable(getattr(instance, name, None)) for name in _AUDIO_STREAM_METHODS)


class AudioInputStream(metaclass=_AudioInputStreamMeta):
    """Read-only shared-mode local microphone or deterministic fixture input stream.

    Acts as the structural interface for every stream (``isinstance`` succeeds for any
    object with ``start``/``stop``/``permission_status``) and as a factory: calling
    ``AudioInputStream(...)`` returns the platform stream from ``create_audio_stream``.
    ``device_index`` selects an input device; a negative index never exists and yields a
    stream that refuses to start and reports ``PermissionStatus.UNAVAILABLE``.
    """

    def __new__(
        cls,
        *args: Any,
        device_index: int | None = None,
        backend: str = "auto",
        **kwargs: Any,
    ) -> Any:
        if cls is not AudioInputStream:
            return super().__new__(cls)
        if device_index is not None:
            if isinstance(device_index, bool) or not isinstance(device_index, int):
                raise TypeError(f"device_index must be int or None, got {device_index!r}")
            if device_index < 0:
                return _UnavailableAudioStream(f"No audio input device at index {device_index}")
        return create_audio_stream(backend, *args, **kwargs)

    def start(self, callback: Callable[..., None]) -> bool:
        """Start streaming audio chunks in memory to ``callback``."""
        raise NotImplementedError

    def stop(self) -> None:
        """Stop streaming audio chunks (idempotent)."""
        raise NotImplementedError

    def permission_status(self) -> PermissionStatus:
        """Return current OS microphone permission / availability status."""
        raise NotImplementedError


class _UnavailableAudioStream:
    """Stream for a missing input device: never starts, never touches hardware."""

    def __init__(self, detail: str) -> None:
        self._detail = detail

    @property
    def is_running(self) -> bool:
        return False

    @property
    def status_detail(self) -> str:
        return self._detail

    def start(self, callback: Callable[..., None]) -> bool:
        del callback
        return False

    def stop(self) -> None:
        return None

    def permission_status(self) -> PermissionStatus:
        return PermissionStatus.UNAVAILABLE


class MacCoreAudioStream:
    """macOS shared non-exclusive ``AudioQueueNewInput`` stream via ``libgf_triggers``."""

    def __init__(
        self,
        sample_rate: int = 48000,
        chunk_duration_ms: float = 20.0,
        ring_capacity_frames: int | None = None,
        lib_path: str | Path | None = None,
        clock: Clock | None = None,
        permission_provider: PermissionStatusProvider | None = None,
    ) -> None:
        if sample_rate < 8000 or sample_rate > 192000:
            raise ValueError(f"sample_rate must be in [8000, 192000], got {sample_rate}")
        if chunk_duration_ms <= 0.0:
            raise ValueError(f"chunk_duration_ms must be > 0, got {chunk_duration_ms}")

        self._sample_rate = int(sample_rate)
        self._frames_per_chunk = max(64, int(round(chunk_duration_ms * self._sample_rate / 1000.0)))
        self._ring_capacity = (
            int(ring_capacity_frames)
            if ring_capacity_frames is not None
            else max(self._sample_rate, self._frames_per_chunk * 8)
        )
        self._chunk_duration_ms = float(chunk_duration_ms)
        self._clock = clock
        self._permission_provider = permission_provider

        self._lock = threading.RLock()
        self._bridge: NativeTriggersBridge | None = None
        self._bridge_error: str | None = None
        self._tap_ptr: int | None = None
        self._running = False
        self._stop_event = threading.Event()
        self._reader_thread: threading.Thread | None = None
        self._status_detail = ""

        try:
            self._bridge = NativeTriggersBridge(lib_path)
        except (TriggersLibraryNotFoundError, TriggersABIMismatchError, OSError) as exc:
            self._bridge_error = str(exc)
            self._status_detail = (
                "Native macOS audio tap library unavailable; snap detection disabled while "
                "global hotkeys and UI triggers remain active."
            )

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def status_detail(self) -> str:
        with self._lock:
            return self._status_detail

    def permission_status(self) -> PermissionStatus:
        """Query macOS mic TCC status without prompting."""
        if self._permission_provider is not None:
            dev = self._permission_provider.microphone_status()
            if dev.limitation_message:
                self._status_detail = dev.limitation_message
            return dev.status

        if self._bridge is None:
            return PermissionStatus.UNAVAILABLE

        probe = self._bridge.probe_permissions()
        auth = int(probe.get("mic_auth_status", NativeAuthStatus.UNKNOWN))
        dev_avail = bool(probe.get("mic_device_available", 0))

        if auth == NativeAuthStatus.RESTRICTED:
            self._status_detail = (
                "Microphone access restricted by macOS policy; snap detection disabled while "
                "hotkeys and UI triggers remain active."
            )
            return PermissionStatus.RESTRICTED
        if auth in (NativeAuthStatus.DENIED, NativeAuthStatus.NOT_DETERMINED):
            self._status_detail = (
                "Microphone permission denied by macOS TCC; snap detection unavailable while "
                "hotkeys and UI triggers remain active."
            )
            return PermissionStatus.DENIED
        if auth == NativeAuthStatus.AUTHORIZED:
            if dev_avail:
                self._status_detail = "Shared non-exclusive CoreAudio input ready."
                return PermissionStatus.GRANTED
            self._status_detail = (
                "No macOS microphone input device detected; snap detection unavailable while "
                "hotkeys and UI triggers remain active."
            )
            return PermissionStatus.UNAVAILABLE
        self._status_detail = "Microphone status unknown."
        return PermissionStatus.UNAVAILABLE

    def start(self, callback: Callable[..., None]) -> bool:
        """Start non-exclusive shared CoreAudio ring-buffer capture."""
        arity = _resolve_callback_arity(callback)
        with self._lock:
            if self._running:
                return True
            perm = self.permission_status()
            if perm != PermissionStatus.GRANTED or self._bridge is None:
                return False

            tap = self._bridge.raw_lib.gf_audio_tap_create(
                self._sample_rate,
                self._frames_per_chunk,
                self._ring_capacity,
            )
            if not tap:
                self._status_detail = "Failed to allocate native audio tap ring buffer."
                return False

            rc = int(self._bridge.raw_lib.gf_audio_tap_start(tap))
            if rc != NativeTriggerStatus.OK:
                self._bridge.raw_lib.gf_audio_tap_destroy(tap)
                self._status_detail = (
                    f"AudioQueue start failed ({self._bridge.status_string(rc)}); "
                    "hotkeys and UI triggers remain active."
                )
                return False

            self._tap_ptr = int(tap)
            self._stop_event.clear()
            self._running = True
            self._reader_thread = threading.Thread(
                target=self._reader_loop,
                args=(callback, arity),
                name="dustout-mac-audio-reader",
                daemon=True,
            )
            self._reader_thread.start()
            return True

    def _reader_loop(self, callback: Callable[..., None], arity: int) -> None:
        assert self._bridge is not None
        c_buf = (ctypes.c_float * self._frames_per_chunk)()
        frames_read = ctypes.c_uint32(0)
        ts_ns = ctypes.c_uint64(0)
        poll_sleep_s = max(0.002, (self._chunk_duration_ms / 1000.0) * 0.4)

        while not self._stop_event.is_set():
            tap = self._tap_ptr
            if tap is None:
                break
            rc = int(
                self._bridge.raw_lib.gf_audio_tap_read(
                    tap,
                    c_buf,
                    self._frames_per_chunk,
                    ctypes.byref(frames_read),
                    ctypes.byref(ts_ns),
                )
            )
            if rc != NativeTriggerStatus.OK:
                break
            n = int(frames_read.value)
            if n > 0:
                samples = np.ctypeslib.as_array(c_buf)[:n].astype(np.float32, copy=True)
                stamp = (
                    self._clock.now_ns() - round(n * 1_000_000_000 / self._sample_rate)
                    if self._clock is not None
                    else int(ts_ns.value)
                )
                _dispatch_callback(callback, arity, samples, self._sample_rate, max(0, stamp))
            else:
                self._stop_event.wait(poll_sleep_s)

    def stop(self) -> None:
        """Stop native audio queue and join reader thread (idempotent)."""
        thread_to_join: threading.Thread | None = None
        tap_to_destroy: int | None = None
        with self._lock:
            self._running = False
            self._stop_event.set()
            thread_to_join = self._reader_thread
            self._reader_thread = None
            tap_to_destroy = self._tap_ptr
            self._tap_ptr = None

        if thread_to_join is not None and thread_to_join.is_alive():
            thread_to_join.join(timeout=2.0)

        if self._bridge is not None and tap_to_destroy is not None:
            self._bridge.raw_lib.gf_audio_tap_stop(tap_to_destroy)
            self._bridge.raw_lib.gf_audio_tap_destroy(tap_to_destroy)

    def __del__(self) -> None:
        try:
            self.stop()
        except Exception:
            pass


class WinWasapiAudioStream:
    """Windows shared-mode WASAPI input stream (mock-injectable COM backend for CI)."""

    AUDCLNT_SHAREMODE_SHARED = _AUDCLNT_SHAREMODE_SHARED

    def __init__(
        self,
        com_backend: Any | None = None,
        sample_rate: int = 48000,
        chunk_duration_ms: float = 20.0,
        clock: Clock | None = None,
        lib_path: str | Path | None = None,
    ) -> None:
        self._com_backend = com_backend
        self._sample_rate = int(sample_rate)
        self._chunk_duration_ms = float(chunk_duration_ms)
        self._clock = clock
        self._lib_path = lib_path

        self._lock = threading.RLock()
        self._running = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._status_detail = ""
        self._native_tap: int | None = None
        self._bridge: NativeTriggersBridge | None = None

        if self._com_backend is None and sys.platform == "win32":
            try:
                self._bridge = NativeTriggersBridge(lib_path)
            except (TriggersLibraryNotFoundError, TriggersABIMismatchError, OSError) as exc:
                self._status_detail = str(exc)

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def status_detail(self) -> str:
        with self._lock:
            return self._status_detail

    @staticmethod
    def _is_access_denied_hr(hr: int) -> bool:
        return (hr & 0xFFFFFFFF) == _E_ACCESSDENIED or hr == _E_ACCESSDENIED_SIGNED

    @staticmethod
    def _is_not_found_hr(hr: int) -> bool:
        return (hr & 0xFFFFFFFF) == _ERROR_NOT_FOUND or hr == _ERROR_NOT_FOUND_SIGNED

    def permission_status(self) -> PermissionStatus:
        """Check Windows WASAPI microphone permission without exclusive device lock."""
        if self._com_backend is not None:
            try:
                enumerator = self._com_backend.create_device_enumerator()
                endpoint = enumerator.get_default_audio_endpoint(1, 1)  # eCapture=1, eConsole=1
                if endpoint is None:
                    self._status_detail = "No default Windows capture endpoint available."
                    return PermissionStatus.UNAVAILABLE
                client = endpoint.activate_audio_client()
                mix_fmt = client.get_mix_format()
                hr = int(
                    client.initialize(
                        _AUDCLNT_SHAREMODE_SHARED,
                        0,
                        1_000_000,
                        0,
                        mix_fmt,
                        None,
                    )
                )
                if self._is_access_denied_hr(hr):
                    self._status_detail = (
                        "Windows microphone access denied (E_ACCESSDENIED); "
                        "global hotkeys and UI triggers remain operational."
                    )
                    return PermissionStatus.DENIED
                if self._is_not_found_hr(hr):
                    self._status_detail = "Windows microphone endpoint not found."
                    return PermissionStatus.UNAVAILABLE
                if hr < 0:
                    self._status_detail = f"WASAPI Initialize failed with HRESULT 0x{hr & 0xFFFFFFFF:08x}."
                    return PermissionStatus.UNAVAILABLE
                self._status_detail = "Windows WASAPI shared-mode input ready."
                return PermissionStatus.GRANTED
            except PermissionError:
                self._status_detail = (
                    "Windows microphone access denied; hotkeys and UI triggers remain operational."
                )
                return PermissionStatus.DENIED
            except OSError as exc:
                winerr = getattr(exc, "winerror", None)
                if winerr == 5 or (isinstance(winerr, int) and self._is_access_denied_hr(winerr)):
                    return PermissionStatus.DENIED
                self._status_detail = str(exc)
                return PermissionStatus.UNAVAILABLE

        if sys.platform != "win32":
            self._status_detail = "WASAPI audio input is only available on Windows."
            return PermissionStatus.UNAVAILABLE

        if self._bridge is None:
            return PermissionStatus.UNAVAILABLE

        probe = self._bridge.probe_permissions()
        auth = int(probe.get("mic_auth_status", NativeAuthStatus.UNKNOWN))
        dev_avail = bool(probe.get("mic_device_available", 0))
        if auth == NativeAuthStatus.DENIED:
            return PermissionStatus.DENIED
        if auth == NativeAuthStatus.RESTRICTED:
            return PermissionStatus.RESTRICTED
        if auth == NativeAuthStatus.AUTHORIZED and dev_avail:
            return PermissionStatus.GRANTED
        return PermissionStatus.UNAVAILABLE

    def start(self, callback: Callable[..., None]) -> bool:
        """Start WASAPI shared-mode capture using ``com_backend`` or native Windows tap."""
        arity = _resolve_callback_arity(callback)
        with self._lock:
            if self._running:
                return True

            if self._com_backend is not None:
                try:
                    enumerator = self._com_backend.create_device_enumerator()
                    endpoint = enumerator.get_default_audio_endpoint(1, 1)
                    if endpoint is None:
                        self._status_detail = "No default capture endpoint found."
                        return False
                    client = endpoint.activate_audio_client()
                    mix_fmt = client.get_mix_format()
                    sr = int(getattr(mix_fmt, "nSamplesPerSec", self._sample_rate))
                    self._sample_rate = sr
                    hr = int(
                        client.initialize(
                            _AUDCLNT_SHAREMODE_SHARED,
                            0,
                            1_000_000,
                            0,
                            mix_fmt,
                            None,
                        )
                    )
                    if self._is_access_denied_hr(hr):
                        self._status_detail = "Windows microphone access denied (E_ACCESSDENIED)."
                        return False
                    if hr != 0:
                        self._status_detail = f"WASAPI initialize returned {hr}."
                        return False
                    capture_client = client.get_capture_client()
                    client.start()
                except PermissionError:
                    self._status_detail = "Windows microphone access denied."
                    return False
                except Exception as exc:
                    self._status_detail = f"WASAPI startup failed: {exc}"
                    return False

                self._stop_event.clear()
                self._running = True
                self._thread = threading.Thread(
                    target=self._mock_com_loop,
                    args=(client, capture_client, sr, callback, arity),
                    name="dustout-win-wasapi-reader",
                    daemon=True,
                )
                self._thread.start()
                return True

            if sys.platform != "win32" or self._bridge is None:
                return False

            if self.permission_status() != PermissionStatus.GRANTED:
                return False

            frames = max(64, int(round(self._chunk_duration_ms * self._sample_rate / 1000.0)))
            tap = self._bridge.raw_lib.gf_audio_tap_create(
                self._sample_rate, frames, max(self._sample_rate, frames * 8)
            )
            if not tap:
                return False
            rc = int(self._bridge.raw_lib.gf_audio_tap_start(tap))
            if rc != NativeTriggerStatus.OK:
                self._bridge.raw_lib.gf_audio_tap_destroy(tap)
                return False
            self._native_tap = int(tap)
            self._stop_event.clear()
            self._running = True
            self._thread = threading.Thread(
                target=self._native_win_loop,
                args=(frames, callback, arity),
                name="dustout-win-native-reader",
                daemon=True,
            )
            self._thread.start()
            return True

    def _mock_com_loop(
        self,
        client: Any,
        capture_client: Any,
        sample_rate: int,
        callback: Callable[..., None],
        arity: int,
    ) -> None:
        try:
            while not self._stop_event.is_set():
                pkt_frames = int(capture_client.get_next_packet_size())
                if pkt_frames <= 0:
                    if getattr(capture_client, "eof", False):
                        break
                    self._stop_event.wait(0.005)
                    continue
                while pkt_frames > 0 and not self._stop_event.is_set():
                    data, num_frames, flags = capture_client.get_buffer()
                    t_ns = self._clock.now_ns() if self._clock is not None else time.monotonic_ns()
                    if (flags & 0x2) != 0 or data is None:  # AUDCLNT_BUFFERFLAGS_SILENT
                        mono = np.zeros(int(num_frames), dtype=np.float32)
                    else:
                        mono = _to_mono_float32(np.asarray(data))
                    _dispatch_callback(callback, arity, mono, sample_rate, t_ns)
                    capture_client.release_buffer(num_frames)
                    pkt_frames = int(capture_client.get_next_packet_size())
        finally:
            try:
                client.stop()
            except Exception:
                pass
            with self._lock:
                self._running = False

    def _native_win_loop(
        self,
        frames_per_chunk: int,
        callback: Callable[..., None],
        arity: int,
    ) -> None:
        assert self._bridge is not None
        c_buf = (ctypes.c_float * frames_per_chunk)()
        frames_read = ctypes.c_uint32(0)
        ts_ns = ctypes.c_uint64(0)
        while not self._stop_event.is_set():
            tap = self._native_tap
            if tap is None:
                break
            rc = int(
                self._bridge.raw_lib.gf_audio_tap_read(
                    tap, c_buf, frames_per_chunk, ctypes.byref(frames_read), ctypes.byref(ts_ns)
                )
            )
            if rc != NativeTriggerStatus.OK:
                break
            n = int(frames_read.value)
            if n > 0:
                samples = np.ctypeslib.as_array(c_buf)[:n].astype(np.float32, copy=True)
                stamp = self._clock.now_ns() if self._clock is not None else int(ts_ns.value)
                _dispatch_callback(callback, arity, samples, self._sample_rate, stamp)
            else:
                self._stop_event.wait(0.005)

    def stop(self) -> None:
        """Stop WASAPI capture and release stream resources (idempotent)."""
        thread_to_join: threading.Thread | None = None
        tap_to_destroy: int | None = None
        with self._lock:
            self._running = False
            self._stop_event.set()
            thread_to_join = self._thread
            self._thread = None
            tap_to_destroy = self._native_tap
            self._native_tap = None

        if thread_to_join is not None and thread_to_join.is_alive():
            thread_to_join.join(timeout=2.0)

        if self._bridge is not None and tap_to_destroy is not None:
            self._bridge.raw_lib.gf_audio_tap_stop(tap_to_destroy)
            self._bridge.raw_lib.gf_audio_tap_destroy(tap_to_destroy)


def _read_wav_mono_float32(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 1:
        arr = np.frombuffer(raw, dtype=np.uint8)
    elif sampwidth == 2:
        arr = np.frombuffer(raw, dtype="<i2")
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype="<i4")
    else:
        raise ValueError(f"Unsupported WAV sample width {sampwidth} bytes in {path}")

    if n_channels > 1:
        arr = arr.reshape(-1, n_channels)
    return _to_mono_float32(arr), int(sample_rate)


class FixtureAudioInputStream:
    """Deterministic in-memory / WAV fixture audio stream supporting sync and realtime modes."""

    def __init__(
        self,
        samples: np.ndarray | str | Path | None = None,
        sample_rate: int = 48000,
        *,
        wav_path: str | Path | None = None,
        chunk_duration_ms: float = 20.0,
        chunk_frames: int | None = None,
        realtime: bool = False,
        clock: Clock | None = None,
        start_timestamp_ns: int | None = None,
    ) -> None:
        if wav_path is None and isinstance(samples, (str, Path)):
            wav_path = samples
            samples = None

        if wav_path is not None:
            loaded_samples, loaded_sr = _read_wav_mono_float32(Path(wav_path))
            self._samples = loaded_samples
            self._sample_rate = loaded_sr
        elif samples is not None:
            if sample_rate <= 0:
                raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
            self._samples = _to_mono_float32(samples)
            self._sample_rate = int(sample_rate)
        else:
            raise ValueError("Provide either samples or wav_path")

        if chunk_frames is not None:
            if isinstance(chunk_frames, bool) or not isinstance(chunk_frames, int) or chunk_frames <= 0:
                raise ValueError(f"chunk_frames must be positive int, got {chunk_frames!r}")
            self._chunk_len = int(chunk_frames)
            self._chunk_duration_ms = (self._chunk_len * 1000.0) / float(self._sample_rate)
        else:
            if chunk_duration_ms <= 0.0:
                raise ValueError(f"chunk_duration_ms must be > 0, got {chunk_duration_ms}")
            self._chunk_duration_ms = float(chunk_duration_ms)
            self._chunk_len = max(
                1, int(round(self._chunk_duration_ms * self._sample_rate / 1000.0))
            )
        self._realtime = bool(realtime)
        self._clock = clock
        self._initial_t_ns = (
            int(start_timestamp_ns)
            if start_timestamp_ns is not None
            else (clock.now_ns() if clock is not None else 0)
        )

        self._lock = threading.RLock()
        self._cursor = 0
        self._t_ns = self._initial_t_ns
        self._running = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._callback: Callable[..., None] | None = None
        self._callback_arity = 2
        self._status_detail = "Deterministic fixture audio stream ready."

    @classmethod
    def from_wav(cls, path: str | Path, **kwargs: Any) -> FixtureAudioInputStream:
        """Load a PCM WAV file once into RAM and stream chunks deterministically."""
        return cls(wav_path=path, **kwargs)

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def chunk_len(self) -> int:
        return self._chunk_len

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def status_detail(self) -> str:
        return self._status_detail

    def permission_status(self) -> PermissionStatus:
        return PermissionStatus.GRANTED

    def reset(self) -> None:
        """Reset playback cursor to the start of the in-memory fixture buffer."""
        with self._lock:
            self._cursor = 0
            self._t_ns = (
                self._clock.now_ns() if self._clock is not None else self._initial_t_ns
            )

    def _next_chunk_locked(self) -> tuple[np.ndarray, int] | None:
        if self._cursor >= self._samples.size:
            return None
        end = min(self._samples.size, self._cursor + self._chunk_len)
        chunk = np.ascontiguousarray(self._samples[self._cursor : end], dtype=np.float32)
        chunk_start_ns = self._clock.now_ns() if self._clock is not None else self._t_ns
        dt_ns = round(len(chunk) * 1_000_000_000 / self._sample_rate)
        self._cursor = end
        self._t_ns = chunk_start_ns + dt_ns
        if isinstance(self._clock, FixedClock):
            self._clock.advance_ns(dt_ns)
        return chunk, chunk_start_ns

    def step_next(self, callback: Callable[..., None] | None = None) -> bool:
        """Synchronously emit one chunk to ``callback`` (or registered start callback)."""
        with self._lock:
            cb = callback if callback is not None else self._callback
            if cb is None:
                raise RuntimeError("No callback supplied to step_next()")
            arity = _resolve_callback_arity(cb) if callback is not None else self._callback_arity
            nxt = self._next_chunk_locked()
            if nxt is None:
                return False
            chunk, chunk_start_ns = nxt
        _dispatch_callback(cb, arity, chunk, self._sample_rate, chunk_start_ns)
        return True

    def start(self, callback: Callable[..., None]) -> bool:
        """Deliver all chunks synchronously (``realtime=False``) or paced on a thread."""
        arity = _resolve_callback_arity(callback)
        with self._lock:
            self._callback = callback
            self._callback_arity = arity
            self._stop_event.clear()
            self._running = True

        if not self._realtime:
            try:
                while not self._stop_event.is_set():
                    with self._lock:
                        nxt = self._next_chunk_locked()
                    if nxt is None:
                        break
                    chunk, chunk_start_ns = nxt
                    _dispatch_callback(callback, arity, chunk, self._sample_rate, chunk_start_ns)
            finally:
                with self._lock:
                    self._running = False
            return True

        with self._lock:
            self._thread = threading.Thread(
                target=self._realtime_loop,
                args=(callback, arity),
                name="dustout-fixture-audio",
                daemon=True,
            )
            self._thread.start()
        return True

    def _realtime_loop(self, callback: Callable[..., None], arity: int) -> None:
        dt_s = self._chunk_duration_ms / 1000.0
        next_wall = time.monotonic()
        try:
            while not self._stop_event.is_set():
                with self._lock:
                    nxt = self._next_chunk_locked()
                if nxt is None:
                    break
                chunk, chunk_start_ns = nxt
                _dispatch_callback(callback, arity, chunk, self._sample_rate, chunk_start_ns)
                next_wall += dt_s
                rem = next_wall - time.monotonic()
                if rem > 0.0:
                    self._stop_event.wait(rem)
        finally:
            with self._lock:
                self._running = False

    def stop(self) -> None:
        """Stop fixture delivery (idempotent)."""
        thread_to_join: threading.Thread | None = None
        with self._lock:
            self._running = False
            self._stop_event.set()
            thread_to_join = self._thread
            self._thread = None
        if thread_to_join is not None and thread_to_join.is_alive():
            thread_to_join.join(timeout=2.0)


def create_audio_stream(
    backend: str = "auto",
    *,
    sample_rate: int = 48000,
    chunk_duration_ms: float = 20.0,
    clock: Clock | None = None,
    samples: np.ndarray | None = None,
    wav_path: str | Path | None = None,
    realtime: bool = False,
    com_backend: Any | None = None,
    lib_path: str | Path | None = None,
) -> AudioInputStream:
    """Create platform-appropriate ``AudioInputStream`` or deterministic fixture stream."""
    selected = backend.strip().lower()
    if selected == "fixture" or samples is not None or wav_path is not None:
        return FixtureAudioInputStream(
            samples=samples,
            sample_rate=sample_rate,
            wav_path=wav_path,
            chunk_duration_ms=chunk_duration_ms,
            realtime=realtime,
            clock=clock,
        )
    if selected == "auto":
        if sys.platform == "darwin":
            selected = "macos"
        elif sys.platform == "win32":
            selected = "windows"
        else:
            selected = "windows"

    if selected == "macos":
        return MacCoreAudioStream(
            sample_rate=sample_rate,
            chunk_duration_ms=chunk_duration_ms,
            lib_path=lib_path,
            clock=clock,
        )
    if selected == "windows":
        return WinWasapiAudioStream(
            com_backend=com_backend,
            sample_rate=sample_rate,
            chunk_duration_ms=chunk_duration_ms,
            clock=clock,
            lib_path=lib_path,
        )
    raise ValueError(f"Unsupported audio stream backend: {backend!r}")


__all__ = [
    "AudioInputStream",
    "FixtureAudioInputStream",
    "MacCoreAudioStream",
    "WinWasapiAudioStream",
    "create_audio_stream",
]
