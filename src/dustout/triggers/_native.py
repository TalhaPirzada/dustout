"""Internal ctypes loader and ABI definitions for ``libgf_triggers``."""

from __future__ import annotations

import ctypes
from enum import IntEnum
import os
from pathlib import Path
import sys
from typing import Any

from dustout.core.paths import bundled_library

TRIGGERS_ABI_MAJOR = 1
TRIGGERS_ABI_MINOR = 0
TRIGGERS_ABI_VERSION = (TRIGGERS_ABI_MAJOR << 16) | TRIGGERS_ABI_MINOR
EXPECTED_PROBE_STRUCT_SIZE = 32


class TriggersLibraryNotFoundError(FileNotFoundError):
    """Raised when the compiled ``gf_triggers`` shared library cannot be found."""


class TriggersABIMismatchError(RuntimeError):
    """Raised when the loaded ``gf_triggers`` binary fails ABI validation."""


class NativeTriggerStatus(IntEnum):
    """C ABI ``gf_triggers_status_t`` codes."""

    OK = 0
    ERR_NULL_POINTER = -1
    ERR_INVALID_ARGUMENT = -2
    ERR_PERMISSION_DENIED = -3
    ERR_DEVICE_UNAVAILABLE = -4
    ERR_NOT_SUPPORTED = -5
    ERR_ALREADY_RUNNING = -6
    ERR_REGISTRATION_FAILED = -7
    ERR_INTERNAL = -8


class NativeAuthStatus(IntEnum):
    """C ABI ``gf_auth_status_t`` authorization status codes."""

    UNKNOWN = -1
    NOT_DETERMINED = 0
    RESTRICTED = 1
    DENIED = 2
    AUTHORIZED = 3


class NativeHotkeyModifier(IntEnum):
    """C ABI ``gf_hotkey_modifier_t`` bitmask flags."""

    CTRL = 1 << 0
    ALT = 1 << 1
    SHIFT = 1 << 2
    CMD_OR_WIN = 1 << 3


class CGfTriggersVersionInfo(ctypes.Structure):
    """Mirror of C ``gf_triggers_version_info_t``."""

    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("abi_major", ctypes.c_uint32),
        ("abi_minor", ctypes.c_uint32),
        ("struct_size_probe", ctypes.c_uint32),
        ("engine_name", ctypes.c_char_p),
        ("build_platform", ctypes.c_char_p),
    ]


class CGfPermissionProbe(ctypes.Structure):
    """Mirror of C ``gf_permission_probe_t`` (32 bytes)."""

    _fields_ = [
        ("mic_auth_status", ctypes.c_int32),
        ("mic_device_available", ctypes.c_int32),
        ("cam_auth_status", ctypes.c_int32),
        ("cam_device_available", ctypes.c_int32),
        ("listen_event_access", ctypes.c_int32),
        ("accessibility_trusted", ctypes.c_int32),
        ("carbon_hotkeys_supported", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
    ]


assert ctypes.sizeof(CGfPermissionProbe) == EXPECTED_PROBE_STRUCT_SIZE


AUDIO_TAP_CB = ctypes.CFUNCTYPE(
    None,
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint64,
    ctypes.c_void_p,
)

HOTKEY_CB = ctypes.CFUNCTYPE(
    None,
    ctypes.c_int32,
    ctypes.c_uint64,
    ctypes.c_void_p,
)


def _platform_triggers_lib_name() -> str:
    if sys.platform == "darwin":
        return "libgf_triggers.dylib"
    if sys.platform == "win32":
        return "gf_triggers.dll"
    return "libgf_triggers.so"


def find_triggers_library(explicit_path: str | Path | None = None) -> Path:
    """Locate compiled ``gf_triggers`` shared library across standard search paths."""
    lib_name = _platform_triggers_lib_name()
    candidates: list[Path] = []

    if explicit_path is not None:
        explicit = Path(explicit_path)
        if explicit.is_file():
            return explicit.resolve()
        raise TriggersLibraryNotFoundError(
            f"Triggers native library not found at explicit path: {explicit}"
        )

    env_path = os.environ.get("DUSTOUT_TRIGGERS_LIB")
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend(bundled_library(lib_name))

    repo_root = Path(__file__).resolve().parents[3]
    candidates.extend(
        [
            repo_root / "build" / "native" / "triggers" / lib_name,
            repo_root / "build" / "native" / "triggers" / "Release" / lib_name,
            repo_root / "build" / "native" / lib_name,
            Path.cwd() / "build" / "native" / "triggers" / lib_name,
        ]
    )

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    searched = ", ".join(str(p) for p in candidates)
    raise TriggersLibraryNotFoundError(
        f"Could not locate {lib_name}. Searched: {searched}"
    )


class NativeTriggersBridge:
    """Typed ctypes wrapper around ``libgf_triggers``."""

    def __init__(self, lib_path: str | Path | None = None) -> None:
        self._lib_path = find_triggers_library(lib_path)
        self._lib = ctypes.CDLL(str(self._lib_path))
        self._bind_signatures()
        self._verify_abi()

    @property
    def lib_path(self) -> Path:
        return self._lib_path

    @property
    def raw_lib(self) -> ctypes.CDLL:
        return self._lib

    def _bind_signatures(self) -> None:
        lib = self._lib

        lib.gf_triggers_abi_version.argtypes = []
        lib.gf_triggers_abi_version.restype = ctypes.c_uint32

        lib.gf_triggers_version_info.argtypes = [ctypes.POINTER(CGfTriggersVersionInfo)]
        lib.gf_triggers_version_info.restype = ctypes.c_int32

        lib.gf_triggers_status_string.argtypes = [ctypes.c_int32]
        lib.gf_triggers_status_string.restype = ctypes.c_char_p

        lib.gf_triggers_monotonic_now_ns.argtypes = []
        lib.gf_triggers_monotonic_now_ns.restype = ctypes.c_uint64

        lib.gf_triggers_probe_permissions.argtypes = [ctypes.POINTER(CGfPermissionProbe)]
        lib.gf_triggers_probe_permissions.restype = ctypes.c_int32

        lib.gf_triggers_mic_permission_status.argtypes = []
        lib.gf_triggers_mic_permission_status.restype = ctypes.c_int32

        lib.gf_audio_tap_create.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.gf_audio_tap_create.restype = ctypes.c_void_p

        lib.gf_audio_tap_set_callback.argtypes = [
            ctypes.c_void_p,
            AUDIO_TAP_CB,
            ctypes.c_void_p,
        ]
        lib.gf_audio_tap_set_callback.restype = ctypes.c_int32

        lib.gf_audio_tap_start.argtypes = [ctypes.c_void_p]
        lib.gf_audio_tap_start.restype = ctypes.c_int32

        lib.gf_audio_tap_read.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.gf_audio_tap_read.restype = ctypes.c_int32

        lib.gf_audio_tap_stop.argtypes = [ctypes.c_void_p]
        lib.gf_audio_tap_stop.restype = ctypes.c_int32

        lib.gf_audio_tap_sample_rate.argtypes = [ctypes.c_void_p]
        lib.gf_audio_tap_sample_rate.restype = ctypes.c_uint32

        lib.gf_audio_tap_dropped_frames.argtypes = [ctypes.c_void_p]
        lib.gf_audio_tap_dropped_frames.restype = ctypes.c_uint64

        lib.gf_audio_tap_destroy.argtypes = [ctypes.c_void_p]
        lib.gf_audio_tap_destroy.restype = None

        lib.gf_hotkey_create.argtypes = [HOTKEY_CB, ctypes.c_void_p]
        lib.gf_hotkey_create.restype = ctypes.c_void_p

        lib.gf_hotkey_register.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.gf_hotkey_register.restype = ctypes.c_int32

        lib.gf_hotkey_unregister.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.gf_hotkey_unregister.restype = ctypes.c_int32

        lib.gf_hotkey_unregister_all.argtypes = [ctypes.c_void_p]
        lib.gf_hotkey_unregister_all.restype = ctypes.c_int32

        lib.gf_hotkey_start.argtypes = [ctypes.c_void_p]
        lib.gf_hotkey_start.restype = ctypes.c_int32

        lib.gf_hotkey_stop.argtypes = [ctypes.c_void_p]
        lib.gf_hotkey_stop.restype = ctypes.c_int32

        lib.gf_hotkey_destroy.argtypes = [ctypes.c_void_p]
        lib.gf_hotkey_destroy.restype = None

    def _verify_abi(self) -> None:
        abi = int(self._lib.gf_triggers_abi_version())
        if abi != TRIGGERS_ABI_VERSION:
            raise TriggersABIMismatchError(
                f"Triggers ABI mismatch: expected 0x{TRIGGERS_ABI_VERSION:08x}, got 0x{abi:08x}"
            )
        info = CGfTriggersVersionInfo()
        rc = int(self._lib.gf_triggers_version_info(ctypes.byref(info)))
        if rc != NativeTriggerStatus.OK:
            raise TriggersABIMismatchError(f"gf_triggers_version_info failed: {rc}")
        if info.struct_size_probe != EXPECTED_PROBE_STRUCT_SIZE:
            raise TriggersABIMismatchError(
                f"gf_permission_probe_t size mismatch: expected {EXPECTED_PROBE_STRUCT_SIZE}, "
                f"got {info.struct_size_probe}"
            )
        self._version_info: dict[str, Any] = {
            "abi_version": int(info.abi_version),
            "abi_major": int(info.abi_major),
            "abi_minor": int(info.abi_minor),
            "struct_size_probe": int(info.struct_size_probe),
            "engine_name": info.engine_name.decode("utf-8") if info.engine_name else "",
            "build_platform": info.build_platform.decode("utf-8") if info.build_platform else "",
        }

    def version_info(self) -> dict[str, Any]:
        return dict(self._version_info)

    def probe_permissions(self) -> dict[str, int]:
        probe = CGfPermissionProbe()
        rc = int(self._lib.gf_triggers_probe_permissions(ctypes.byref(probe)))
        if rc != NativeTriggerStatus.OK:
            raise RuntimeError(f"gf_triggers_probe_permissions failed with status {rc}")
        return {
            "mic_auth_status": int(probe.mic_auth_status),
            "mic_device_available": int(probe.mic_device_available),
            "cam_auth_status": int(probe.cam_auth_status),
            "cam_device_available": int(probe.cam_device_available),
            "listen_event_access": int(probe.listen_event_access),
            "accessibility_trusted": int(probe.accessibility_trusted),
            "carbon_hotkeys_supported": int(probe.carbon_hotkeys_supported),
        }

    def status_string(self, status_code: int) -> str:
        raw = self._lib.gf_triggers_status_string(int(status_code))
        return raw.decode("utf-8") if raw else f"UNKNOWN({status_code})"
