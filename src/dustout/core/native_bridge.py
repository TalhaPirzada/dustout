"""ctypes FFI bridge and ABI handshake for the native ``gf_engine`` library."""

from __future__ import annotations

import ctypes
from enum import IntEnum
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

from dustout.core.paths import bundled_library
from dustout.core.config import EffectConfig
from dustout.core.types import ParticleMetrics, QualityTier

EXPECTED_ABI_MAJOR = 1
EXPECTED_ABI_MINOR = 0
EXPECTED_ABI_VERSION = (EXPECTED_ABI_MAJOR << 16) | EXPECTED_ABI_MINOR

EXPECTED_CONFIG_STRUCT_SIZE = 36
EXPECTED_METRICS_STRUCT_SIZE = 32


class NativeLibraryNotFoundError(FileNotFoundError):
    """Raised when the compiled ``gf_engine`` shared library cannot be found."""


class NativeABIMismatchError(RuntimeError):
    """Raised when the loaded ``gf_engine`` binary fails the ABI or struct-size handshake."""


class NativeEngineError(RuntimeError):
    """Raised when a native ``gf_engine`` C ABI call returns a non-zero status code."""

    def __init__(self, status: int, message: str) -> None:
        self.status = int(status)
        super().__init__(message)


class NativeStatus(IntEnum):
    """C ABI ``gf_status_t`` status codes."""

    OK = 0
    ERR_NULL_POINTER = -1
    ERR_INVALID_ARGUMENT = -2
    ERR_INVALID_CONFIG = -3
    ERR_OUT_OF_MEMORY = -4
    ERR_BACKEND_UNAVAILABLE = -5
    ERR_INTERNAL = -6


class NativeBackend(IntEnum):
    """C ABI ``gf_backend_t`` backend identifiers."""

    AUTO = 0
    METAL = 1
    OPENGL = 2
    CPU = 3


class DegradationTier(IntEnum):
    """C ABI ``gf_degradation_tier_t`` identifiers."""

    HIGH = 0
    MEDIUM = 1
    LOW = 2
    CPU_FALLBACK = 3


class NativeDisintegrationStyle(IntEnum):
    """C ABI ``gf_disintegration_style_t`` identifiers."""

    SLOW_CINEMATIC_DRIFT = 0
    WIND_RIGHT = 1
    WIND_LEFT = 2
    RISING_UPWARD = 3
    OUTWARD_EXPLOSION = 4


_BACKEND_TO_NAME: dict[int, str] = {
    NativeBackend.AUTO: "auto",
    NativeBackend.METAL: "metal",
    NativeBackend.OPENGL: "opengl",
    NativeBackend.CPU: "cpu",
}


class CGfVersionInfo(ctypes.Structure):
    """Mirror of C ``gf_version_info_t``."""

    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("abi_major", ctypes.c_uint32),
        ("abi_minor", ctypes.c_uint32),
        ("struct_size_config", ctypes.c_uint32),
        ("struct_size_metrics", ctypes.c_uint32),
        ("engine_name", ctypes.c_char_p),
        ("build_platform", ctypes.c_char_p),
    ]


class CGfEffectConfig(ctypes.Structure):
    """Mirror of C ``gf_effect_config_t`` (36 bytes)."""

    _fields_ = [
        ("style", ctypes.c_int32),
        ("effect_duration", ctypes.c_float),
        ("particle_density", ctypes.c_float),
        ("particle_size", ctypes.c_float),
        ("wind_direction", ctypes.c_float),
        ("wind_intensity", ctypes.c_float),
        ("turbulence", ctypes.c_float),
        ("disintegration_spread", ctypes.c_float),
        ("fade_duration", ctypes.c_float),
    ]


class CGfMetrics(ctypes.Structure):
    """Mirror of C ``gf_metrics_t`` (32 bytes)."""

    _fields_ = [
        ("active_particles", ctypes.c_uint32),
        ("emitted_this_frame", ctypes.c_uint32),
        ("outside_mask_spawn_count", ctypes.c_uint32),
        ("active_backend", ctypes.c_int32),
        ("degradation_tier", ctypes.c_int32),
        ("render_ms", ctypes.c_float),
        ("first_emission_timestamp_ns", ctypes.c_uint64),
    ]


assert ctypes.sizeof(CGfEffectConfig) == EXPECTED_CONFIG_STRUCT_SIZE, (
    f"CGfEffectConfig size mismatch: {ctypes.sizeof(CGfEffectConfig)} != {EXPECTED_CONFIG_STRUCT_SIZE}"
)
assert ctypes.sizeof(CGfMetrics) == EXPECTED_METRICS_STRUCT_SIZE, (
    f"CGfMetrics size mismatch: {ctypes.sizeof(CGfMetrics)} != {EXPECTED_METRICS_STRUCT_SIZE}"
)


def _platform_library_name() -> str:
    if sys.platform == "darwin":
        return "libgf_engine.dylib"
    if sys.platform == "win32":
        return "gf_engine.dll"
    return "libgf_engine.so"


def find_native_library(explicit_path: str | Path | None = None) -> Path:
    """Locate the compiled ``gf_engine`` shared library across standard search paths."""
    lib_name = _platform_library_name()
    candidates: list[Path] = []

    if explicit_path is not None:
        explicit = Path(explicit_path)
        if explicit.is_file():
            return explicit.resolve()
        raise NativeLibraryNotFoundError(
            f"Native library not found at explicit path: {explicit}"
        )

    env_path = os.environ.get("DUSTOUT_ENGINE_LIB")
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend(bundled_library(lib_name))

    repo_root = Path(__file__).resolve().parents[3]
    candidates.extend(
        [
            repo_root / "build" / "native" / lib_name,
            repo_root / "build" / "native" / "Release" / lib_name,
            repo_root / "build" / "native" / "Debug" / lib_name,
            repo_root / "native" / "build" / lib_name,
            Path.cwd() / "build" / "native" / lib_name,
        ]
    )

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    searched = ", ".join(str(p) for p in candidates)
    raise NativeLibraryNotFoundError(
        f"Could not locate {lib_name}. Searched: {searched}"
    )


def _validate_rgb_buffer(
    arr: np.ndarray,
    name: str,
    width: int,
    height: int,
    require_writeable: bool = False,
) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"{name} must be numpy.ndarray, got {type(arr).__name__}")
    if arr.dtype != np.uint8:
        raise ValueError(f"{name} must have dtype uint8, got {arr.dtype}")
    if arr.shape != (height, width, 3):
        raise ValueError(f"{name} must have shape ({height}, {width}, 3), got {arr.shape}")
    if not arr.flags.c_contiguous:
        raise ValueError(f"{name} must be C-contiguous")
    if require_writeable and not arr.flags.writeable:
        raise ValueError(f"{name} must be writeable")
    return arr


def _validate_mask_buffer(arr: np.ndarray, name: str, width: int, height: int) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"{name} must be numpy.ndarray, got {type(arr).__name__}")
    if arr.dtype != np.float32:
        raise ValueError(f"{name} must have dtype float32, got {arr.dtype}")
    if arr.shape != (height, width):
        raise ValueError(f"{name} must have shape ({height}, {width}), got {arr.shape}")
    if not arr.flags.c_contiguous:
        raise ValueError(f"{name} must be C-contiguous")
    return arr


class NativeEngineBridge:
    """Loads ``gf_engine``, verifies the C ABI handshake, and spawns engine handles."""

    def __init__(self, lib_path: str | Path | None = None) -> None:
        self._lib_path = find_native_library(lib_path)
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

        lib.gf_engine_abi_version.argtypes = []
        lib.gf_engine_abi_version.restype = ctypes.c_uint32

        lib.gf_engine_version_info.argtypes = [ctypes.POINTER(CGfVersionInfo)]
        lib.gf_engine_version_info.restype = ctypes.c_int32

        lib.gf_engine_status_string.argtypes = [ctypes.c_int32]
        lib.gf_engine_status_string.restype = ctypes.c_char_p

        lib.gf_engine_create.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_uint64,
        ]
        lib.gf_engine_create.restype = ctypes.c_void_p

        lib.gf_engine_set_config.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(CGfEffectConfig),
        ]
        lib.gf_engine_set_config.restype = ctypes.c_int32

        lib.gf_engine_trigger.argtypes = [ctypes.c_void_p, ctypes.c_double]
        lib.gf_engine_trigger.restype = ctypes.c_int32

        lib.gf_engine_reset.argtypes = [ctypes.c_void_p]
        lib.gf_engine_reset.restype = ctypes.c_int32

        lib.gf_engine_step_and_render.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_uint8,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(CGfMetrics),
        ]
        lib.gf_engine_step_and_render.restype = ctypes.c_int32

        lib.gf_engine_force_tier.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.gf_engine_force_tier.restype = ctypes.c_int32

        lib.gf_engine_destroy.argtypes = [ctypes.c_void_p]
        lib.gf_engine_destroy.restype = None

    def _verify_abi(self) -> None:
        abi_version = int(self._lib.gf_engine_abi_version())
        if abi_version != EXPECTED_ABI_VERSION:
            raise NativeABIMismatchError(
                f"ABI version mismatch: expected 0x{EXPECTED_ABI_VERSION:08x}, "
                f"got 0x{abi_version:08x}"
            )

        info = CGfVersionInfo()
        status = int(self._lib.gf_engine_version_info(ctypes.byref(info)))
        if status != NativeStatus.OK:
            raise NativeABIMismatchError(
                f"gf_engine_version_info failed with status {self.status_string(status)}"
            )

        if info.abi_major != EXPECTED_ABI_MAJOR:
            raise NativeABIMismatchError(
                f"ABI major mismatch: expected {EXPECTED_ABI_MAJOR}, got {info.abi_major}"
            )
        if info.struct_size_config != EXPECTED_CONFIG_STRUCT_SIZE:
            raise NativeABIMismatchError(
                f"gf_effect_config_t size mismatch: expected {EXPECTED_CONFIG_STRUCT_SIZE}, "
                f"got {info.struct_size_config}"
            )
        if info.struct_size_metrics != EXPECTED_METRICS_STRUCT_SIZE:
            raise NativeABIMismatchError(
                f"gf_metrics_t size mismatch: expected {EXPECTED_METRICS_STRUCT_SIZE}, "
                f"got {info.struct_size_metrics}"
            )

        self._version_info = {
            "abi_version": int(info.abi_version),
            "abi_major": int(info.abi_major),
            "abi_minor": int(info.abi_minor),
            "struct_size_config": int(info.struct_size_config),
            "struct_size_metrics": int(info.struct_size_metrics),
            "engine_name": info.engine_name.decode("utf-8") if info.engine_name else "",
            "build_platform": info.build_platform.decode("utf-8") if info.build_platform else "",
        }

    def version_info(self) -> dict[str, Any]:
        """Return a copy of the verified native version & ABI metadata."""
        return dict(self._version_info)

    def status_string(self, status_code: int) -> str:
        """Resolve a C ``gf_status_t`` code into its symbolic name."""
        raw = self._lib.gf_engine_status_string(int(status_code))
        return raw.decode("utf-8") if raw else f"UNKNOWN({status_code})"

    def _check_status(self, status_code: int, op: str) -> None:
        code = int(status_code)
        if code != NativeStatus.OK:
            raise NativeEngineError(code, f"{op} failed: {self.status_string(code)} ({code})")

    def open_engine(
        self,
        width: int,
        height: int,
        preferred_backend: NativeBackend = NativeBackend.AUTO,
        seed: int = 42,
    ) -> NativeEngineHandle:
        """Create a managed native ``gf_engine_t`` instance."""
        if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
            raise ValueError(f"width must be a positive int, got {width!r}")
        if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
            raise ValueError(f"height must be a positive int, got {height!r}")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"seed must be a non-negative int, got {seed!r}")

        backend = NativeBackend(preferred_backend)
        ptr = self._lib.gf_engine_create(width, height, int(backend), seed)
        if not ptr:
            raise NativeEngineError(
                NativeStatus.ERR_INVALID_ARGUMENT,
                f"gf_engine_create({width}, {height}, {backend.name}, {seed}) returned NULL",
            )
        return NativeEngineHandle(self, ptr, width, height)


class NativeEngineHandle:
    """RAII / context-manager wrapper around a native ``gf_engine_t*`` handle."""

    def __init__(
        self,
        bridge: NativeEngineBridge,
        ptr: int,
        width: int,
        height: int,
    ) -> None:
        self._bridge = bridge
        self._ptr: int | None = ptr
        self._width = width
        self._height = height
        self._scratch_out: np.ndarray | None = None

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def is_closed(self) -> bool:
        return self._ptr is None

    def _require_ptr(self) -> int:
        if self._ptr is None:
            raise NativeEngineError(
                NativeStatus.ERR_NULL_POINTER,
                "NativeEngineHandle has already been closed",
            )
        return self._ptr

    def __enter__(self) -> NativeEngineHandle:
        self._require_ptr()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Destroy the underlying native engine instance (idempotent)."""
        if self._ptr is not None:
            ptr = self._ptr
            self._ptr = None
            self._bridge.raw_lib.gf_engine_destroy(ptr)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def set_config(self, config: EffectConfig) -> None:
        """Push a validated Python ``EffectConfig`` to the native engine."""
        if not isinstance(config, EffectConfig):
            raise TypeError(f"Expected EffectConfig, got {type(config).__name__}")
        ptr = self._require_ptr()
        c_cfg = CGfEffectConfig(
            style=config.style.to_c_style(),
            effect_duration=float(config.effect_duration),
            particle_density=float(config.particle_density),
            particle_size=float(config.particle_size),
            wind_direction=float(config.wind_direction),
            wind_intensity=float(config.wind_intensity),
            turbulence=float(config.turbulence),
            disintegration_spread=float(config.disintegration_spread),
            fade_duration=float(config.fade_duration),
        )
        status = self._bridge.raw_lib.gf_engine_set_config(ptr, ctypes.byref(c_cfg))
        self._bridge._check_status(status, "gf_engine_set_config")

    def trigger(self, t_trigger_sec: float = 0.0) -> None:
        """Notify the native engine that disintegration was triggered."""
        ptr = self._require_ptr()
        status = self._bridge.raw_lib.gf_engine_trigger(ptr, float(t_trigger_sec))
        self._bridge._check_status(status, "gf_engine_trigger")

    def reset(self) -> None:
        """Reset particle and trigger state inside the native engine."""
        ptr = self._require_ptr()
        status = self._bridge.raw_lib.gf_engine_reset(ptr)
        self._bridge._check_status(status, "gf_engine_reset")

    def force_tier(self, tier: QualityTier | DegradationTier | int) -> None:
        """Force a specific hardware degradation tier in the native engine."""
        ptr = self._require_ptr()
        if isinstance(tier, QualityTier):
            c_tier = tier.to_c_tier()
        elif isinstance(tier, DegradationTier):
            c_tier = int(tier)
        elif isinstance(tier, int) and not isinstance(tier, bool):
            c_tier = tier
        else:
            raise TypeError(f"Unsupported tier type: {type(tier).__name__}")
        status = self._bridge.raw_lib.gf_engine_force_tier(ptr, c_tier)
        self._bridge._check_status(status, "gf_engine_force_tier")

    def step_and_render(
        self,
        live_rgb: np.ndarray | None,
        clean_rgb: np.ndarray,
        soft_mask: np.ndarray | None = None,
        edge_dist: np.ndarray | None = None,
        dt: float = 0.0,
        elapsed: float = 0.0,
        allow_live_read: bool = True,
        out_rgb: np.ndarray | None = None,
    ) -> ParticleMetrics:
        """Step simulation and render one RGB24 frame into ``out_rgb``."""
        ptr = self._require_ptr()
        w, h = self._width, self._height

        _validate_rgb_buffer(clean_rgb, "clean_rgb", w, h)
        clean_ptr = clean_rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        if live_rgb is not None:
            _validate_rgb_buffer(live_rgb, "live_rgb", w, h)
            live_ptr = live_rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        else:
            live_ptr = ctypes.POINTER(ctypes.c_uint8)()

        if soft_mask is not None:
            _validate_mask_buffer(soft_mask, "soft_mask", w, h)
            soft_ptr = soft_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            soft_ptr = ctypes.POINTER(ctypes.c_float)()

        if edge_dist is not None:
            _validate_mask_buffer(edge_dist, "edge_dist", w, h)
            edge_ptr = edge_dist.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            edge_ptr = ctypes.POINTER(ctypes.c_float)()

        if out_rgb is None:
            if self._scratch_out is None or self._scratch_out.shape != (h, w, 3):
                self._scratch_out = np.empty((h, w, 3), dtype=np.uint8)
            target_out = self._scratch_out
        else:
            target_out = _validate_rgb_buffer(
                out_rgb, "out_rgb", w, h, require_writeable=True
            )
        out_ptr = target_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        c_metrics = CGfMetrics()
        status = self._bridge.raw_lib.gf_engine_step_and_render(
            ptr,
            live_ptr,
            clean_ptr,
            soft_ptr,
            edge_ptr,
            float(dt),
            float(elapsed),
            1 if allow_live_read else 0,
            out_ptr,
            ctypes.byref(c_metrics),
        )
        self._bridge._check_status(status, "gf_engine_step_and_render")

        return ParticleMetrics(
            active_particles=int(c_metrics.active_particles),
            emitted_this_frame=int(c_metrics.emitted_this_frame),
            outside_mask_spawn_count=int(c_metrics.outside_mask_spawn_count),
            render_ms=float(c_metrics.render_ms),
            active_backend=_BACKEND_TO_NAME.get(
                int(c_metrics.active_backend), f"unknown({c_metrics.active_backend})"
            ),
            degradation_tier=QualityTier.from_c_tier(int(c_metrics.degradation_tier)),
            first_emission_timestamp_ns=int(c_metrics.first_emission_timestamp_ns),
        )


__all__ = [
    "CGfEffectConfig",
    "CGfMetrics",
    "CGfVersionInfo",
    "DegradationTier",
    "EXPECTED_ABI_MAJOR",
    "EXPECTED_ABI_MINOR",
    "EXPECTED_ABI_VERSION",
    "EXPECTED_CONFIG_STRUCT_SIZE",
    "EXPECTED_METRICS_STRUCT_SIZE",
    "NativeABIMismatchError",
    "NativeBackend",
    "NativeDisintegrationStyle",
    "NativeEngineBridge",
    "NativeEngineError",
    "NativeEngineHandle",
    "NativeLibraryNotFoundError",
    "NativeStatus",
    "find_native_library",
]
