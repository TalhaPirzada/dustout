"""Opaque-box E2E test harness targeting PROJECT.md § Interface Contracts."""

from __future__ import annotations

import ctypes
import importlib
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np
import pytest

_OPTIONAL_RUNTIME_DEPS = frozenset(
    {
        "cv2",
        "PIL",
        "scipy",
        "fastapi",
        "httpx",
        "websockets",
        "uvicorn",
        "starlette",
        "pydantic",
        "pytest_asyncio",
    }
)


def require_module(module_name: str, symbol: str | None = None) -> Any:
    """Import a module (and optional symbol), skipping only for missing dustout/optional deps.

    Any SyntaxError, ImportError inside tests/, or unexpected internal error is re-raised
    loudly so broken test code is never masked as a skip.
    """
    if module_name.startswith("tests"):
        mod = importlib.import_module(module_name)
    else:
        try:
            mod = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            missing = exc.name or ""
            if missing.startswith("tests"):
                raise
            top_mod = module_name.split(".")[0]
            top_missing = missing.split(".")[0]
            is_dustout = top_mod == "dustout"
            missing_is_dustout = top_missing == "dustout"
            missing_is_opt = top_missing in _OPTIONAL_RUNTIME_DEPS
            if (is_dustout and (missing_is_dustout or missing_is_opt)) or (
                top_mod in _OPTIONAL_RUNTIME_DEPS and missing_is_opt
            ):
                pytest.skip(f"Module '{module_name}' not yet implemented/available: {exc}")
            raise

    if symbol is not None:
        if not hasattr(mod, symbol):
            pytest.skip(
                f"Contract symbol '{symbol}' not yet exposed on '{module_name}'"
            )
        return getattr(mod, symbol)
    return mod


class GFVersionInfo(ctypes.Structure):
    """C ABI mirror of gf_version_info_t from native/engine/include/gf_engine.h."""

    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("abi_major", ctypes.c_uint32),
        ("abi_minor", ctypes.c_uint32),
        ("struct_size_config", ctypes.c_uint32),
        ("struct_size_metrics", ctypes.c_uint32),
        ("engine_name", ctypes.c_char_p),
        ("build_platform", ctypes.c_char_p),
    ]


class GFEffectConfig(ctypes.Structure):
    """C ABI mirror of gf_effect_config_t from native/engine/include/gf_engine.h."""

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


class GFMetrics(ctypes.Structure):
    """C ABI mirror of gf_metrics_t from native/engine/include/gf_engine.h."""

    _fields_ = [
        ("active_particles", ctypes.c_uint32),
        ("emitted_this_frame", ctypes.c_uint32),
        ("outside_mask_spawn_count", ctypes.c_uint32),
        ("active_backend", ctypes.c_int32),
        ("degradation_tier", ctypes.c_int32),
        ("render_ms", ctypes.c_float),
        ("first_emission_timestamp_ns", ctypes.c_uint64),
    ]


@dataclass
class E2ERunResult:
    """Captured output and telemetry from an opaque-box Dustout E2E sequence run."""

    output_frames: list[np.ndarray] = field(default_factory=list)
    modes: list[Any] = field(default_factory=list)
    metrics: list[Any] = field(default_factory=list)
    virtualcam_stats: Any = None
    trigger_latency_ms: float | None = None
    outside_mask_spawn_total: int = 0
    achieved_fps: float = 0.0


class DustoutE2EHarness:
    """Strictly opaque-box driver wrapping Dustout public contracts."""

    def __init__(self, repo_root: Path | None = None) -> None:
        if repo_root is None:
            repo_root = Path(__file__).resolve().parents[2]
        self.repo_root = Path(repo_root)
        self.src_dir = self.repo_root / "src"

    def _resolve_symbols(
        self,
        module_candidates: Sequence[str],
        required_symbols: Sequence[str],
        optional_symbols: Sequence[str] = (),
    ) -> SimpleNamespace:
        found: dict[str, Any] = {}
        loaded_mods: list[Any] = []
        last_skip_reason: str | None = None

        for mod_name in module_candidates:
            try:
                mod = require_module(mod_name)
                loaded_mods.append(mod)
            except pytest.skip.Exception as exc:
                last_skip_reason = str(exc)
                continue

            for sym in (*required_symbols, *optional_symbols):
                if sym not in found and hasattr(mod, sym):
                    found[sym] = getattr(mod, sym)

        if not loaded_mods:
            pytest.skip(
                last_skip_reason
                or f"None of {list(module_candidates)} are implemented yet"
            )

        missing_req = [sym for sym in required_symbols if sym not in found]
        if missing_req:
            pytest.skip(
                f"Contract symbols {missing_req} not yet exposed by {list(module_candidates)}"
            )

        for sym in optional_symbols:
            found.setdefault(sym, None)
        return SimpleNamespace(**found)

    def core(self) -> SimpleNamespace:
        """Resolve Core State & Controls public symbols."""
        return self._resolve_symbols(
            module_candidates=(
                "dustout.core",
                "dustout.core.types",
                "dustout.core.config",
                "dustout.core.state_machine",
                "dustout.core.clock",
                "dustout.core.rng",
            ),
            required_symbols=(
                "PipelineMode",
                "DisintegrationStyle",
                "TriggerSource",
                "QualityTier",
                "EffectConfig",
                "ModeStateMachine",
                "FixedClock",
                "SystemClock",
                "SeededRNG",
            ),
            optional_symbols=("Frame", "MaskResult", "AudioChunk", "TriggerEvent"),
        )

    def pipeline(self) -> SimpleNamespace:
        """Resolve Camera, Clean Plate & Virtual Cam public symbols."""
        return self._resolve_symbols(
            module_candidates=(
                "dustout.pipeline",
                "dustout.virtualcam",
            ),
            required_symbols=(
                "FrameSource",
                "CleanPlateManager",
                "OutputPacer",
                "VirtualCameraSink",
            ),
            optional_symbols=(
                "FrameRingBuffer",
                "FixtureFrameSource",
                "LoopbackVirtualCamSink",
                "VirtualCamStats",
                "SourceCapabilities",
            ),
        )

    def segmentation(self) -> SimpleNamespace:
        """Resolve Foreground Segmentation public symbols."""
        return self._resolve_symbols(
            module_candidates=("dustout.segmentation",),
            required_symbols=("ForegroundSegmenter", "MaskResult"),
            optional_symbols=("BackgroundRefSegmenter",),
        )

    def particles(self) -> SimpleNamespace:
        """Resolve ParticleEngine Python contract symbols."""
        return self._resolve_symbols(
            module_candidates=("dustout.particles",),
            required_symbols=("ParticleEngine",),
            optional_symbols=("CpuFallbackParticleEngine", "HardwareDegradationMonitor"),
        )

    def load_native_engine(self, lib_path: Path | None = None) -> ctypes.CDLL:
        """Load the gf_engine native shared library via ctypes and configure ABI types."""
        if lib_path is None:
            env_path = os.environ.get("DUSTOUT_ENGINE_LIB") or os.environ.get("GF_ENGINE_LIB")
            if env_path:
                lib_path = Path(env_path)
            else:
                ext = (
                    ".dylib"
                    if sys.platform == "darwin"
                    else ".dll"
                    if sys.platform == "win32"
                    else ".so"
                )
                candidates = (
                    self.repo_root / "build" / "native" / f"libgf_engine{ext}",
                    self.repo_root / "build" / "native" / "engine" / f"libgf_engine{ext}",
                    self.repo_root / "build" / f"libgf_engine{ext}",
                )
                lib_path = next((p for p in candidates if p.exists()), candidates[0])

        if not Path(lib_path).exists():
            pytest.skip(f"Native gf_engine library not built yet at {lib_path}")

        lib = ctypes.CDLL(str(lib_path))
        # Configure core C ABI signatures from native/engine/include/gf_engine.h
        if hasattr(lib, "gf_engine_abi_version"):
            lib.gf_engine_abi_version.argtypes = []
            lib.gf_engine_abi_version.restype = ctypes.c_uint32
        if hasattr(lib, "gf_engine_version_info"):
            lib.gf_engine_version_info.argtypes = [ctypes.POINTER(GFVersionInfo)]
            lib.gf_engine_version_info.restype = ctypes.c_int32
        if hasattr(lib, "gf_engine_status_string"):
            lib.gf_engine_status_string.argtypes = [ctypes.c_int32]
            lib.gf_engine_status_string.restype = ctypes.c_char_p
        if hasattr(lib, "gf_engine_create"):
            lib.gf_engine_create.argtypes = [
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_uint64,
            ]
            lib.gf_engine_create.restype = ctypes.c_void_p
        if hasattr(lib, "gf_engine_destroy"):
            lib.gf_engine_destroy.argtypes = [ctypes.c_void_p]
            lib.gf_engine_destroy.restype = None
        if hasattr(lib, "gf_engine_set_config"):
            lib.gf_engine_set_config.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(GFEffectConfig),
            ]
            lib.gf_engine_set_config.restype = ctypes.c_int32
        if hasattr(lib, "gf_engine_trigger"):
            lib.gf_engine_trigger.argtypes = [ctypes.c_void_p, ctypes.c_double]
            lib.gf_engine_trigger.restype = ctypes.c_int32
        if hasattr(lib, "gf_engine_reset"):
            lib.gf_engine_reset.argtypes = [ctypes.c_void_p]
            lib.gf_engine_reset.restype = ctypes.c_int32
        if hasattr(lib, "gf_engine_force_tier"):
            lib.gf_engine_force_tier.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            lib.gf_engine_force_tier.restype = ctypes.c_int32
        if hasattr(lib, "gf_engine_step_and_render"):
            u8_ptr = ctypes.POINTER(ctypes.c_uint8)
            f32_ptr = ctypes.POINTER(ctypes.c_float)
            lib.gf_engine_step_and_render.argtypes = [
                ctypes.c_void_p,
                u8_ptr,
                u8_ptr,
                f32_ptr,
                f32_ptr,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_uint8,
                u8_ptr,
                ctypes.POINTER(GFMetrics),
            ]
            lib.gf_engine_step_and_render.restype = ctypes.c_int32
        return lib

    def audio_triggers(self) -> SimpleNamespace:
        """Resolve Audio Snap, Hotkeys & Trigger Bus public symbols."""
        return self._resolve_symbols(
            module_candidates=("dustout.audio", "dustout.triggers"),
            required_symbols=(
                "AudioInputStream",
                "SnapDetector",
                "HotkeyManager",
                "TriggerBus",
            ),
            optional_symbols=(
                "PermissionStatus",
                "PermissionStatusProvider",
                "FixtureAudioInputStream",
                "SnapEvent",
                "LatencyReport",
            ),
        )

    def app_client(self, app_instance: Any | None = None) -> Any:
        """Create a FastAPI TestClient targeting Dustout UI/API endpoints."""
        require_module("fastapi")
        require_module("httpx")
        from fastapi.testclient import TestClient  # type: ignore[import-not-found]

        if app_instance is None:
            ui_ns = self._resolve_symbols(
                module_candidates=("dustout.ui", "dustout.app"),
                required_symbols=(),
                optional_symbols=("create_app", "app", "DustoutApp"),
            )
            if ui_ns.create_app is not None:
                app_instance = ui_ns.create_app()
            elif ui_ns.app is not None:
                app_instance = ui_ns.app
            elif ui_ns.DustoutApp is not None:
                gf_app = ui_ns.DustoutApp()
                app_instance = getattr(gf_app, "app", getattr(gf_app, "fastapi_app", None))
            if app_instance is None:
                pytest.skip("FastAPI app factory/instance not yet exposed by dustout.ui/app")

        return TestClient(app_instance)

    def run_cli(
        self,
        args: Sequence[str],
        timeout_s: float = 10.0,
    ) -> subprocess.CompletedProcess[str]:
        """Run Dustout CLI entrypoint as an isolated subprocess."""
        require_module("dustout.app")
        env = os.environ.copy()
        if self.src_dir.exists():
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = (
                f"{self.src_dir}{os.pathsep}{existing_pp}"
                if existing_pp
                else str(self.src_dir)
            )
        env["PATH"] = f"/opt/homebrew/bin{os.pathsep}{env.get('PATH', '')}"
        return subprocess.run(
            [sys.executable, "-m", "dustout.app", *args],
            cwd=str(self.repo_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )

    def run_sequence(
        self,
        clean_plate_rgb: np.ndarray,
        frames_rgb: Sequence[np.ndarray],
        *,
        fps: int = 30,
        trigger_idx: int | None = None,
        interrupt_idx: int | None = None,
        override_events: dict[int, Any] | None = None,
        effect_config: Any | None = None,
        seed: int = 42,
    ) -> E2ERunResult:
        """Execute an end-to-end frame sequence through public Dustout contracts."""
        core = self.core()
        pipe = self.pipeline()
        seg = self.segmentation()
        part = self.particles()

        if effect_config is None:
            effect_config = core.EffectConfig()

        clock = core.FixedClock(initial_ns=1_000_000_000)
        state_machine = core.ModeStateMachine(
            clock=clock,
            effect_duration=effect_config.effect_duration,
            has_clean_plate=True,
        )
        clean_mgr = pipe.CleanPlateManager()
        clean_mgr.capture_from_frames([clean_plate_rgb])
        segmenter = seg.ForegroundSegmenter()

        h, w, _ = clean_plate_rgb.shape
        engine = part.ParticleEngine(width=w, height=h, seed=seed)
        if hasattr(engine, "set_config"):
            engine.set_config(effect_config)

        sink = None
        if pipe.LoopbackVirtualCamSink is not None:
            sink = pipe.LoopbackVirtualCamSink()
            sink.open(w, h, fps)

        dt_s = 1.0 / float(fps)
        dt_ns = int(round(1_000_000_000.0 * dt_s))
        t_trigger_s: float | None = None
        first_emission_ns: int | None = None
        trigger_ns: int | None = None
        measured_latency_ms: float | None = None

        output_frames: list[np.ndarray] = []
        modes: list[Any] = []
        metrics_list: list[Any] = []
        outside_total = 0

        t_wall_start = time.perf_counter()
        try:
            for idx, frame in enumerate(frames_rgb):
                now_ns = clock.now_ns()
                if override_events and idx in override_events:
                    override_mode = override_events[idx]
                    state_machine.set_override(override_mode)
                    if override_mode is not None:
                        trigger_ns = None
                if trigger_idx is not None and idx == trigger_idx:
                    if state_machine.trigger_disintegration(now_ns, core.TriggerSource.UI):
                        trigger_ns = now_ns
                        t_trigger_s = float(now_ns) / 1e9
                        if hasattr(engine, "trigger"):
                            engine.trigger(t_trigger_s)
                if interrupt_idx is not None and idx == interrupt_idx:
                    state_machine.interrupt_restore(now_ns)
                    trigger_ns = None
                    if hasattr(engine, "reset"):
                        engine.reset()

                state_machine.step(now_ns)
                allow_read = state_machine.allow_live_frame_read()
                tier = getattr(core.QualityTier, "HIGH", None)
                mask_res = (
                    segmenter.segment(frame, clean_mgr.get_clean_plate(), tier)
                    if allow_read
                    else None
                )
                elapsed_s = (
                    float(now_ns - trigger_ns) / 1e9
                    if trigger_ns is not None
                    else 0.0
                )

                out_rgb, step_metrics = engine.step_and_render(
                    live_rgb=frame if allow_read else None,
                    clean_rgb=clean_mgr.get_clean_plate(),
                    soft_mask=mask_res.soft_mask if mask_res is not None else None,
                    edge_dist=mask_res.edge_distance if mask_res is not None else None,
                    dt=dt_s,
                    elapsed=elapsed_s,
                    allow_live_read=allow_read,
                )
                if sink is not None:
                    sink.send(out_rgb, now_ns)

                outside_total += int(getattr(step_metrics, "outside_mask_spawn_count", 0))
                if first_emission_ns is None and getattr(step_metrics, "emitted_this_frame", 0) > 0:
                    first_emission_ns = int(
                        getattr(step_metrics, "first_emission_timestamp_ns", now_ns) or now_ns
                    )
                    if trigger_ns is not None:
                        measured_latency_ms = float(first_emission_ns - trigger_ns) / 1e6

                output_frames.append(out_rgb)
                modes.append(state_machine.mode if hasattr(state_machine, "mode") else None)
                metrics_list.append(step_metrics)
                clock.advance_ns(dt_ns)
        finally:
            stats = sink.stats() if sink is not None else None
            if sink is not None:
                sink.close()

        elapsed_wall = max(time.perf_counter() - t_wall_start, 1e-6)
        return E2ERunResult(
            output_frames=output_frames,
            modes=modes,
            metrics=metrics_list,
            virtualcam_stats=stats,
            trigger_latency_ms=measured_latency_ms,
            outside_mask_spawn_total=outside_total,
            achieved_fps=float(len(output_frames)) / elapsed_wall,
        )
