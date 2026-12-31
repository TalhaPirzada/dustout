"""Image-derived snap-to-dust particle engine (vectorized NumPy/OpenCV reference backend).

How a frame is produced once the effect is triggered:

1. **Erosion order.** Every foreground pixel gets a dissolve threshold
   ``t_d = 0.9 * ((1 - spread) * edge_distance + spread * noise)``, optionally blended with a
   vertical sweep (style ``vertical_order``: top-first for drift, bottom-first for rising,
   so later dust starts where that style sends it; edges still go first), ``edge_distance``
   is 0 at the silhouette boundary and 1 at the deepest core, and ``noise`` is a
   seeded, spatially coherent field equalized to a uniform distribution. A pixel is
   eroded (replaced by the clean plate) once ``progress = elapsed / effect_duration``
   passes its threshold, so the silhouette dissolves edge-first, then inward; a larger
   ``disintegration_spread`` scatters erosion into the core earlier.
2. **Emission.** Pixels that cross their threshold this frame emit particles carrying
   the live pixel's colour (``particle_density`` x tier budget is the emission chance).
   Particles only ever spawn inside the foreground mask.
3. **Motion.** Each style has its own force model built on the wind vector
   ``(cos wind_direction, sin wind_direction)`` in screen space (y down, 270 deg = up),
   plus Gaussian turbulence.
4. **Fade.** A particle fades over ``fade_duration * U(0.55, 1)`` seconds of age, and a
   global tail fades all dust out within ``FADE_TAIL_FRACTION * fade_duration`` after the
   effect completes, so the output settles to the exact clean plate.
5. **Rendering.** Particles are splatted as ``particle_size`` px squares via dilation of a
   sparse point layer, then alpha-blended over the base frame.

``allow_live_read=False`` is a hard privacy gate: ``live_rgb`` is never read, the base
frame is the clean plate and no new particles are emitted.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import math
import threading
import time
from typing import Any

import cv2
import numpy as np

from dustout.core.config import EffectConfig
from dustout.core.types import DisintegrationStyle, ParticleMetrics, QualityTier
from dustout.segmentation.conditioning import compute_edge_distance, generate_coherent_noise

# Fraction of the progress range used by thresholds; the rest guarantees the whole
# silhouette is gone before the effect completes.
THRESHOLD_SPAN = 0.9
# Progress head-start so the first dust appears on the trigger frame itself.
ONSET_PROGRESS = 0.02
# After completion all dust fades out within this fraction of ``fade_duration``.
FADE_TAIL_FRACTION = 0.4
# Base probability that an eroding foreground pixel emits a particle (x density x budget).
SPAWN_PROBABILITY = 0.6
# Pixels above this soft-mask value count as halo and are replaced by the clean plate.
HALO_THRESHOLD = 0.02
FOREGROUND_THRESHOLD = 0.5

# Emission budget multiplier and particle-cap multiplier per quality tier.
TIER_BUDGET: dict[QualityTier, float] = {
    QualityTier.HIGH: 1.0,
    QualityTier.MEDIUM: 0.6,
    QualityTier.LOW: 0.35,
    QualityTier.CPU_FALLBACK: 0.5,
}
BASE_PARTICLE_CAP = 200_000

_MAX_DT_S = 0.25


@dataclass(frozen=True, slots=True)
class StyleDynamics:
    """Per-style motion model, in px/s (or px/s^2) at 480 px reference resolution.

    ``wind`` terms scale the unit wind vector times ``wind_intensity``; ``lift`` terms
    push upward (screen -y). ``radial_*`` launch particles away from the silhouette
    centroid. Velocities decay by ``exp(-drag * dt)``.
    """

    launch_wind: float
    launch_lift: float
    launch_jitter: float
    accel_wind: float
    accel_lift: float
    drag: float
    radial_speed: float = 0.0
    radial_speed_jitter: float = 0.0
    # Share of the dissolve order taken by a vertical sweep: > 0 dissolves top-first,
    # < 0 bottom-first, 0 is purely edge/noise driven.
    vertical_order: float = 0.0


STYLE_DYNAMICS: dict[DisintegrationStyle, StyleDynamics] = {
    DisintegrationStyle.SLOW_CINEMATIC_DRIFT: StyleDynamics(
        launch_wind=45.0, launch_lift=60.0, launch_jitter=12.0,
        accel_wind=20.0, accel_lift=50.0, drag=0.5, vertical_order=0.5,
    ),
    DisintegrationStyle.WIND_RIGHT: StyleDynamics(
        launch_wind=90.0, launch_lift=10.0, launch_jitter=15.0,
        accel_wind=160.0, accel_lift=5.0, drag=0.2,
    ),
    DisintegrationStyle.WIND_LEFT: StyleDynamics(
        launch_wind=90.0, launch_lift=10.0, launch_jitter=15.0,
        accel_wind=160.0, accel_lift=5.0, drag=0.2,
    ),
    DisintegrationStyle.RISING_UPWARD: StyleDynamics(
        launch_wind=15.0, launch_lift=70.0, launch_jitter=15.0,
        accel_wind=10.0, accel_lift=60.0, drag=0.3, vertical_order=-0.35,
    ),
    DisintegrationStyle.OUTWARD_EXPLOSION: StyleDynamics(
        launch_wind=20.0, launch_lift=0.0, launch_jitter=20.0,
        accel_wind=10.0, accel_lift=0.0, drag=1.6,
        radial_speed=170.0, radial_speed_jitter=150.0,
    ),
}
# The vertical sweep phases in over base thresholds [0, 1/VERTICAL_EDGE_RAMP].
VERTICAL_EDGE_RAMP = 4.0
# Gaussian turbulence acceleration per unit ``turbulence`` (px/s^2 at reference scale).
TURBULENCE_ACCEL = 220.0


class ParticleBackend(StrEnum):
    """Render backend reported in metrics."""

    METAL = "metal"
    OPENGL = "opengl"
    CPU = "cpu"


_BACKEND_ALIASES: dict[str, str] = {
    "auto": "auto",
    "metal": "metal",
    "opengl": "opengl",
    "gl": "opengl",
    "cpu": "cpu",
}


def _normalize_backend(preferred_backend: Any) -> str:
    if isinstance(preferred_backend, ParticleBackend):
        return preferred_backend.value
    if isinstance(preferred_backend, int) and not isinstance(preferred_backend, bool):
        mapping = {0: "auto", 1: "metal", 2: "opengl", 3: "cpu"}
        if preferred_backend not in mapping:
            raise ValueError(f"Unknown backend id {preferred_backend}")
        return mapping[preferred_backend]
    if not isinstance(preferred_backend, str):
        raise TypeError(f"preferred_backend must be str, got {type(preferred_backend).__name__}")
    key = preferred_backend.strip().lower()
    if key not in _BACKEND_ALIASES:
        raise ValueError(
            f"Unknown preferred_backend {preferred_backend!r}; expected one of "
            f"{sorted(_BACKEND_ALIASES)}"
        )
    return _BACKEND_ALIASES[key]


def _uniform_noise_field(height: int, width: int, seed: int) -> np.ndarray:
    """Coherent noise equalized to an (approximately) uniform [0, 1] distribution."""
    raw = generate_coherent_noise(height, width, seed, octaves=3, base_scale=max(8.0, min(height, width) / 10.0))
    u8 = np.clip(raw * 255.0 + 0.5, 0, 255).astype(np.uint8)
    eq = cv2.equalizeHist(u8)
    return eq.astype(np.float32) * np.float32(1.0 / 255.0)


class _ParticleState:
    """Structure-of-arrays particle storage with in-place compaction."""

    __slots__ = ("x", "y", "vx", "vy", "rgb", "birth", "life", "n")

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.x = np.empty(0, dtype=np.float32)
        self.y = np.empty(0, dtype=np.float32)
        self.vx = np.empty(0, dtype=np.float32)
        self.vy = np.empty(0, dtype=np.float32)
        self.rgb = np.empty((0, 3), dtype=np.uint8)
        self.birth = np.empty(0, dtype=np.float32)
        self.life = np.empty(0, dtype=np.float32)
        self.n = 0

    def keep(self, mask: np.ndarray) -> None:
        self.x = self.x[mask]
        self.y = self.y[mask]
        self.vx = self.vx[mask]
        self.vy = self.vy[mask]
        self.rgb = self.rgb[mask]
        self.birth = self.birth[mask]
        self.life = self.life[mask]
        self.n = int(self.x.shape[0])

    def append(
        self,
        x: np.ndarray,
        y: np.ndarray,
        vx: np.ndarray,
        vy: np.ndarray,
        rgb: np.ndarray,
        birth: np.ndarray,
        life: np.ndarray,
    ) -> None:
        self.x = np.concatenate((self.x, x))
        self.y = np.concatenate((self.y, y))
        self.vx = np.concatenate((self.vx, vx))
        self.vy = np.concatenate((self.vy, vy))
        self.rgb = np.concatenate((self.rgb, rgb))
        self.birth = np.concatenate((self.birth, birth))
        self.life = np.concatenate((self.life, life))
        self.n = int(self.x.shape[0])


class ParticleEngine:
    """Snap-to-dust particle engine; see the module docstring for the algorithm.

    ``step_and_render`` returns ``(out_rgb, ParticleMetrics)`` and is deterministic for a
    given ``seed`` and call sequence.
    """

    def __init__(
        self,
        width: int,
        height: int,
        seed: int = 42,
        preferred_backend: Any = "auto",
        config: EffectConfig | None = None,
        max_particles: int | None = None,
    ) -> None:
        if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
            raise ValueError(f"width must be a positive int, got {width!r}")
        if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
            raise ValueError(f"height must be a positive int, got {height!r}")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"seed must be a non-negative int, got {seed!r}")
        if max_particles is not None and (
            isinstance(max_particles, bool) or not isinstance(max_particles, int) or max_particles < 1
        ):
            raise ValueError(f"max_particles must be a positive int, got {max_particles!r}")

        self._width = width
        self._height = height
        self._seed = seed
        self._requested_backend = _normalize_backend(preferred_backend)
        # This reference backend renders on the CPU with vectorized NumPy/OpenCV. GPU
        # backends live in the native gf_engine; here every request resolves to CPU.
        self._backend = ParticleBackend.CPU
        self._tier = (
            QualityTier.CPU_FALLBACK if self._requested_backend == "cpu" else QualityTier.HIGH
        )
        self._max_particles = max_particles if max_particles is not None else BASE_PARTICLE_CAP
        self._config = config if config is not None else EffectConfig()
        if not isinstance(self._config, EffectConfig):
            raise TypeError(f"config must be EffectConfig, got {type(self._config).__name__}")

        self._lock = threading.RLock()
        self._scale = min(width, height) / 480.0
        self._noise = _uniform_noise_field(height, width, seed)
        self._threshold_noise: np.ndarray | None = None
        self._threshold_key: float | None = None

        self._particles = _ParticleState()
        self._trigger_count = 0
        self._rng = np.random.default_rng(seed)
        self._triggered = False
        self._t_trigger_s = 0.0
        self._prev_progress = -1.0
        self._first_emission_ns = 0
        self._origin_xy: tuple[float, float] | None = None
        self._last_elapsed = 0.0

    # ------------------------------------------------------------------ properties
    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def config(self) -> EffectConfig:
        with self._lock:
            return self._config

    @property
    def active_backend(self) -> ParticleBackend:
        return self._backend

    @property
    def requested_backend(self) -> str:
        return self._requested_backend

    @property
    def tier(self) -> QualityTier:
        with self._lock:
            return self._tier

    @property
    def is_triggered(self) -> bool:
        with self._lock:
            return self._triggered

    @property
    def active_particles(self) -> int:
        with self._lock:
            return self._particles.n

    @property
    def particle_cap(self) -> int:
        with self._lock:
            return max(1, int(self._max_particles * TIER_BUDGET[self._tier]))

    # ------------------------------------------------------------------ control
    def set_config(self, config: EffectConfig) -> None:
        """Apply a validated ``EffectConfig`` (takes effect on the next step)."""
        if not isinstance(config, EffectConfig):
            raise TypeError(f"config must be EffectConfig, got {type(config).__name__}")
        with self._lock:
            self._config = config.with_updates()

    def force_tier(self, tier: QualityTier | str | int) -> None:
        """Pin the quality tier, which scales emission and the particle cap."""
        if isinstance(tier, int) and not isinstance(tier, bool):
            resolved = QualityTier.from_c_tier(tier)
        else:
            resolved = QualityTier(tier)
        with self._lock:
            self._tier = resolved

    def trigger(self, t_trigger_sec: float = 0.0) -> None:
        """Start a disintegration at absolute time ``t_trigger_sec`` (seconds)."""
        t = float(t_trigger_sec)
        if not math.isfinite(t) or t < 0.0:
            raise ValueError(f"t_trigger_sec must be finite and >= 0, got {t_trigger_sec!r}")
        with self._lock:
            self._particles.clear()
            self._rng = np.random.default_rng([self._seed, self._trigger_count])
            self._trigger_count += 1
            self._triggered = True
            self._t_trigger_s = t
            self._prev_progress = -1.0
            self._first_emission_ns = 0
            self._origin_xy = None
            self._last_elapsed = 0.0

    def reset(self) -> None:
        """Cancel the effect and drop every particle immediately (interrupt-to-live)."""
        with self._lock:
            self._particles.clear()
            self._triggered = False
            self._t_trigger_s = 0.0
            self._prev_progress = -1.0
            self._first_emission_ns = 0
            self._origin_xy = None
            self._last_elapsed = 0.0

    # ------------------------------------------------------------------ validation
    def _check_rgb(self, arr: Any, name: str) -> np.ndarray:
        if not isinstance(arr, np.ndarray):
            raise TypeError(f"{name} must be numpy.ndarray, got {type(arr).__name__}")
        if arr.shape != (self._height, self._width, 3) or arr.dtype != np.uint8:
            raise ValueError(
                f"{name} must be uint8 ({self._height}, {self._width}, 3), got {arr.shape} {arr.dtype}"
            )
        return arr

    def _check_map(self, arr: Any, name: str) -> np.ndarray:
        if not isinstance(arr, np.ndarray):
            raise TypeError(f"{name} must be numpy.ndarray, got {type(arr).__name__}")
        if arr.shape != (self._height, self._width):
            raise ValueError(f"{name} must have shape ({self._height}, {self._width}), got {arr.shape}")
        out = arr if arr.dtype == np.float32 else arr.astype(np.float32)
        if not np.isfinite(out).all():
            out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)
        return out

    # ------------------------------------------------------------------ simulation
    def _vertical_ramp(self, vertical: float) -> np.ndarray | None:
        """Per-row ramp in [0, 1] that is 0 at the end of the frame that dissolves first."""
        if vertical == 0.0:
            return None
        if self._threshold_key != vertical or self._threshold_noise is None:
            ramp = (np.arange(self._height, dtype=np.float32) + 0.5) / np.float32(self._height)
            if vertical < 0.0:
                ramp = 1.0 - ramp
            self._threshold_noise = np.ascontiguousarray(ramp[:, None], dtype=np.float32)
            self._threshold_key = vertical
        return self._threshold_noise

    def _wind(self, cfg: EffectConfig) -> tuple[float, float]:
        theta = math.radians(cfg.wind_direction)
        return math.cos(theta) * cfg.wind_intensity, math.sin(theta) * cfg.wind_intensity

    def _initial_velocity(
        self, cfg: EffectConfig, x: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        n = x.shape[0]
        dyn = STYLE_DYNAMICS[cfg.style]
        wx, wy = self._wind(cfg)
        jitter = self._rng.standard_normal((2, n)).astype(np.float32) * np.float32(dyn.launch_jitter)
        vx = np.float32(wx * dyn.launch_wind) + jitter[0]
        vy = np.float32(wy * dyn.launch_wind - dyn.launch_lift) + jitter[1]
        if dyn.radial_speed > 0.0:
            ox, oy = self._origin_xy or (self._width / 2.0, self._height / 2.0)
            dx = x - np.float32(ox)
            dy = y - np.float32(oy)
            inv_norm = np.float32(1.0) / (np.sqrt(dx * dx + dy * dy) + np.float32(1e-3))
            speed = (dyn.radial_speed + dyn.radial_speed_jitter * self._rng.random(n)).astype(np.float32)
            vx += dx * inv_norm * speed
            vy += dy * inv_norm * speed
        s = np.float32(self._scale)
        return vx * s, vy * s

    def _integrate(self, cfg: EffectConfig, dt: float) -> None:
        p = self._particles
        if p.n == 0 or dt <= 0.0:
            return
        dyn = STYLE_DYNAMICS[cfg.style]
        wx, wy = self._wind(cfg)
        s = self._scale
        ax = (wx * dyn.accel_wind) * s * dt
        ay = (wy * dyn.accel_wind - dyn.accel_lift) * s * dt

        turb = self._rng.standard_normal((2, p.n)).astype(np.float32)
        turb_gain = np.float32(cfg.turbulence * TURBULENCE_ACCEL * s * dt)
        p.vx += np.float32(ax) + turb[0] * turb_gain
        p.vy += np.float32(ay) + turb[1] * turb_gain
        damp = np.float32(math.exp(-dyn.drag * dt))
        p.vx *= damp
        p.vy *= damp
        dt32 = np.float32(dt)
        p.x += p.vx * dt32
        p.y += p.vy * dt32

    def _cull(self, cfg: EffectConfig, elapsed: float) -> None:
        p = self._particles
        if p.n == 0:
            return
        kill_at = cfg.effect_duration + FADE_TAIL_FRACTION * cfg.fade_duration
        if elapsed >= kill_at:
            p.clear()
            return
        margin = np.float32(max(4.0, cfg.particle_size))
        alive = (elapsed - p.birth) < p.life
        alive &= (p.x > -margin) & (p.x < self._width + margin)
        alive &= (p.y > -margin) & (p.y < self._height + margin)
        if not alive.all():
            p.keep(alive)

    def _emit(
        self,
        cfg: EffectConfig,
        live: np.ndarray,
        soft: np.ndarray,
        newly: np.ndarray,
        elapsed: float,
    ) -> tuple[int, int]:
        """Spawn particles from newly eroded foreground pixels; returns (emitted, outside)."""
        idx = np.flatnonzero(newly)
        if idx.size == 0:
            return 0, 0
        prob = cfg.particle_density * SPAWN_PROBABILITY * TIER_BUDGET[self._tier]
        idx = idx[self._rng.random(idx.size) < prob]
        room = max(0, self.particle_cap - self._particles.n)
        if idx.size > room:
            idx = idx[:room]
        if idx.size == 0:
            return 0, 0

        soft_flat = soft.reshape(-1)
        outside = int(np.count_nonzero(soft_flat[idx] < FOREGROUND_THRESHOLD))
        if outside:
            # Never spawn outside the mask; the count is reported for diagnostics.
            idx = idx[soft_flat[idx] >= FOREGROUND_THRESHOLD]
            if idx.size == 0:
                return 0, outside

        n = idx.size
        x = (idx % self._width).astype(np.float32) + (self._rng.random(n, dtype=np.float32) - 0.5)
        y = (idx // self._width).astype(np.float32) + (self._rng.random(n, dtype=np.float32) - 0.5)
        rgb = live.reshape(-1, 3)[idx].copy()
        vx, vy = self._initial_velocity(cfg, x, y)
        life = (cfg.fade_duration * (0.55 + 0.45 * self._rng.random(n))).astype(np.float32)
        birth = np.full(n, elapsed, dtype=np.float32)
        self._particles.append(x, y, vx, vy, rgb, birth, life)
        return n, outside

    # ------------------------------------------------------------------ rendering
    def _render_particles(self, cfg: EffectConfig, out: np.ndarray, elapsed: float) -> None:
        p = self._particles
        if p.n == 0:
            return
        age = np.maximum(np.float32(elapsed) - p.birth, 0.0)
        alpha = np.clip(1.0 - age / p.life, 0.0, 1.0) ** np.float32(0.8)
        if elapsed > cfg.effect_duration:
            tail = FADE_TAIL_FRACTION * cfg.fade_duration
            alpha *= np.float32(max(0.0, 1.0 - (elapsed - cfg.effect_duration) / tail))
        a8 = np.rint(alpha * 255.0).astype(np.uint8)

        xi = np.rint(p.x).astype(np.int32)
        yi = np.rint(p.y).astype(np.int32)
        visible = (a8 > 0) & (xi >= 0) & (xi < self._width) & (yi >= 0) & (yi < self._height)
        if not visible.any():
            return
        xi, yi, a8, rgb = xi[visible], yi[visible], a8[visible], p.rgb[visible]

        k = max(1, int(round(cfg.particle_size)))
        r_lo = (k - 1) // 2
        r_hi = k // 2
        x0 = max(0, int(xi.min()) - r_hi)
        x1 = min(self._width, int(xi.max()) + r_lo + 1)
        y0 = max(0, int(yi.min()) - r_hi)
        y1 = min(self._height, int(yi.max()) + r_lo + 1)

        roi_h, roi_w = y1 - y0, x1 - x0
        color = np.zeros((roi_h, roi_w, 3), dtype=np.uint8)
        alpha_layer = np.zeros((roi_h, roi_w), dtype=np.uint8)
        # Draw older particles first so younger (brighter) ones win shared pixels.
        color[yi - y0, xi - x0] = rgb
        alpha_layer[yi - y0, xi - x0] = a8
        if k > 1:
            kernel = np.ones((k, k), dtype=np.uint8)
            color = cv2.dilate(color, kernel)
            alpha_layer = cv2.dilate(alpha_layer, kernel)

        roi = out[y0:y1, x0:x1]
        w2 = alpha_layer.astype(np.float32) * np.float32(1.0 / 255.0)
        w1 = np.float32(1.0) - w2
        roi[...] = cv2.blendLinear(roi, color, w1, w2)

    # ------------------------------------------------------------------ main entry
    def step_and_render(
        self,
        live_rgb: np.ndarray | None,
        clean_rgb: np.ndarray | None,
        soft_mask: np.ndarray | None = None,
        edge_dist: np.ndarray | None = None,
        dt: float = 1.0 / 30.0,
        elapsed: float = 0.0,
        allow_live_read: bool = True,
    ) -> tuple[np.ndarray, ParticleMetrics]:
        """Advance the simulation by ``dt`` and render the output frame.

        ``elapsed`` is seconds since the trigger. When ``allow_live_read`` is False,
        ``live_rgb`` is ignored entirely and ``clean_rgb`` is required.
        """
        t0 = time.perf_counter()
        dt_f = float(dt)
        el = float(elapsed)
        if not math.isfinite(dt_f) or dt_f < 0.0:
            raise ValueError(f"dt must be finite and >= 0, got {dt!r}")
        if not math.isfinite(el):
            raise ValueError(f"elapsed must be finite, got {elapsed!r}")
        el = max(0.0, el)
        dt_f = min(dt_f, _MAX_DT_S)
        allow = bool(allow_live_read)

        clean = self._check_rgb(clean_rgb, "clean_rgb") if clean_rgb is not None else None
        live = None
        if allow and live_rgb is not None:
            live = self._check_rgb(live_rgb, "live_rgb")

        with self._lock:
            cfg = self._config
            if live is not None:
                out = live.copy()
            elif clean is not None:
                out = clean.copy()
            elif allow:
                raise ValueError("live_rgb or clean_rgb is required to render a frame")
            else:
                raise ValueError("clean_rgb is required when allow_live_read is False")

            emitted = 0
            outside = 0
            if self._triggered:
                self._integrate(cfg, dt_f)
                self._cull(cfg, el)

                if live is not None and clean is not None and soft_mask is not None:
                    soft = self._check_map(soft_mask, "soft_mask")
                    if edge_dist is not None:
                        edge = self._check_map(edge_dist, "edge_dist")
                    else:
                        edge = compute_edge_distance((soft >= FOREGROUND_THRESHOLD).astype(np.uint8))
                    emitted, outside = self._erode_and_emit(cfg, live, clean, soft, edge, el, out)

                self._render_particles(cfg, out, el)
                self._last_elapsed = el

            render_ms = (time.perf_counter() - t0) * 1000.0
            metrics = ParticleMetrics(
                active_particles=self._particles.n,
                emitted_this_frame=emitted,
                outside_mask_spawn_count=outside,
                render_ms=render_ms,
                active_backend=self._backend.value,
                degradation_tier=self._tier,
                first_emission_timestamp_ns=self._first_emission_ns,
            )
        return out, metrics

    def _erode_and_emit(
        self,
        cfg: EffectConfig,
        live: np.ndarray,
        clean: np.ndarray,
        soft: np.ndarray,
        edge: np.ndarray,
        elapsed: float,
        out: np.ndarray,
    ) -> tuple[int, int]:
        spread = cfg.disintegration_spread
        progress = elapsed / cfg.effect_duration + ONSET_PROGRESS
        base = edge * np.float32(1.0 - spread)
        base += self._noise * np.float32(spread)
        vertical = STYLE_DYNAMICS[cfg.style].vertical_order
        ramp = self._vertical_ramp(vertical)
        if ramp is None:
            thresholds = base * np.float32(THRESHOLD_SPAN)
        else:
            # Silhouette edges (small base) still dissolve first everywhere; the interior
            # is ordered partly by a vertical sweep toward where this style's dust flies.
            v = abs(vertical)
            sweep = np.minimum(base * np.float32(VERTICAL_EDGE_RAMP), np.float32(1.0)) * ramp
            thresholds = (base * np.float32(1.0 - v) + sweep * np.float32(v)) * np.float32(THRESHOLD_SPAN)

        below = thresholds < np.float32(progress)
        eroded = below & (soft > np.float32(HALO_THRESHOLD))
        np.copyto(out, clean, where=eroded[..., None])

        fg = soft >= np.float32(FOREGROUND_THRESHOLD)
        if self._origin_xy is None:
            moments = cv2.moments(fg.view(np.uint8), binaryImage=True)
            if moments["m00"] > 0:
                self._origin_xy = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
        newly = fg & below
        if self._prev_progress > 0.0:
            newly &= thresholds >= np.float32(self._prev_progress)
        self._prev_progress = progress

        emitted, outside = self._emit(cfg, live, soft, newly, elapsed)
        if emitted and not self._first_emission_ns:
            self._first_emission_ns = int(round((self._t_trigger_s + elapsed) * 1e9))
        return emitted, outside


class CpuFallbackParticleEngine(ParticleEngine):
    """ParticleEngine pinned to the CPU backend and CPU_FALLBACK quality tier."""

    def __init__(
        self,
        width: int,
        height: int,
        seed: int = 42,
        preferred_backend: Any = "cpu",
        config: EffectConfig | None = None,
        max_particles: int | None = None,
    ) -> None:
        del preferred_backend
        super().__init__(
            width,
            height,
            seed=seed,
            preferred_backend="cpu",
            config=config,
            max_particles=max_particles,
        )


__all__ = [
    "BASE_PARTICLE_CAP",
    "CpuFallbackParticleEngine",
    "FADE_TAIL_FRACTION",
    "ParticleBackend",
    "ParticleEngine",
    "STYLE_DYNAMICS",
    "StyleDynamics",
    "TIER_BUDGET",
]
