"""Snap-to-dust particle engine and hardware degradation monitor (Milestone M4)."""

from dustout.particles.degradation import HardwareDegradationMonitor
from dustout.particles.engine import (
    BASE_PARTICLE_CAP,
    FADE_TAIL_FRACTION,
    STYLE_DYNAMICS,
    TIER_BUDGET,
    CpuFallbackParticleEngine,
    ParticleBackend,
    ParticleEngine,
    StyleDynamics,
)

__all__ = [
    "BASE_PARTICLE_CAP",
    "CpuFallbackParticleEngine",
    "FADE_TAIL_FRACTION",
    "HardwareDegradationMonitor",
    "ParticleBackend",
    "ParticleEngine",
    "STYLE_DYNAMICS",
    "StyleDynamics",
    "TIER_BUDGET",
]
