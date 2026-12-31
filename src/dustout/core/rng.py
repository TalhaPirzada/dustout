"""Deterministic seeded PRNG built on NumPy PCG64."""

from __future__ import annotations

from typing import Any

import numpy as np


def _validate_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be int, got {type(seed).__name__}")
    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")
    return seed


class SeededRNG:
    """Bit-exact deterministic PRNG wrapper using ``np.random.PCG64``."""

    def __init__(self, seed: int = 42) -> None:
        self._seed = _validate_seed(seed)
        self._generator = np.random.Generator(np.random.PCG64(self._seed))

    @property
    def seed(self) -> int:
        return self._seed

    def uniform(
        self,
        low: float = 0.0,
        high: float = 1.0,
        size: int | tuple[int, ...] | None = None,
        dtype: Any = np.float32,
    ) -> np.ndarray | float:
        """Sample uniform random numbers; casts array output to ``dtype``."""
        raw = self._generator.uniform(low=low, high=high, size=size)
        if size is None:
            return float(raw)
        return np.asarray(raw, dtype=dtype)

    def normal(
        self,
        loc: float = 0.0,
        scale: float = 1.0,
        size: int | tuple[int, ...] | None = None,
        dtype: Any = np.float32,
    ) -> np.ndarray | float:
        """Sample normal random numbers; casts array output to ``dtype``."""
        raw = self._generator.normal(loc=loc, scale=scale, size=size)
        if size is None:
            return float(raw)
        return np.asarray(raw, dtype=dtype)

    def integers(
        self,
        low: int,
        high: int | None = None,
        size: int | tuple[int, ...] | None = None,
        dtype: Any = np.int64,
    ) -> np.ndarray | int:
        """Sample discrete uniform integers in ``[low, high)``."""
        res = self._generator.integers(low=low, high=high, size=size, dtype=dtype)
        if size is None:
            return int(res)
        return res

    def choice(
        self,
        a: int | np.ndarray,
        size: int | tuple[int, ...] | None = None,
        replace: bool = True,
        p: np.ndarray | None = None,
    ) -> Any:
        """Sample elements from ``a`` deterministically."""
        return self._generator.choice(a, size=size, replace=replace, p=p)

    def spawn_child(self, stream_id: int) -> SeededRNG:
        """Create an independent deterministic child RNG for subsystem ``stream_id``."""
        if isinstance(stream_id, bool) or not isinstance(stream_id, int):
            raise TypeError(f"stream_id must be int, got {type(stream_id).__name__}")
        if stream_id < 0:
            raise ValueError(f"stream_id must be >= 0, got {stream_id}")
        seq = np.random.SeedSequence([self._seed, stream_id])
        child = SeededRNG.__new__(SeededRNG)
        child._seed = self._seed
        child._generator = np.random.Generator(np.random.PCG64(seq))
        return child

    def reset(self, seed: int | None = None) -> None:
        """Reset generator state to ``seed`` (or the existing seed if ``None``)."""
        if seed is not None:
            self._seed = _validate_seed(seed)
        self._generator = np.random.Generator(np.random.PCG64(self._seed))


__all__ = ["SeededRNG"]
