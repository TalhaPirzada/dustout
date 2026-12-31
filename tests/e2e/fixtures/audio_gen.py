"""Deterministic physical-acoustic audio fixture generators (pure NumPy + stdlib wave)."""

from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Sequence

import numpy as np


def _fft_bandpass(
    samples: np.ndarray,
    sample_rate: int,
    low_hz: float,
    high_hz: float,
) -> np.ndarray:
    """Zero-phase FFT bandpass filter with 5% raised-cosine edge tapers in NumPy."""
    n = len(samples)
    if n == 0:
        return samples.astype(np.float32)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate))
    spec = np.fft.rfft(samples.astype(np.float64))
    bw = max(high_hz - low_hz, 1.0)
    edge = 0.05 * bw
    taper = np.zeros_like(freqs, dtype=np.float64)
    in_band = (freqs >= low_hz) & (freqs <= high_hz)
    taper[in_band] = 1.0
    if edge > 0.0:
        lo_ramp = (freqs >= low_hz) & (freqs < low_hz + edge)
        hi_ramp = (freqs > high_hz - edge) & (freqs <= high_hz)
        if np.any(lo_ramp):
            u_lo = (freqs[lo_ramp] - low_hz) / edge
            taper[lo_ramp] = 0.5 * (1.0 - np.cos(math.pi * u_lo))
        if np.any(hi_ramp):
            u_hi = (high_hz - freqs[hi_ramp]) / edge
            taper[hi_ramp] = 0.5 * (1.0 - np.cos(math.pi * u_hi))
    spec *= taper
    return np.fft.irfft(spec, n=n).astype(np.float32)


def write_wav_i16(
    path: Path,
    samples_f32: np.ndarray,
    sample_rate: int = 48000,
) -> Path:
    """Write mono float32 samples in [-1, 1] to a 16-bit PCM WAV file."""
    if sample_rate < 8000:
        raise ValueError(f"sample_rate must be >= 8000, got {sample_rate}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples_f32, dtype=np.float32).reshape(-1)
    pcm_i16 = np.rint(np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm_i16.tobytes())
    return path


def generate_snap_samples(
    sample_rate: int = 48000,
    duration_s: float = 2.0,
    snap_times_s: Sequence[float] = (0.5,),
    amplitude: float = 0.85,
    seed: int = 42,
) -> np.ndarray:
    """Generate finger-snap transient samples (1.5-8 kHz cavity pop, <100 ms decay)."""
    if duration_s <= 0.0:
        raise ValueError(f"duration_s must be > 0, got {duration_s}")
    n_total = int(round(duration_s * sample_rate))
    out = np.zeros(n_total, dtype=np.float32)
    rng = np.random.default_rng(seed)

    win_len = int(round(0.11 * sample_rate))
    tau = np.arange(win_len, dtype=np.float64) / float(sample_rate)

    for idx, t0 in enumerate(snap_times_s):
        start = int(round(float(t0) * sample_rate))
        if start < 0 or start >= n_total:
            continue
        end = min(n_total, start + win_len)
        m = end - start
        t_local = tau[:m]

        # Sharp broadband micro-impulse filtered to 1.5-8.0 kHz
        raw_noise = rng.standard_normal(m)
        imp = _fft_bandpass(raw_noise, sample_rate, 1500.0, 8000.0).astype(np.float64)
        imp *= np.exp(-t_local / 0.0032)

        # Resonant finger-palm cavity pop modes (2.3-5.2 kHz)
        jitter = rng.uniform(0.95, 1.05, size=3)
        phases = rng.uniform(0.0, 2.0 * math.pi, size=3)
        freqs = np.array([2350.0, 3480.0, 5150.0]) * jitter
        weights = np.array([0.55, 0.35, 0.22])
        pop = np.zeros(m, dtype=np.float64)
        for f, w, ph in zip(freqs, weights, phases):
            pop += w * np.sin(2.0 * math.pi * f * t_local + ph)
        attack_env = 1.0 - np.exp(-t_local / 0.00035)
        decay_env = np.exp(-t_local / 0.013)
        pop *= attack_env * decay_env

        snap_seg = 0.70 * imp + 0.85 * pop
        peak = float(np.max(np.abs(snap_seg)))
        if peak > 1e-8:
            snap_seg = snap_seg * (float(amplitude) / peak)
        out[start:end] += snap_seg.astype(np.float32)

    return np.clip(out, -1.0, 1.0).astype(np.float32)


def generate_snap_wav(
    path: Path,
    sample_rate: int = 48000,
    duration_s: float = 2.0,
    snap_times_s: Sequence[float] = (0.5,),
    amplitude: float = 0.85,
    seed: int = 42,
) -> Path:
    samples = generate_snap_samples(
        sample_rate=sample_rate,
        duration_s=duration_s,
        snap_times_s=snap_times_s,
        amplitude=amplitude,
        seed=seed,
    )
    return write_wav_i16(path, samples, sample_rate=sample_rate)


def generate_keyboard_typing_samples(
    sample_rate: int = 48000,
    duration_s: float = 3.0,
    key_rate_hz: float = 6.0,
    amplitude: float = 0.45,
    seed: int = 42,
) -> np.ndarray:
    """Generate mechanical/laptop keystroke double-impulse + housing thock transients."""
    if duration_s <= 0.0:
        raise ValueError(f"duration_s must be > 0, got {duration_s}")
    if key_rate_hz <= 0.0:
        raise ValueError(f"key_rate_hz must be > 0, got {key_rate_hz}")

    n_total = int(round(duration_s * sample_rate))
    out = np.zeros(n_total, dtype=np.float32)
    rng = np.random.default_rng(seed)

    win_len = int(round(0.06 * sample_rate))
    tau = np.arange(win_len, dtype=np.float64) / float(sample_rate)

    t_cursor = 0.08
    mean_dt = 1.0 / float(key_rate_hz)
    while t_cursor < duration_s - 0.05:
        start = int(round(t_cursor * sample_rate))
        end = min(n_total, start + win_len)
        m = end - start
        t_local = tau[:m]

        # 1. Actuation click + low-mid housing thock
        click1 = _fft_bandpass(rng.standard_normal(m), sample_rate, 2500.0, 6000.0).astype(
            np.float64
        ) * np.exp(-t_local / 0.0025)
        thock1 = (
            0.75 * np.sin(2.0 * math.pi * 350.0 * t_local)
            + 0.45 * np.sin(2.0 * math.pi * 780.0 * t_local)
        ) * np.exp(-t_local / 0.009)

        # 2. Bottom-out click ~10 ms later
        offset = int(round(0.010 * sample_rate))
        click2 = np.zeros(m, dtype=np.float64)
        thock2 = np.zeros(m, dtype=np.float64)
        if offset < m:
            t2 = tau[: m - offset]
            click2[offset:] = _fft_bandpass(
                rng.standard_normal(m - offset), sample_rate, 2000.0, 5500.0
            ).astype(np.float64) * np.exp(-t2 / 0.003)
            thock2[offset:] = (
                0.85 * np.sin(2.0 * math.pi * 420.0 * t2) * np.exp(-t2 / 0.011)
            )

        key_sig = 0.45 * (click1 + click2) + 0.85 * (thock1 + thock2)
        key_gain = rng.uniform(0.75, 1.05)
        out[start:end] += (key_gain * key_sig).astype(np.float32)

        t_cursor += mean_dt * float(rng.uniform(0.75, 1.25))

    peak = float(np.max(np.abs(out)))
    if peak > 1e-8:
        out = out * (float(amplitude) / peak)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def generate_keyboard_typing_wav(
    path: Path,
    sample_rate: int = 48000,
    duration_s: float = 3.0,
    key_rate_hz: float = 6.0,
    amplitude: float = 0.45,
    seed: int = 42,
) -> Path:
    samples = generate_keyboard_typing_samples(
        sample_rate=sample_rate,
        duration_s=duration_s,
        key_rate_hz=key_rate_hz,
        amplitude=amplitude,
        seed=seed,
    )
    return write_wav_i16(path, samples, sample_rate=sample_rate)


def generate_fan_noise_samples(
    sample_rate: int = 48000,
    duration_s: float = 3.0,
    amplitude: float = 0.18,
    seed: int = 42,
) -> np.ndarray:
    """Generate steady stationary 1/f pink fan noise + low-frequency motor hum."""
    if duration_s <= 0.0:
        raise ValueError(f"duration_s must be > 0, got {duration_s}")
    n_total = int(round(duration_s * sample_rate))
    rng = np.random.default_rng(seed)

    white = rng.standard_normal(n_total)
    freqs = np.fft.rfftfreq(n_total, d=1.0 / float(sample_rate))
    spec = np.fft.rfft(white)
    pink_scale = np.where(freqs >= 35.0, 1.0 / np.sqrt(np.maximum(freqs, 20.0)), 0.0)
    pink = np.fft.irfft(spec * pink_scale, n=n_total)

    t = np.arange(n_total, dtype=np.float64) / float(sample_rate)
    hum = 0.08 * np.sin(2.0 * math.pi * 120.0 * t) + 0.04 * np.sin(
        2.0 * math.pi * 240.0 * t
    )

    sig = pink / max(float(np.std(pink)), 1e-8) * 0.32 + hum
    peak = float(np.max(np.abs(sig)))
    if peak > 1e-8:
        sig = sig * (float(amplitude) / peak)
    return np.clip(sig, -1.0, 1.0).astype(np.float32)


def generate_fan_noise_wav(
    path: Path,
    sample_rate: int = 48000,
    duration_s: float = 3.0,
    amplitude: float = 0.18,
    seed: int = 42,
) -> Path:
    samples = generate_fan_noise_samples(
        sample_rate=sample_rate,
        duration_s=duration_s,
        amplitude=amplitude,
        seed=seed,
    )
    return write_wav_i16(path, samples, sample_rate=sample_rate)


def generate_speech_samples(
    sample_rate: int = 48000,
    duration_s: float = 3.0,
    amplitude: float = 0.35,
    seed: int = 42,
) -> np.ndarray:
    """Generate modulated harmonic formant speech (100 Hz - 3 kHz) with syllabic AM."""
    if duration_s <= 0.0:
        raise ValueError(f"duration_s must be > 0, got {duration_s}")
    n_total = int(round(duration_s * sample_rate))
    rng = np.random.default_rng(seed)
    t = np.arange(n_total, dtype=np.float64) / float(sample_rate)

    # Time-varying fundamental pitch f0(t) ~ 132 +- 18 Hz
    f0 = 132.0 + 18.0 * np.sin(2.0 * math.pi * 0.7 * t + rng.uniform(0.0, 1.0))
    phase0 = np.cumsum(2.0 * math.pi * f0 / float(sample_rate))

    # Time-varying formant centers
    f1 = 520.0 + 120.0 * np.sin(2.0 * math.pi * 1.3 * t)
    f2 = 1450.0 + 350.0 * np.sin(2.0 * math.pi * 0.9 * t)
    f3 = 2550.0

    voiced = np.zeros(n_total, dtype=np.float64)
    for k in range(1, 22):
        fk = k * f0
        # Spectral weighting by nearest formant resonances + rolloff
        w_f1 = np.exp(-0.5 * ((fk - f1) / 140.0) ** 2)
        w_f2 = 0.75 * np.exp(-0.5 * ((fk - f2) / 220.0) ** 2)
        w_f3 = 0.40 * np.exp(-0.5 * ((fk - f3) / 300.0) ** 2)
        gain = (1.0 / (k**0.85)) * (0.15 + w_f1 + w_f2 + w_f3)
        voiced += gain * np.sin(k * phase0)

    # Subtle unvoiced fricative breathiness in 1.2-3.0 kHz
    breath = _fft_bandpass(rng.standard_normal(n_total), sample_rate, 1200.0, 2900.0)
    raw = voiced + 0.04 * breath.astype(np.float64)
    raw = _fft_bandpass(raw, sample_rate, 100.0, 3000.0).astype(np.float64)

    # Syllabic amplitude envelope (~4.2 Hz)
    syllabic_env = (0.5 + 0.5 * np.sin(2.0 * math.pi * 4.2 * t)) ** 2
    sig = raw * (0.15 + 0.85 * syllabic_env)

    peak = float(np.max(np.abs(sig)))
    if peak > 1e-8:
        sig = sig * (float(amplitude) / peak)
    return np.clip(sig, -1.0, 1.0).astype(np.float32)


def generate_speech_wav(
    path: Path,
    sample_rate: int = 48000,
    duration_s: float = 3.0,
    amplitude: float = 0.35,
    seed: int = 42,
) -> Path:
    samples = generate_speech_samples(
        sample_rate=sample_rate,
        duration_s=duration_s,
        amplitude=amplitude,
        seed=seed,
    )
    return write_wav_i16(path, samples, sample_rate=sample_rate)


def generate_mixed_meeting_samples(
    sample_rate: int = 48000,
    duration_s: float = 5.0,
    snap_times_s: Sequence[float] = (1.5, 3.8),
    fan_amplitude: float = 0.10,
    typing_amplitude: float = 0.22,
    speech_amplitude: float = 0.25,
    snap_amplitude: float = 0.85,
    seed: int = 42,
) -> np.ndarray:
    """Generate combined meeting audio (fan + typing + speech + isolated finger snaps)."""
    fan = generate_fan_noise_samples(
        sample_rate=sample_rate,
        duration_s=duration_s,
        amplitude=fan_amplitude,
        seed=seed + 1,
    )
    typing = generate_keyboard_typing_samples(
        sample_rate=sample_rate,
        duration_s=duration_s,
        key_rate_hz=6.0,
        amplitude=typing_amplitude,
        seed=seed + 2,
    )
    speech = generate_speech_samples(
        sample_rate=sample_rate,
        duration_s=duration_s,
        amplitude=speech_amplitude,
        seed=seed + 3,
    )
    snaps = generate_snap_samples(
        sample_rate=sample_rate,
        duration_s=duration_s,
        snap_times_s=snap_times_s,
        amplitude=snap_amplitude,
        seed=seed + 4,
    )
    mixed = (fan + typing + speech + snaps).astype(np.float64)
    # Soft limit only above 0.95 so snap transients retain sharp crest factor
    over = np.abs(mixed) > 0.95
    mixed = np.where(
        over,
        np.sign(mixed) * (0.95 + 0.04 * np.tanh((np.abs(mixed) - 0.95) / 0.04)),
        mixed,
    )
    return np.clip(mixed, -1.0, 1.0).astype(np.float32)


def generate_mixed_meeting_wav(
    path: Path,
    sample_rate: int = 48000,
    duration_s: float = 5.0,
    snap_times_s: Sequence[float] = (1.5, 3.8),
    fan_amplitude: float = 0.10,
    typing_amplitude: float = 0.22,
    speech_amplitude: float = 0.25,
    snap_amplitude: float = 0.85,
    seed: int = 42,
) -> Path:
    samples = generate_mixed_meeting_samples(
        sample_rate=sample_rate,
        duration_s=duration_s,
        snap_times_s=snap_times_s,
        fan_amplitude=fan_amplitude,
        typing_amplitude=typing_amplitude,
        speech_amplitude=speech_amplitude,
        snap_amplitude=snap_amplitude,
        seed=seed,
    )
    return write_wav_i16(path, samples, sample_rate=sample_rate)
