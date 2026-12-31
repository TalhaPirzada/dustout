"""Zero-persistence local circular-buffer DSP finger-snap detector."""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading
import time

import numpy as np

from dustout.core.clock import Clock
from dustout.core.config import EffectConfig


@dataclass(frozen=True, slots=True)
class SnapEvent:
    """Detected acoustic finger-snap transient event."""

    timestamp_ns: int
    onset_timestamp_ns: int
    detection_latency_ms: float
    confidence: float
    peak_amplitude: float
    snr: float
    hi_lo_ratio: float
    tonality: float
    spectral_flux: float
    sample_rate: int


@dataclass(slots=True)
class _PendingCandidate:
    onset_ns: int
    peak_e: float
    peak_amplitude: float
    peak_sample: int
    snr: float
    hi_lo_ratio: float
    tonality: float
    spectral_flux: float
    min_e: float
    hops_after_peak: int = 0


def _validate_sensitivity(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"snap_sensitivity must be float, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(f"snap_sensitivity must be finite and in [0.0, 1.0], got {value!r}")
    return val


def _validate_enabled(value: bool) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"snap_enabled must be bool, got {type(value).__name__}")
    return value


class SnapDetector:
    """Privacy-friendly RAM-only DSP finger-snap detector with distractor rejection."""

    def __init__(
        self,
        sensitivity: float = 0.5,
        enabled: bool = True,
        cooldown_ms: float = 600.0,
        clock: Clock | None = None,
        config: EffectConfig | None = None,
    ) -> None:
        if config is not None:
            sensitivity = config.snap_sensitivity
            enabled = config.snap_enabled
        if isinstance(cooldown_ms, bool) or not isinstance(cooldown_ms, (int, float)):
            raise TypeError("cooldown_ms must be numeric")
        if not math.isfinite(float(cooldown_ms)) or float(cooldown_ms) < 0.0:
            raise ValueError(f"cooldown_ms must be >= 0, got {cooldown_ms!r}")

        self._lock = threading.Lock()
        self._sensitivity = _validate_sensitivity(sensitivity)
        self._enabled = _validate_enabled(enabled)
        self._cooldown_ns = round(float(cooldown_ms) * 1_000_000.0)
        self._clock = clock

        self._sample_rate: int | None = None
        self._frame_len = 0
        self._hop_len = 0
        self._nfft = 0

        # Pre-allocated circular RAM buffers (allocated once per sample_rate)
        self._in_ring = np.zeros(0, dtype=np.float32)
        self._in_cap = 0
        self._read_idx = 0
        self._write_idx = 0
        self._avail = 0
        self._total_samples_pushed = 0

        self._rms_ring_120ms = np.zeros(0, dtype=np.float32)
        self._rms_cap = 0
        self._rms_idx = 0

        self._frame_buf = np.zeros(0, dtype=np.float64)
        self._center_buf = np.zeros(0, dtype=np.float64)
        self._tail_buf = np.zeros(0, dtype=np.float64)
        self._win = np.zeros(0, dtype=np.float64)
        self._sqrt_win_norm = 1.0

        self._freqs = np.zeros(0, dtype=np.float64)
        self._lo_mask = np.zeros(0, dtype=bool)
        self._midlo_mask = np.zeros(0, dtype=bool)
        self._snap_mask = np.zeros(0, dtype=bool)
        self._cav_res_mask = np.zeros(0, dtype=bool)
        self._hi_ext_mask = np.zeros(0, dtype=bool)
        self._hi58_mask = np.zeros(0, dtype=bool)
        self._hi4_mask = np.zeros(0, dtype=bool)
        self._lo4_mask = np.zeros(0, dtype=bool)
        self._has_hi_ext = False

        self._prev_mag = np.zeros(0, dtype=np.float64)
        self._prev2_mag = np.zeros(0, dtype=np.float64)
        self._ema_snap = 1e-6
        self._hop_count = 0
        self._last_trigger_ns = -self._cooldown_ns
        self._suppress_until_ns = 0
        self._pending: _PendingCandidate | None = None
        self._stream_origin_ns: int | None = None

    @property
    def sensitivity(self) -> float:
        with self._lock:
            return self._sensitivity

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def set_sensitivity(self, value: float) -> None:
        validated = _validate_sensitivity(value)
        with self._lock:
            self._sensitivity = validated

    def set_enabled(self, flag: bool) -> None:
        validated = _validate_enabled(flag)
        with self._lock:
            self._enabled = validated
            if not validated:
                self._pending = None

    def reset(self) -> None:
        """Reset all circular buffers and adaptive DSP state in RAM."""
        with self._lock:
            if self._in_ring.size > 0:
                self._in_ring.fill(0.0)
            if self._rms_ring_120ms.size > 0:
                self._rms_ring_120ms.fill(0.0)
            if self._prev_mag.size > 0:
                self._prev_mag.fill(0.0)
            if self._prev2_mag.size > 0:
                self._prev2_mag.fill(0.0)
            self._read_idx = 0
            self._write_idx = 0
            self._avail = 0
            self._total_samples_pushed = 0
            self._rms_idx = 0
            self._ema_snap = 1e-6
            self._hop_count = 0
            self._last_trigger_ns = -self._cooldown_ns
            self._suppress_until_ns = 0
            self._pending = None
            self._stream_origin_ns = None

    def _init_geometry(self, sr: int) -> None:
        self._sample_rate = sr
        self._frame_len = max(64, int(round(0.020 * sr)))
        self._hop_len = max(32, int(round(0.010 * sr)))
        self._nfft = 1024 if sr <= 24000 else 2048

        self._in_cap = max(4096, int(round(0.500 * sr)))
        self._in_ring = np.zeros(self._in_cap, dtype=np.float32)
        self._read_idx = 0
        self._write_idx = 0
        self._avail = 0
        self._total_samples_pushed = 0

        self._rms_cap = max(self._frame_len, int(round(0.120 * sr)))
        self._rms_ring_120ms = np.zeros(self._rms_cap, dtype=np.float32)
        self._rms_idx = 0

        self._frame_buf = np.zeros(self._frame_len, dtype=np.float64)
        self._center_buf = np.zeros(self._frame_len, dtype=np.float64)
        self._tail_buf = np.zeros(max(16, int(round(0.018 * sr))), dtype=np.float64)
        self._win = np.hanning(self._frame_len).astype(np.float64)
        self._sqrt_win_norm = max(float(np.sum(self._win)), 1e-12)

        freqs = np.fft.rfftfreq(self._nfft, d=1.0 / float(sr))
        self._freqs = freqs
        snap_hi = 6800.0 if sr >= 32000 else 0.47 * sr
        cav_hi = min(5800.0, 0.45 * sr)
        hi_top = min(12000.0, 0.48 * sr)
        self._lo_mask = (freqs >= 50.0) & (freqs <= 600.0)
        self._midlo_mask = (freqs > 600.0) & (freqs <= 1250.0)
        self._snap_mask = (freqs >= 1500.0) & (freqs <= snap_hi)
        self._cav_res_mask = (freqs >= 1800.0) & (freqs <= cav_hi)
        self._hi58_mask = (freqs > 5800.0) & (freqs <= hi_top)
        self._hi4_mask = (freqs >= 4000.0) & (freqs <= hi_top)
        self._lo4_mask = (freqs >= 1500.0) & (freqs < 4000.0)
        self._has_hi_ext = sr >= 32000
        if self._has_hi_ext:
            self._hi_ext_mask = (freqs > 6800.0) & (freqs <= hi_top)
        else:
            self._hi_ext_mask = np.zeros_like(freqs, dtype=bool)

        self._prev_mag = np.zeros(freqs.shape, dtype=np.float64)
        self._prev2_mag = np.zeros(freqs.shape, dtype=np.float64)
        self._ema_snap = 1e-6
        self._hop_count = 0
        self._last_trigger_ns = -self._cooldown_ns
        self._suppress_until_ns = 0
        self._pending = None
        self._stream_origin_ns = None

    def _push_ring_slice(self, block: np.ndarray) -> None:
        n = int(block.size)
        if n == 0:
            return
        cap = self._in_cap
        first = min(n, cap - self._write_idx)
        self._in_ring[self._write_idx : self._write_idx + first] = block[:first]
        rem = n - first
        if rem > 0:
            self._in_ring[:rem] = block[first:]
        self._write_idx = (self._write_idx + n) % cap
        self._avail += n
        self._total_samples_pushed += n

    def _read_frame_from_ring(self) -> None:
        cap = self._in_cap
        n = self._frame_len
        start = self._read_idx
        first = min(n, cap - start)
        self._frame_buf[:first] = self._in_ring[start : start + first]
        rem = n - first
        if rem > 0:
            self._frame_buf[first:] = self._in_ring[:rem]

    def _push_rms_hop(self, hop_samples: np.ndarray) -> None:
        n = int(hop_samples.size)
        cap = self._rms_cap
        if n >= cap:
            self._rms_ring_120ms[:] = hop_samples[-cap:]
            self._rms_idx = 0
            return
        first = min(n, cap - self._rms_idx)
        self._rms_ring_120ms[self._rms_idx : self._rms_idx + first] = hop_samples[:first]
        rem = n - first
        if rem > 0:
            self._rms_ring_120ms[:rem] = hop_samples[first:]
        self._rms_idx = (self._rms_idx + n) % cap

    def _read_ring_window(self, start_sample: int, out_buf: np.ndarray) -> bool:
        """Copy ``out_buf.size`` samples starting at global ``start_sample`` from ``_in_ring``."""
        n = int(out_buf.size)
        oldest = max(0, self._total_samples_pushed - self._in_cap)
        if start_sample < oldest or start_sample + n > self._total_samples_pushed:
            return False
        cap = self._in_cap
        age = self._total_samples_pushed - start_sample
        ring_start = (self._write_idx - age) % cap
        first = min(n, cap - ring_start)
        out_buf[:first] = self._in_ring[ring_start : ring_start + first]
        rem = n - first
        if rem > 0:
            out_buf[first:] = self._in_ring[:rem]
        return True

    def _verify_peak_centered_shape(self, peak_sample: int, sr: int) -> tuple[bool, float, float, float]:
        """Verify phase-invariant spectral skirt, cavity breadth, and envelope tail around peak."""
        s = self._sensitivity
        c_start = max(0, peak_sample - (self._frame_len // 2))
        if not self._read_ring_window(c_start, self._center_buf):
            return False, 0.0, 0.0, 0.0
        if not self._read_ring_window(peak_sample, self._tail_buf):
            return False, 0.0, 0.0, 0.0

        c_ac = self._center_buf - float(np.mean(self._center_buf))
        c_mag = np.abs(np.fft.rfft(c_ac * self._win, n=self._nfft)) / self._sqrt_win_norm
        c_pwr = c_mag * c_mag

        ce_snap = float(np.sum(c_pwr[self._snap_mask]))
        ce_lo = float(np.sum(c_pwr[self._lo_mask])) + 1e-12
        ce_midlo = float(np.sum(c_pwr[self._midlo_mask])) + 1e-12
        c_hilo = ce_snap / ce_lo
        c_himid = ce_snap / ce_midlo
        if self._has_hi_ext and np.any(self._hi_ext_mask):
            c_cav = ce_snap / (float(np.sum(c_pwr[self._hi_ext_mask])) + 1e-12)
        else:
            c_cav = math.inf

        c_hi58 = float(np.sum(c_pwr[self._hi58_mask])) / (ce_snap + 1e-18)
        c_hi4 = float(np.sum(c_pwr[self._hi4_mask])) / (float(np.sum(c_pwr[self._lo4_mask])) + 1e-12)

        csb = c_pwr[self._cav_res_mask]
        csb_mean = float(np.mean(csb)) + 1e-18
        c_ton = float(np.max(csb)) / csb_mean
        c_flat = math.exp(float(np.mean(np.log(csb + 1e-18)))) / csb_mean

        cav_indices = np.flatnonzero(self._cav_res_mask)
        pk_bin = int(cav_indices[int(np.argmax(csb))])
        pk_freq = float(self._freqs[pk_bin])
        c_out250 = float(
            np.sum(c_pwr[self._snap_mask & (np.abs(self._freqs - pk_freq) > 250.0)])
        ) / (ce_snap + 1e-18)
        c_out350 = float(
            np.sum(c_pwr[self._cav_res_mask & (np.abs(self._freqs - pk_freq) > 350.0)])
        ) / (float(np.sum(csb)) + 1e-18)

        n0 = max(4, int(round(0.005 * sr)))
        n8 = min(self._tail_buf.size - 2, int(round(0.008 * sr)))
        w0 = self._tail_buf[:n0]
        w1 = self._tail_buf[n8:]
        r_tail = math.sqrt(float(np.mean(w1 * w1))) / (math.sqrt(float(np.mean(w0 * w0))) + 1e-12)

        min_hi_lo = 2.6 - 1.1 * s
        min_hi_mid = 3.5 - 1.0 * s
        min_tonality = (6.3 - 0.9 * s) if self._has_hi_ext else (5.8 - 1.0 * s)
        min_flatness = 0.045 - 0.015 * s
        max_flatness = 0.54 + 0.06 * s
        min_cavity = 4.6 - 0.75 * s
        min_out250 = 0.08 - 0.02 * s
        min_out350 = 0.285 - 0.025 * s
        min_r_tail = 0.31 - 0.03 * s
        min_hi4 = 0.34 - 0.05 * s
        min_hi58 = (0.075 - 0.015 * s) if self._has_hi_ext else (0.055 - 0.015 * s)

        broad_sustained = (
            c_out350 >= min_out350
            and (r_tail >= min_r_tail or (c_hi4 >= min_hi4 and c_hi58 >= 0.014))
        )
        bright_single = (
            c_hi58 >= min_hi58
            and c_out250 >= 0.11
            and (not self._has_hi_ext or c_cav <= 25.0)
        )
        ok = (
            c_hilo >= min_hi_lo
            and c_himid >= min_hi_mid
            and c_ton >= min_tonality
            and (min_flatness <= c_flat <= max_flatness)
            and c_cav >= min_cavity
            and c_out250 >= min_out250
            and (broad_sustained or bright_single)
        )
        return ok, c_hilo, c_ton, c_flat

    def _analyze_hop(self, frame_end_ns: int, sr: int) -> SnapEvent | None:
        self._read_frame_from_ring()
        frame_start_sample = self._total_samples_pushed - self._avail

        # Update 120 ms trailing RMS ring with the newly covered hop (or full first frame)
        if self._hop_count == 0:
            self._push_rms_hop(self._frame_buf.astype(np.float32))
        else:
            self._push_rms_hop(self._frame_buf[-self._hop_len :].astype(np.float32))

        fr_ac = self._frame_buf - float(np.mean(self._frame_buf))
        pk_local = int(np.argmax(np.abs(fr_ac)))
        pk = float(abs(fr_ac[pk_local]))
        rms_120 = math.sqrt(float(np.mean(self._rms_ring_120ms * self._rms_ring_120ms)))
        crest_120 = pk / (rms_120 + 1e-12)

        mag = np.abs(np.fft.rfft(fr_ac * self._win, n=self._nfft)) / self._sqrt_win_norm
        pwr = mag * mag

        e_snap = float(np.sum(pwr[self._snap_mask]))
        e_lo = float(np.sum(pwr[self._lo_mask])) + 1e-12
        e_midlo = float(np.sum(pwr[self._midlo_mask])) + 1e-12
        hi_lo = e_snap / e_lo
        hi_mid = e_snap / e_midlo

        sb = pwr[self._cav_res_mask]
        sb_mean = float(np.mean(sb)) + 1e-18
        tonality = float(np.max(sb)) / sb_mean

        if self._hop_count == 0:
            flux = 0.0
        else:
            diff1 = np.maximum(0.0, mag[self._snap_mask] - self._prev_mag[self._snap_mask])
            flux1 = float(np.sum(diff1)) / (float(np.sum(self._prev_mag[self._snap_mask])) + 1e-5)
            if self._hop_count >= 2:
                diff2 = np.maximum(0.0, mag[self._snap_mask] - self._prev2_mag[self._snap_mask])
                flux2 = float(np.sum(diff2)) / (
                    float(np.sum(self._prev2_mag[self._snap_mask])) + 1e-5
                )
                flux = max(flux1, flux2)
            else:
                flux = flux1
        self._prev2_mag[:] = self._prev_mag
        self._prev_mag[:] = mag

        snr_snap = e_snap / max(self._ema_snap, 1e-9)

        # Adaptive ambient noise-floor EMA (frozen during transients)
        if self._hop_count == 0:
            self._ema_snap = max(e_snap, 1e-7) if e_snap < 1e-4 else 1e-6
        else:
            alpha = 0.03 if snr_snap < 4.0 else 0.002
            self._ema_snap = (1.0 - alpha) * self._ema_snap + alpha * e_snap

        self._hop_count += 1

        # Advance pending candidate verification & decay tracking
        emitted: SnapEvent | None = None
        if self._pending is not None:
            self._pending.hops_after_peak += 1
            self._pending.min_e = min(self._pending.min_e, e_snap)
            if self._pending.hops_after_peak == 1 and (
                e_snap > self._pending.peak_e or pk > self._pending.peak_amplitude
            ):
                self._pending.peak_e = max(self._pending.peak_e, e_snap)
                if pk > self._pending.peak_amplitude:
                    self._pending.peak_amplitude = pk
                    self._pending.peak_sample = frame_start_sample + pk_local
                self._pending.snr = max(self._pending.snr, snr_snap)
                self._pending.hi_lo_ratio = max(self._pending.hi_lo_ratio, hi_lo)
                self._pending.tonality = max(self._pending.tonality, tonality)
                self._pending.spectral_flux = max(self._pending.spectral_flux, flux)
                self._pending.onset_ns = frame_end_ns
                self._pending.hops_after_peak = 0
                self._pending.min_e = e_snap
                return None

            if self._pending.hops_after_peak == 2:
                ok_shape, c_hilo, c_ton, _c_flat = self._verify_peak_centered_shape(
                    self._pending.peak_sample, sr
                )
                if not ok_shape:
                    self._pending = None
                    self._suppress_until_ns = frame_end_ns + 350_000_000
                    return None
                self._pending.hi_lo_ratio = max(self._pending.hi_lo_ratio, c_hilo)
                self._pending.tonality = max(self._pending.tonality, c_ton)

            if self._pending.hops_after_peak >= 2 and e_snap > max(
                2.2 * self._pending.min_e, 0.18 * self._pending.peak_e
            ):
                # Secondary transient rebound within 20-50 ms (e.g., keystroke actuation+bottom-out)
                self._pending = None
                self._suppress_until_ns = frame_end_ns + 350_000_000
                return None

            if self._pending.hops_after_peak >= 5:
                if e_snap <= 0.30 * self._pending.peak_e:
                    latency_ms = max(0.0, (frame_end_ns - self._pending.onset_ns) / 1_000_000.0)
                    conf = min(
                        1.0,
                        max(
                            0.1,
                            0.35 * min(1.0, self._pending.snr / 40.0)
                            + 0.25 * min(1.0, self._pending.hi_lo_ratio / 6.0)
                            + 0.20 * min(1.0, self._pending.tonality / 10.0)
                            + 0.20 * min(1.0, self._pending.spectral_flux / 4.0),
                        ),
                    )
                    emitted = SnapEvent(
                        timestamp_ns=frame_end_ns,
                        onset_timestamp_ns=self._pending.onset_ns,
                        detection_latency_ms=latency_ms,
                        confidence=conf,
                        peak_amplitude=self._pending.peak_amplitude,
                        snr=self._pending.snr,
                        hi_lo_ratio=self._pending.hi_lo_ratio,
                        tonality=self._pending.tonality,
                        spectral_flux=self._pending.spectral_flux,
                        sample_rate=sr,
                    )
                    self._last_trigger_ns = frame_end_ns
                else:
                    self._suppress_until_ns = frame_end_ns + 350_000_000
                self._pending = None
            return emitted

        # Evaluate monotonic sensitivity gates for new candidate onset
        s = self._sensitivity
        min_peak = 0.45 - 0.37 * s
        min_snr = 60.0 * (10.0 ** (-0.8 * s))
        min_hi_lo = (2.6 - 1.1 * s) * 0.6
        min_hi_mid = (3.5 - 1.0 * s) * 0.6
        min_flux = 2.5 - 1.7 * s
        min_crest_120 = 4.2 - 1.2 * s

        if frame_end_ns < self._suppress_until_ns:
            if pk >= min_peak and crest_120 >= min_crest_120 and hi_lo >= 1.0:
                self._suppress_until_ns = frame_end_ns + 350_000_000
            return None

        if (frame_end_ns - self._last_trigger_ns) < self._cooldown_ns:
            return None

        if (
            pk >= min_peak
            and snr_snap >= min_snr
            and hi_lo >= min_hi_lo
            and hi_mid >= min_hi_mid
            and flux >= min_flux
            and crest_120 >= min_crest_120
        ):
            self._pending = _PendingCandidate(
                onset_ns=frame_end_ns,
                peak_e=e_snap,
                peak_amplitude=pk,
                peak_sample=frame_start_sample + pk_local,
                snr=snr_snap,
                hi_lo_ratio=hi_lo,
                tonality=tonality,
                spectral_flux=flux,
                min_e=e_snap,
                hops_after_peak=0,
            )

        return None

    def process_chunk_all(
        self,
        samples_f32: np.ndarray,
        sample_rate: int,
        timestamp_ns: int | None = None,
    ) -> list[SnapEvent]:
        """Process an in-memory PCM chunk and return all confirmed ``SnapEvent`` instances."""
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate < 8000:
            raise ValueError(f"sample_rate must be an int >= 8000 Hz, got {sample_rate!r}")
        arr = np.asarray(samples_f32, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError(f"samples_f32 must be 1D, got shape {arr.shape}")
        if arr.size > 0 and not np.all(np.isfinite(arr)):
            raise ValueError("samples_f32 contains NaN or Inf")

        explicit_ts: int | None = None
        if timestamp_ns is not None:
            if isinstance(timestamp_ns, bool) or not isinstance(timestamp_ns, int):
                raise TypeError("timestamp_ns must be int")
            if timestamp_ns < 0:
                raise ValueError(f"timestamp_ns must be >= 0, got {timestamp_ns}")
            explicit_ts = timestamp_ns

        events: list[SnapEvent] = []
        with self._lock:
            if self._sample_rate != sample_rate:
                self._init_geometry(sample_rate)

            if explicit_ts is not None:
                chunk_start_ns = explicit_ts
            elif self._clock is not None:
                chunk_start_ns = self._clock.now_ns()
            else:
                wall_ns = time.monotonic_ns()
                if self._stream_origin_ns is None:
                    self._stream_origin_ns = wall_ns
                sample_clock_ns = self._stream_origin_ns + round(
                    self._total_samples_pushed * 1_000_000_000 / sample_rate
                )
                if wall_ns > sample_clock_ns:
                    chunk_start_ns = wall_ns
                    self._stream_origin_ns = wall_ns - round(
                        self._total_samples_pushed * 1_000_000_000 / sample_rate
                    )
                else:
                    chunk_start_ns = sample_clock_ns

            if not self._enabled:
                self._pending = None
                return events

            if self._stream_origin_ns is None:
                self._stream_origin_ns = chunk_start_ns

            n_total = int(arr.size)
            pos = 0
            while pos < n_total:
                free_space = self._in_cap - self._avail
                if free_space <= 0:
                    # Drop oldest hop if ring somehow full (only if frame_len > cap, impossible here)
                    drop = min(self._avail, self._hop_len)
                    self._read_idx = (self._read_idx + drop) % self._in_cap
                    self._avail -= drop
                    free_space = self._in_cap - self._avail

                take = min(free_space, n_total - pos)
                self._push_ring_slice(arr[pos : pos + take])
                pos += take

                while self._avail >= self._frame_len:
                    samples_consumed = self._total_samples_pushed - self._avail
                    frame_end_sample = samples_consumed + self._frame_len
                    # Anchor frame_end_ns directly to chunk_start_ns for the active chunk
                    samples_before_chunk = self._total_samples_pushed - pos
                    rel_end_samples = frame_end_sample - samples_before_chunk
                    frame_end_ns = chunk_start_ns + round(
                        rel_end_samples * 1_000_000_000 / sample_rate
                    )

                    ev = self._analyze_hop(max(0, frame_end_ns), sample_rate)
                    if ev is not None:
                        events.append(ev)

                    self._read_idx = (self._read_idx + self._hop_len) % self._in_cap
                    self._avail -= self._hop_len

        return events

    def process_chunk(
        self,
        samples_f32: np.ndarray,
        sample_rate: int,
        timestamp_ns: int | None = None,
    ) -> SnapEvent | None:
        """Process a chunk and return the latest confirmed ``SnapEvent`` if any."""
        events = self.process_chunk_all(samples_f32, sample_rate, timestamp_ns=timestamp_ns)
        return events[-1] if events else None


__all__ = ["SnapDetector", "SnapEvent"]
