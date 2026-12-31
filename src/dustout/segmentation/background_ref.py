"""Illumination- and AWB-robust clean-plate foreground segmenter."""

from __future__ import annotations

import cv2
import numpy as np

from dustout.core.types import MaskResult, QualityTier
from dustout.segmentation.base import (
    SegmenterBackend,
    validate_clean_plate_rgb,
    validate_frame_rgb,
    validate_quality_tier,
    validate_timestamp_ns,
)
from dustout.segmentation.conditioning import (
    compute_edge_distance,
    compute_mask_centroid,
)

_KERNEL_7X7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
_KERNEL_5X5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_KERNEL_3X3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_ARANGE_F32 = np.arange(256, dtype=np.float32)


def _select_work_scale(height: int, width: int, tier: QualityTier) -> float:
    if min(height, width) < 64:
        return 1.0
    if tier is QualityTier.HIGH:
        return 1.0
    if tier is QualityTier.MEDIUM:
        return 0.5
    return 0.25


def _downsample_pyr(img: np.ndarray, scale: float) -> np.ndarray:
    if scale >= 1.0:
        return img
    if scale >= 0.5:
        return cv2.pyrDown(img)
    return cv2.pyrDown(cv2.pyrDown(img))


def _mode_from_ratios(ratios: np.ndarray) -> float | None:
    if ratios.size < 16:
        return None
    r = np.clip(ratios, 0.35, 2.35)
    hist, edges = np.histogram(r, bins=40, range=(0.35, 2.35))
    smooth = hist.astype(np.int32).copy()
    smooth[1:] += hist[:-1]
    smooth[:-1] += hist[1:]
    best_idx = int(np.argmax(smooth))
    center = 0.5 * (float(edges[best_idx]) + float(edges[best_idx + 1]))
    in_band = r[np.abs(r - center) <= 0.12]
    if in_band.size >= 8:
        return float(np.median(in_band))
    return float(np.median(r))


def _estimate_rgb_gains(frame_proc: np.ndarray, clean_proc: np.ndarray) -> np.ndarray:
    """Estimate per-channel gain robustly under highlight clipping, shadows, and >50% foreground."""
    ph, pw = frame_proc.shape[:2]
    my = max(1, int(round(ph * 0.15)))
    mx = max(1, int(round(pw * 0.15)))
    sh = max(1, ph // 36)
    sw = max(1, pw // 48)

    f_full = frame_proc[::sh, ::sw].reshape(-1, 3).astype(np.float32)
    c_full = clean_proc[::sh, ::sw].reshape(-1, 3).astype(np.float32)

    m_top_f = frame_proc[:my:max(1, my // 8), ::sw].reshape(-1, 3)
    m_top_c = clean_proc[:my:max(1, my // 8), ::sw].reshape(-1, 3)
    m_left_f = frame_proc[my::sh, :mx:max(1, mx // 8)].reshape(-1, 3)
    m_left_c = clean_proc[my::sh, :mx:max(1, mx // 8)].reshape(-1, 3)
    m_right_f = frame_proc[my::sh, pw - mx::max(1, mx // 8)].reshape(-1, 3)
    m_right_c = clean_proc[my::sh, pw - mx::max(1, mx // 8)].reshape(-1, 3)

    f_marg = np.concatenate([m_top_f, m_left_f, m_right_f], axis=0).astype(np.float32)
    c_marg = np.concatenate([m_top_c, m_left_c, m_right_c], axis=0).astype(np.float32)

    valid_m_all = (c_marg > 15.0) & (c_marg < 245.0)
    unclipped_m = valid_m_all & (f_marg < 250.0)
    valid_f_all = (c_full > 15.0) & (c_full < 245.0)
    unclipped_f = valid_f_all & (f_full < 250.0)

    m_counts = np.sum(unclipped_m, axis=0)
    f_counts = np.sum(unclipped_f, axis=0)

    use_margin = int(np.max(m_counts)) >= 64
    f_ref, c_ref = (f_marg, c_marg) if use_margin else (f_full, c_full)
    valid_ref = valid_m_all if use_margin else valid_f_all
    unclip_ref = unclipped_m if use_margin else unclipped_f
    counts_ref = m_counts if use_margin else f_counts

    anchor_ch = int(np.argmax(counts_ref))
    gains = np.ones(3, dtype=np.float32)

    v_anc = unclip_ref[:, anchor_ch]
    g_anc = (
        _mode_from_ratios(f_ref[v_anc, anchor_ch] / c_ref[v_anc, anchor_ch])
        if int(np.count_nonzero(v_anc)) >= 16
        else None
    )
    if g_anc is None and int(np.count_nonzero(unclipped_f[:, anchor_ch])) >= 16:
        v_af = unclipped_f[:, anchor_ch]
        g_anc = _mode_from_ratios(f_full[v_af, anchor_ch] / c_full[v_af, anchor_ch])
    if g_anc is None:
        g_anc = float(np.median((f_ref[:, anchor_ch] + 4.0) / (c_ref[:, anchor_ch] + 4.0)))
    gains[anchor_ch] = float(np.clip(g_anc, 0.45, 2.2))

    anc_ratio = f_ref[:, anchor_ch] / np.maximum(c_ref[:, anchor_ch], 1.0)
    bg_consistent = unclip_ref[:, anchor_ch] & (
        np.abs(anc_ratio - gains[anchor_ch]) <= 0.16 * gains[anchor_ch]
    )
    if int(np.count_nonzero(bg_consistent)) < 24:
        f_ref, c_ref = f_full, c_full
        valid_ref, unclip_ref = valid_f_all, unclipped_f
        anc_ratio = f_ref[:, anchor_ch] / np.maximum(c_ref[:, anchor_ch], 1.0)
        bg_consistent = unclip_ref[:, anchor_ch] & (
            np.abs(anc_ratio - gains[anchor_ch]) <= 0.16 * gains[anchor_ch]
        )

    for ch in range(3):
        if ch == anchor_ch:
            continue
        v_ch = bg_consistent & unclip_ref[:, ch] & valid_ref[:, ch]
        sat_ch = bg_consistent & valid_ref[:, ch] & (f_ref[:, ch] >= 250.0)
        n_v = int(np.count_nonzero(v_ch))
        n_s = int(np.count_nonzero(sat_ch))

        est: float | None = None
        if n_v >= 16:
            est = _mode_from_ratios(f_ref[v_ch, ch] / c_ref[v_ch, ch])
        elif int(np.count_nonzero(unclipped_f[:, ch])) >= 32:
            vf = unclipped_f[:, ch]
            est = _mode_from_ratios(f_full[vf, ch] / c_full[vf, ch])
        elif int(np.count_nonzero(unclip_ref[:, ch])) >= 16:
            vr = unclip_ref[:, ch]
            est = _mode_from_ratios(f_ref[vr, ch] / c_ref[vr, ch])

        if est is None:
            est = float(gains[anchor_ch])

        if n_s >= 16 and n_s > 0.15 * (n_v + n_s):
            lb = float(np.percentile(254.0 / np.maximum(c_ref[sat_ch, ch], 1.0), 30))
            est = max(est, lb)

        gains[ch] = float(np.clip(est, 0.45, 2.2))

    return gains


def _adapt_clean_plate(clean_proc: np.ndarray, gains: np.ndarray) -> np.ndarray:
    if float(np.max(np.abs(gains - 1.0))) <= 0.015:
        return clean_proc
    lut = np.empty((1, 256, 3), dtype=np.uint8)
    for ch in range(3):
        lut[0, :, ch] = np.clip(np.rint(_ARANGE_F32 * gains[ch]), 0.0, 255.0).astype(np.uint8)
    return cv2.LUT(clean_proc, lut)


class BackgroundRefSegmenter:
    """Real-time foreground segmenter comparing live frames against a clean empty-room plate."""

    def __init__(
        self,
        *,
        hue_threshold: int = 8,
        sat_threshold: int = 16,
        val_bright_threshold: int = 16,
        val_dark_threshold: int = 20,
        min_sat_for_hue: int = 25,
    ) -> None:
        if hue_threshold < 1:
            raise ValueError(f"hue_threshold must be >= 1, got {hue_threshold}")
        if sat_threshold < 1:
            raise ValueError(f"sat_threshold must be >= 1, got {sat_threshold}")
        if val_bright_threshold < 1:
            raise ValueError(f"val_bright_threshold must be >= 1, got {val_bright_threshold}")
        if val_dark_threshold < 1:
            raise ValueError(f"val_dark_threshold must be >= 1, got {val_dark_threshold}")
        if min_sat_for_hue < 0:
            raise ValueError(f"min_sat_for_hue must be >= 0, got {min_sat_for_hue}")
        self._hue_threshold = int(hue_threshold)
        self._sat_threshold = int(sat_threshold)
        self._val_bright_threshold = int(val_bright_threshold)
        self._val_dark_threshold = int(val_dark_threshold)
        self._min_sat_for_hue = int(min_sat_for_hue)

    @property
    def backend_name(self) -> str:
        return SegmenterBackend.BACKGROUND_REF.value

    def is_available(self) -> bool:
        return True

    def _compute_soft_u8(
        self,
        frame: np.ndarray,
        clean: np.ndarray,
        tier: QualityTier,
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        scale = _select_work_scale(h, w, tier)
        frame_proc = _downsample_pyr(frame, scale)
        clean_proc = _downsample_pyr(clean, scale)

        gains = _estimate_rgb_gains(frame_proc, clean_proc)
        clean_adapted = _adapt_clean_plate(clean_proc, gains)

        # HSV Hue and Saturation are invariant to multiplicative cast-shadow luminance scaling.
        f_hsv = cv2.cvtColor(frame_proc, cv2.COLOR_RGB2HSV)
        c_hsv = cv2.cvtColor(clean_adapted, cv2.COLOR_RGB2HSV)

        # Work on contiguous single channels: OpenCV is much slower on strided views.
        f_h, f_s, f_v = cv2.split(f_hsv)
        c_h, c_s_base, c_v = cv2.split(c_hsv)
        dh = cv2.absdiff(f_h, c_h)
        ds = cv2.absdiff(f_s, c_s_base)
        dv = cv2.absdiff(f_v, c_v)

        max_g = float(np.max(gains))
        if max_g > 1.015 and max_g * 240.0 > 255.0:
            # Unshadowed highlights clip to 255, whereas shadowed regions preserve unclipped hue/sat.
            f0, f1, f2 = cv2.split(frame_proc)
            f_max = cv2.max(cv2.max(f0, f1), f2)
            clean_hp = _adapt_clean_plate(clean_proc, gains / max_g)
            c_hsv_hp = cv2.cvtColor(clean_hp, cv2.COLOR_RGB2HSV)
            dh_hp, ds_hp, _ = cv2.split(cv2.absdiff(f_hsv, c_hsv_hp))
            unclipped_px = f_max < 250
            dh = np.where(unclipped_px, cv2.min(dh, dh_hp), dh)
            ds = np.where(unclipped_px, cv2.min(ds, ds_hp), ds)
            c_s = np.where(
                unclipped_px,
                cv2.max(c_s_base, np.ascontiguousarray(c_hsv_hp[:, :, 1])),
                c_s_base,
            )
        else:
            c_s = c_s_base

        min_s = cv2.min(f_s, c_s)
        _, sat_ok = cv2.threshold(min_s, self._min_sat_for_hue, 255, cv2.THRESH_BINARY)
        fg_h = cv2.bitwise_and(
            cv2.inRange(dh, self._hue_threshold + 1, 179 - self._hue_threshold - 1),
            sat_ok,
        )
        _, fg_s = cv2.threshold(ds, self._sat_threshold, 255, cv2.THRESH_BINARY)

        _, fg_v_bright = cv2.threshold(
            cv2.subtract(f_v, c_v), self._val_bright_threshold, 255, cv2.THRESH_BINARY
        )
        # Cast shadows (0.25..0.95 * c_v) with matching H/S are suppressed;
        # extreme darkening (f_v <= 0.24 * c_v) is seeded as dark foreground.
        c_v_low = cv2.convertScaleAbs(c_v, alpha=0.24)
        very_dark = cv2.compare(f_v, c_v_low, cv2.CMP_LE)
        _, dv_ok = cv2.threshold(dv, self._val_dark_threshold, 255, cv2.THRESH_BINARY)
        fg_v_dark = cv2.bitwise_and(very_dark, dv_ok)

        fg_seed = cv2.bitwise_or(
            cv2.bitwise_or(fg_h, fg_s),
            cv2.bitwise_or(fg_v_bright, fg_v_dark),
        )
        open_kernel = _KERNEL_3X3
        close_kernel = _KERNEL_7X7 if scale >= 1.0 else _KERNEL_5X5
        fg_seed = cv2.morphologyEx(fg_seed, cv2.MORPH_OPEN, open_kernel)

        # Smooth-interior propagation recovers neutral/tan & dark-on-dark garments connected to seed_core
        # while blocking cast shadows at person-to-background silhouette edges.
        ph, pw = frame_proc.shape[:2]
        if min(ph, pw) >= 480:
            sub_size = (max(32, pw // 4), max(32, ph // 4))
            f_sub = cv2.resize(frame_proc, sub_size, interpolation=cv2.INTER_AREA)
            c_sub = cv2.resize(clean_adapted, sub_size, interpolation=cv2.INTER_AREA)
            seed_sub = cv2.resize(fg_seed, sub_size, interpolation=cv2.INTER_NEAREST)
        elif min(ph, pw) >= 120:
            sub_size = (max(32, pw // 2), max(32, ph // 2))
            f_sub = cv2.resize(frame_proc, sub_size, interpolation=cv2.INTER_AREA)
            c_sub = cv2.resize(clean_adapted, sub_size, interpolation=cv2.INTER_AREA)
            seed_sub = cv2.resize(fg_seed, sub_size, interpolation=cv2.INTER_NEAREST)
        else:
            f_sub = frame_proc
            c_sub = clean_adapted
            seed_sub = fg_seed

        d0, d1, d2 = cv2.split(cv2.absdiff(f_sub, c_sub))
        max_rgb_diff = cv2.max(cv2.max(d0, d1), d2)
        g0, g1, g2 = cv2.split(cv2.morphologyEx(f_sub, cv2.MORPH_GRADIENT, _KERNEL_3X3))
        max_grad = cv2.max(cv2.max(g0, g1), g2)

        _, cand_u8 = cv2.threshold(max_rgb_diff, 7, 1, cv2.THRESH_BINARY)
        _, flat_u8 = cv2.threshold(max_grad, 16, 1, cv2.THRESH_BINARY_INV)
        walkable = cv2.bitwise_and(cand_u8, flat_u8)
        seed_core = cv2.bitwise_and(cv2.erode(seed_sub, _KERNEL_3X3, iterations=1), flat_u8)
        if cv2.countNonZero(seed_core) > 0:
            num_cc, labels = cv2.connectedComponents(walkable, connectivity=4)
            counts = np.bincount(labels[seed_core > 0], minlength=num_cc)
            counts[0] = 0
            lut = (counts > 0).astype(np.uint8) * 255
            grown = lut[labels]
            if f_sub is not frame_proc:
                grown = cv2.resize(grown, (pw, ph), interpolation=cv2.INTER_NEAREST)
            fg_u8 = cv2.bitwise_or(grown, fg_seed)
        else:
            fg_u8 = fg_seed

        fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, close_kernel)

        soft_u8 = cv2.GaussianBlur(fg_u8, (5, 5), 1.2)
        if scale < 1.0:
            soft_u8 = cv2.resize(soft_u8, (w, h), interpolation=cv2.INTER_LINEAR)
        return soft_u8

    def _segment_soft(
        self,
        frame: np.ndarray,
        clean: np.ndarray | None,
        tier: QualityTier,
    ) -> tuple[np.ndarray, str]:
        h, w = frame.shape[:2]
        if clean is None:
            return np.zeros((h, w), dtype=np.float32), self.backend_name
        soft_u8 = self._compute_soft_u8(frame, clean, tier)
        soft_mask = np.empty((h, w), dtype=np.float32)
        np.multiply(soft_u8, np.float32(1.0 / 255.0), out=soft_mask, dtype=np.float32)
        return soft_mask, self.backend_name

    def segment(
        self,
        frame_rgb: np.ndarray,
        clean_plate_rgb: np.ndarray | None,
        quality_tier: QualityTier = QualityTier.HIGH,
        timestamp_ns: int = 0,
    ) -> MaskResult:
        """Segment foreground subject against ``clean_plate_rgb``."""
        frame = validate_frame_rgb(frame_rgb)
        clean = validate_clean_plate_rgb(clean_plate_rgb, frame.shape)
        tier = validate_quality_tier(quality_tier)
        ts = validate_timestamp_ns(timestamp_ns)

        h, w = frame.shape[:2]
        if clean is None:
            zeros_f32 = np.zeros((h, w), dtype=np.float32)
            zeros_u8 = np.zeros((h, w), dtype=np.uint8)
            return MaskResult(
                soft_mask=zeros_f32,
                binary_mask=zeros_u8,
                edge_distance=zeros_f32.copy(),
                centroid_xy=(float(w) * 0.5, float(h) * 0.5),
                backend=self.backend_name,
                timestamp_ns=ts,
            )

        soft_u8 = self._compute_soft_u8(frame, clean, tier)
        soft_mask = np.empty((h, w), dtype=np.float32)
        np.multiply(soft_u8, np.float32(1.0 / 255.0), out=soft_mask, dtype=np.float32)

        _, binary_mask = cv2.threshold(soft_u8, 127, 1, cv2.THRESH_BINARY)
        binary_mask = np.ascontiguousarray(binary_mask, dtype=np.uint8)

        edge_distance = compute_edge_distance(binary_mask, quality_tier=tier)
        centroid_xy = compute_mask_centroid(binary_mask)

        return MaskResult(
            soft_mask=soft_mask,
            binary_mask=binary_mask,
            edge_distance=edge_distance,
            centroid_xy=centroid_xy,
            backend=self.backend_name,
            timestamp_ns=ts,
        )


__all__ = ["BackgroundRefSegmenter"]
