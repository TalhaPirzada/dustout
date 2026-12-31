"""Deterministic synthetic video & clean-room plate generators for Dustout E2E tests."""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path
from typing import Sequence

import numpy as np

_HOMEBREW_FFMPEG = Path("/opt/homebrew/bin/ffmpeg")
_VALID_MOTION_MODES = frozenset({"sway", "lean", "wave", "static"})


def _find_ffmpeg() -> str | None:
    which_path = shutil.which("ffmpeg")
    if which_path:
        return which_path
    if _HOMEBREW_FFMPEG.exists() and _HOMEBREW_FFMPEG.is_file():
        return str(_HOMEBREW_FFMPEG)
    return None


def _smooth_aa(sdf_px: np.ndarray, half_width_px: float = 1.25) -> np.ndarray:
    """Convert signed distance (negative inside, positive outside) to smooth [0, 1] alpha."""
    t = np.clip(0.5 - sdf_px / (2.0 * half_width_px), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def generate_clean_room_plate(
    width: int = 640,
    height: int = 480,
    seed: int = 42,
) -> np.ndarray:
    """Generate a deterministic textured empty-room background plate (uint8 RGB HxWx3)."""
    if width < 64 or height < 64:
        raise ValueError(f"width and height must be >= 64, got ({width}, {height})")

    rng = np.random.default_rng(seed)

    # Normalized [0, 1] coordinates
    nx = ((np.arange(width, dtype=np.float32) + 0.5) / float(width))[None, :]
    ny = ((np.arange(height, dtype=np.float32) + 0.5) / float(height))[:, None]

    # 1. Warm plaster wall gradient + low-frequency lighting + deterministic grain
    wall_base = np.empty((height, width, 3), dtype=np.float32)
    grad = 1.0 - 0.16 * (0.65 * nx + 0.35 * ny)
    lamp_glow = 12.0 * np.exp(-(((nx - 0.18) / 0.28) ** 2 + ((ny - 0.18) / 0.32) ** 2))
    wall_base[..., 0] = 228.0 * grad + lamp_glow
    wall_base[..., 1] = 220.0 * grad + 0.9 * lamp_glow
    wall_base[..., 2] = 208.0 * grad + 0.7 * lamp_glow

    # Subtle wainscoting panels in lower wall band
    wainscot_mask = (ny >= 0.60) & (ny < 0.88)
    wall_base = np.where(wainscot_mask[..., None], wall_base - 14.0, wall_base)
    rail_mask = (ny >= 0.595) & (ny <= 0.612)
    wall_base = np.where(rail_mask[..., None], wall_base + 16.0, wall_base)
    panel_seams = np.abs(np.sin(nx * math.pi * 8.0)) < 0.035
    wall_base = np.where(
        (wainscot_mask & panel_seams)[..., None], wall_base - 10.0, wall_base
    )

    # Fine plaster grain
    grain = rng.normal(0.0, 2.4, size=(height, width, 1)).astype(np.float32)
    canvas = wall_base + grain

    # 2. Wooden baseboard
    baseboard_mask = ny >= 0.88
    canvas = np.where(
        baseboard_mask[..., None],
        np.array([88.0, 64.0, 48.0], dtype=np.float32),
        canvas,
    )
    bevel_mask = (ny >= 0.875) & (ny < 0.884)
    canvas = np.where(
        bevel_mask[..., None],
        np.array([124.0, 94.0, 72.0], dtype=np.float32),
        canvas,
    )

    # 3. Framed landscape window / artwork on left (nx in [0.06, 0.27], ny in [0.12, 0.48])
    x0, x1 = int(round(0.06 * width)), int(round(0.27 * width))
    y0, y1 = int(round(0.12 * height)), int(round(0.48 * height))
    frame_t = max(3, int(round(0.008 * min(width, height))))
    mat_t = max(4, int(round(0.015 * min(width, height))))

    # Outer dark walnut frame
    canvas[y0:y1, x0:x1] = np.array([54.0, 40.0, 32.0], dtype=np.float32)
    # Inner cream mat
    mx0, mx1 = x0 + frame_t, x1 - frame_t
    my0, my1 = y0 + frame_t, y1 - frame_t
    if mx1 > mx0 and my1 > my0:
        canvas[my0:my1, mx0:mx1] = np.array([236.0, 231.0, 222.0], dtype=np.float32)
    # Artwork interior
    ax0, ax1 = mx0 + mat_t, mx1 - mat_t
    ay0, ay1 = my0 + mat_t, my1 - mat_t
    if ax1 > ax0 and ay1 > ay0:
        ay_rel = np.linspace(0.0, 1.0, ay1 - ay0, dtype=np.float32)[:, None]
        ax_rel = np.linspace(0.0, 1.0, ax1 - ax0, dtype=np.float32)[None, :]
        sky = np.zeros((ay1 - ay0, ax1 - ax0, 3), dtype=np.float32)
        sky[..., 0] = 86.0 + 115.0 * ay_rel
        sky[..., 1] = 148.0 + 62.0 * ay_rel
        sky[..., 2] = 216.0 - 52.0 * ay_rel
        # Sun disc
        sun_d2 = (ax_rel - 0.72) ** 2 + ((ay_rel - 0.28) * 1.1) ** 2
        sun_m = sun_d2 < 0.015
        sky[sun_m] = np.array([248.0, 222.0, 146.0], dtype=np.float32)
        # Rolling hills
        hill1 = ay_rel > (0.58 + 0.06 * np.sin(ax_rel * math.pi * 2.3 + seed * 0.2))
        hill2 = ay_rel > (0.74 + 0.05 * np.cos(ax_rel * math.pi * 3.1 + seed * 0.4))
        sky[hill1] = np.array([62.0, 108.0, 82.0], dtype=np.float32)
        sky[hill2] = np.array([38.0, 74.0, 56.0], dtype=np.float32)
        canvas[ay0:ay1, ax0:ax1] = sky

    # 4. Bookshelf on right (nx in [0.73, 0.95], ny in [0.10, 0.72])
    bx0, bx1 = int(round(0.73 * width)), int(round(0.95 * width))
    by0, by1 = int(round(0.10 * height)), int(round(0.72 * height))
    shelf_border = max(3, int(round(0.009 * min(width, height))))
    canvas[by0:by1, bx0:bx1] = np.array([96.0, 68.0, 48.0], dtype=np.float32)
    ibx0, ibx1 = bx0 + shelf_border, bx1 - shelf_border
    iby0, iby1 = by0 + shelf_border, by1 - shelf_border
    if ibx1 > ibx0 and iby1 > iby0:
        canvas[iby0:iby1, ibx0:ibx1] = np.array([62.0, 44.0, 34.0], dtype=np.float32)
        palette = np.array(
            [
                [168, 46, 52],
                [38, 72, 128],
                [34, 124, 118],
                [196, 152, 48],
                [84, 114, 58],
                [132, 62, 108],
                [214, 204, 186],
            ],
            dtype=np.float32,
        )
        n_shelves = 3
        shelf_h = (iby1 - iby0) // n_shelves
        plank_h = max(3, shelf_h // 10)
        for s_idx in range(n_shelves):
            sy_top = iby0 + s_idx * shelf_h
            sy_bot = iby0 + (s_idx + 1) * shelf_h - plank_h
            if sy_bot <= sy_top:
                continue
            # Populate book spines across shelf width
            cur_x = ibx0 + 2
            while cur_x < ibx1 - 4:
                bw = int(rng.integers(max(4, width // 75), max(7, width // 36)))
                if cur_x + bw >= ibx1 - 1:
                    break
                bh_ratio = float(rng.uniform(0.68, 0.94))
                book_top = sy_bot - max(4, int((sy_bot - sy_top) * bh_ratio))
                color = palette[int(rng.integers(0, len(palette)))]
                shade = rng.uniform(0.88, 1.08)
                canvas[book_top:sy_bot, cur_x : cur_x + bw] = np.clip(
                    color * shade, 0.0, 255.0
                )
                # Subtle spine highlight band
                band_y = book_top + max(2, (sy_bot - book_top) // 5)
                if band_y + 2 < sy_bot:
                    canvas[band_y : band_y + 2, cur_x : cur_x + bw] = np.clip(
                        color * 1.25 + 22.0, 0.0, 255.0
                    )
                cur_x += bw + int(rng.integers(1, 3))
            # Shelf wood plank
            canvas[sy_bot : sy_bot + plank_h, ibx0:ibx1] = np.array(
                [112.0, 80.0, 56.0], dtype=np.float32
            )

    # 5. Dark charcoal office chair backrest behind seated center
    cx0, cx1 = int(round(0.39 * width)), int(round(0.61 * width))
    cy0, cy1 = int(round(0.47 * height)), int(round(0.84 * height))
    chair_nx = (np.arange(cx0, cx1, dtype=np.float32)[None, :] - 0.50 * width) / (
        0.11 * width
    )
    chair_ny = (np.arange(cy0, cy1, dtype=np.float32)[:, None] - 0.66 * height) / (
        0.19 * height
    )
    chair_mask = (chair_nx**2 + (chair_ny * 0.92) ** 2) <= 1.0
    chair_patch = canvas[cy0:cy1, cx0:cx1]
    chair_col = np.array([44.0, 48.0, 56.0], dtype=np.float32) + 8.0 * (
        1.0 - np.clip(chair_nx**2, 0.0, 1.0)
    )[..., None]
    chair_col_full = np.broadcast_to(chair_col, chair_patch.shape)
    chair_patch[chair_mask] = chair_col_full[chair_mask]

    # 6. Foreground wooden desk (ny >= 0.79) + desk notebook/mug accent
    desk_y = int(round(0.79 * height))
    desk_rows = np.linspace(0.0, 1.0, height - desk_y, dtype=np.float32)[:, None]
    wood_streak = 6.0 * np.sin(
        np.arange(height - desk_y, dtype=np.float32)[:, None] * 0.45 + seed * 0.3
    )
    desk_rgb = np.zeros((height - desk_y, width, 3), dtype=np.float32)
    desk_rgb[..., 0] = 136.0 - 22.0 * desk_rows + wood_streak
    desk_rgb[..., 1] = 98.0 - 16.0 * desk_rows + 0.7 * wood_streak
    desk_rgb[..., 2] = 68.0 - 12.0 * desk_rows + 0.5 * wood_streak
    canvas[desk_y:, :] = desk_rgb + rng.normal(
        0.0, 1.6, size=(height - desk_y, width, 1)
    ).astype(np.float32)
    # Desk edge highlight
    canvas[desk_y : min(height, desk_y + 2), :] = np.array(
        [164.0, 124.0, 88.0], dtype=np.float32
    )

    # Small ceramic mug on desk left
    mug_x0, mug_x1 = int(round(0.11 * width)), int(round(0.16 * width))
    mug_y0, mug_y1 = int(round(0.81 * height)), int(round(0.91 * height))
    canvas[mug_y0:mug_y1, mug_x0:mug_x1] = np.array(
        [224.0, 228.0, 232.0], dtype=np.float32
    )
    canvas[mug_y0 : mug_y0 + 3, mug_x0:mug_x1] = np.array(
        [92.0, 62.0, 44.0], dtype=np.float32
    )

    return np.clip(np.rint(canvas), 0.0, 255.0).astype(np.uint8)


def generate_person_sequence(
    width: int = 640,
    height: int = 480,
    num_frames: int = 90,
    fps: int = 30,
    seed: int = 42,
    motion_mode: str = "sway",
    illumination_drift: float = 0.0,
    include_empty_lead_frames: int = 0,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Generate (clean_plate_rgb, frames_rgb, gt_masks_u8) with a moving textured subject."""
    if width < 64 or height < 64:
        raise ValueError(f"width and height must be >= 64, got ({width}, {height})")
    if num_frames < 1:
        raise ValueError(f"num_frames must be >= 1, got {num_frames}")
    if fps < 1:
        raise ValueError(f"fps must be >= 1, got {fps}")
    if not (0 <= include_empty_lead_frames <= num_frames):
        raise ValueError(
            f"include_empty_lead_frames ({include_empty_lead_frames}) must be in [0, {num_frames}]"
        )
    if motion_mode not in _VALID_MOTION_MODES:
        raise ValueError(
            f"motion_mode must be one of {sorted(_VALID_MOTION_MODES)}, got {motion_mode!r}"
        )

    clean_plate_rgb = generate_clean_room_plate(width, height, seed=seed)
    clean_f32 = clean_plate_rgb.astype(np.float32)

    # Pixel grids in float32
    px = (np.arange(width, dtype=np.float32) + 0.5)[None, :]
    py = (np.arange(height, dtype=np.float32) + 0.5)[:, None]
    scale_h = float(height)

    # Pre-compute deterministic shirt fabric weave noise
    rng = np.random.default_rng(seed + 101)
    fabric_noise = rng.normal(0.0, 4.0, size=(height, width, 1)).astype(np.float32)

    frames_rgb: list[np.ndarray] = []
    gt_masks_u8: list[np.ndarray] = []

    for i in range(num_frames):
        t = float(i) / float(fps)
        drift_gain = (
            1.0 + float(illumination_drift) * math.sin(2.0 * math.pi * t / 4.0)
            if illumination_drift != 0.0
            else 1.0
        )

        if i < include_empty_lead_frames:
            if illumination_drift == 0.0:
                frames_rgb.append(clean_plate_rgb.copy())
            else:
                frames_rgb.append(
                    np.clip(np.rint(clean_f32 * drift_gain), 0.0, 255.0).astype(np.uint8)
                )
            gt_masks_u8.append(np.zeros((height, width), dtype=np.uint8))
            continue

        # Body motion trajectories
        if motion_mode == "static":
            dx_px = 0.0
            dy_px = 0.0
        elif motion_mode == "lean":
            dx_px = 0.060 * width * math.sin(2.0 * math.pi * t / 2.4)
            dy_px = 0.008 * height * abs(math.sin(2.0 * math.pi * t / 2.4))
        else:  # "sway" or "wave"
            dx_px = 0.035 * width * math.sin(2.0 * math.pi * t / 3.0)
            dy_px = 0.012 * height * math.sin(2.0 * math.pi * t / 1.8)

        cx = 0.50 * width + dx_px
        head_cy = 0.34 * height + dy_px
        head_rx = 0.135 * scale_h
        head_ry = 0.165 * scale_h

        # --- Signed distance fields (negative inside, positive outside) ---
        # Head ellipse SDF (in approximate pixels)
        hx = (px - cx) / head_rx
        hy = (py - head_cy) / head_ry
        head_sdf = (np.sqrt(hx * hx + hy * hy) - 1.0) * min(head_rx, head_ry)

        # Neck rectangle/capsule SDF
        neck_rx = 0.058 * scale_h
        neck_top = head_cy + 0.72 * head_ry
        neck_bot = head_cy + 1.38 * head_ry
        neck_dx = np.abs(px - cx) - neck_rx
        neck_dy = np.maximum(neck_top - py, py - neck_bot)
        neck_sdf = np.maximum(neck_dx, neck_dy)

        # Torso + rounded shoulders SDF
        sh_cy = 0.80 * height + dy_px
        sh_rx = 0.33 * scale_h
        sh_ry = 0.30 * scale_h
        sx = (px - cx) / sh_rx
        sy = np.minimum((py - sh_cy) / sh_ry, 0.0)  # flares down to bottom of frame
        torso_ell_sdf = (np.sqrt(sx * sx + sy * sy) - 1.0) * min(sh_rx, sh_ry)
        torso_side_sdf = np.abs(px - cx) - sh_rx * (
            1.0 + 0.12 * np.clip((py - sh_cy) / (0.25 * scale_h), 0.0, 1.0)
        )
        torso_sdf = np.where(py <= sh_cy, torso_ell_sdf, torso_side_sdf)

        # Optional raised waving arm ("wave" mode)
        wave_sdf = np.full((height, width), 1e4, dtype=np.float32)
        wave_hand_sdf = np.full((height, width), 1e4, dtype=np.float32)
        if motion_mode == "wave":
            elbow_x = cx + 0.27 * scale_h
            elbow_y = sh_cy - 0.03 * scale_h
            ang = -1.05 + 0.38 * math.sin(2.0 * math.pi * t / 0.85)
            arm_len = 0.26 * scale_h
            hand_x = elbow_x + arm_len * math.cos(ang)
            hand_y = elbow_y + arm_len * math.sin(ang)
            vx, vy = hand_x - elbow_x, hand_y - elbow_y
            denom = max(vx * vx + vy * vy, 1.0)
            proj = np.clip(((px - elbow_x) * vx + (py - elbow_y) * vy) / denom, 0.0, 1.0)
            dist_arm = np.sqrt(
                (px - (elbow_x + proj * vx)) ** 2 + (py - (elbow_y + proj * vy)) ** 2
            )
            wave_sdf = dist_arm - (0.048 * scale_h)
            wave_hand_sdf = (
                np.sqrt((px - hand_x) ** 2 + (py - hand_y) ** 2) - 0.056 * scale_h
            )

        # Combined body SDF & anti-aliased alpha
        body_sdf = np.minimum(
            np.minimum(head_sdf, neck_sdf),
            np.minimum(torso_sdf, np.minimum(wave_sdf, wave_hand_sdf)),
        )
        alpha = _smooth_aa(body_sdf, half_width_px=1.25)
        gt_mask = (alpha >= 0.5).astype(np.uint8)

        # --- Foreground RGB appearance (high-contrast textured shirt, skin, hair) ---
        fg = np.zeros((height, width, 3), dtype=np.float32)

        # 1. Textured striped/plaid shirt on torso/arm
        rel_x = (px - cx) / scale_h
        rel_y = (py - sh_cy) / scale_h
        shirt_col = np.empty((height, width, 3), dtype=np.float32)
        shirt_col[..., 0] = 26.0
        shirt_col[..., 1] = 122.0
        shirt_col[..., 2] = 168.0
        h_stripe = np.sin(rel_y * 78.0) > 0.62
        v_stripe = np.sin(rel_x * 72.0) > 0.72
        diag_pin = np.sin((rel_x + rel_y) * 115.0) > 0.84
        shirt_col = np.where(
            h_stripe[..., None],
            np.array([230.0, 102.0, 54.0], dtype=np.float32),
            shirt_col,
        )
        shirt_col = np.where(
            v_stripe[..., None],
            np.array([242.0, 234.0, 214.0], dtype=np.float32),
            shirt_col,
        )
        shirt_col[diag_pin] = np.array([246.0, 210.0, 120.0], dtype=np.float32)
        # Subtle 3D torso curvature shading + weave
        torso_shade = 1.0 - 0.25 * np.clip(np.abs(rel_x) / 0.36, 0.0, 1.0)
        shirt_col = np.clip(shirt_col * torso_shade[..., None] + fabric_noise, 0.0, 255.0)

        # Dark V-neck collar near neck-torso junction
        v_collar = (np.abs(px - cx) < 0.085 * scale_h) & (
            py < sh_cy - 0.14 * scale_h + 0.55 * np.abs(px - cx)
        )
        shirt_col[v_collar] = np.array([28.0, 36.0, 48.0], dtype=np.float32)
        fg = shirt_col

        # 2. Skin for neck, face, and waving hand
        skin_mask = (neck_sdf <= 1.5) | (head_sdf <= 1.5) | (wave_hand_sdf <= 1.5)
        r_face = np.clip(np.sqrt(hx * hx + hy * hy), 0.0, 1.2)
        skin_shade = 1.04 - 0.18 * (r_face**2)
        skin_rgb = np.empty((height, width, 3), dtype=np.float32)
        skin_rgb[..., 0] = 216.0 * skin_shade
        skin_rgb[..., 1] = 166.0 * skin_shade
        skin_rgb[..., 2] = 132.0 * skin_shade
        # Chin shadow on neck
        chin_shadow = (neck_sdf <= 1.5) & (head_sdf > 0.0) & (py < head_cy + 1.08 * head_ry)
        skin_rgb[chin_shadow] *= 0.78
        fg = np.where(skin_mask[..., None], skin_rgb, fg)

        # 3. Facial features (eyes, eyebrows, mouth) for unmistakable person likeness
        eye_y = head_cy - 0.08 * head_ry
        eye_dx = 0.34 * head_rx
        for side in (-1.0, 1.0):
            ex = cx + side * eye_dx
            sclera = ((px - ex) / (0.14 * head_rx)) ** 2 + (
                (py - eye_y) / (0.08 * head_ry)
            ) ** 2 <= 1.0
            iris = ((px - ex) / (0.065 * head_rx)) ** 2 + (
                (py - eye_y) / (0.065 * head_ry)
            ) ** 2 <= 1.0
            brow = (np.abs(px - ex) < 0.17 * head_rx) & (
                np.abs(py - (eye_y - 0.14 * head_ry)) < 0.03 * head_ry
            )
            fg[sclera] = np.array([238.0, 238.0, 240.0], dtype=np.float32)
            fg[iris] = np.array([38.0, 30.0, 28.0], dtype=np.float32)
            fg[brow] = np.array([48.0, 32.0, 24.0], dtype=np.float32)

        mouth_m = ((px - cx) / (0.20 * head_rx)) ** 2 + (
            (py - (head_cy + 0.42 * head_ry)) / (0.045 * head_ry)
        ) ** 2 <= 1.0
        fg[mouth_m] = np.array([164.0, 88.0, 84.0], dtype=np.float32)

        # 4. Textured dark-brown hair cap over top/sides of head
        hair_cap = (head_sdf <= 1.5) & (
            (py < head_cy - 0.32 * head_ry + 0.12 * head_ry * np.sin((px - cx) / (0.35 * head_rx)))
            | ((np.abs(px - cx) > 0.78 * head_rx) & (py < head_cy + 0.25 * head_ry))
        )
        strand = np.sin((px - cx) * 0.55 + (py - head_cy) * 0.15) > 0.55
        hair_rgb = np.where(
            strand[..., None],
            np.array([82.0, 56.0, 40.0], dtype=np.float32),
            np.array([48.0, 32.0, 24.0], dtype=np.float32),
        )
        fg = np.where(hair_cap[..., None], hair_rgb, fg)

        # Composite over clean plate (strictly 0 delta where alpha == 0)
        comp = alpha[..., None] * fg + (1.0 - alpha[..., None]) * clean_f32
        if illumination_drift != 0.0:
            comp = comp * drift_gain
        frames_rgb.append(np.clip(np.rint(comp), 0.0, 255.0).astype(np.uint8))
        gt_masks_u8.append(gt_mask)

    return clean_plate_rgb, frames_rgb, gt_masks_u8


def write_video_file(
    frames_rgb: Sequence[np.ndarray],
    out_path: Path,
    fps: int = 30,
) -> Path:
    """Write a sequence of uint8 RGB frames deterministically to MP4 or AVI."""
    if not frames_rgb:
        raise ValueError("frames_rgb must be non-empty")
    if fps < 1:
        raise ValueError(f"fps must be >= 1, got {fps}")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    first = np.asarray(frames_rgb[0])
    if first.ndim != 3 or first.shape[2] != 3 or first.dtype != np.uint8:
        raise ValueError(
            f"Expected uint8 (H, W, 3) frames, got shape={first.shape}, dtype={first.dtype}"
        )
    height, width, _ = first.shape
    for idx, frame in enumerate(frames_rgb):
        arr = np.asarray(frame)
        if arr.shape != (height, width, 3) or arr.dtype != np.uint8:
            raise ValueError(
                f"Frame {idx} shape/dtype mismatch: expected ({height}, {width}, 3) uint8, "
                f"got {arr.shape} {arr.dtype}"
            )

    suffix = out_path.suffix.lower()
    ffmpeg_bin = _find_ffmpeg()
    if ffmpeg_bin is not None and suffix in {".mp4", ".avi", ".mkv"}:
        if suffix == ".avi":
            codec_args = ["-c:v", "mjpeg", "-q:v", "3"]
        else:
            codec_args = [
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "15",
                "-pix_fmt",
                "yuv420p",
            ]
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            str(fps),
            "-i",
            "-",
            *codec_args,
            str(out_path),
        ]
        raw_bytes = b"".join(np.ascontiguousarray(f).tobytes() for f in frames_rgb)
        proc = subprocess.run(cmd, input=raw_bytes, capture_output=True, check=False)
        if proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0:
            return out_path

    try:
        import cv2  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"Neither ffmpeg nor cv2 could write video file {out_path}"
        ) from exc

    fourcc = cv2.VideoWriter_fourcc(*("MJPG" if suffix == ".avi" else "mp4v"))
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"cv2.VideoWriter failed to open {out_path}")
    try:
        for frame in frames_rgb:
            writer.write(frame[:, :, ::-1])  # RGB -> BGR
    finally:
        writer.release()

    if not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(f"Video file was not created cleanly: {out_path}")
    return out_path
