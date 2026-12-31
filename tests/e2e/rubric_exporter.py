"""Annotated PNG contact-sheet exporter and clean-plate metrics for Agent-as-Judge rubric."""

from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path
from typing import Sequence

import numpy as np

RUBRIC_STAGE_LABELS: tuple[str, ...] = (
    "T0_pre_trigger",
    "T1_onset",
    "T2_early_dust",
    "T3_mid_drift",
    "T4_late_fade",
    "T5_completed_clean_plate",
)

# Minimal 5x7 uppercase/symbol bitmap glyphs (rows top-to-bottom, 5 bits per row)
_FONT_5X7: dict[str, tuple[int, ...]] = {
    " ": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00),
    "_": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F),
    "-": (0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00),
    ".": (0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C),
    ":": (0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00),
    "/": (0x01, 0x02, 0x04, 0x04, 0x08, 0x10, 0x00),
    "(": (0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02),
    ")": (0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08),
    "%": (0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03),
    "0": (0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E),
    "1": (0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "2": (0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F),
    "3": (0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E),
    "4": (0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02),
    "5": (0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E),
    "6": (0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E),
    "7": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08),
    "8": (0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E),
    "9": (0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C),
    "A": (0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "B": (0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E),
    "C": (0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E),
    "D": (0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C),
    "E": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F),
    "F": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10),
    "G": (0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F),
    "H": (0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "I": (0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "J": (0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C),
    "K": (0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11),
    "L": (0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F),
    "M": (0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11),
    "N": (0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11),
    "O": (0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "P": (0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10),
    "Q": (0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D),
    "R": (0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11),
    "S": (0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E),
    "T": (0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    "U": (0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "V": (0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "W": (0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11),
    "X": (0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11),
    "Y": (0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04),
    "Z": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F),
}


def _resize_bilinear_numpy(img: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Resize uint8 RGB HxWx3 image using pure NumPy bilinear interpolation."""
    in_h, in_w, _ = img.shape
    if in_w == out_w and in_h == out_h:
        return img.copy()
    x = np.linspace(0.0, float(in_w - 1), out_w, dtype=np.float32)
    y = np.linspace(0.0, float(in_h - 1), out_h, dtype=np.float32)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, in_w - 1)
    y1 = np.minimum(y0 + 1, in_h - 1)
    wx = (x - x0)[None, :, None]
    wy = (y - y0)[:, None, None]

    c00 = img[y0[:, None], x0[None, :]].astype(np.float32)
    c01 = img[y0[:, None], x1[None, :]].astype(np.float32)
    c10 = img[y1[:, None], x0[None, :]].astype(np.float32)
    c11 = img[y1[:, None], x1[None, :]].astype(np.float32)

    top = c00 * (1.0 - wx) + c01 * wx
    bot = c10 * (1.0 - wx) + c11 * wx
    out = top * (1.0 - wy) + bot * wy
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)


def _draw_bitmap_text(
    canvas: np.ndarray,
    x: int,
    y: int,
    text: str,
    color: tuple[int, int, int] = (242, 245, 250),
    scale: int = 2,
) -> None:
    """Render crisp ASCII 5x7 bitmap text onto uint8 RGB canvas in pure NumPy."""
    h, w, _ = canvas.shape
    col_arr = np.array(color, dtype=np.uint8)
    cur_x = x
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for row_idx, bits in enumerate(glyph):
            for col_idx in range(5):
                if bits & (1 << (4 - col_idx)):
                    py0 = y + row_idx * scale
                    px0 = cur_x + col_idx * scale
                    py1 = min(h, py0 + scale)
                    px1 = min(w, px0 + scale)
                    if py0 >= 0 and px0 >= 0 and py0 < py1 and px0 < px1:
                        canvas[py0:py1, px0:px1] = col_arr
        cur_x += 6 * scale
        if cur_x >= w:
            break


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def _write_png_rgb_stdlib(path: Path, rgb: np.ndarray) -> None:
    """Encode a uint8 RGB array as a valid PNG using only stdlib zlib + struct."""
    h, w, _ = rgb.shape
    raw_rows = b"".join(b"\x00" + np.ascontiguousarray(rgb[r]).tobytes() for r in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw_rows, level=6)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )
    path.write_bytes(png_bytes)


def compute_clean_plate_metrics(
    frame_rgb: np.ndarray,
    clean_plate_rgb: np.ndarray,
) -> tuple[float, int]:
    """Compute exact (MAE, max_abs_diff) between uint8 RGB frames without underflow."""
    a = np.asarray(frame_rgb)
    b = np.asarray(clean_plate_rgb)
    if a.ndim != 3 or a.shape[2] != 3 or b.ndim != 3 or b.shape[2] != 3:
        raise ValueError(
            f"Expected (H, W, 3) RGB arrays, got {a.shape} and {b.shape}"
        )
    if a.shape != b.shape:
        raise ValueError(
            f"Frame shape mismatch: {a.shape} != {b.shape}"
        )
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return float(diff.mean()), int(diff.max())


def select_rubric_keyframes(
    frames: Sequence[np.ndarray],
    trigger_idx: int,
    completion_idx: int,
) -> tuple[list[np.ndarray], list[str]]:
    """Select the 6 canonical Agent-as-Judge stage keyframes from a rendered sequence."""
    if not frames:
        raise ValueError("frames must be non-empty")
    last = len(frames) - 1
    if not (0 <= trigger_idx <= last):
        raise ValueError(f"trigger_idx ({trigger_idx}) out of range [0, {last}]")
    if not (trigger_idx <= completion_idx <= last):
        raise ValueError(
            f"completion_idx ({completion_idx}) must be in [{trigger_idx}, {last}]"
        )

    span = max(1, completion_idx - trigger_idx)
    indices = [
        max(0, trigger_idx - 1),
        min(last, trigger_idx + 1),
        min(last, trigger_idx + int(round(0.20 * span))),
        min(last, trigger_idx + int(round(0.50 * span))),
        min(last, trigger_idx + int(round(0.85 * span))),
        min(last, completion_idx + 1),
    ]
    selected = [np.asarray(frames[idx], dtype=np.uint8) for idx in indices]
    return selected, list(RUBRIC_STAGE_LABELS)


def export_frame_strip(
    frames: Sequence[np.ndarray],
    labels: Sequence[str],
    out_path: Path,
    *,
    cols: int = 3,
    panel_width: int = 320,
    header_height: int = 32,
    pad: int = 8,
) -> Path:
    """Export an annotated RGB PNG contact sheet of labeled frames."""
    if not frames:
        raise ValueError("frames must be non-empty")
    if len(frames) != len(labels):
        raise ValueError(
            f"frames ({len(frames)}) and labels ({len(labels)}) must have equal length"
        )
    if cols < 1:
        raise ValueError(f"cols must be >= 1, got {cols}")
    if panel_width < 32:
        raise ValueError(f"panel_width must be >= 32, got {panel_width}")

    validated: list[np.ndarray] = []
    for idx, f in enumerate(frames):
        arr = np.asarray(f)
        if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
            raise ValueError(
                f"Frame {idx} must be uint8 (H, W, 3), got {arr.shape} {arr.dtype}"
            )
        validated.append(arr)

    first_h, first_w, _ = validated[0].shape
    panel_height = max(24, int(round(panel_width * (float(first_h) / float(first_w)))))
    used_cols = min(cols, len(validated))
    rows = int(math.ceil(len(validated) / float(used_cols)))

    cell_w = panel_width + 2
    cell_h = header_height + panel_height + 2
    canvas_w = pad + used_cols * (cell_w + pad)
    canvas_h = pad + rows * (cell_h + pad)

    canvas = np.full((canvas_h, canvas_w, 3), (24, 26, 32), dtype=np.uint8)

    pil_available = False
    try:
        from PIL import Image, ImageDraw, ImageFont  # type: ignore[import-not-found]

        pil_available = True
    except ModuleNotFoundError:
        pil_available = False

    resized_panels: list[np.ndarray] = []
    for arr in validated:
        if pil_available:
            im = Image.fromarray(arr, mode="RGB").resize(
                (panel_width, panel_height),
                resample=Image.Resampling.BILINEAR,
            )
            resized_panels.append(np.asarray(im, dtype=np.uint8))
        else:
            resized_panels.append(_resize_bilinear_numpy(arr, panel_width, panel_height))

    border_col = np.array([72, 78, 92], dtype=np.uint8)
    header_col = np.array([14, 16, 20], dtype=np.uint8)

    for idx, (panel, label) in enumerate(zip(resized_panels, labels)):
        r = idx // used_cols
        c = idx % used_cols
        x0 = pad + c * (cell_w + pad)
        y0 = pad + r * (cell_h + pad)

        # Panel border
        canvas[y0 : y0 + cell_h, x0 : x0 + cell_w] = border_col
        # Header background
        canvas[y0 + 1 : y0 + 1 + header_height, x0 + 1 : x0 + 1 + panel_width] = header_col
        # Frame content
        py = y0 + 1 + header_height
        px = x0 + 1
        canvas[py : py + panel_height, px : px + panel_width] = panel

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if pil_available:
        pil_canvas = Image.fromarray(canvas, mode="RGB")
        draw = ImageDraw.Draw(pil_canvas)
        try:
            font = ImageFont.load_default(size=15)
        except TypeError:
            font = ImageFont.load_default()
        for idx, label in enumerate(labels):
            r = idx // used_cols
            c = idx % used_cols
            x0 = pad + c * (cell_w + pad) + 8
            y0 = pad + r * (cell_h + pad) + max(4, (header_height - 16) // 2)
            draw.text((x0, y0), str(label), fill=(242, 245, 250), font=font)
        pil_canvas.save(str(out_path), format="PNG")
    else:
        for idx, label in enumerate(labels):
            r = idx // used_cols
            c = idx % used_cols
            x0 = pad + c * (cell_w + pad) + 8
            y0 = pad + r * (cell_h + pad) + max(4, (header_height - 14) // 2)
            _draw_bitmap_text(canvas, x0, y0, str(label), scale=2)
        _write_png_rgb_stdlib(out_path, canvas)

    return out_path
