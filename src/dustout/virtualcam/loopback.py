"""In-memory loopback and frame-sequence recorder virtual camera sinks."""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import shutil
import struct
import subprocess
import zlib

import numpy as np

from dustout.virtualcam.sink import (
    VirtualCamDeviceStatus,
    VirtualCameraSink,
    validate_rgb_frame,
    validate_stream_params,
)

_HOMEBREW_FFMPEG = Path("/opt/homebrew/bin/ffmpeg")


def _find_ffmpeg() -> str | None:
    which_path = shutil.which("ffmpeg")
    if which_path:
        return which_path
    if _HOMEBREW_FFMPEG.exists() and _HOMEBREW_FFMPEG.is_file():
        return str(_HOMEBREW_FFMPEG)
    return None


def _write_png_rgb24(path: Path, frame_rgb: np.ndarray) -> None:
    """Write an RGB24 uint8 numpy array to a PNG file."""
    try:
        from PIL import Image  # type: ignore[import-not-found]

        Image.fromarray(frame_rgb, mode="RGB").save(path)
        return
    except ImportError:
        pass

    # Pure-stdlib PNG fallback (RGB8, color type 2)
    h, w, _ = frame_rgb.shape
    raw_rows = b"".join(b"\x00" + frame_rgb[row].tobytes() for row in range(h))

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw_rows, level=1)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )
    path.write_bytes(png_bytes)


class LoopbackVirtualCamSink(VirtualCameraSink):
    """Thread-safe in-memory virtual camera sink for testing and E2E verification."""

    def __init__(self, max_history: int = 300, store_frames: bool = True) -> None:
        if isinstance(max_history, bool) or not isinstance(max_history, int):
            raise TypeError(f"max_history must be int, got {type(max_history).__name__}")
        if max_history < 1:
            raise ValueError(f"max_history must be >= 1, got {max_history}")
        if not isinstance(store_frames, bool):
            raise TypeError(f"store_frames must be bool, got {type(store_frames).__name__}")

        super().__init__(backend="loopback")
        self._max_history = max_history
        self._store_frames = store_frames
        self._history: deque[tuple[int, np.ndarray]] = deque(maxlen=max_history)
        self._latest_entry: tuple[int, np.ndarray] | None = None

    def open(self, width: int, height: int, fps: int) -> bool:
        with self._lock:
            already_open, increment_reopen = self._begin_open_locked(width, height, fps)
            if already_open:
                return True
            if self._is_open:
                self._is_open = False
            self._mark_opened_locked(width, height, fps, increment_reopen=increment_reopen)
            return True

    def send(self, frame_rgb: np.ndarray, pts_ns: int) -> bool:
        with self._lock:
            if not self._is_open:
                self._dropped_frames += 1
                return False
            contiguous = validate_rgb_frame(frame_rgb, pts_ns, self._width, self._height)
            copied = contiguous.copy()
            self._latest_entry = (pts_ns, copied)
            if self._store_frames:
                self._history.append((pts_ns, copied))
            self._record_send_success_locked(pts_ns)
            return True

    def close(self) -> None:
        with self._lock:
            self._is_open = False

    def frames(self, copy: bool = True) -> list[np.ndarray]:
        """Return captured frames in chronological order."""
        with self._lock:
            if copy:
                return [arr.copy() for _, arr in self._history]
            return [arr for _, arr in self._history]

    def frames_with_pts(self, copy: bool = True) -> list[tuple[int, np.ndarray]]:
        """Return ``(pts_ns, frame_rgb)`` tuples in chronological order."""
        with self._lock:
            if copy:
                return [(pts, arr.copy()) for pts, arr in self._history]
            return list(self._history)

    def latest(self, copy: bool = True) -> tuple[int, np.ndarray] | None:
        """Return the most recent ``(pts_ns, frame_rgb)`` or ``None`` if empty."""
        with self._lock:
            if self._latest_entry is None:
                return None
            pts, arr = self._latest_entry
            return (pts, arr.copy() if copy else arr)

    def clear(self) -> None:
        """Clear stored frame history without altering open/continuity state."""
        with self._lock:
            self._history.clear()
            self._latest_entry = None

    def simulate_disconnect(self, reason: str = "simulated_disconnect") -> None:
        """Simulate an unexpected mid-stream disconnect for continuity tests."""
        with self._lock:
            self._record_disconnect_locked(reason)

    def probe_status(self) -> VirtualCamDeviceStatus:
        return VirtualCamDeviceStatus(
            backend="loopback",
            available=True,
            ready=True,
            device_name="Dustout Loopback",
        )


class FrameSequenceRecorderSink(VirtualCameraSink):
    """Virtual camera sink that records PNG sequences, manifest, and optional video."""

    def __init__(
        self,
        output_dir: str | Path,
        inner: VirtualCameraSink | None = None,
        write_pngs: bool = True,
        write_video: bool = False,
        video_filename: str = "output.mp4",
    ) -> None:
        super().__init__(backend="recorder")
        self._output_dir = Path(output_dir)
        self._inner = inner
        self._write_pngs = write_pngs
        self._write_video = write_video
        self._video_filename = video_filename
        self._manifest_entries: list[dict[str, object]] = []
        self._video_frames: list[np.ndarray] = []

    def open(self, width: int, height: int, fps: int) -> bool:
        with self._lock:
            already_open, increment_reopen = self._begin_open_locked(width, height, fps)
            if already_open:
                return True
            if self._is_open:
                self.close()
            validate_stream_params(width, height, fps)
            if self._inner is not None:
                if not self._inner.open(width, height, fps):
                    self._last_error = self._inner.stats().last_error or "inner sink open failed"
                    return False
            self._output_dir.mkdir(parents=True, exist_ok=True)
            self._mark_opened_locked(width, height, fps, increment_reopen=increment_reopen)
            return True

    def send(self, frame_rgb: np.ndarray, pts_ns: int) -> bool:
        with self._lock:
            if not self._is_open:
                self._dropped_frames += 1
                return False
            contiguous = validate_rgb_frame(frame_rgb, pts_ns, self._width, self._height)

            if self._inner is not None:
                if not self._inner.send(contiguous, pts_ns):
                    inner_err = self._inner.stats().last_error or "inner sink send failed"
                    self._record_disconnect_locked(inner_err)
                    return False

            idx = self._frames_sent
            filename: str | None = None
            if self._write_pngs:
                filename = f"frame_{idx:06d}.png"
                _write_png_rgb24(self._output_dir / filename, contiguous)
            if self._write_video:
                self._video_frames.append(contiguous.copy())
            entry: dict[str, object] = {"index": idx, "pts_ns": pts_ns}
            if filename is not None:
                entry["filename"] = filename
            self._manifest_entries.append(entry)

            self._record_send_success_locked(pts_ns)
            return True

    def close(self) -> None:
        with self._lock:
            was_open = self._is_open
            self._is_open = False
            if was_open or self._manifest_entries:
                self._output_dir.mkdir(parents=True, exist_ok=True)
                manifest = {
                    "width": self._width,
                    "height": self._height,
                    "fps": self._fps,
                    "frames_sent": self._frames_sent,
                    "frames": self._manifest_entries,
                }
                (self._output_dir / "manifest.json").write_text(
                    json.dumps(manifest, indent=2),
                    encoding="utf-8",
                )
            if self._write_video and self._video_frames and self._width > 0 and self._height > 0:
                self._export_video_locked(self._output_dir / self._video_filename)
                self._video_frames.clear()
            if self._inner is not None:
                self._inner.close()

    def _export_video_locked(self, out_path: Path) -> None:
        ffmpeg_bin = _find_ffmpeg()
        suffix = out_path.suffix.lower()
        if ffmpeg_bin is not None and suffix in {".mp4", ".avi", ".mkv"}:
            codec_args = (
                ["-c:v", "mjpeg", "-q:v", "3"]
                if suffix == ".avi"
                else [
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-crf",
                    "15",
                    "-pix_fmt",
                    "yuv420p",
                ]
            )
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
                f"{self._width}x{self._height}",
                "-framerate",
                str(max(1, self._fps)),
                "-i",
                "-",
                *codec_args,
                str(out_path),
            ]
            raw = b"".join(np.ascontiguousarray(f).tobytes() for f in self._video_frames)
            proc = subprocess.run(cmd, input=raw, capture_output=True, check=False)
            if proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0:
                return

        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError:
            return
        fourcc = cv2.VideoWriter_fourcc(*("MJPG" if suffix == ".avi" else "mp4v"))
        writer = cv2.VideoWriter(
            str(out_path), fourcc, float(max(1, self._fps)), (self._width, self._height)
        )
        if not writer.isOpened():
            return
        try:
            for frame in self._video_frames:
                writer.write(frame[:, :, ::-1])
        finally:
            writer.release()

    def probe_status(self) -> VirtualCamDeviceStatus:
        if self._inner is not None:
            return self._inner.probe_status()
        return VirtualCamDeviceStatus(
            backend="recorder",
            available=True,
            ready=True,
            device_name=str(self._output_dir),
        )


__all__ = ["FrameSequenceRecorderSink", "LoopbackVirtualCamSink"]
