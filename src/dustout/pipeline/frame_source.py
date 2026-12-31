"""Camera permission probing and synchronous/fixture FrameSource implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod
import ctypes
import ctypes.util
from dataclasses import dataclass
import math
from pathlib import Path
import sys
import threading
import time
from types import TracebackType
from typing import Any, Callable, Literal, Sequence

import cv2
import numpy as np

from dustout.core.clock import Clock, SystemClock
from dustout.core.rng import SeededRNG
from dustout.core.types import Frame
from dustout.pipeline.cameras import Camera, pick_camera

_K_CF_STRING_ENCODING_UTF8 = 0x08000100
_VALID_MOTION_MODES = frozenset({"sway", "lean", "wave", "static"})


@dataclass(frozen=True, slots=True)
class CameraPermissionStatus:
    """Non-blocking OS camera permission and device availability snapshot."""

    state: Literal[
        "granted",
        "denied",
        "restricted",
        "not_determined",
        "unavailable",
        "fixture",
    ]
    device_count: int
    detail: str


def probe_camera_permission() -> CameraPermissionStatus:
    """Query OS camera permission status without triggering GUI TCC prompts."""
    if sys.platform != "darwin":
        return CameraPermissionStatus(
            state="unavailable",
            device_count=0,
            detail=f"macOS AVFoundation TCC pre-check not applicable on {sys.platform}",
        )

    objc_path = ctypes.util.find_library("objc") or "/usr/lib/libobjc.dylib"
    avf_path = ctypes.util.find_library("AVFoundation")
    cf_path = ctypes.util.find_library("CoreFoundation")
    if not avf_path or not cf_path:
        return CameraPermissionStatus(
            state="unavailable",
            device_count=0,
            detail="AVFoundation or CoreFoundation framework unavailable",
        )

    try:
        objc = ctypes.CDLL(objc_path)
        _ = ctypes.CDLL(avf_path)
        cf = ctypes.CDLL(cf_path)
    except OSError as exc:
        return CameraPermissionStatus(
            state="unavailable",
            device_count=0,
            detail=f"Failed to load macOS camera frameworks: {exc}",
        )

    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p

    cf.CFStringCreateWithCString.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
    ]
    cf.CFStringCreateWithCString.restype = ctypes.c_void_p
    cf.CFRelease.argtypes = [ctypes.c_void_p]
    cf.CFRelease.restype = None

    msg_long_id = ctypes.CFUNCTYPE(
        ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
    )(("objc_msgSend", objc))
    msg_ptr_id = ctypes.CFUNCTYPE(
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
    )(("objc_msgSend", objc))
    msg_ulong_0 = ctypes.CFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p, ctypes.c_void_p)(
        ("objc_msgSend", objc)
    )

    av_capture_cls = objc.objc_getClass(b"AVCaptureDevice")
    if not av_capture_cls:
        return CameraPermissionStatus(
            state="unavailable",
            device_count=0,
            detail="AVCaptureDevice Objective-C class not found",
        )

    media_type_cf = cf.CFStringCreateWithCString(None, b"vide", _K_CF_STRING_ENCODING_UTF8)
    if not media_type_cf:
        return CameraPermissionStatus(
            state="unavailable",
            device_count=0,
            detail="Failed to allocate CFString for AVMediaTypeVideo",
        )

    try:
        auth_sel = objc.sel_registerName(b"authorizationStatusForMediaType:")
        status_code = int(msg_long_id(av_capture_cls, auth_sel, media_type_cf))

        devices_sel = objc.sel_registerName(b"devicesWithMediaType:")
        devices_arr = msg_ptr_id(av_capture_cls, devices_sel, media_type_cf)
        device_count = 0
        if devices_arr:
            count_sel = objc.sel_registerName(b"count")
            device_count = int(msg_ulong_0(devices_arr, count_sel))
    finally:
        cf.CFRelease(media_type_cf)

    mapping: dict[int, tuple[Literal["not_determined", "restricted", "denied", "granted"], str]] = {
        0: ("not_determined", "Camera access not yet determined by user"),
        1: ("restricted", "Camera access restricted by system policy"),
        2: ("denied", "Camera access denied in macOS Privacy & Security settings"),
        3: ("granted", "Camera access granted"),
    }
    state, detail = mapping.get(
        status_code,
        ("not_determined", f"Unknown AVAuthorizationStatus code {status_code}"),
    )
    return CameraPermissionStatus(state=state, device_count=device_count, detail=detail)


def _show_camera_prompt() -> None:
    # On macOS, OpenCV asks for access when it opens a camera without permission. That first
    # open always fails, because it does not wait for the answer.
    cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION).release()


def request_camera_permission(
    timeout_s: float = 60.0,
    *,
    prober: Callable[[], CameraPermissionStatus] = probe_camera_permission,
    show_prompt: Callable[[], None] = _show_camera_prompt,
    poll_s: float = 0.2,
) -> CameraPermissionStatus:
    """Ask for camera access if macOS has not decided yet, and wait for the user's answer.

    Call from the main thread: OpenCV can only show the prompt from there. Returns the
    status after the answer, or ``not_determined`` if none came within ``timeout_s``.
    """
    status = prober()
    if status.state != "not_determined":
        return status
    show_prompt()
    deadline = time.monotonic() + timeout_s
    while (status := prober()).state == "not_determined" and time.monotonic() < deadline:
        time.sleep(poll_s)
    return status


@dataclass(frozen=True, slots=True)
class SourceCapabilities:
    """Capabilities and runtime metadata reported by a FrameSource."""

    width: int
    height: int
    fps: float
    source_id: str
    is_live: bool = False
    backend: str = "unknown"
    permission_state: str = "fixture"
    frame_count: int | None = None
    last_error: str | None = None


class FrameSource(ABC):
    """Abstract video frame source producing RGB24 ``Frame`` objects."""

    @abstractmethod
    def open(self, width: int = 640, height: int = 480, fps: int = 30) -> bool:
        """Open the frame source with requested geometry and rate."""

    @abstractmethod
    def read(self, timeout_ms: int = 100) -> Frame | None:
        """Read the next RGB24 ``Frame``, or return ``None`` on timeout/EOF."""

    @abstractmethod
    def close(self) -> None:
        """Close the frame source and release resources idempotently."""

    @abstractmethod
    def capabilities(self) -> SourceCapabilities:
        """Return source dimensions, rate, and status metadata."""

    @property
    @abstractmethod
    def is_open(self) -> bool:
        """Whether the source is currently open."""

    def __enter__(self) -> FrameSource:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return value


def _bgr_or_gray_to_rgb24(arr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    if arr.ndim == 2:
        rgb = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        rgb = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB)
    else:
        raise ValueError(f"Unsupported decoded camera frame shape: {arr.shape}")

    if rgb.shape[0] != target_h or rgb.shape[1] != target_w:
        rgb = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(rgb, dtype=np.uint8)


class LiveCameraSource(FrameSource):
    """Cross-platform live webcam FrameSource using OpenCV + macOS TCC pre-check."""

    def __init__(
        self,
        device_index: int = 0,
        clock: Clock | None = None,
        allow_prompt: bool = False,
        source_id: str | None = None,
        permission_prober: Callable[[], CameraPermissionStatus] | None = None,
        capture_factory: Callable[[int, int], Any] | None = None,
        camera_id: str | None = None,
        camera_lister: Callable[[], list[Camera] | None] | None = None,
    ) -> None:
        """With ``camera_lister``, opens ``camera_id`` (or the best camera) instead of a fixed index."""
        if isinstance(device_index, bool) or not isinstance(device_index, int) or device_index < 0:
            raise ValueError(f"device_index must be non-negative int, got {device_index!r}")
        self._device_index = device_index
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._allow_prompt = bool(allow_prompt)
        self._source_id = source_id or f"camera:{device_index}"
        self._permission_prober = permission_prober
        self._capture_factory = capture_factory
        self._camera_lister = camera_lister
        self.camera_id = camera_id
        """The camera to open next, or ``None`` for the best one. Takes effect in ``open()``."""
        self.camera: Camera | None = None
        """The camera in use, if its name is known."""

        self._lock = threading.Lock()
        self._changing = False  # makes read() step aside, so it can't hold the lock for long
        self._cap: Any = None
        self._is_open = False
        self._width = 640
        self._height = 480
        self._fps = 30.0
        self._seq = 0
        self._backend_name = self._default_backend_name()
        self._permission_state = "unknown"
        self._last_error: str | None = None

    @staticmethod
    def _default_backend_code() -> int:
        if sys.platform == "darwin":
            return int(getattr(cv2, "CAP_AVFOUNDATION", cv2.CAP_ANY))
        if sys.platform == "win32":
            return int(getattr(cv2, "CAP_DSHOW", getattr(cv2, "CAP_MSMF", cv2.CAP_ANY)))
        return int(cv2.CAP_ANY)

    @staticmethod
    def _default_backend_name() -> str:
        if sys.platform == "darwin":
            return "avfoundation"
        if sys.platform == "win32":
            return "dshow"
        return "opencv"

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._is_open

    @property
    def last_error(self) -> str | None:
        """Why there is no picture, if opening or reading failed (does not wait for the camera)."""
        return self._last_error

    def list_cameras(self) -> list[Camera] | None:
        return self._camera_lister() if self._camera_lister is not None else None

    def open(self, width: int = 640, height: int = 480, fps: int = 30) -> bool:
        _validate_positive_int("width", width)
        _validate_positive_int("height", height)
        _validate_positive_int("fps", fps)

        self._changing = True
        try:
            return self._open(width, height, fps)
        finally:
            self._changing = False

    def _open(self, width: int, height: int, fps: int) -> bool:
        with self._lock:
            self._close_locked()
            self._width = width
            self._height = height
            self._fps = float(fps)

            if sys.platform == "darwin" or self._permission_prober is not None:
                prober = (
                    self._permission_prober
                    if self._permission_prober is not None
                    else probe_camera_permission
                )
                perm = prober()
                self._permission_state = perm.state
                if perm.state in {"denied", "restricted"} or (
                    perm.state == "not_determined" and not self._allow_prompt
                ):
                    self._last_error = f"Camera permission {perm.state}: {perm.detail}"
                    return False
            else:
                self._permission_state = "unknown"

            index, camera = self._device_index, None
            cameras = self.list_cameras()
            if cameras is not None:
                camera = pick_camera(cameras, self.camera_id)
                if camera is None:
                    self._last_error = "No camera found. Connect one, then choose it under Camera."
                    return False
                index = camera.index

            backend_code = self._default_backend_code()
            factory = self._capture_factory if self._capture_factory is not None else cv2.VideoCapture
            try:
                cap = factory(index, backend_code)
            except Exception as exc:  # noqa: BLE001
                self._last_error = f"VideoCapture creation failed: {exc}"
                return False

            if cap is None or not cap.isOpened():
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:  # noqa: BLE001
                        pass
                name = camera.name if camera is not None else f"camera {index}"
                self._last_error = f"Could not open {name}. Another app may be using it."
                return False

            for prop, val in (
                (cv2.CAP_PROP_FRAME_WIDTH, float(width)),
                (cv2.CAP_PROP_FRAME_HEIGHT, float(height)),
                (cv2.CAP_PROP_FPS, float(fps)),
                (cv2.CAP_PROP_BUFFERSIZE, 1.0),
            ):
                try:
                    cap.set(prop, val)
                except Exception:  # noqa: BLE001
                    pass

            self._cap = cap
            self.camera = camera
            self._is_open = True
            self._seq = 0
            self._last_error = None
            return True

    def read(self, timeout_ms: int = 100) -> Frame | None:
        del timeout_ms  # OpenCV VideoCapture.read() does not support per-call timeout
        if self._changing:
            return None
        with self._lock:
            if not self._is_open or self._cap is None:
                return None
            try:
                ok, bgr = self._cap.read()
            except Exception as exc:  # noqa: BLE001
                self._last_error = f"Camera read error: {exc}"
                return None

            if not ok or bgr is None:
                return None

            rgb = _bgr_or_gray_to_rgb24(np.asarray(bgr), self._width, self._height)
            seq = self._seq
            self._seq += 1
            return Frame(
                data=rgb,
                timestamp_ns=self._clock.now_ns(),
                seq=seq,
                source_id=self._source_id,
            )

    def _close_locked(self) -> None:
        cap = self._cap
        self._cap = None
        self.camera = None
        self._is_open = False
        if cap is not None:
            try:
                cap.release()
            except Exception:  # noqa: BLE001
                pass

    def close(self) -> None:
        self._changing = True
        try:
            with self._lock:
                self._close_locked()
        finally:
            self._changing = False

    def capabilities(self) -> SourceCapabilities:
        with self._lock:
            return SourceCapabilities(
                width=self._width,
                height=self._height,
                fps=self._fps,
                source_id=self._source_id,
                is_live=True,
                backend=self._backend_name,
                permission_state=self._permission_state,
                frame_count=None,
                last_error=self._last_error,
            )


class VideoFixtureSource(FrameSource):
    """Deterministic video-file FrameSource backed by OpenCV VideoCapture."""

    def __init__(
        self,
        path: str | Path,
        loop: bool = True,
        clock: Clock | None = None,
        read_delay_s: float = 0.0,
        source_id: str = "video_fixture",
    ) -> None:
        resolved = Path(path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Video fixture file not found: {resolved}")
        if read_delay_s < 0.0:
            raise ValueError(f"read_delay_s must be >= 0.0, got {read_delay_s}")

        self._path = resolved
        self._loop = bool(loop)
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._read_delay_s = float(read_delay_s)
        self._source_id = source_id

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._cap: Any = None
        self._is_open = False
        self._width = 640
        self._height = 480
        self._fps = 30.0
        self._frame_count: int | None = None
        self._seq = 0
        self._last_error: str | None = None

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._is_open

    def open(
        self,
        width: int | None = None,
        height: int | None = None,
        fps: int | None = None,
    ) -> bool:
        if width is not None:
            _validate_positive_int("width", width)
        if height is not None:
            _validate_positive_int("height", height)
        if fps is not None:
            _validate_positive_int("fps", fps)

        with self._lock:
            self._close_locked()
            self._stop_event.clear()
            cap = cv2.VideoCapture(str(self._path))
            if not cap.isOpened():
                cap.release()
                self._last_error = f"Failed to open video fixture: {self._path}"
                return False

            native_w = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
            native_h = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            native_fps = float(cap.get(cv2.CAP_PROP_FPS))
            raw_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            self._width = width if width is not None else max(1, native_w)
            self._height = height if height is not None else max(1, native_h)
            self._fps = float(fps) if fps is not None else (native_fps if native_fps > 0.0 else 30.0)
            self._frame_count = int(round(raw_count)) if raw_count > 0.0 else None
            self._cap = cap
            self._is_open = True
            self._seq = 0
            self._last_error = None
            return True

    def read(self, timeout_ms: int = 100) -> Frame | None:
        del timeout_ms
        if self._read_delay_s > 0.0:
            if self._stop_event.wait(self._read_delay_s):
                return None

        with self._lock:
            if not self._is_open or self._cap is None:
                return None
            ok, bgr = self._cap.read()
            if (not ok or bgr is None) and self._loop:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, bgr = self._cap.read()
            if not ok or bgr is None:
                return None

            rgb = _bgr_or_gray_to_rgb24(np.asarray(bgr), self._width, self._height)
            seq = self._seq
            self._seq += 1
            return Frame(
                data=rgb,
                timestamp_ns=self._clock.now_ns(),
                seq=seq,
                source_id=self._source_id,
            )

    def _close_locked(self) -> None:
        self._stop_event.set()
        cap = self._cap
        self._cap = None
        self._is_open = False
        if cap is not None:
            try:
                cap.release()
            except Exception:  # noqa: BLE001
                pass

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def capabilities(self) -> SourceCapabilities:
        with self._lock:
            return SourceCapabilities(
                width=self._width,
                height=self._height,
                fps=self._fps,
                source_id=self._source_id,
                is_live=False,
                backend="video_fixture",
                permission_state="fixture",
                frame_count=self._frame_count,
                last_error=self._last_error,
            )


def _generate_synthetic_room_bg(width: int, height: int, rng: SeededRNG) -> np.ndarray:
    nx = ((np.arange(width, dtype=np.float32) + 0.5) / float(width))[None, :]
    ny = ((np.arange(height, dtype=np.float32) + 0.5) / float(height))[:, None]

    wall = np.empty((height, width, 3), dtype=np.float32)
    grad = 1.0 - 0.16 * (0.6 * nx + 0.4 * ny)
    wall[..., 0] = 222.0 * grad
    wall[..., 1] = 214.0 * grad
    wall[..., 2] = 202.0 * grad

    # Subtle bookshelf block on right & framed poster on left
    px0, px1 = int(round(0.08 * width)), int(round(0.26 * width))
    py0, py1 = int(round(0.14 * height)), int(round(0.46 * height))
    wall[py0:py1, px0:px1] = np.array([72.0, 98.0, 128.0], dtype=np.float32)

    bx0, bx1 = int(round(0.75 * width)), int(round(0.94 * width))
    by0, by1 = int(round(0.12 * height)), int(round(0.72 * height))
    wall[by0:by1, bx0:bx1] = np.array([92.0, 68.0, 50.0], dtype=np.float32)

    desk_y = int(round(0.80 * height))
    wall[desk_y:, :] = np.array([128.0, 92.0, 64.0], dtype=np.float32)

    grain = rng.normal(0.0, 2.0, size=(height, width, 1), dtype=np.float32)
    return np.clip(np.rint(wall + grain), 0.0, 255.0).astype(np.uint8)


def _render_synthetic_person_frame(
    clean_bg_f32: np.ndarray,
    frame_idx: int,
    fps: float,
    motion_mode: str,
    illumination_drift: float,
    fabric_noise: np.ndarray,
) -> np.ndarray:
    height, width, _ = clean_bg_f32.shape
    t = float(frame_idx) / max(1.0, fps)
    drift_gain = (
        1.0 + illumination_drift * math.sin(2.0 * math.pi * t / 4.0)
        if illumination_drift != 0.0
        else 1.0
    )

    if motion_mode == "static":
        dx_px, dy_px = 0.0, 0.0
    elif motion_mode == "lean":
        dx_px = 0.060 * width * math.sin(2.0 * math.pi * t / 2.4)
        dy_px = 0.008 * height * abs(math.sin(2.0 * math.pi * t / 2.4))
    else:
        dx_px = 0.035 * width * math.sin(2.0 * math.pi * t / 3.0)
        dy_px = 0.012 * height * math.sin(2.0 * math.pi * t / 1.8)

    px = (np.arange(width, dtype=np.float32) + 0.5)[None, :]
    py = (np.arange(height, dtype=np.float32) + 0.5)[:, None]
    scale_h = float(height)

    cx = 0.50 * width + dx_px
    head_cy = 0.34 * height + dy_px
    head_rx = 0.135 * scale_h
    head_ry = 0.165 * scale_h

    hx = (px - cx) / head_rx
    hy = (py - head_cy) / head_ry
    head_sdf = (np.sqrt(hx * hx + hy * hy) - 1.0) * min(head_rx, head_ry)

    neck_rx = 0.058 * scale_h
    neck_top = head_cy + 0.72 * head_ry
    neck_bot = head_cy + 1.38 * head_ry
    neck_sdf = np.maximum(np.abs(px - cx) - neck_rx, np.maximum(neck_top - py, py - neck_bot))

    sh_cy = 0.80 * height + dy_px
    sh_rx = 0.33 * scale_h
    sh_ry = 0.30 * scale_h
    sx = (px - cx) / sh_rx
    sy = np.minimum((py - sh_cy) / sh_ry, 0.0)
    torso_ell_sdf = (np.sqrt(sx * sx + sy * sy) - 1.0) * min(sh_rx, sh_ry)
    torso_side_sdf = np.abs(px - cx) - sh_rx * (
        1.0 + 0.12 * np.clip((py - sh_cy) / (0.25 * scale_h), 0.0, 1.0)
    )
    torso_sdf = np.where(py <= sh_cy, torso_ell_sdf, torso_side_sdf)

    body_sdf = np.minimum(head_sdf, np.minimum(neck_sdf, torso_sdf))
    t_aa = np.clip(0.5 - body_sdf / 2.5, 0.0, 1.0)
    alpha = (t_aa * t_aa * (3.0 - 2.0 * t_aa)).astype(np.float32)

    rel_x = (px - cx) / scale_h
    rel_y = (py - sh_cy) / scale_h
    shirt_col = np.empty((height, width, 3), dtype=np.float32)
    shirt_col[..., 0] = 28.0
    shirt_col[..., 1] = 118.0
    shirt_col[..., 2] = 166.0
    shirt_col = np.where(
        (np.sin(rel_y * 70.0) > 0.6)[..., None],
        np.array([224.0, 102.0, 56.0], dtype=np.float32),
        shirt_col,
    )
    shirt_col = np.clip(shirt_col + fabric_noise, 0.0, 255.0)

    skin_mask = (neck_sdf <= 1.5) | (head_sdf <= 1.5)
    skin_rgb = np.array([214.0, 164.0, 130.0], dtype=np.float32)
    fg = np.where(skin_mask[..., None], skin_rgb, shirt_col)

    hair_mask = (head_sdf <= 1.5) & (py < head_cy - 0.28 * head_ry)
    fg = np.where(hair_mask[..., None], np.array([50.0, 34.0, 26.0], dtype=np.float32), fg)

    comp = alpha[..., None] * fg + (1.0 - alpha[..., None]) * clean_bg_f32
    if illumination_drift != 0.0:
        comp = comp * drift_gain
    return np.ascontiguousarray(np.clip(np.rint(comp), 0.0, 255.0).astype(np.uint8))


class SyntheticPersonSource(FrameSource):
    """Self-contained deterministic person-in-room synthetic FrameSource."""

    def __init__(
        self,
        seed: int = 42,
        motion_mode: str = "sway",
        include_empty_lead_frames: int = 0,
        illumination_drift: float = 0.0,
        read_delay_s: float = 0.0,
        max_frames: int | None = None,
        loop: bool = True,
        frames: Sequence[np.ndarray] | None = None,
        clock: Clock | None = None,
        source_id: str = "synthetic_person",
    ) -> None:
        if motion_mode not in _VALID_MOTION_MODES:
            raise ValueError(
                f"motion_mode must be one of {sorted(_VALID_MOTION_MODES)}, got {motion_mode!r}"
            )
        if include_empty_lead_frames < 0:
            raise ValueError("include_empty_lead_frames must be >= 0")
        if read_delay_s < 0.0:
            raise ValueError("read_delay_s must be >= 0.0")
        if max_frames is not None and (isinstance(max_frames, bool) or max_frames < 0):
            raise ValueError("max_frames must be None or non-negative int")

        self._seed = seed
        self._motion_mode = motion_mode
        self._include_empty_lead_frames = include_empty_lead_frames
        self._illumination_drift = float(illumination_drift)
        self._read_delay_s = float(read_delay_s)
        self._max_frames = max_frames
        self._loop = bool(loop)
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._source_id = source_id

        self._custom_frames: list[np.ndarray] | None = None
        if frames is not None:
            validated: list[np.ndarray] = []
            for item in frames:
                arr = np.asarray(item)
                if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
                    raise ValueError(
                        f"SyntheticPersonSource custom frames must be uint8 (H, W, 3), "
                        f"got {arr.shape} {arr.dtype}"
                    )
                validated.append(np.ascontiguousarray(arr.copy()))
            self._custom_frames = validated

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._is_open = False
        self._width = 640
        self._height = 480
        self._fps = 30.0
        self._seq = 0
        self._clean_bg_u8: np.ndarray | None = None
        self._clean_bg_f32: np.ndarray | None = None
        self._fabric_noise: np.ndarray | None = None

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._is_open

    def open(self, width: int = 640, height: int = 480, fps: int = 30) -> bool:
        _validate_positive_int("width", width)
        _validate_positive_int("height", height)
        _validate_positive_int("fps", fps)

        with self._lock:
            self._stop_event.clear()
            self._width = width
            self._height = height
            self._fps = float(fps)
            self._seq = 0
            if self._custom_frames is None:
                rng = SeededRNG(self._seed)
                bg_u8 = _generate_synthetic_room_bg(width, height, rng.spawn_child(1))
                self._clean_bg_u8 = bg_u8
                self._clean_bg_f32 = bg_u8.astype(np.float32)
                self._fabric_noise = rng.spawn_child(2).normal(
                    0.0, 3.5, size=(height, width, 1), dtype=np.float32
                )
            self._is_open = True
            return True

    def read(self, timeout_ms: int = 100) -> Frame | None:
        del timeout_ms
        if self._read_delay_s > 0.0:
            if self._stop_event.wait(self._read_delay_s):
                return None

        with self._lock:
            if not self._is_open:
                return None
            if self._max_frames is not None and self._seq >= self._max_frames:
                return None

            idx = self._seq
            if self._custom_frames is not None:
                n = len(self._custom_frames)
                if n == 0:
                    return None
                if idx >= n:
                    if not self._loop:
                        return None
                    idx = idx % n
                rgb = self._custom_frames[idx]
                if rgb.shape[0] != self._height or rgb.shape[1] != self._width:
                    rgb = cv2.resize(
                        rgb, (self._width, self._height), interpolation=cv2.INTER_AREA
                    )
                out = np.ascontiguousarray(rgb.copy(), dtype=np.uint8)
            else:
                assert self._clean_bg_u8 is not None
                assert self._clean_bg_f32 is not None
                assert self._fabric_noise is not None
                if idx < self._include_empty_lead_frames:
                    out = self._clean_bg_u8.copy()
                else:
                    out = _render_synthetic_person_frame(
                        clean_bg_f32=self._clean_bg_f32,
                        frame_idx=idx,
                        fps=self._fps,
                        motion_mode=self._motion_mode,
                        illumination_drift=self._illumination_drift,
                        fabric_noise=self._fabric_noise,
                    )

            seq = self._seq
            self._seq += 1
            return Frame(
                data=out,
                timestamp_ns=self._clock.now_ns(),
                seq=seq,
                source_id=self._source_id,
            )

    def close(self) -> None:
        with self._lock:
            self._stop_event.set()
            self._is_open = False

    def capabilities(self) -> SourceCapabilities:
        with self._lock:
            frame_count = (
                len(self._custom_frames)
                if self._custom_frames is not None
                else self._max_frames
            )
            return SourceCapabilities(
                width=self._width,
                height=self._height,
                fps=self._fps,
                source_id=self._source_id,
                is_live=False,
                backend="synthetic_person",
                permission_state="fixture",
                frame_count=frame_count,
                last_error=None,
            )


class FixtureFrameSource(FrameSource):
    """Unified deterministic fixture FrameSource delegating to video or synthetic source."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        frames: Sequence[np.ndarray] | None = None,
        loop: bool = True,
        clock: Clock | None = None,
        read_delay_s: float = 0.0,
        seed: int = 42,
        motion_mode: str = "sway",
        include_empty_lead_frames: int = 0,
        illumination_drift: float = 0.0,
        max_frames: int | None = None,
        source_id: str | None = None,
    ) -> None:
        if path is not None:
            self._delegate: FrameSource = VideoFixtureSource(
                path=path,
                loop=loop,
                clock=clock,
                read_delay_s=read_delay_s,
                source_id=source_id or "video_fixture",
            )
        else:
            self._delegate = SyntheticPersonSource(
                seed=seed,
                motion_mode=motion_mode,
                include_empty_lead_frames=include_empty_lead_frames,
                illumination_drift=illumination_drift,
                read_delay_s=read_delay_s,
                max_frames=max_frames,
                loop=loop,
                frames=frames,
                clock=clock,
                source_id=source_id or "fixture_synthetic",
            )

    @property
    def is_open(self) -> bool:
        return self._delegate.is_open

    def open(self, width: int = 640, height: int = 480, fps: int = 30) -> bool:
        return self._delegate.open(width=width, height=height, fps=fps)

    def read(self, timeout_ms: int = 100) -> Frame | None:
        return self._delegate.read(timeout_ms=timeout_ms)

    def close(self) -> None:
        self._delegate.close()

    def capabilities(self) -> SourceCapabilities:
        return self._delegate.capabilities()


__all__ = [
    "CameraPermissionStatus",
    "FixtureFrameSource",
    "FrameSource",
    "LiveCameraSource",
    "SourceCapabilities",
    "SyntheticPersonSource",
    "VideoFixtureSource",
    "probe_camera_permission",
    "request_camera_permission",
]
