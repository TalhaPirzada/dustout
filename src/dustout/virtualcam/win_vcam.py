"""Windows DirectShow / OBS virtual camera probe and pyvirtualcam sink adapter."""

from __future__ import annotations

import importlib
import sys
from typing import Any, Callable

import numpy as np

from dustout.virtualcam.sink import (
    VirtualCamDeviceStatus,
    VirtualCameraSink,
    validate_rgb_frame,
    validate_stream_params,
)

_UNSET: Any = object()

_OBS_DIRECTSHOW_CLSID = r"CLSID\{A3FCE0F5-3493-419F-958A-ABA1250EC20B}"
_UNITY_CAPTURE_CLSID = r"CLSID\{5C2CD55C-92AD-4999-8666-912BD3E70010}"


def _default_win_registry_probe(clsid_subkey: str) -> bool:
    if sys.platform != "win32":
        return False
    try:
        import winreg  # type: ignore[import-not-found]

        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, clsid_subkey):
            return True
    except OSError:
        return False


def _resolve_pyvirtualcam(pyvirtualcam_module: Any) -> Any | None:
    if pyvirtualcam_module is not _UNSET:
        return pyvirtualcam_module
    try:
        return importlib.import_module("pyvirtualcam")
    except ImportError:
        return None


def probe_win_vcam_status(
    *,
    platform: str | None = None,
    backend: str = "obs",
    registry_probe: Callable[[str], bool] | None = None,
    pyvirtualcam_module: Any = _UNSET,
) -> VirtualCamDeviceStatus:
    """Probe Windows DirectShow / OBS Virtual Camera availability safely on any OS."""
    plat = sys.platform if platform is None else platform
    if plat != "win32":
        return VirtualCamDeviceStatus(
            backend="win_vcam",
            available=False,
            ready=False,
            limitation_reason="WinVirtualCamSink requires Windows (DirectShow / OBS Virtual Camera)",
            details={"platform": plat, "requested_backend": backend},
        )

    probe_fn = registry_probe if registry_probe is not None else _default_win_registry_probe
    obs_registered = False
    unity_registered = False
    try:
        obs_registered = bool(probe_fn(_OBS_DIRECTSHOW_CLSID))
    except Exception:  # noqa: BLE001
        obs_registered = False
    try:
        unity_registered = bool(probe_fn(_UNITY_CAPTURE_CLSID))
    except Exception:  # noqa: BLE001
        unity_registered = False

    driver_available = obs_registered or unity_registered
    pvc = _resolve_pyvirtualcam(pyvirtualcam_module)
    has_pvc = pvc is not None
    ready = bool(driver_available and has_pvc)

    reasons: list[str] = []
    if not driver_available:
        reasons.append(
            "OBS Virtual Camera / UnityCapture DirectShow filter is not registered in HKCR"
        )
    if not has_pvc:
        reasons.append("pyvirtualcam package is not installed")

    device_name = (
        "OBS Virtual Camera"
        if obs_registered
        else ("Unity Video Capture" if unity_registered else None)
    )

    return VirtualCamDeviceStatus(
        backend="win_vcam",
        available=driver_available,
        ready=ready,
        device_name=device_name,
        limitation_reason="; ".join(reasons) if reasons else None,
        details={
            "platform": plat,
            "requested_backend": backend,
            "obs_directshow_registered": obs_registered,
            "unity_capture_registered": unity_registered,
            "pyvirtualcam_installed": has_pvc,
        },
    )


class WinVirtualCamSink(VirtualCameraSink):
    """Windows Virtual Camera sink backed by pyvirtualcam (OBS / UnityCapture)."""

    def __init__(
        self,
        device_name: str | None = None,
        backend: str = "obs",
        pyvirtualcam_module: Any = _UNSET,
        status_prober: Callable[[], VirtualCamDeviceStatus] | None = None,
        platform_override: str | None = None,
    ) -> None:
        super().__init__(backend="win_vcam")
        self._device_name = device_name
        self._pvc_backend = backend
        self._pyvirtualcam_module = pyvirtualcam_module
        self._status_prober = status_prober
        self._platform_override = platform_override
        self._camera: Any = None

    def probe_status(self) -> VirtualCamDeviceStatus:
        if self._status_prober is not None:
            return self._status_prober()
        return probe_win_vcam_status(
            platform=self._platform_override,
            backend=self._pvc_backend,
            pyvirtualcam_module=self._pyvirtualcam_module,
        )

    def open(self, width: int, height: int, fps: int) -> bool:
        with self._lock:
            already_open, increment_reopen = self._begin_open_locked(width, height, fps)
            if already_open:
                return True
            if self._is_open:
                self.close()
            validate_stream_params(width, height, fps)

            status = self.probe_status()
            pvc = _resolve_pyvirtualcam(self._pyvirtualcam_module)
            if not status.ready or pvc is None:
                self._last_error = status.limitation_reason or "Windows Virtual Camera not ready"
                return False

            try:
                kwargs: dict[str, Any] = {
                    "width": width,
                    "height": height,
                    "fps": fps,
                    "fmt": pvc.PixelFormat.RGB,
                    "backend": self._pvc_backend,
                }
                if self._device_name is not None:
                    kwargs["device"] = self._device_name
                self._camera = pvc.Camera(**kwargs)
            except Exception as exc:  # noqa: BLE001
                self._camera = None
                self._last_error = str(exc)
                return False

            self._mark_opened_locked(width, height, fps, increment_reopen=increment_reopen)
            return True

    def send(self, frame_rgb: np.ndarray, pts_ns: int) -> bool:
        with self._lock:
            if not self._is_open or self._camera is None:
                self._dropped_frames += 1
                return False
            contiguous = validate_rgb_frame(frame_rgb, pts_ns, self._width, self._height)
            try:
                self._camera.send(contiguous)
            except Exception as exc:  # noqa: BLE001
                self._close_camera_locked()
                self._record_disconnect_locked(str(exc) or "win_vcam send error")
                return False
            self._record_send_success_locked(pts_ns)
            return True

    def _close_camera_locked(self) -> None:
        cam = self._camera
        self._camera = None
        if cam is not None:
            try:
                cam.close()
            except Exception:  # noqa: BLE001
                pass

    def close(self) -> None:
        with self._lock:
            self._is_open = False
            self._close_camera_locked()


__all__ = ["WinVirtualCamSink", "probe_win_vcam_status"]
