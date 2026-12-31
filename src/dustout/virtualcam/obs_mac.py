"""macOS OBS CMIO / DAL virtual camera probe and pyvirtualcam sink adapter."""

from __future__ import annotations

import ctypes
import ctypes.util
from dataclasses import dataclass
import importlib
from pathlib import Path
import plistlib
import struct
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

_OBS_EXTENSION_ID = "com.obsproject.obs-studio.mac-camera-extension"
_OBS_CAMERA_DEVICE_UUID = "7626645E-4425-469E-9D8B-97E0FA59AC75"

_K_CMIO_OBJECT_SYSTEM_OBJECT = 1
_K_CF_STRING_ENCODING_UTF8 = 0x08000100


def _fourcc(code: bytes) -> int:
    return int(struct.unpack(">I", code)[0])


class _CMIOObjectPropertyAddress(ctypes.Structure):
    _fields_ = [
        ("mSelector", ctypes.c_uint32),
        ("mScope", ctypes.c_uint32),
        ("mElement", ctypes.c_uint32),
    ]


@dataclass(frozen=True, slots=True)
class CMIODeviceInfo:
    """Metadata for a discovered macOS CoreMediaIO video device."""

    object_id: int
    name: str
    uid: str


def _read_cmio_cfstring(
    cmio: ctypes.CDLL,
    cf: ctypes.CDLL,
    object_id: int,
    selector: int,
) -> str:
    addr = _CMIOObjectPropertyAddress(
        mSelector=selector,
        mScope=_fourcc(b"glob"),
        mElement=0,
    )
    if not cmio.CMIOObjectHasProperty(object_id, ctypes.byref(addr)):
        return ""
    cf_str = ctypes.c_void_p(0)
    data_used = ctypes.c_uint32(0)
    err = cmio.CMIOObjectGetPropertyData(
        object_id,
        ctypes.byref(addr),
        0,
        None,
        ctypes.sizeof(ctypes.c_void_p),
        ctypes.byref(data_used),
        ctypes.byref(cf_str),
    )
    if err != 0 or not cf_str.value:
        return ""
    try:
        buf = ctypes.create_string_buffer(512)
        ok = cf.CFStringGetCString(
            cf_str,
            buf,
            ctypes.sizeof(buf),
            _K_CF_STRING_ENCODING_UTF8,
        )
        if not ok:
            return ""
        return buf.value.decode("utf-8", errors="replace")
    finally:
        cf.CFRelease(cf_str)


def enumerate_cmio_devices() -> list[CMIODeviceInfo]:
    """Enumerate active CoreMediaIO video devices on macOS via ctypes."""
    if sys.platform != "darwin":
        return []

    cmio_path = ctypes.util.find_library("CoreMediaIO")
    cf_path = ctypes.util.find_library("CoreFoundation")
    if not cmio_path or not cf_path:
        return []

    try:
        cmio = ctypes.CDLL(cmio_path)
        cf = ctypes.CDLL(cf_path)
    except OSError:
        return []

    addr_ptr = ctypes.POINTER(_CMIOObjectPropertyAddress)
    u32_ptr = ctypes.POINTER(ctypes.c_uint32)

    cmio.CMIOObjectHasProperty.argtypes = [ctypes.c_uint32, addr_ptr]
    cmio.CMIOObjectHasProperty.restype = ctypes.c_uint8

    cmio.CMIOObjectGetPropertyDataSize.argtypes = [
        ctypes.c_uint32,
        addr_ptr,
        ctypes.c_uint32,
        ctypes.c_void_p,
        u32_ptr,
    ]
    cmio.CMIOObjectGetPropertyDataSize.restype = ctypes.c_int32

    cmio.CMIOObjectGetPropertyData.argtypes = [
        ctypes.c_uint32,
        addr_ptr,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        u32_ptr,
        ctypes.c_void_p,
    ]
    cmio.CMIOObjectGetPropertyData.restype = ctypes.c_int32

    cf.CFStringGetCString.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_long,
        ctypes.c_uint32,
    ]
    cf.CFStringGetCString.restype = ctypes.c_uint8
    cf.CFRelease.argtypes = [ctypes.c_void_p]
    cf.CFRelease.restype = None

    devices_addr = _CMIOObjectPropertyAddress(
        mSelector=_fourcc(b"dev#"),
        mScope=_fourcc(b"glob"),
        mElement=0,
    )
    if not cmio.CMIOObjectHasProperty(_K_CMIO_OBJECT_SYSTEM_OBJECT, ctypes.byref(devices_addr)):
        return []

    data_size = ctypes.c_uint32(0)
    err = cmio.CMIOObjectGetPropertyDataSize(
        _K_CMIO_OBJECT_SYSTEM_OBJECT,
        ctypes.byref(devices_addr),
        0,
        None,
        ctypes.byref(data_size),
    )
    if err != 0 or data_size.value == 0:
        return []

    count = data_size.value // ctypes.sizeof(ctypes.c_uint32)
    if count <= 0:
        return []

    dev_ids = (ctypes.c_uint32 * count)()
    data_used = ctypes.c_uint32(0)
    err = cmio.CMIOObjectGetPropertyData(
        _K_CMIO_OBJECT_SYSTEM_OBJECT,
        ctypes.byref(devices_addr),
        0,
        None,
        data_size,
        ctypes.byref(data_used),
        dev_ids,
    )
    if err != 0:
        return []

    actual_count = min(count, data_used.value // ctypes.sizeof(ctypes.c_uint32))
    name_sel = _fourcc(b"lnam")
    uid_sel = _fourcc(b"uid ")
    devices: list[CMIODeviceInfo] = []
    for idx in range(actual_count):
        obj_id = int(dev_ids[idx])
        name = _read_cmio_cfstring(cmio, cf, obj_id, name_sel)
        uid = _read_cmio_cfstring(cmio, cf, obj_id, uid_sel)
        devices.append(CMIODeviceInfo(object_id=obj_id, name=name, uid=uid))
    return devices


def _resolve_pyvirtualcam(pyvirtualcam_module: Any) -> Any | None:
    if pyvirtualcam_module is not _UNSET:
        return pyvirtualcam_module
    try:
        return importlib.import_module("pyvirtualcam")
    except ImportError:
        return None


def probe_obs_mac_status(
    *,
    platform: str | None = None,
    sys_ext_plist_path: str | Path = Path("/Library/SystemExtensions/db.plist"),
    dal_plugin_path: str | Path = Path(
        "/Library/CoreMediaIO/Plug-Ins/DAL/obs-mac-virtualcam.plugin"
    ),
    obs_app_path: str | Path = Path("/Applications/OBS.app"),
    cmio_enumerator: Callable[[], list[CMIODeviceInfo]] | None = None,
    pyvirtualcam_module: Any = _UNSET,
) -> VirtualCamDeviceStatus:
    """Probe macOS OBS CMIO extension, legacy DAL plugin, CMIO devices, and pyvirtualcam."""
    plat = sys.platform if platform is None else platform
    if plat != "darwin":
        return VirtualCamDeviceStatus(
            backend="obs_mac",
            available=False,
            ready=False,
            limitation_reason="ObsMacVirtualCamSink requires macOS (darwin)",
            details={"platform": plat},
        )

    plist_path = Path(sys_ext_plist_path)
    dal_path = Path(dal_plugin_path)
    obs_path = Path(obs_app_path)

    obs_app_installed = obs_path.exists()
    dal_installed = dal_path.exists()
    ext_state: str | None = None
    plist_error: str | None = None

    if plist_path.is_file():
        try:
            plist_data = plistlib.loads(plist_path.read_bytes())
            for entry in plist_data.get("extensions", []):
                if isinstance(entry, dict) and entry.get("identifier") == _OBS_EXTENSION_ID:
                    state_val = entry.get("state")
                    ext_state = str(state_val) if state_val is not None else None
                    break
        except Exception as exc:  # noqa: BLE001
            plist_error = str(exc)

    enum_fn = cmio_enumerator if cmio_enumerator is not None else enumerate_cmio_devices
    cmio_devices: list[CMIODeviceInfo] = []
    try:
        cmio_devices = list(enum_fn())
    except Exception:  # noqa: BLE001
        cmio_devices = []

    obs_cmio = next(
        (
            d
            for d in cmio_devices
            if "OBS" in d.name.upper() or d.uid.upper() == _OBS_CAMERA_DEVICE_UUID
        ),
        None,
    )

    pvc = _resolve_pyvirtualcam(pyvirtualcam_module)
    has_pvc = pvc is not None

    driver_ready = ext_state == "activated_enabled" or dal_installed or obs_cmio is not None
    available = bool(
        obs_app_installed or dal_installed or ext_state is not None or obs_cmio is not None
    )
    ready = bool(driver_ready and has_pvc)

    reasons: list[str] = []
    if ext_state == "activated_waiting_for_user":
        reasons.append(
            "OBS macOS Camera Extension is activated_waiting_for_user "
            "(approve in System Settings > General > Login Items & Extensions)"
        )
    elif ext_state is not None and ext_state != "activated_enabled" and not dal_installed:
        reasons.append(f"OBS macOS Camera Extension state is {ext_state!r}")
    elif not driver_ready:
        reasons.append("OBS Virtual Camera CMIO extension or DAL plugin is not active")

    if not has_pvc:
        reasons.append("pyvirtualcam package is not installed")

    device_name = obs_cmio.name if obs_cmio is not None else (
        "OBS Virtual Camera" if (driver_ready or obs_app_installed) else None
    )

    return VirtualCamDeviceStatus(
        backend="obs_mac",
        available=available,
        ready=ready,
        device_name=device_name,
        limitation_reason="; ".join(reasons) if reasons else None,
        details={
            "platform": plat,
            "obs_app_installed": obs_app_installed,
            "extension_state": ext_state,
            "dal_installed": dal_installed,
            "cmio_device_count": len(cmio_devices),
            "cmio_obs_present": obs_cmio is not None,
            "pyvirtualcam_installed": has_pvc,
            "plist_error": plist_error,
        },
    )


class ObsMacVirtualCamSink(VirtualCameraSink):
    """macOS OBS Virtual Camera output sink backed by pyvirtualcam."""

    def __init__(
        self,
        device_name: str | None = None,
        backend: str = "obs",
        pyvirtualcam_module: Any = _UNSET,
        status_prober: Callable[[], VirtualCamDeviceStatus] | None = None,
    ) -> None:
        super().__init__(backend="obs_mac")
        self._device_name = device_name
        self._pvc_backend = backend
        self._pyvirtualcam_module = pyvirtualcam_module
        self._status_prober = status_prober
        self._camera: Any = None

    def probe_status(self) -> VirtualCamDeviceStatus:
        if self._status_prober is not None:
            return self._status_prober()
        return probe_obs_mac_status(pyvirtualcam_module=self._pyvirtualcam_module)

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
                self._last_error = status.limitation_reason or "OBS Virtual Camera not ready"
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
                self._record_disconnect_locked(str(exc) or "obs_mac send error")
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


__all__ = [
    "CMIODeviceInfo",
    "ObsMacVirtualCamSink",
    "enumerate_cmio_devices",
    "probe_obs_mac_status",
]
