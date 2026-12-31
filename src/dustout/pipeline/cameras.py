"""The cameras on this computer, and which one to use.

OpenCV opens a camera by its position in a list that changes when cameras come and go, and
it has no names. This module reads the same list from the operating system, so a camera can
be shown by name and found again by an ID that stays the same.
"""

from __future__ import annotations

from collections.abc import Sequence
import ctypes
import ctypes.util
from dataclasses import dataclass
import logging
import sys
from typing import Any, Literal

log = logging.getLogger("dustout.cameras")

CameraKind = Literal["webcam", "phone", "virtual"]

_AUTOMATIC_ORDER: dict[str, int] = {"webcam": 0, "phone": 1, "virtual": 2}
# What Dustout sends its own picture to. Reading from it would show Dustout to itself.
_OUTPUT_CAMERAS = ("obs virtual camera", "unity video capture")


@dataclass(frozen=True, slots=True)
class Camera:
    """One camera as the operating system lists it."""

    index: int
    """OpenCV's number for it right now."""
    id: str
    """Stays the same when other cameras come and go."""
    name: str
    kind: CameraKind = "webcam"

    @property
    def is_output(self) -> bool:
        return self.name.strip().lower().startswith(_OUTPUT_CAMERAS)


def list_cameras() -> list[Camera] | None:
    """Every camera the system knows, in OpenCV's order. ``None`` if it can't be asked."""
    try:
        if sys.platform == "darwin":
            return _mac_cameras()
        if sys.platform == "win32":
            return _windows_cameras()
    except Exception as exc:  # noqa: BLE001 - the default camera still works without a list
        log.warning("could not list cameras: %s", exc)
    return None


def usable_cameras(cameras: Sequence[Camera]) -> list[Camera]:
    """The cameras you can choose from: all but the one Dustout sends its picture to."""
    return [c for c in cameras if not c.is_output]


def pick_camera(cameras: Sequence[Camera], camera_id: str | None = None) -> Camera | None:
    """The chosen camera if it is connected, else the best other one.

    A real webcam wins over a phone, and a phone over another app's virtual camera, which
    often shows only a message until that app runs.
    """
    usable = usable_cameras(cameras)
    for camera in usable:
        if camera.id == camera_id:
            return camera
    return min(usable, key=lambda c: (_AUTOMATIC_ORDER[c.kind], c.index), default=None)


# ------------------------------------------------------------------------------- macOS
def _four_chars(code: str) -> int:
    return int.from_bytes(code.encode("ascii"), "big")


_MAC_KINDS: dict[int, CameraKind] = {
    _four_chars("virt"): "virtual",
    _four_chars("ccwd"): "phone",  # an iPhone on a cable
    _four_chars("ccwl"): "phone",  # an iPhone without one
}


def _mac_cameras() -> list[Camera]:
    objc = ctypes.CDLL(ctypes.util.find_library("objc") or "/usr/lib/libobjc.dylib")
    framework = ctypes.util.find_library("AVFoundation")
    if not framework:
        raise OSError("AVFoundation is missing")
    ctypes.CDLL(framework)

    objc.objc_getClass.argtypes = objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc.objc_getClass.restype = objc.sel_registerName.restype = ctypes.c_void_p
    objc.objc_autoreleasePoolPush.restype = ctypes.c_void_p
    objc.objc_autoreleasePoolPop.argtypes = [ctypes.c_void_p]

    def send(result: Any, target: int, selector: bytes, *args: Any) -> Any:
        kinds = [ctypes.c_char_p if isinstance(a, bytes) else ctypes.c_void_p for a in args]
        call = ctypes.CFUNCTYPE(result, ctypes.c_void_p, ctypes.c_void_p, *kinds)(("objc_msgSend", objc))
        return call(target, objc.sel_registerName(selector), *args)

    def text(target: int, selector: bytes) -> str:
        value = send(ctypes.c_void_p, target, selector)
        raw = send(ctypes.c_char_p, value, b"UTF8String") if value else None
        return raw.decode("utf-8", "replace") if raw else ""

    pool = objc.objc_autoreleasePoolPush()
    try:
        device_class = objc.objc_getClass(b"AVCaptureDevice")
        string_class = objc.objc_getClass(b"NSString")
        found: list[tuple[str, str, CameraKind]] = []
        # OpenCV takes video devices, then combined video and sound devices, and sorts by ID.
        for media in (b"vide", b"muxx"):
            media_type = send(ctypes.c_void_p, string_class, b"stringWithUTF8String:", media)
            devices = send(ctypes.c_void_p, device_class, b"devicesWithMediaType:", media_type)
            count = send(ctypes.c_ulong, devices, b"count") if devices else 0
            for i in range(count):
                device = send(ctypes.c_void_p, devices, b"objectAtIndex:", i)
                transport = send(ctypes.c_int32, device, b"transportType") & 0xFFFFFFFF
                found.append(
                    (
                        text(device, b"uniqueID"),
                        text(device, b"localizedName") or "Camera",
                        _MAC_KINDS.get(transport, "webcam"),
                    )
                )
    finally:
        objc.objc_autoreleasePoolPop(pool)
    found.sort(key=lambda c: c[0])
    return [Camera(index, uid, name, kind) for index, (uid, name, kind) in enumerate(found)]


# ----------------------------------------------------------------------------- Windows
def _windows_cameras() -> list[Camera]:
    """DirectShow's camera list, which is the one OpenCV counts through."""
    from ctypes import wintypes

    class Guid(ctypes.Structure):
        _fields_ = [
            ("a", ctypes.c_uint32),
            ("b", ctypes.c_uint16),
            ("c", ctypes.c_uint16),
            ("d", ctypes.c_ubyte * 8),
        ]

    class Variant(ctypes.Structure):
        _fields_ = [
            ("type", ctypes.c_uint16),
            ("reserved", ctypes.c_uint16 * 3),
            ("text", ctypes.c_wchar_p),
            ("more", ctypes.c_void_p),
        ]

    ole32, oleaut32 = ctypes.WinDLL("ole32"), ctypes.WinDLL("oleaut32")  # type: ignore[attr-defined]
    long, pointer = ctypes.c_long, ctypes.c_void_p

    def guid(value: str) -> Guid:
        out = Guid()
        if ole32.CLSIDFromString(ctypes.c_wchar_p("{" + value + "}"), ctypes.byref(out)) != 0:
            raise OSError(f"bad GUID {value}")
        return out

    def call(target: Any, slot: int, kinds: Sequence[Any], *args: Any) -> int:
        """Call the COM method at ``slot`` in the object's method table."""
        table = ctypes.cast(target, ctypes.POINTER(ctypes.POINTER(pointer))).contents
        return ctypes.WINFUNCTYPE(long, pointer, *kinds)(table[slot])(target, *args)  # type: ignore[attr-defined]

    def release(target: Any) -> None:
        if target:
            call(target, 2, [])

    any_out = ctypes.POINTER(pointer)
    any_guid = ctypes.POINTER(Guid)
    video_inputs = guid("860BB310-5D01-11D0-BD3B-00A0C911CE86")
    device_enumerator = guid("62BE5D10-60EB-11D0-BD3B-00A0C911CE86")
    create_dev_enum = guid("29840822-5B84-11D0-BD3B-00A0C911CE86")
    property_bag = guid("55272A00-42CB-11CE-8135-00AA004BB851")

    def read(bag: Any, name: str) -> str:
        value = Variant()
        kinds = [wintypes.LPCWSTR, ctypes.POINTER(Variant), pointer]
        try:
            ok = call(bag, 3, kinds, name, ctypes.byref(value), None) == 0
            return (value.text or "") if ok and value.type == 8 else ""  # 8: a string
        finally:
            oleaut32.VariantClear(ctypes.byref(value))

    cameras: list[Camera] = []
    started = ole32.CoInitializeEx(None, 0) in (0, 1)
    enumerator, monikers = pointer(), pointer()
    try:
        if ole32.CoCreateInstance(
            ctypes.byref(device_enumerator), None, 1, ctypes.byref(create_dev_enum), ctypes.byref(enumerator)
        ):
            raise OSError("DirectShow's device list is unavailable")
        kinds = [any_guid, any_out, wintypes.DWORD]
        if call(enumerator, 3, kinds, ctypes.byref(video_inputs), ctypes.byref(monikers), 0) != 0:
            return []  # no cameras at all
        index = 0
        while True:
            moniker = pointer()
            if call(monikers, 3, [ctypes.c_ulong, any_out, pointer], 1, ctypes.byref(moniker), None) != 0:
                break
            bag = pointer()
            kinds = [pointer, pointer, any_guid, any_out]
            if call(moniker, 9, kinds, None, None, ctypes.byref(property_bag), ctypes.byref(bag)) == 0:
                name, path = read(bag, "FriendlyName"), read(bag, "DevicePath")
                # Cameras made by software have no device path.
                kind: CameraKind = "webcam" if path else "virtual"
                cameras.append(Camera(index, path or f"name:{name}", name or "Camera", kind))
                release(bag)
            release(moniker)
            index += 1
    finally:
        release(monikers)
        release(enumerator)
        if started:
            ole32.CoUninitialize()
    return cameras


__all__ = ["Camera", "list_cameras", "pick_camera", "usable_cameras"]
