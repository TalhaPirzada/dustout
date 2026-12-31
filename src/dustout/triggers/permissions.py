"""Non-prompting OS permission and hardware availability diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
import sys
import time
from typing import Any, Callable, Literal

from dustout.core.clock import Clock
from dustout.triggers._native import (
    NativeAuthStatus,
    NativeTriggersBridge,
    TriggersABIMismatchError,
    TriggersLibraryNotFoundError,
)


class PermissionStatus(StrEnum):
    """Cross-platform permission and device availability states."""

    GRANTED = "granted"
    DENIED = "denied"
    RESTRICTED = "restricted"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class DevicePermission:
    """Permission status, fallback capability, and remediation guidance for a resource."""

    resource: Literal["microphone", "hotkey", "camera"]
    status: PermissionStatus
    available: bool
    can_fallback: bool
    limitation_message: str
    remediation: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PermissionReport:
    """Aggregated non-prompting permission snapshot across mic, hotkey, and camera."""

    microphone: DevicePermission
    hotkey: DevicePermission
    camera: DevicePermission
    platform: str
    timestamp_ns: int

    def summary_messages(self) -> list[str]:
        """Return clear user-facing limitation messages for any non-granted resource."""
        messages: list[str] = []
        for item in (self.microphone, self.hotkey, self.camera):
            if item.status != PermissionStatus.GRANTED and item.limitation_message:
                messages.append(item.limitation_message)
        return messages

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into JSON-friendly dictionary."""
        return {
            "platform": self.platform,
            "timestamp_ns": self.timestamp_ns,
            "microphone": {
                "resource": self.microphone.resource,
                "status": str(self.microphone.status),
                "available": self.microphone.available,
                "can_fallback": self.microphone.can_fallback,
                "limitation_message": self.microphone.limitation_message,
                "remediation": self.microphone.remediation,
                "details": dict(self.microphone.details),
            },
            "hotkey": {
                "resource": self.hotkey.resource,
                "status": str(self.hotkey.status),
                "available": self.hotkey.available,
                "can_fallback": self.hotkey.can_fallback,
                "limitation_message": self.hotkey.limitation_message,
                "remediation": self.hotkey.remediation,
                "details": dict(self.hotkey.details),
            },
            "camera": {
                "resource": self.camera.resource,
                "status": str(self.camera.status),
                "available": self.camera.available,
                "can_fallback": self.camera.can_fallback,
                "limitation_message": self.camera.limitation_message,
                "remediation": self.camera.remediation,
                "details": dict(self.camera.details),
            },
            "summary_messages": self.summary_messages(),
        }


def _remediation_for(resource: str, platform_name: str) -> str:
    is_mac = platform_name.startswith("darwin") or platform_name == "macos"
    is_win = platform_name.startswith("win")
    if resource == "microphone":
        if is_mac:
            return (
                "Open System Settings -> Privacy & Security -> Microphone and enable access "
                "for Dustout or your terminal/Python host."
            )
        if is_win:
            return (
                "Open Settings -> Privacy & security -> Microphone and enable 'Let desktop apps "
                "access your microphone'."
            )
        return "Verify OS audio input permissions and ensure a shared capture device is connected."
    if resource == "camera":
        if is_mac:
            return (
                "Open System Settings -> Privacy & Security -> Camera and enable access, "
                "or use a recorded video fixture / Privacy Shutter fallback."
            )
        if is_win:
            return (
                "Open Settings -> Privacy & security -> Camera and enable desktop app camera access, "
                "or use Privacy Shutter / recorded fixture fallback."
            )
        return "Verify camera device permissions or switch to Privacy Shutter fallback."
    if is_mac:
        return (
            "Run Dustout in an active macOS GUI session for Carbon global hotkeys "
            "(optional Input Monitoring under Privacy & Security -> Input Monitoring); "
            "UI trigger buttons remain available."
        )
    if is_win:
        return (
            "Ensure a Windows desktop session is active and no conflicting application has "
            "claimed the shortcut; UI trigger buttons remain available."
        )
    return "Global hotkeys require a desktop session; UI trigger buttons remain available."


def _coerce_status(value: Any) -> PermissionStatus | None:
    if isinstance(value, PermissionStatus):
        return value
    if isinstance(value, str):
        try:
            return PermissionStatus(value.lower())
        except ValueError:
            return None
    return None


class PermissionStatusProvider:
    """Passive, non-prompting OS permission and hardware readiness provider."""

    def __init__(
        self,
        probe_fn: Callable[[], dict[str, Any]] | None = None,
        triggers_lib_path: str | Path | None = None,
        clock: Clock | None = None,
        platform_name: str | None = None,
    ) -> None:
        self._probe_fn = probe_fn
        self._triggers_lib_path = triggers_lib_path
        self._clock = clock
        self._platform = platform_name or sys.platform
        self._bridge: NativeTriggersBridge | None = None
        self._bridge_error: str | None = None

    def _now_ns(self) -> int:
        if self._clock is not None:
            return self._clock.now_ns()
        return time.monotonic_ns()

    def _raw_probe(self) -> dict[str, Any]:
        if self._probe_fn is not None:
            result = self._probe_fn()
            return dict(result)

        if self._bridge is None and self._bridge_error is None:
            try:
                self._bridge = NativeTriggersBridge(self._triggers_lib_path)
            except (TriggersLibraryNotFoundError, TriggersABIMismatchError, OSError) as exc:
                self._bridge_error = str(exc)

        if self._bridge is not None:
            try:
                probe = self._bridge.probe_permissions()
                probe["native_loaded"] = True
                return probe
            except Exception as exc:
                return {
                    "native_loaded": False,
                    "probe_error": str(exc),
                    "mic_auth_status": NativeAuthStatus.UNKNOWN,
                    "mic_device_available": 0,
                    "cam_auth_status": NativeAuthStatus.UNKNOWN,
                    "cam_device_available": 0,
                    "listen_event_access": 0,
                    "accessibility_trusted": 0,
                    "carbon_hotkeys_supported": 0,
                }

        return {
            "native_loaded": False,
            "probe_error": self._bridge_error or "native triggers library unavailable",
            "mic_auth_status": NativeAuthStatus.UNKNOWN,
            "mic_device_available": 0,
            "cam_auth_status": NativeAuthStatus.UNKNOWN,
            "cam_device_available": 0,
            "listen_event_access": 0,
            "accessibility_trusted": 0,
            "carbon_hotkeys_supported": 0,
        }

    def microphone_status(self) -> DevicePermission:
        """Inspect microphone permission and hardware availability without prompting."""
        probe = self._raw_probe()
        explicit = _coerce_status(probe.get("microphone"))
        auth_code = int(probe.get("mic_auth_status", NativeAuthStatus.UNKNOWN))
        dev_avail = bool(probe.get("mic_device_available", 0))
        remediation = _remediation_for("microphone", self._platform)

        if explicit is not None:
            status = explicit
        elif auth_code == NativeAuthStatus.RESTRICTED:
            status = PermissionStatus.RESTRICTED
        elif auth_code in (NativeAuthStatus.DENIED, NativeAuthStatus.NOT_DETERMINED):
            status = PermissionStatus.DENIED
        elif auth_code == NativeAuthStatus.AUTHORIZED:
            status = PermissionStatus.GRANTED if dev_avail else PermissionStatus.UNAVAILABLE
        else:
            status = PermissionStatus.UNAVAILABLE

        if status == PermissionStatus.GRANTED:
            msg = ""
        elif status == PermissionStatus.RESTRICTED:
            msg = (
                "Microphone access is restricted by system policy; local snap detection is "
                "disabled while global hotkeys and UI triggers remain fully operational."
            )
        elif status == PermissionStatus.DENIED:
            msg = (
                "Microphone permission is denied or not yet granted; local snap detection is "
                "inactive while global hotkeys and UI triggers remain fully operational."
            )
        else:
            msg = (
                "No usable microphone input is currently available; local snap detection is "
                "inactive while global hotkeys and UI triggers remain fully operational."
            )

        return DevicePermission(
            resource="microphone",
            status=status,
            available=(status == PermissionStatus.GRANTED and dev_avail),
            can_fallback=True,
            limitation_message=msg,
            remediation=remediation if status != PermissionStatus.GRANTED else "",
            details={
                "mic_auth_status": auth_code,
                "mic_device_available": dev_avail,
                "native_loaded": bool(probe.get("native_loaded", False)),
            },
        )

    def hotkey_status(self) -> DevicePermission:
        """Inspect global hotkey readiness without prompting."""
        probe = self._raw_probe()
        explicit = _coerce_status(probe.get("hotkey"))
        carbon_ok = bool(probe.get("carbon_hotkeys_supported", 0))
        listen_ok = bool(probe.get("listen_event_access", 0))
        ax_ok = bool(probe.get("accessibility_trusted", 0))
        is_mac = self._platform.startswith("darwin") or self._platform == "macos"
        is_win = self._platform.startswith("win")
        remediation = _remediation_for("hotkey", self._platform)

        if explicit is not None:
            status = explicit
        elif is_mac:
            status = PermissionStatus.GRANTED if carbon_ok else PermissionStatus.UNAVAILABLE
        elif is_win:
            status = PermissionStatus.GRANTED if probe.get("win_hotkeys_supported", True) else PermissionStatus.UNAVAILABLE
        else:
            status = PermissionStatus.UNAVAILABLE

        if status == PermissionStatus.GRANTED:
            msg = ""
        elif status == PermissionStatus.DENIED:
            msg = (
                "Global hotkey access is denied by OS input security settings; UI trigger "
                "buttons remain operational."
            )
        elif status == PermissionStatus.RESTRICTED:
            msg = (
                "Global hotkeys are restricted by system policy; UI trigger buttons remain "
                "operational."
            )
        else:
            msg = (
                "Global hotkey registration is unavailable in the current session (e.g. headless "
                "or unsupported window server); UI trigger buttons remain operational."
            )

        return DevicePermission(
            resource="hotkey",
            status=status,
            available=(status == PermissionStatus.GRANTED),
            can_fallback=True,
            limitation_message=msg,
            remediation=remediation if status != PermissionStatus.GRANTED else "",
            details={
                "carbon_hotkeys_supported": carbon_ok,
                "listen_event_access": listen_ok,
                "accessibility_trusted": ax_ok,
                "native_loaded": bool(probe.get("native_loaded", False)),
            },
        )

    def camera_status(self) -> DevicePermission:
        """Inspect camera permission and device availability without prompting."""
        probe = self._raw_probe()
        explicit = _coerce_status(probe.get("camera"))
        auth_code = int(probe.get("cam_auth_status", NativeAuthStatus.UNKNOWN))
        dev_avail = bool(probe.get("cam_device_available", 0))
        remediation = _remediation_for("camera", self._platform)

        if explicit is not None:
            status = explicit
        elif auth_code == NativeAuthStatus.RESTRICTED:
            status = PermissionStatus.RESTRICTED
        elif auth_code in (NativeAuthStatus.DENIED, NativeAuthStatus.NOT_DETERMINED):
            status = PermissionStatus.DENIED
        elif auth_code == NativeAuthStatus.AUTHORIZED:
            status = PermissionStatus.GRANTED if dev_avail else PermissionStatus.UNAVAILABLE
        else:
            status = PermissionStatus.UNAVAILABLE

        if status == PermissionStatus.GRANTED:
            msg = ""
        elif status == PermissionStatus.RESTRICTED:
            msg = (
                "Camera access is restricted by system policy; switch to Privacy Shutter or a "
                "recorded video fixture fallback."
            )
        elif status == PermissionStatus.DENIED:
            msg = (
                "Camera permission is denied or not yet granted; Privacy Shutter and recorded "
                "video fixtures remain available."
            )
        else:
            msg = (
                "No live camera device is currently available; Privacy Shutter and recorded "
                "video fixtures remain available."
            )

        return DevicePermission(
            resource="camera",
            status=status,
            available=(status == PermissionStatus.GRANTED and dev_avail),
            can_fallback=True,
            limitation_message=msg,
            remediation=remediation if status != PermissionStatus.GRANTED else "",
            details={
                "cam_auth_status": auth_code,
                "cam_device_available": dev_avail,
                "native_loaded": bool(probe.get("native_loaded", False)),
            },
        )

    def check_all(self) -> PermissionReport:
        """Return a complete non-prompting permission and availability report."""
        return PermissionReport(
            microphone=self.microphone_status(),
            hotkey=self.hotkey_status(),
            camera=self.camera_status(),
            platform=self._platform,
            timestamp_ns=self._now_ns(),
        )


__all__ = [
    "DevicePermission",
    "PermissionReport",
    "PermissionStatus",
    "PermissionStatusProvider",
]
