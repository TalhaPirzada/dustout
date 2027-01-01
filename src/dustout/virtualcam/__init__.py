"""Public exports and factory for Dustout virtual camera output sinks."""

from __future__ import annotations

import sys
from typing import Any

from dustout.virtualcam.auto import AutoVirtualCamSink
from dustout.virtualcam.loopback import FrameSequenceRecorderSink, LoopbackVirtualCamSink
from dustout.virtualcam.obs_mac import (
    CMIODeviceInfo,
    ObsMacVirtualCamSink,
    enumerate_cmio_devices,
    probe_obs_mac_status,
)
from dustout.virtualcam.sink import (
    VirtualCamDeviceStatus,
    VirtualCameraSink,
    VirtualCamStats,
    validate_rgb_frame,
    validate_stream_params,
)
from dustout.virtualcam.win_vcam import WinVirtualCamSink, probe_win_vcam_status


def create_virtual_cam_sink(prefer: str = "auto", **kwargs: Any) -> VirtualCameraSink:
    """Create a VirtualCameraSink matching ``prefer`` or auto-selecting for host OS."""
    if prefer == "loopback":
        return LoopbackVirtualCamSink(**kwargs)
    if prefer == "recorder":
        return FrameSequenceRecorderSink(**kwargs)
    if prefer == "obs_mac":
        return ObsMacVirtualCamSink(**kwargs)
    if prefer == "win_vcam":
        return WinVirtualCamSink(**kwargs)
    if prefer == "auto":
        if sys.platform == "darwin":
            return AutoVirtualCamSink(ObsMacVirtualCamSink(**kwargs))
        if sys.platform == "win32":
            return AutoVirtualCamSink(WinVirtualCamSink(**kwargs))
        return LoopbackVirtualCamSink()
    raise ValueError(
        f"Unknown virtual camera preference {prefer!r}; "
        "expected 'auto', 'loopback', 'recorder', 'obs_mac', or 'win_vcam'"
    )


__all__ = [
    "AutoVirtualCamSink",
    "CMIODeviceInfo",
    "FrameSequenceRecorderSink",
    "LoopbackVirtualCamSink",
    "ObsMacVirtualCamSink",
    "VirtualCamDeviceStatus",
    "VirtualCamStats",
    "VirtualCameraSink",
    "WinVirtualCamSink",
    "create_virtual_cam_sink",
    "enumerate_cmio_devices",
    "probe_obs_mac_status",
    "probe_win_vcam_status",
    "validate_rgb_frame",
    "validate_stream_params",
]
