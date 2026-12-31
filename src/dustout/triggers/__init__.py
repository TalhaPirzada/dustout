"""Dustout triggers, global hotkeys, and non-prompting OS permission diagnostics."""

from dustout.triggers.hotkeys import (
    ACTION_DISINTEGRATE,
    ACTION_INVISIBLE,
    ACTION_PRIVACY_SHUTTER,
    ACTION_RESTORE,
    BaseHotkeyManager,
    DEFAULT_MAC_SHORTCUTS,
    DEFAULT_WIN_SHORTCUTS,
    HotkeyManager,
    HotkeyStatus,
    MacHotkeyManager,
    MockHotkeyManager,
    WinHotkeyManager,
    bind_trigger_bus,
    normalize_action,
    parse_shortcut,
)
from dustout.triggers.permissions import (
    DevicePermission,
    PermissionReport,
    PermissionStatus,
    PermissionStatusProvider,
)
from dustout.triggers.trigger_bus import LatencyReport, TriggerBus

__all__ = [
    "ACTION_DISINTEGRATE",
    "ACTION_INVISIBLE",
    "ACTION_PRIVACY_SHUTTER",
    "ACTION_RESTORE",
    "BaseHotkeyManager",
    "DEFAULT_MAC_SHORTCUTS",
    "DEFAULT_WIN_SHORTCUTS",
    "DevicePermission",
    "HotkeyManager",
    "HotkeyStatus",
    "LatencyReport",
    "MacHotkeyManager",
    "MockHotkeyManager",
    "PermissionReport",
    "PermissionStatus",
    "PermissionStatusProvider",
    "TriggerBus",
    "WinHotkeyManager",
    "bind_trigger_bus",
    "normalize_action",
    "parse_shortcut",
]
