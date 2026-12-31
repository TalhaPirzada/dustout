"""Cross-platform global hotkey managers (macOS Carbon, Win32 RegisterHotKey, Mock)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
import ctypes
from dataclasses import dataclass
import inspect
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any, Callable

from dustout.core.clock import Clock
from dustout.core.types import PipelineMode, TriggerSource
from dustout.triggers._native import (
    HOTKEY_CB,
    NativeHotkeyModifier,
    NativeTriggersBridge,
    NativeTriggerStatus,
    TriggersABIMismatchError,
    TriggersLibraryNotFoundError,
)
from dustout.triggers.trigger_bus import TriggerBus

ACTION_DISINTEGRATE = "trigger_disintegration"
ACTION_RESTORE = "restore_live"
ACTION_INVISIBLE = "invisible_mode"
ACTION_PRIVACY_SHUTTER = "privacy_shutter"

_ACTION_ALIASES: dict[str, str] = {
    "trigger_disintegration": ACTION_DISINTEGRATE,
    "disintegrate": ACTION_DISINTEGRATE,
    "trigger": ACTION_DISINTEGRATE,
    "restore_live": ACTION_RESTORE,
    "restore": ACTION_RESTORE,
    "instant_restore": ACTION_RESTORE,
    "invisible_mode": ACTION_INVISIBLE,
    "invisible": ACTION_INVISIBLE,
    "privacy_shutter": ACTION_PRIVACY_SHUTTER,
    "shutter": ACTION_PRIVACY_SHUTTER,
}

DEFAULT_MAC_SHORTCUTS: dict[str, str] = {
    ACTION_DISINTEGRATE: "cmd+shift+d",
    ACTION_RESTORE: "cmd+shift+r",
    ACTION_INVISIBLE: "cmd+shift+i",
    ACTION_PRIVACY_SHUTTER: "cmd+shift+p",
}

DEFAULT_WIN_SHORTCUTS: dict[str, str] = {
    ACTION_DISINTEGRATE: "ctrl+shift+d",
    ACTION_RESTORE: "ctrl+shift+r",
    ACTION_INVISIBLE: "ctrl+shift+i",
    ACTION_PRIVACY_SHUTTER: "ctrl+shift+p",
}

# macOS ANSI virtual keycodes (HIToolbox Events.h)
_MAC_KEYCODES: dict[str, int] = {
    "a": 0x00,
    "s": 0x01,
    "d": 0x02,
    "f": 0x03,
    "h": 0x04,
    "g": 0x05,
    "z": 0x06,
    "x": 0x07,
    "c": 0x08,
    "v": 0x09,
    "b": 0x0B,
    "q": 0x0C,
    "w": 0x0D,
    "e": 0x0E,
    "r": 0x0F,
    "y": 0x10,
    "t": 0x11,
    "1": 0x12,
    "2": 0x13,
    "3": 0x14,
    "4": 0x15,
    "6": 0x16,
    "5": 0x17,
    "9": 0x19,
    "7": 0x1A,
    "8": 0x1C,
    "0": 0x1D,
    "o": 0x1F,
    "u": 0x20,
    "i": 0x22,
    "p": 0x23,
    "return": 0x24,
    "enter": 0x24,
    "l": 0x25,
    "j": 0x26,
    "k": 0x28,
    "n": 0x2D,
    "m": 0x2E,
    "tab": 0x30,
    "space": 0x31,
    "escape": 0x35,
    "esc": 0x35,
    "f5": 0x60,
    "f6": 0x61,
    "f7": 0x62,
    "f3": 0x63,
    "f8": 0x64,
    "f9": 0x65,
    "f11": 0x67,
    "f10": 0x6D,
    "f12": 0x6F,
    "f1": 0x7A,
    "f2": 0x78,
    "f4": 0x76,
    "left": 0x7B,
    "right": 0x7C,
    "down": 0x7D,
    "up": 0x7E,
}

# Win32 Virtual-Key codes (WinUser.h)
_WIN_VKCODES: dict[str, int] = {
    **{chr(c): ord(chr(c).upper()) for c in range(ord("a"), ord("z") + 1)},
    **{str(d): ord(str(d)) for d in range(10)},
    "tab": 0x09,
    "return": 0x0D,
    "enter": 0x0D,
    "escape": 0x1B,
    "esc": 0x1B,
    "space": 0x20,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    **{f"f{i}": 0x6F + i for i in range(1, 13)},
}

_WIN_MOD_ALT = 0x0001
_WIN_MOD_CONTROL = 0x0002
_WIN_MOD_SHIFT = 0x0004
_WIN_MOD_WIN = 0x0008
_WIN_MOD_NOREPEAT = 0x4000
_WM_HOTKEY = 0x0312
_WM_QUIT = 0x0012
_WM_APP_SYNC = 0x8001


def normalize_action(action: str) -> str:
    """Normalize known hotkey action aliases while preserving custom action names."""
    if not isinstance(action, str) or not action.strip():
        raise ValueError(f"action must be a non-empty string, got {action!r}")
    key = action.strip().lower()
    return _ACTION_ALIASES.get(key, action.strip())


def parse_shortcut(shortcut: str) -> tuple[set[str], str]:
    """Parse ``cmd+shift+d`` style shortcut into normalized modifiers and key name."""
    if not isinstance(shortcut, str) or not shortcut.strip():
        raise ValueError(f"shortcut must be a non-empty string, got {shortcut!r}")
    parts = [p.strip().lower() for p in shortcut.split("+") if p.strip()]
    if not parts:
        raise ValueError(f"Invalid shortcut: {shortcut!r}")

    mods: set[str] = set()
    key_token: str | None = None
    mod_aliases = {
        "ctrl": "ctrl",
        "control": "ctrl",
        "alt": "alt",
        "option": "alt",
        "opt": "alt",
        "shift": "shift",
        "cmd": "cmd",
        "command": "cmd",
        "super": "cmd",
        "win": "cmd",
        "meta": "cmd",
    }

    for part in parts:
        if part in mod_aliases:
            mods.add(mod_aliases[part])
        elif key_token is None:
            key_token = part
        else:
            raise ValueError(f"Multiple non-modifier keys in shortcut {shortcut!r}")

    if key_token is None:
        raise ValueError(f"Shortcut {shortcut!r} is missing a primary key")
    return mods, key_token


def _invoke_hotkey_callback(callback: Callable[..., None], t_ns: int) -> None:
    try:
        sig = inspect.signature(callback)
        positional = [
            p
            for p in sig.parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == p.VAR_POSITIONAL for p in sig.parameters.values())
        if has_varargs or len(positional) >= 1:
            callback(t_ns)
        else:
            callback()
    except (ValueError, TypeError):
        callback(t_ns)


@dataclass(frozen=True, slots=True)
class HotkeyStatus:
    """Operational state and limitation metadata for a ``HotkeyManager``."""

    backend: str
    supported: bool
    active: bool
    registered_actions: dict[str, str]
    limitation_message: str | None = None
    last_error: str | None = None


class BaseHotkeyManager(ABC):
    """Abstract interface for global and simulated hotkey managers."""

    @abstractmethod
    def register(
        self,
        action: str,
        shortcut: str,
        callback: Callable[[int], None],
    ) -> bool:
        """Register a shortcut for ``action`` and return whether binding succeeded."""

    @abstractmethod
    def unregister(self, action: str) -> bool:
        """Unregister a previously registered action."""

    @abstractmethod
    def unregister_all(self) -> None:
        """Unregister all shortcuts and release native bindings."""

    @abstractmethod
    def start(self) -> bool:
        """Start listening for registered hotkeys."""

    @abstractmethod
    def stop(self) -> None:
        """Stop listening for registered hotkeys."""

    @abstractmethod
    def status(self) -> HotkeyStatus:
        """Return current hotkey backend and registration status."""


class MacHotkeyManager(BaseHotkeyManager):
    """macOS Carbon ``RegisterEventHotKey`` manager via ``libgf_triggers``."""

    def __init__(
        self,
        lib_path: str | Path | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._clock = clock
        self._bridge: NativeTriggersBridge | None = None
        self._ctx: int | None = None
        self._supported = False
        self._active = False
        self._last_error: str | None = None
        self._limitation_message: str | None = None

        self._next_id = 1
        self._action_to_id: dict[str, int] = {}
        self._id_to_action: dict[int, str] = {}
        self._action_bindings: dict[str, tuple[int, int, int]] = {}
        self._action_shortcuts: dict[str, str] = {}
        self._callbacks: dict[int, Callable[[int], None]] = {}
        self._c_callback = HOTKEY_CB(self._on_native_hotkey)

        self._init_native(lib_path)

    def _init_native(self, lib_path: str | Path | None) -> None:
        if sys.platform != "darwin" and lib_path is None:
            self._supported = False
            self._limitation_message = "MacHotkeyManager requires macOS Carbon runtime."
            return
        try:
            self._bridge = NativeTriggersBridge(lib_path)
            ctx = self._bridge.raw_lib.gf_hotkey_create(self._c_callback, None)
            if not ctx:
                self._supported = False
                self._last_error = "gf_hotkey_create returned NULL"
                self._limitation_message = (
                    "Carbon hotkey context could not be initialized; UI triggers remain active."
                )
                return
            self._ctx = int(ctx)
            self._supported = True
        except (TriggersLibraryNotFoundError, TriggersABIMismatchError, OSError) as exc:
            self._supported = False
            self._last_error = str(exc)
            self._limitation_message = (
                "Native triggers library unavailable for macOS global hotkeys; "
                "UI trigger buttons remain operational."
            )

    def _on_native_hotkey(self, hotkey_id: int, timestamp_ns: int, _user_data: Any) -> None:
        with self._lock:
            cb = self._callbacks.get(int(hotkey_id))
        if cb is not None:
            t_ns = self._clock.now_ns() if self._clock is not None else int(timestamp_ns)
            _invoke_hotkey_callback(cb, t_ns)

    @staticmethod
    def _encode_mac_shortcut(shortcut: str) -> tuple[int, int]:
        mods, key_token = parse_shortcut(shortcut)
        if key_token not in _MAC_KEYCODES:
            raise ValueError(f"Unsupported macOS hotkey key: {key_token!r}")
        gf_mods = 0
        if "ctrl" in mods:
            gf_mods |= NativeHotkeyModifier.CTRL
        if "alt" in mods:
            gf_mods |= NativeHotkeyModifier.ALT
        if "shift" in mods:
            gf_mods |= NativeHotkeyModifier.SHIFT
        if "cmd" in mods:
            gf_mods |= NativeHotkeyModifier.CMD_OR_WIN
        return _MAC_KEYCODES[key_token], gf_mods

    def register(
        self,
        action: str,
        shortcut: str,
        callback: Callable[[int], None],
    ) -> bool:
        canon = normalize_action(action)
        if not callable(callback):
            raise TypeError("callback must be callable")
        key_code, gf_mods = self._encode_mac_shortcut(shortcut)

        with self._lock:
            if not self._supported or self._bridge is None or self._ctx is None:
                self._last_error = "macOS Carbon hotkey backend unavailable"
                return False

            existing = self._action_bindings.get(canon)
            if existing is not None and (existing[1], existing[2]) == (key_code, gf_mods):
                old_id = existing[0]
                self._action_shortcuts[canon] = shortcut
                self._callbacks[old_id] = callback
                self._last_error = None
                return True

            for other_action, (_, other_kc, other_mods) in self._action_bindings.items():
                if other_action != canon and (other_kc, other_mods) == (key_code, gf_mods):
                    self._last_error = (
                        f"Carbon RegisterEventHotKey conflict for {shortcut!r}: "
                        f"already bound to {other_action!r}"
                    )
                    self._limitation_message = (
                        "Global hotkey registration failed (headless or conflicting shortcut); "
                        "UI triggers remain operational."
                    )
                    return False

            hk_id = self._next_id
            self._next_id += 1
            rc = int(
                self._bridge.raw_lib.gf_hotkey_register(
                    self._ctx, hk_id, key_code, gf_mods
                )
            )
            if rc != NativeTriggerStatus.OK:
                self._last_error = (
                    f"Carbon RegisterEventHotKey failed for {shortcut!r}: "
                    f"{self._bridge.status_string(rc)}"
                )
                self._limitation_message = (
                    "Global hotkey registration failed (headless or conflicting shortcut); "
                    "UI triggers remain operational."
                )
                return False

            if existing is not None:
                old_id = existing[0]
                self._bridge.raw_lib.gf_hotkey_unregister(self._ctx, old_id)
                self._id_to_action.pop(old_id, None)
                self._callbacks.pop(old_id, None)

            self._action_to_id[canon] = hk_id
            self._id_to_action[hk_id] = canon
            self._action_bindings[canon] = (hk_id, key_code, gf_mods)
            self._action_shortcuts[canon] = shortcut
            self._callbacks[hk_id] = callback
            self._last_error = None
            return True

    def unregister(self, action: str) -> bool:
        canon = normalize_action(action)
        with self._lock:
            hk_id = self._action_to_id.pop(canon, None)
            if hk_id is None:
                return False
            self._action_bindings.pop(canon, None)
            self._action_shortcuts.pop(canon, None)
            self._id_to_action.pop(hk_id, None)
            self._callbacks.pop(hk_id, None)
            if self._bridge is not None and self._ctx is not None:
                self._bridge.raw_lib.gf_hotkey_unregister(self._ctx, hk_id)
            return True

    def unregister_all(self) -> None:
        with self._lock:
            self._action_to_id.clear()
            self._id_to_action.clear()
            self._action_bindings.clear()
            self._action_shortcuts.clear()
            self._callbacks.clear()
            if self._bridge is not None and self._ctx is not None:
                self._bridge.raw_lib.gf_hotkey_unregister_all(self._ctx)

    def start(self) -> bool:
        with self._lock:
            if not self._supported or self._bridge is None or self._ctx is None:
                return False
            if self._active:
                return True
            rc = int(self._bridge.raw_lib.gf_hotkey_start(self._ctx))
            if rc != NativeTriggerStatus.OK:
                self._last_error = (
                    f"gf_hotkey_start failed: {self._bridge.status_string(rc)}"
                )
                return False
            self._active = True
            return True

    def stop(self) -> None:
        with self._lock:
            if self._bridge is not None and self._ctx is not None and self._active:
                self._bridge.raw_lib.gf_hotkey_stop(self._ctx)
            self._active = False

    def close(self) -> None:
        with self._lock:
            self.stop()
            self.unregister_all()
            if self._bridge is not None and self._ctx is not None:
                self._bridge.raw_lib.gf_hotkey_destroy(self._ctx)
                self._ctx = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def status(self) -> HotkeyStatus:
        with self._lock:
            return HotkeyStatus(
                backend="macos_carbon",
                supported=self._supported,
                active=self._active,
                registered_actions=dict(self._action_shortcuts),
                limitation_message=self._limitation_message,
                last_error=self._last_error,
            )


class _WinMSG(ctypes.Structure):
    """Minimal Win32 ``MSG`` structure for ``GetMessageW`` dispatch."""

    _fields_ = [
        ("hwnd", ctypes.c_void_p),
        ("message", ctypes.c_uint32),
        ("wParam", ctypes.c_size_t),
        ("lParam", ctypes.c_ssize_t),
        ("time", ctypes.c_uint32),
        ("pt_x", ctypes.c_long),
        ("pt_y", ctypes.c_long),
    ]


class WinHotkeyManager(BaseHotkeyManager):
    """Windows ``RegisterHotKey`` / ``GetMessageW`` manager (mock-injectable for CI)."""

    def __init__(
        self,
        user32: Any | None = None,
        kernel32: Any | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._clock = clock
        if user32 is not None:
            self._user32 = user32
            self._kernel32 = kernel32
            self._owns_real_win32 = False
        elif sys.platform == "win32":
            self._user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            self._kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            self._owns_real_win32 = True
        else:
            self._user32 = None
            self._kernel32 = None
            self._owns_real_win32 = False

        self._supported = self._user32 is not None
        self._active = False
        self._last_error: str | None = None
        self._limitation_message: str | None = (
            None
            if self._supported
            else "Win32 user32 RegisterHotKey is unavailable on this platform."
        )

        self._next_id = 1
        self._action_to_id: dict[str, int] = {}
        self._action_bindings: dict[str, tuple[int, int, int]] = {}
        self._action_shortcuts: dict[str, str] = {}
        self._callbacks: dict[int, Callable[[int], None]] = {}

        self._thread: threading.Thread | None = None
        self._thread_id: int | None = None
        self._ready_event = threading.Event()
        self._stop_event = threading.Event()
        self._cmd_queue: queue.Queue[tuple[str, tuple[Any, ...], threading.Event, list[Any]]] = (
            queue.Queue()
        )

    @staticmethod
    def _encode_win_shortcut(shortcut: str) -> tuple[int, int]:
        mods, key_token = parse_shortcut(shortcut)
        if key_token not in _WIN_VKCODES:
            raise ValueError(f"Unsupported Windows hotkey key: {key_token!r}")
        win_mods = _WIN_MOD_NOREPEAT
        if "ctrl" in mods:
            win_mods |= _WIN_MOD_CONTROL
        if "alt" in mods:
            win_mods |= _WIN_MOD_ALT
        if "shift" in mods:
            win_mods |= _WIN_MOD_SHIFT
        if "cmd" in mods:
            win_mods |= _WIN_MOD_WIN
        return _WIN_VKCODES[key_token], win_mods

    def _now_ns(self) -> int:
        return self._clock.now_ns() if self._clock is not None else time.monotonic_ns()

    def register(
        self,
        action: str,
        shortcut: str,
        callback: Callable[[int], None],
    ) -> bool:
        canon = normalize_action(action)
        if not callable(callback):
            raise TypeError("callback must be callable")
        vk, win_mods = self._encode_win_shortcut(shortcut)

        with self._lock:
            if not self._supported or self._user32 is None:
                self._last_error = "Win32 user32 backend unavailable"
                return False

            existing = self._action_bindings.get(canon)
            if existing is not None and (existing[1], existing[2]) == (win_mods, vk):
                old_id = existing[0]
                self._action_shortcuts[canon] = shortcut
                self._callbacks[old_id] = callback
                self._last_error = None
                return True

            for other_action, (_, other_mods, other_vk) in self._action_bindings.items():
                if other_action != canon and (other_mods, other_vk) == (win_mods, vk):
                    self._last_error = (
                        f"RegisterHotKey failed for {shortcut!r} "
                        f"(already bound to {other_action!r})"
                    )
                    return False

            hk_id = self._next_id
            self._next_id += 1

            if self._active and self._owns_real_win32 and self._thread_id:
                done = threading.Event()
                out: list[Any] = []
                self._cmd_queue.put(("register", (hk_id, win_mods, vk), done, out))
                self._user32.PostThreadMessageW(self._thread_id, _WM_APP_SYNC, 0, 0)
                done.wait(timeout=2.0)
                ok = bool(out[0]) if out else False
            else:
                ok = bool(self._user32.RegisterHotKey(None, hk_id, win_mods, vk))

            if not ok:
                self._last_error = (
                    f"RegisterHotKey failed for {shortcut!r} (possible shortcut conflict)"
                )
                return False

            if existing is not None:
                old_id = existing[0]
                self._callbacks.pop(old_id, None)
                if self._active and self._owns_real_win32 and self._thread_id:
                    done = threading.Event()
                    out = []
                    self._cmd_queue.put(("unregister", (old_id,), done, out))
                    self._user32.PostThreadMessageW(self._thread_id, _WM_APP_SYNC, 0, 0)
                    done.wait(timeout=2.0)
                else:
                    self._user32.UnregisterHotKey(None, old_id)

            self._action_to_id[canon] = hk_id
            self._action_bindings[canon] = (hk_id, win_mods, vk)
            self._action_shortcuts[canon] = shortcut
            self._callbacks[hk_id] = callback
            self._last_error = None
            return True

    def unregister(self, action: str) -> bool:
        canon = normalize_action(action)
        with self._lock:
            hk_id = self._action_to_id.pop(canon, None)
            if hk_id is None:
                return False
            self._action_bindings.pop(canon, None)
            self._action_shortcuts.pop(canon, None)
            self._callbacks.pop(hk_id, None)
            if self._user32 is not None:
                if self._active and self._owns_real_win32 and self._thread_id:
                    done = threading.Event()
                    out: list[Any] = []
                    self._cmd_queue.put(("unregister", (hk_id,), done, out))
                    self._user32.PostThreadMessageW(self._thread_id, _WM_APP_SYNC, 0, 0)
                    done.wait(timeout=2.0)
                else:
                    self._user32.UnregisterHotKey(None, hk_id)
            return True

    def unregister_all(self) -> None:
        with self._lock:
            for action in list(self._action_to_id.keys()):
                self.unregister(action)

    def _drain_commands(self) -> None:
        while True:
            try:
                op, args, done, out = self._cmd_queue.get_nowait()
            except queue.Empty:
                break
            try:
                if op == "register":
                    hk_id, win_mods, vk = args
                    out.append(bool(self._user32.RegisterHotKey(None, hk_id, win_mods, vk)))
                elif op == "unregister":
                    (hk_id,) = args
                    out.append(bool(self._user32.UnregisterHotKey(None, hk_id)))
            finally:
                done.set()

    def _message_loop(self) -> None:
        assert self._user32 is not None
        if self._kernel32 is not None and hasattr(self._kernel32, "GetCurrentThreadId"):
            self._thread_id = int(self._kernel32.GetCurrentThreadId())
        self._ready_event.set()

        if self._owns_real_win32:
            with self._lock:
                for hk_id, win_mods, vk in self._action_bindings.values():
                    self._user32.UnregisterHotKey(None, hk_id)
                    self._user32.RegisterHotKey(None, hk_id, win_mods, vk)

        msg = _WinMSG()
        while not self._stop_event.is_set():
            self._drain_commands()
            ret = self._user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
            if not isinstance(ret, int) or ret <= 0:
                break
            if int(msg.message) == _WM_QUIT:
                break
            if int(msg.message) == _WM_APP_SYNC:
                self._drain_commands()
                continue
            if int(msg.message) == _WM_HOTKEY:
                hk_id = int(msg.wParam)
                with self._lock:
                    cb = self._callbacks.get(hk_id)
                if cb is not None:
                    _invoke_hotkey_callback(cb, self._now_ns())

        self._active = False

    def start(self) -> bool:
        with self._lock:
            if not self._supported or self._user32 is None:
                return False
            if self._active:
                return True
            self._stop_event.clear()
            self._ready_event.clear()
            self._active = True
            self._thread = threading.Thread(
                target=self._message_loop,
                name="dustout-win-hotkeys",
                daemon=True,
            )
            self._thread.start()
        self._ready_event.wait(timeout=1.0)
        return True

    def stop(self) -> None:
        thread_to_join: threading.Thread | None = None
        with self._lock:
            self._stop_event.set()
            self._active = False
            if self._user32 is not None and self._thread_id is not None:
                if hasattr(self._user32, "PostThreadMessageW"):
                    self._user32.PostThreadMessageW(self._thread_id, _WM_QUIT, 0, 0)
            thread_to_join = self._thread
            self._thread = None
        if thread_to_join is not None and thread_to_join.is_alive():
            thread_to_join.join(timeout=2.0)

    def status(self) -> HotkeyStatus:
        with self._lock:
            return HotkeyStatus(
                backend="win32_register_hotkey",
                supported=self._supported,
                active=self._active,
                registered_actions=dict(self._action_shortcuts),
                limitation_message=self._limitation_message,
                last_error=self._last_error,
            )


class MockHotkeyManager(BaseHotkeyManager):
    """Deterministic in-memory hotkey manager for unit, integration, and E2E tests."""

    def __init__(self, clock: Clock | None = None) -> None:
        self._lock = threading.RLock()
        self._clock = clock
        self._active = True
        self._action_shortcuts: dict[str, str] = {}
        self._parsed_shortcuts: dict[str, tuple[frozenset[str], str]] = {}
        self._callbacks: dict[str, Callable[[int], None]] = {}
        self._last_error: str | None = None

    def register(
        self,
        action: str,
        shortcut: str,
        callback: Callable[[int], None],
    ) -> bool:
        canon = normalize_action(action)
        mods, key_token = parse_shortcut(shortcut)
        norm_sc = (frozenset(mods), key_token)
        if not callable(callback):
            raise TypeError("callback must be callable")
        with self._lock:
            for other_action, other_sc in self._parsed_shortcuts.items():
                if other_action != canon and other_sc == norm_sc:
                    self._last_error = (
                        f"Hotkey shortcut {shortcut!r} conflicts with {other_action!r}"
                    )
                    return False
            self._action_shortcuts[canon] = shortcut
            self._parsed_shortcuts[canon] = norm_sc
            self._callbacks[canon] = callback
            self._last_error = None
            return True

    def unregister(self, action: str) -> bool:
        canon = normalize_action(action)
        with self._lock:
            removed = canon in self._action_shortcuts
            self._action_shortcuts.pop(canon, None)
            self._parsed_shortcuts.pop(canon, None)
            self._callbacks.pop(canon, None)
            return removed

    def unregister_all(self) -> None:
        with self._lock:
            self._action_shortcuts.clear()
            self._parsed_shortcuts.clear()
            self._callbacks.clear()

    def start(self) -> bool:
        with self._lock:
            self._active = True
            return True

    def stop(self) -> None:
        with self._lock:
            self._active = False

    def simulate_hotkey(
        self,
        action_or_shortcut: str,
        t_ns: int | None = None,
    ) -> bool:
        """Fire a registered hotkey callback deterministically by action or shortcut."""
        with self._lock:
            if not self._active:
                return False
            cb: Callable[[int], None] | None = None
            key_norm = action_or_shortcut.strip().lower()
            canon = _ACTION_ALIASES.get(key_norm, action_or_shortcut.strip())
            if canon in self._callbacks:
                cb = self._callbacks[canon]
            else:
                for act, sc in self._action_shortcuts.items():
                    if sc.strip().lower() == key_norm:
                        cb = self._callbacks.get(act)
                        break
            if cb is None:
                return False
            now_ns = (
                t_ns
                if t_ns is not None
                else (self._clock.now_ns() if self._clock is not None else time.monotonic_ns())
            )
        _invoke_hotkey_callback(cb, now_ns)
        return True

    def status(self) -> HotkeyStatus:
        with self._lock:
            return HotkeyStatus(
                backend="mock",
                supported=True,
                active=self._active,
                registered_actions=dict(self._action_shortcuts),
                limitation_message=None,
                last_error=self._last_error,
            )


class HotkeyManager(BaseHotkeyManager):
    """Platform-selecting facade delegating to macOS Carbon, Win32, or Mock backend."""

    def __init__(
        self,
        backend: str = "auto",
        *,
        clock: Clock | None = None,
        user32: Any | None = None,
        kernel32: Any | None = None,
        lib_path: str | Path | None = None,
    ) -> None:
        self._clock = clock
        selected = backend.strip().lower()
        if selected == "auto":
            if user32 is not None or sys.platform == "win32":
                selected = "windows"
            elif sys.platform == "darwin":
                selected = "macos"
            else:
                selected = "mock"

        if selected == "macos":
            self._impl: BaseHotkeyManager = MacHotkeyManager(lib_path=lib_path, clock=clock)
        elif selected == "windows":
            self._impl = WinHotkeyManager(user32=user32, kernel32=kernel32, clock=clock)
        elif selected == "mock":
            self._impl = MockHotkeyManager(clock=clock)
        else:
            raise ValueError(f"Unsupported hotkey backend: {backend!r}")

    @property
    def backend_manager(self) -> BaseHotkeyManager:
        return self._impl

    def register(
        self,
        action: str,
        shortcut: str,
        callback: Callable[[int], None],
    ) -> bool:
        return self._impl.register(action, shortcut, callback)

    def unregister(self, action: str) -> bool:
        return self._impl.unregister(action)

    def unregister_all(self) -> None:
        self._impl.unregister_all()

    def start(self) -> bool:
        return self._impl.start()

    def stop(self) -> None:
        self._impl.stop()

    def status(self) -> HotkeyStatus:
        return self._impl.status()

    def simulate_hotkey(self, action_or_shortcut: str, t_ns: int | None = None) -> bool:
        """Forward simulation if backed by ``MockHotkeyManager``."""
        if isinstance(self._impl, MockHotkeyManager):
            return self._impl.simulate_hotkey(action_or_shortcut, t_ns=t_ns)
        raise RuntimeError(
            f"simulate_hotkey is only available on mock backend, active={self.status().backend}"
        )


def bind_trigger_bus(
    manager: BaseHotkeyManager,
    bus: TriggerBus,
    shortcuts: Mapping[str, str] | None = None,
) -> dict[str, bool]:
    """Bind all four Dustout actions on ``manager`` to ``bus``."""
    is_win = (
        sys.platform == "win32"
        or isinstance(manager, WinHotkeyManager)
        or isinstance(getattr(manager, "backend_manager", None), WinHotkeyManager)
    )
    defaults = DEFAULT_WIN_SHORTCUTS if is_win else DEFAULT_MAC_SHORTCUTS
    resolved = dict(defaults)
    if shortcuts is not None:
        for k, v in shortcuts.items():
            resolved[normalize_action(k)] = v

    results: dict[str, bool] = {}
    action_handlers: dict[str, Callable[[int], None]] = {
        ACTION_DISINTEGRATE: lambda t: bus.emit_trigger(TriggerSource.HOTKEY, t),
        ACTION_RESTORE: lambda t: bus.emit_interrupt(TriggerSource.HOTKEY, t),
        ACTION_INVISIBLE: lambda t: bus.emit_override(
            PipelineMode.INVISIBLE, t, source=TriggerSource.HOTKEY
        ),
        ACTION_PRIVACY_SHUTTER: lambda t: bus.emit_override(
            PipelineMode.PRIVACY_SHUTTER, t, source=TriggerSource.HOTKEY
        ),
    }

    for action, handler in action_handlers.items():
        shortcut = resolved[action]
        results[action] = manager.register(action, shortcut, handler)
    return results


__all__ = [
    "ACTION_DISINTEGRATE",
    "ACTION_INVISIBLE",
    "ACTION_PRIVACY_SHUTTER",
    "ACTION_RESTORE",
    "BaseHotkeyManager",
    "DEFAULT_MAC_SHORTCUTS",
    "DEFAULT_WIN_SHORTCUTS",
    "HotkeyManager",
    "HotkeyStatus",
    "MacHotkeyManager",
    "MockHotkeyManager",
    "WinHotkeyManager",
    "bind_trigger_bus",
    "normalize_action",
    "parse_shortcut",
]
