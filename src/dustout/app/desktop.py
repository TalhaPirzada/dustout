"""Dustout as a desktop app: the control panel in its own window.

This is what the packaged Mac and Windows apps start. Closing the window turns the camera
off and quits. ``--self-test FILE`` runs without a window and writes a report, which the
build scripts use to prove that a finished build works.
"""

from __future__ import annotations

import json
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from dustout.app.__main__ import _diagnostics, _parser, build_app

LOG_FILE = Path.home() / ".dustout" / "dustout.log"
PERMISSION_TIMEOUT_S = 60.0

_PAGE = """<!doctype html><meta charset="utf-8"><title>Dustout</title><style>
body{margin:0;height:100vh;display:grid;place-content:center;text-align:center;gap:6px;
background:#0f1115;color:#e6e8ee;font:15px/1.5 system-ui,"Segoe UI",sans-serif}
p{margin:0;color:#9aa1b1;max-width:46ch}h1{font-size:17px;margin:0;font-weight:600}
</style><h1>%s</h1><p>%s</p>"""


class PanelServer:
    """Runs the Dustout server on a background thread."""

    def __init__(self, args: Any) -> None:
        import uvicorn

        self.url = f"http://{args.host}:{args.port}/"
        # No log config: uvicorn's default one needs a console, and windowed apps have none.
        config = uvicorn.Config(build_app(args), host=args.host, port=args.port, log_config=None)
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, name="gf-server", daemon=True)

    def start(self, timeout_s: float = 60.0) -> None:
        self._thread.start()
        deadline = time.monotonic() + timeout_s
        while not self._server.started:
            if not self._thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("The Dustout server did not start")
            time.sleep(0.05)

    def stop(self) -> None:
        """Turn the camera off and stop serving."""
        self._server.should_exit = True
        self._thread.join(timeout=3.0)
        if self._thread.is_alive():  # an open preview connection can hold it up
            self._server.force_exit = True
            self._thread.join(timeout=5.0)


def _dustout_running_at(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + "api/state", timeout=2.0) as reply:
            return "has_clean_plate" in json.load(reply)
    except (OSError, ValueError):
        return False


def _port_is_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(1.0)
        return probe.connect_ex((host, port)) != 0


def _any_free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind((host, 0))
        return int(probe.getsockname()[1])


def _ask_mac_for(kind: str) -> None:
    """Show the macOS prompt for ``"camera"`` or ``"microphone"`` and wait for the answer."""
    import objc

    objc.loadBundle("AVFoundation", {}, bundle_path="/System/Library/Frameworks/AVFoundation.framework")
    objc.registerMetaDataForSelector(
        b"AVCaptureDevice",
        b"requestAccessForMediaType:completionHandler:",
        {"arguments": {3: {"callable": {"retval": {"type": b"v"}, "arguments": {0: {"type": b"^v"}, 1: {"type": b"Z"}}}}}},
    )
    device = objc.lookUpClass("AVCaptureDevice")
    media = {"camera": "vide", "microphone": "soun"}[kind]
    if device.authorizationStatusForMediaType_(media) != 0:  # already answered
        return
    answered = threading.Event()
    device.requestAccessForMediaType_completionHandler_(media, lambda _granted: answered.set())
    answered.wait(PERMISSION_TIMEOUT_S)


def _keep_mac_awake() -> Any:
    """Stop macOS from slowing the app down while its window is hidden behind the meeting."""
    from Foundation import NSProcessInfo

    user_initiated_allowing_sleep, latency_critical = 0x00FFFFFF & ~(1 << 20), 0xFF00000000
    return NSProcessInfo.processInfo().beginActivityWithOptions_reason_(
        user_initiated_allowing_sleep | latency_critical, "Sending live video"
    )


class DesktopApp:
    """The window, and the server behind it."""

    def __init__(self, args: Any) -> None:
        self._args = args
        self._server: PanelServer | None = None
        self._closing = False
        self._activity: Any = None

    def run(self) -> int:
        try:
            import webview

            window = webview.create_window(
                "Dustout",
                html=_PAGE % ("Starting Dustout…", "If your computer asks, allow the camera and the microphone."),
                width=1240,
                height=860,
                min_size=(720, 560),
                background_color="#0f1115",
            )
            webview.start(self._boot, window)
        except Exception as exc:  # noqa: BLE001 - e.g. Windows without the WebView2 runtime
            print(f"No app window, using the browser instead: {exc!r}", file=sys.stderr)
            return self._run_in_browser()
        finally:
            self._shut_down()
        return 0

    def _open_server(self) -> str:
        args = self._args
        url = f"http://{args.host}:{args.port}/"
        if not _port_is_free(args.host, args.port):
            if _dustout_running_at(url):
                return url  # started elsewhere: show that one, and leave it running
            args.port = _any_free_port(args.host)
        server = PanelServer(args)
        server.start()
        self._server = server
        if self._closing:
            self._shut_down()
        return server.url

    def _boot(self, window: Any) -> None:
        try:
            if sys.platform == "darwin":
                self._stop_before_mac_quits()
                self._activity = _keep_mac_awake()
                if self._args.source == "camera":
                    _ask_mac_for("camera")
                if not self._args.no_audio:
                    _ask_mac_for("microphone")
            window.load_url(self._open_server())
        except Exception as exc:  # noqa: BLE001 - show it, the app has no console
            import html
            import traceback

            traceback.print_exc()
            window.load_html(_PAGE % ("Dustout could not start", html.escape(f"{exc} Details: {LOG_FILE}")))

    def _stop_before_mac_quits(self) -> None:
        # Quitting from the menu ends the process without returning from webview.start().
        from Foundation import NSNotificationCenter

        NSNotificationCenter.defaultCenter().addObserverForName_object_queue_usingBlock_(
            "NSApplicationWillTerminateNotification", None, None, lambda _note: self._shut_down()
        )

    def _run_in_browser(self) -> int:
        url = self._open_server()
        webbrowser.open(url)
        if sys.platform == "win32":
            import ctypes

            ctypes.windll.user32.MessageBoxW(
                None, f"Dustout is running at {url}\n\nClick OK to stop it and turn the camera off.", "Dustout", 0x40
            )
        elif self._server is not None:
            self._server._thread.join()
        return 0

    def _shut_down(self) -> None:
        self._closing = True
        server, self._server = self._server, None
        if server is not None:
            server.stop()


def _self_test(args: Any, report_file: Path) -> int:
    """Run the whole pipeline for a few seconds with a test person, without any window."""
    from dustout.virtualcam import probe_obs_mac_status, probe_win_vcam_status

    args.source, args.sink = "synthetic", "loopback"
    args.no_audio = args.no_hotkeys = True
    args.port = _any_free_port(args.host)
    report: dict[str, Any] = {"ok": False}
    try:
        report["diagnostics"] = _diagnostics()
        server = PanelServer(args)
        server.start()
        try:
            with urllib.request.urlopen(server.url, timeout=5.0) as page:
                report["panel"] = b"Dustout" in page.read()
            time.sleep(4.0)
            with urllib.request.urlopen(server.url + "api/state", timeout=5.0) as reply:
                report["state"] = json.load(reply)
        finally:
            server.stop()
        state = report["state"]
        gestures = state["triggers"]["gestures"]
        report["checks"] = checks = {
            "panel": report["panel"],
            "native_engine": report["diagnostics"]["native_engine"].get("available", True),
            "live_room": state["background"]["available"]["live"],
            "hand_gestures": gestures["listening"] and not gestures["error"],
            "virtual_camera_library": any(
                status.details.get("pyvirtualcam_installed") for status in (probe_obs_mac_status(), probe_win_vcam_status())
            ),
            "video_running": state["pacer"]["running"] and state["virtualcam"]["frames_sent"] > 0,
        }
        report["ok"] = all(checks.values())
    except Exception:  # noqa: BLE001 - the report is the point
        import traceback

        report["error"] = traceback.format_exc()
    report_file.write_text(json.dumps(report, indent=2, default=str), "utf-8")
    return 0 if report["ok"] else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    parser.prog = "Dustout"
    parser.add_argument("--self-test", metavar="FILE", help="Test this build, write a JSON report and exit")
    # Finder can add an argument of its own (-psn_...), so unknown ones are ignored.
    args, _ = parser.parse_known_args(argv)

    if sys.stderr is None or (getattr(sys, "frozen", False) and not sys.stderr.isatty()):
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        sys.stdout = sys.stderr = LOG_FILE.open("w", encoding="utf-8", buffering=1)
    if args.self_test:
        return _self_test(args, Path(args.self_test))
    if args.check:
        print(json.dumps(_diagnostics(), indent=2, default=str))
        return 0
    return DesktopApp(args).run()


if __name__ == "__main__":
    raise SystemExit(main())
