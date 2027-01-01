"""Command-line entry point: ``python -m dustout.app``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from dustout import __version__

if TYPE_CHECKING:
    from fastapi import FastAPI


DEFAULT_BACKGROUND_IMAGE = Path.home() / ".dustout" / "background.png"
"""Where an uploaded background picture is kept, so it survives restarts."""
LEARNED_ROOM = Path.home() / ".dustout" / "room.png"
"""Where the learned room (without you in it) is kept, so it is sharp from the start."""
SETTINGS = Path.home() / ".dustout" / "settings.json"
"""Where the chosen camera is remembered."""


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m dustout.app",
        description=(
            "Dustout: snap-to-dust virtual camera. Serves the control panel and "
            "REST/WebSocket API, and streams to the virtual camera."
        ),
    )
    p.add_argument("--version", action="version", version=f"dustout {__version__}")
    p.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8765, help="HTTP port (default: 8765)")
    p.add_argument(
        "--source",
        choices=("camera", "synthetic"),
        default="camera",
        help="Frame source: the real webcam or a synthetic test person (default: camera)",
    )
    p.add_argument(
        "--sink",
        default="auto",
        help="Virtual camera sink: auto, obs_mac, win_vcam, loopback or recorder (default: auto)",
    )
    p.add_argument(
        "--background",
        choices=("live", "image", "capture"),
        default=None,
        help=(
            "What replaces you: 'live' (default) removes you from the live video, no capture "
            "needed; 'image' shows your own picture; 'capture' uses a photo of the empty room"
        ),
    )
    p.add_argument(
        "--background-image",
        metavar="PATH",
        help="Picture to use as the empty room (implies --background image unless set)",
    )
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--no-audio", action="store_true", help="Disable snap detection (microphone)")
    p.add_argument("--no-hotkeys", action="store_true", help="Disable global hotkeys")
    p.add_argument("--no-gestures", action="store_true", help="Disable hand gestures (camera)")
    p.add_argument(
        "--check",
        action="store_true",
        help="Print permission, camera and virtual-camera diagnostics as JSON and exit",
    )
    return p


def _diagnostics() -> dict[str, object]:
    from dustout.core.native_bridge import NativeEngineBridge
    from dustout.gestures import create_hand_detector
    from dustout.pipeline import list_cameras, probe_camera_permission
    from dustout.triggers import PermissionStatusProvider
    from dustout.virtualcam import probe_obs_mac_status, probe_win_vcam_status

    try:
        native: object = NativeEngineBridge().version_info()
    except Exception as exc:  # noqa: BLE001 - diagnostics must never crash
        native = {"available": False, "error": str(exc)}
    cam = probe_camera_permission()
    cameras = list_cameras()
    hands = create_hand_detector()
    report = PermissionStatusProvider().check_all()
    return {
        "version": __version__,
        "native_engine": native,
        "camera": {"state": cam.state, "device_count": cam.device_count, "detail": cam.detail},
        "cameras": [f"{c.name} ({c.kind})" for c in cameras] if cameras is not None else None,
        "hand_gestures": {"available": hands.is_available(), "error": hands.last_error},
        "permissions": report.to_dict(),
        "virtualcam": {
            "obs_mac": repr(probe_obs_mac_status()),
            "win_vcam": repr(probe_win_vcam_status()),
        },
    }


def _ask_for_camera() -> None:
    """Get camera access before the pipeline starts; it opens the camera only once."""
    from dustout.pipeline import probe_camera_permission, request_camera_permission

    if probe_camera_permission().state == "not_determined":
        print("Waiting for camera access: click Allow in the macOS prompt.", file=sys.stderr)
    state = request_camera_permission().state
    if state in {"not_determined", "denied", "restricted"}:
        print(
            "No camera access, so there will be no picture. Turn it on for the app you started "
            "this from in System Settings > Privacy & Security > Camera, then restart.",
            file=sys.stderr,
        )


def build_app(args: argparse.Namespace) -> FastAPI:
    """Create the app from parsed options. Raises ``ValueError`` for an unusable picture."""
    from dustout.app.runtime import BackgroundUnavailableError
    from dustout.app.server import create_app
    from dustout.pipeline.live_background import decode_image_bytes

    saved_image = DEFAULT_BACKGROUND_IMAGE
    image = None
    background = args.background or "live"
    if args.background_image:
        try:
            image = decode_image_bytes(Path(args.background_image).expanduser().read_bytes())
        except (OSError, ValueError) as exc:
            raise ValueError(f"Could not use --background-image: {exc}") from exc
        background = args.background or "image"
    elif saved_image.is_file():
        try:
            image = decode_image_bytes(saved_image.read_bytes())
        except (OSError, ValueError):
            image = None

    def _build(bg: str) -> FastAPI:
        return create_app(
            source=args.source,
            sink=args.sink,
            width=args.width,
            height=args.height,
            fps=args.fps,
            enable_audio=not args.no_audio,
            enable_hotkeys=not args.no_hotkeys,
            enable_gestures=not args.no_gestures,
            autostart=True,
            background=bg,
            background_image=image,
            background_image_path=saved_image,
            room_path=LEARNED_ROOM if args.source == "camera" else None,
            settings_path=SETTINGS,
        )

    try:
        return _build(background)
    except BackgroundUnavailableError as exc:
        print(f"{exc}\nFalling back to --background capture.", file=sys.stderr)
        return _build("capture")


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.check:
        print(json.dumps(_diagnostics(), indent=2, default=str))
        return 0

    import uvicorn

    if args.source == "camera":
        _ask_for_camera()
    try:
        app = build_app(args)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    print(f"Dustout control panel: http://{args.host}:{args.port}/", file=sys.stderr)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
