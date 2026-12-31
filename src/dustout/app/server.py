"""FastAPI control plane: REST endpoints, /ws/preview WebSocket and the browser control panel."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

from dustout import __version__
from dustout.app.runtime import (
    BACKGROUND_CAPTURE,
    BackgroundUnavailableError,
    CameraUnavailableError,
    CleanPlateUnavailableError,
    DustoutRuntime,
)
from dustout.core.config import EffectConfig
from dustout.core.types import TriggerEvent
from dustout.pipeline import FrameSource
from dustout.pipeline.live_background import decode_image_bytes
from dustout.triggers import PermissionStatusProvider
from dustout.virtualcam import VirtualCameraSink

_WS_POLL_S = 0.02
_WS_HEARTBEAT_S = 2.0
_WS_FRAME_INTERVAL_S = 0.1
_MAX_IMAGE_BYTES = 25 * 1024 * 1024


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"detail": message})


async def _json_object(request: Request) -> dict[str, Any] | JSONResponse:
    raw = await request.body()
    try:
        data = json.loads(raw or b"{}")
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return _error(422, f"Malformed JSON body: {exc}")
    if not isinstance(data, dict):
        return _error(422, "Request body must be a JSON object")
    return data


def _event_payload(event: TriggerEvent, runtime: DustoutRuntime) -> dict[str, Any]:
    return {
        "accepted": event.accepted,
        "reason": event.reason,
        "mode": str(runtime.state_machine.mode),
        "has_clean_plate": runtime.clean_plate.has_clean_plate,
    }


def create_app(
    permission_provider: PermissionStatusProvider | None = None,
    *,
    source: str | FrameSource = "synthetic",
    sink: str | VirtualCameraSink = "loopback",
    width: int = 640,
    height: int = 480,
    fps: int = 30,
    config: EffectConfig | None = None,
    enable_audio: bool = False,
    enable_hotkeys: bool = False,
    autostart: bool = False,
    seed: int = 42,
    idle_timeout_s: float | None = 30.0,
    background: str = BACKGROUND_CAPTURE,
    background_image: np.ndarray | None = None,
    background_image_path: str | Path | None = None,
    room_path: str | Path | None = None,
    person_segmenter: Any | None = None,
    enable_gestures: bool = False,
    hand_detector: Any | None = None,
    settings_path: str | Path | None = None,
) -> FastAPI:
    """Build the Dustout FastAPI app.

    Defaults are safe for tests and demos: a synthetic camera, an in-memory virtual
    camera, and no microphone, global hotkeys or hand gestures. The CLI passes the real devices.
    The pipeline starts on the first control request (or at startup with ``autostart``).
    Without ``autostart`` it stops again after ``idle_timeout_s`` seconds with no request
    and no preview client, and restarts on the next control request.

    ``background`` picks how the empty room is made: ``"capture"`` (default here; a photo
    taken while you step out), ``"live"`` (no capture: you are removed from the live video)
    or ``"image"`` (a picture of your choice, given as ``background_image`` or uploaded).
    ``settings_path`` is where the chosen camera is remembered.
    """
    runtime = DustoutRuntime(
        width=width,
        height=height,
        fps=fps,
        source=source,
        sink=sink,
        permission_provider=permission_provider,
        config=config,
        enable_audio=enable_audio,
        enable_hotkeys=enable_hotkeys,
        seed=seed,
        idle_timeout_s=None if autostart else idle_timeout_s,
        background=background,
        background_image=background_image,
        background_image_path=background_image_path,
        room_path=room_path,
        person_segmenter=person_segmenter,
        enable_gestures=enable_gestures,
        hand_detector=hand_detector,
        settings_path=settings_path,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if autostart:
            await run_in_threadpool(runtime.ensure_started)
        try:
            yield
        finally:
            await run_in_threadpool(runtime.stop)

    app = FastAPI(title="Dustout", version=__version__, lifespan=lifespan)
    app.state.runtime = runtime

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return resources.files("dustout.app").joinpath("static/index.html").read_text("utf-8")

    @app.get("/api/state")
    def get_state() -> dict[str, Any]:
        return runtime.state()

    @app.post("/api/config")
    async def post_config(request: Request) -> Any:
        body = await _json_object(request)
        if isinstance(body, JSONResponse):
            return body
        try:
            cfg = await run_in_threadpool(runtime.update_config, body)
        except (ValueError, TypeError) as exc:
            return _error(422, str(exc))
        return {"config": cfg.to_dict()}

    @app.post("/api/trigger")
    def post_trigger() -> dict[str, Any]:
        return _event_payload(runtime.trigger(), runtime)

    @app.post("/api/restore")
    def post_restore() -> dict[str, Any]:
        return _event_payload(runtime.restore(), runtime)

    @app.post("/api/override")
    async def post_override(request: Request) -> Any:
        body = await _json_object(request)
        if isinstance(body, JSONResponse):
            return body
        if "mode" not in body:
            return _error(422, 'Body must contain "mode": "invisible", "privacy_shutter" or null')
        mode = body["mode"]
        if mode is not None and not isinstance(mode, str):
            return _error(422, "mode must be a string or null")
        try:
            event = await run_in_threadpool(runtime.override, mode)
        except ValueError as exc:
            return _error(422, str(exc))
        return _event_payload(event, runtime)

    @app.post("/api/clean-plate")
    def post_clean_plate() -> Any:
        try:
            runtime.capture_clean_plate()
        except CleanPlateUnavailableError as exc:
            return _error(503, str(exc))
        return {"has_clean_plate": True, "mode": str(runtime.state_machine.mode)}

    @app.get("/api/cameras")
    def get_cameras() -> dict[str, Any]:
        return runtime.cameras()

    @app.post("/api/camera")
    async def post_camera(request: Request) -> Any:
        """Choose a camera: {"id": one from /api/cameras} or {"id": null} for automatic."""
        body = await _json_object(request)
        if isinstance(body, JSONResponse):
            return body
        if "id" not in body or not (body["id"] is None or isinstance(body["id"], str)):
            return _error(422, 'Body must contain "id": a camera id from /api/cameras, or null')
        try:
            await run_in_threadpool(runtime.set_camera, body["id"])
        except CameraUnavailableError as exc:
            return _error(409, str(exc))
        return await run_in_threadpool(runtime.cameras)

    @app.post("/api/background")
    async def post_background(request: Request) -> Any:
        """Switch background mode: {"mode": "live" | "image" | "capture"}."""
        body = await _json_object(request)
        if isinstance(body, JSONResponse):
            return body
        mode = body.get("mode")
        if not isinstance(mode, str):
            return _error(422, 'Body must contain "mode": "live", "image" or "capture"')
        try:
            await run_in_threadpool(runtime.set_background_mode, mode)
            if runtime.is_running or mode != BACKGROUND_CAPTURE:
                await run_in_threadpool(runtime.ensure_started)
        except ValueError as exc:
            return _error(422, str(exc))
        except BackgroundUnavailableError as exc:
            return _error(409, str(exc))
        return {"background": runtime.state()["background"]}

    @app.post("/api/background/image")
    async def post_background_image(request: Request) -> Any:
        """Upload a background picture (raw PNG/JPEG/WebP bytes as the request body)."""
        data = await request.body()
        if len(data) > _MAX_IMAGE_BYTES:
            return _error(413, "Image is larger than 25 MB")
        try:
            image = await run_in_threadpool(decode_image_bytes, data)
        except ValueError as exc:
            return _error(422, str(exc))
        try:
            await run_in_threadpool(runtime.set_background_image, image)
            await run_in_threadpool(runtime.ensure_started)
        except BackgroundUnavailableError as exc:
            return _error(409, f"Image saved, but it can't be used yet: {exc}")
        return {"background": runtime.state()["background"]}

    @app.websocket("/ws/preview")
    async def ws_preview(ws: WebSocket) -> None:
        """Push state on every change (and a heartbeat); with ?frames=1 also JPEG previews."""
        await ws.accept()
        runtime.preview_client(+1)
        want_frames = ws.query_params.get("frames") in {"1", "true", "yes"}
        loop = asyncio.get_running_loop()
        try:
            if want_frames:
                await run_in_threadpool(runtime.ensure_started)
            await ws.send_json(await run_in_threadpool(runtime.state))
            last_token = runtime.change_token()
            last_state = last_frame = loop.time()
            while True:
                await asyncio.sleep(_WS_POLL_S)
                now = loop.time()
                token = runtime.change_token()
                frame_due = want_frames and now - last_frame >= _WS_FRAME_INTERVAL_S
                # Timed apart from the frames, which would otherwise keep putting it off.
                state_due = token != last_token or now - last_state >= _WS_HEARTBEAT_S
                if not state_due and not frame_due:
                    continue
                if state_due:
                    msg: dict[str, Any] = await run_in_threadpool(runtime.state)
                    last_state = now
                else:
                    msg = {"mode": token[1], "gestures": runtime.gesture_state()}
                if frame_due:
                    msg["frame_jpeg"] = await run_in_threadpool(runtime.preview_jpeg_b64)
                    last_frame = now
                await ws.send_json(msg)
                last_token = token
        except (WebSocketDisconnect, RuntimeError):
            return
        finally:
            runtime.preview_client(-1)

    return app


__all__ = ["create_app"]
