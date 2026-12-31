"""Choosing a camera: the list, the automatic choice, live switching and remembering it."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dustout.app import create_app
from dustout.core.types import PipelineMode
from dustout.pipeline import Camera, CameraPermissionStatus, LiveCameraSource, list_cameras, pick_camera

OBS = Camera(0, "id-obs", "OBS Virtual Camera", "virtual")
IRIUN = Camera(1, "id-iriun", "Iriun Camera", "virtual")
PHONE = Camera(2, "id-phone", "My iPhone", "phone")
WEBCAM = Camera(3, "id-webcam", "USB Webcam", "webcam")
COLOURS = {OBS.index: 10, IRIUN.index: 60, PHONE.index: 120, WEBCAM.index: 200}


class FakeCameras:
    """Cameras that each show one plain grey, and can be plugged in, unplugged or in use."""

    def __init__(self, *cameras: Camera) -> None:
        self.cameras = list(cameras)
        self.busy: set[int] = set()
        self.opened: list[int] = []
        self.in_use = 0

    def open(self, index: int, _backend: int) -> Any:
        fake = self
        self.opened.append(index)
        usable = index not in self.busy

        class Capture:
            def __init__(self) -> None:
                fake.in_use += usable

            def isOpened(self) -> bool:  # noqa: N802 - OpenCV's name
                return usable

            def set(self, *_: Any) -> bool:
                return True

            def read(self) -> tuple[bool, np.ndarray]:
                time.sleep(0.005)
                return True, np.full((48, 64, 3), COLOURS[index], np.uint8)

            def release(self) -> None:
                fake.in_use -= usable

        return Capture()

    def source(self) -> LiveCameraSource:
        return LiveCameraSource(
            permission_prober=lambda: CameraPermissionStatus("granted", 1, ""),
            capture_factory=self.open,
            camera_lister=lambda: list(self.cameras),
        )


def _wait(pred: Any, timeout: float = 4.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return False


def _shows(runtime: Any, camera: Camera) -> bool:
    frame = runtime._last_output
    return frame is not None and abs(float(frame.mean()) - COLOURS[camera.index]) < 2


def test_automatic_choice_prefers_real_cameras_and_never_our_own_output() -> None:
    assert pick_camera([OBS, IRIUN, PHONE, WEBCAM]) is WEBCAM
    assert pick_camera([OBS, IRIUN, PHONE]) is PHONE
    assert pick_camera([OBS, IRIUN]) is IRIUN
    assert pick_camera([OBS]) is None
    assert pick_camera([OBS, IRIUN, WEBCAM], IRIUN.id) is IRIUN
    assert pick_camera([OBS, WEBCAM], IRIUN.id) is WEBCAM  # the chosen one is unplugged
    assert pick_camera([OBS, WEBCAM], OBS.id) is WEBCAM


@pytest.mark.skipif(sys.platform not in {"darwin", "win32"}, reason="needs a system camera list")
def test_system_camera_list_is_readable() -> None:
    cameras = list_cameras()
    assert cameras is not None
    assert len({c.id for c in cameras}) == len(cameras)
    assert all(c.id and c.name for c in cameras)


def test_switching_live_shows_the_other_camera_and_is_remembered(tmp_path: Path) -> None:
    fake, settings = FakeCameras(OBS, IRIUN, WEBCAM), tmp_path / "settings.json"
    app = create_app(source=fake.source(), settings_path=settings)
    runtime = app.state.runtime
    with TestClient(app) as client:
        runtime.ensure_started()
        listed = client.get("/api/cameras").json()
        assert [c["name"] for c in listed["cameras"]] == [IRIUN.name, WEBCAM.name]
        assert (listed["selected"], listed["active"]) == (None, WEBCAM.id)
        assert _wait(lambda: _shows(runtime, WEBCAM))

        reply = client.post("/api/camera", json={"id": IRIUN.id})
        assert reply.status_code == 200 and reply.json()["active"] == IRIUN.id
        assert _wait(lambda: _shows(runtime, IRIUN))
        assert client.get("/api/state").json()["camera"]["name"] == IRIUN.name
        assert json.loads(settings.read_text())["camera"] == {"id": IRIUN.id, "name": IRIUN.name}
        assert fake.in_use == 1  # the first camera was let go

        count = len(fake.opened)
        client.post("/api/camera", json={"id": IRIUN.id})
        assert len(fake.opened) == count  # already showing it: no interruption
    assert fake.in_use == 0

    later = FakeCameras(OBS, IRIUN, WEBCAM)
    again = create_app(source=later.source(), settings_path=settings)
    with TestClient(again) as client:
        again.state.runtime.ensure_started()
        assert later.opened == [IRIUN.index]
        assert client.post("/api/camera", json={"id": None}).json()["active"] == WEBCAM.id
        assert json.loads(settings.read_text())["camera"] is None


def test_a_camera_that_cannot_be_opened_leaves_the_old_one_running(tmp_path: Path) -> None:
    fake, settings = FakeCameras(IRIUN, WEBCAM), tmp_path / "settings.json"
    fake.busy.add(IRIUN.index)
    app = create_app(source=fake.source(), settings_path=settings)
    with TestClient(app) as client:
        app.state.runtime.ensure_started()
        reply = client.post("/api/camera", json={"id": IRIUN.id})
        assert reply.status_code == 409 and IRIUN.name in reply.json()["detail"]
        state = client.get("/api/cameras").json()
        assert (state["selected"], state["active"]) == (None, WEBCAM.id)
        assert _wait(lambda: _shows(app.state.runtime, WEBCAM))
        assert not settings.exists()
        assert client.post("/api/camera", json={"id": "gone"}).status_code == 409
        assert client.post("/api/camera", json={"id": 3}).status_code == 422
        assert client.post("/api/camera", json={}).status_code == 422


def test_saved_camera_that_is_unplugged_falls_back_but_stays_chosen(tmp_path: Path) -> None:
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"camera": {"id": WEBCAM.id, "name": WEBCAM.name}}))
    fake = FakeCameras(IRIUN)
    app = create_app(source=fake.source(), settings_path=settings)
    with TestClient(app) as client:
        app.state.runtime.ensure_started()
        state = client.get("/api/cameras").json()
        assert (state["selected"], state["active"]) == (WEBCAM.id, IRIUN.id)
        assert state["cameras"][-1] == {
            "id": WEBCAM.id, "name": WEBCAM.name, "kind": "webcam", "connected": False,
        }
        fake.cameras.append(WEBCAM)
        assert client.post("/api/camera", json={"id": WEBCAM.id}).json()["active"] == WEBCAM.id


def test_first_camera_plugged_in_while_running() -> None:
    fake = FakeCameras(OBS)
    app = create_app(source=fake.source())
    with TestClient(app) as client:
        app.state.runtime.ensure_started()
        assert "No camera found" in client.get("/api/state").json()["camera"]["last_error"]
        assert fake.opened == []  # never its own output
        fake.cameras.append(WEBCAM)
        assert client.post("/api/camera", json={"id": WEBCAM.id}).status_code == 200
        assert _wait(lambda: _shows(app.state.runtime, WEBCAM))
        assert client.get("/api/state").json()["camera"]["last_error"] is None


def test_switching_while_hidden_never_shows_the_new_camera() -> None:
    fake = FakeCameras(IRIUN, WEBCAM)
    app = create_app(source=fake.source())
    runtime = app.state.runtime
    with TestClient(app) as client:
        runtime.ensure_started()
        assert _wait(lambda: runtime.source.latest() is not None)
        client.post("/api/clean-plate")
        client.post("/api/override", json={"mode": "invisible"})
        assert _wait(lambda: runtime.state_machine.mode == PipelineMode.INVISIBLE)
        time.sleep(0.2)
        seen: list[float] = []
        inner = runtime.pacer._on_output_frame
        runtime.pacer._on_output_frame = lambda f, m, t: (seen.append(float(f.mean())), inner(f, m, t))
        assert client.post("/api/camera", json={"id": IRIUN.id}).status_code == 200
        time.sleep(0.5)
        assert len(seen) > 5
        assert all(abs(mean - COLOURS[IRIUN.index]) > 2 for mean in seen)


def test_test_picture_has_no_camera_to_choose() -> None:
    with TestClient(create_app()) as client:
        assert client.get("/api/cameras").json()["available"] is False
        assert client.post("/api/camera", json={"id": None}).status_code == 409


def test_panel_keeps_getting_the_status_while_pictures_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("dustout.app.server._WS_HEARTBEAT_S", 0.3)
    with TestClient(create_app()) as client, client.websocket_connect("/ws/preview?frames=1") as ws:
        messages = [ws.receive_json() for _ in range(15)]
    assert sum("frame_jpeg" in m for m in messages) > 8
    assert sum("config" in m for m in messages) >= 3
