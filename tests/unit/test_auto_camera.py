"""The automatic output: it waits for the OBS camera, explains itself, and connects later."""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest

import dustout.virtualcam as virtualcam
from dustout.app.runtime import DustoutRuntime
from dustout.virtualcam import AutoVirtualCamSink, LoopbackVirtualCamSink, WinVirtualCamSink
from dustout.virtualcam.auto import RETRY_S
from dustout.virtualcam.win_vcam import probe_win_vcam_status

FRAME = np.zeros((36, 64, 3), np.uint8)


class FakePc:
    """A Windows PC where OBS can be installed, started and stopped."""

    PixelFormat = SimpleNamespace(RGB="rgb")

    def __init__(self, *, installed: bool = True, busy: bool = False) -> None:
        self.installed, self.busy, self.unplugged = installed, busy, False
        self.now, self.tries, self.shown = 0.0, 0, 0
        camera = WinVirtualCamSink(
            pyvirtualcam_module=self,
            status_prober=lambda: probe_win_vcam_status(
                platform="win32", registry_probe=lambda _key: self.installed, pyvirtualcam_module=self
            ),
        )
        self.sink = AutoVirtualCamSink(camera, platform="win32", clock=lambda: self.now)

    def Camera(self, **_kwargs: object) -> SimpleNamespace:
        self.tries += 1
        if self.busy:
            raise RuntimeError("virtual camera output could not be started")
        return SimpleNamespace(send=self._show, close=lambda: None)

    def _show(self, _frame: np.ndarray) -> None:
        if self.unplugged:
            raise RuntimeError("gone")
        self.shown += 1

    def send(self, *, after: float = 0.0) -> bool:
        self.now += after
        return self.sink.send(FRAME, 1)


def test_ready_camera_gets_frames_and_no_warning() -> None:
    pc = FakePc()
    assert pc.sink.open(64, 36, 30)
    assert pc.sink.problem is None
    assert pc.send() and pc.shown == 1
    assert pc.sink.stats().backend == "win_vcam"


def test_missing_obs_is_explained_and_picked_up_once_installed() -> None:
    pc = FakePc(installed=False)
    assert pc.sink.open(64, 36, 30)
    assert "Install OBS Studio" in (pc.sink.problem or "")
    assert not pc.send()
    stats = pc.sink.stats()
    assert stats.is_open and stats.frames_sent == 0 and stats.backend == "not connected"
    pc.installed = True
    assert pc.send(after=RETRY_S)
    assert pc.sink.problem is None


def test_camera_busy_in_obs_is_explained_and_taken_when_free() -> None:
    pc = FakePc(busy=True)
    assert pc.sink.open(64, 36, 30)
    assert "Stop Virtual Camera" in (pc.sink.problem or "")
    pc.busy = False
    assert pc.send(after=RETRY_S) and pc.sink.problem is None


def test_waiting_does_not_hammer_the_camera() -> None:
    pc = FakePc(busy=True)
    pc.sink.open(64, 36, 30)
    for _ in range(90):  # three seconds of video
        pc.send(after=RETRY_S / 100)
    assert pc.tries == 1


def test_lost_camera_is_found_again() -> None:
    pc = FakePc()
    pc.sink.open(64, 36, 30)
    assert pc.send()
    pc.unplugged = True
    assert not pc.send()
    pc.unplugged = False
    assert pc.send(after=RETRY_S)


def test_closed_output_stays_closed() -> None:
    pc = FakePc(busy=True)
    pc.sink.open(64, 36, 30)
    pc.sink.close()
    pc.busy = False
    assert not pc.send(after=RETRY_S)
    assert not pc.sink.stats().is_open and pc.sink.problem is None


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_auto_keeps_the_real_camera_even_when_it_is_not_ready(monkeypatch, platform: str) -> None:
    monkeypatch.setattr(virtualcam, "sys", SimpleNamespace(platform=platform))
    assert isinstance(virtualcam.create_virtual_cam_sink("auto"), AutoVirtualCamSink)


def test_auto_elsewhere_stays_in_memory(monkeypatch) -> None:
    monkeypatch.setattr(virtualcam, "sys", SimpleNamespace(platform="linux"))
    assert isinstance(virtualcam.create_virtual_cam_sink("auto"), LoopbackVirtualCamSink)


def test_app_runs_and_reports_the_problem_while_obs_has_the_camera() -> None:
    pc = FakePc(busy=True)
    runtime = DustoutRuntime(source="synthetic", sink=pc.sink, width=64, height=36)
    try:
        runtime.ensure_started()
        assert runtime.is_running
        assert "busy" in runtime.state()["virtualcam"]["problem"]
        pc.busy, pc.now = False, RETRY_S
        deadline = time.monotonic() + 10
        while not pc.shown and time.monotonic() < deadline:
            time.sleep(0.02)
        assert pc.shown and runtime.state()["virtualcam"]["problem"] is None
    finally:
        runtime.stop()


