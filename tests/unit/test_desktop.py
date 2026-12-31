"""The packaged desktop app: finding its files, sharing ports, and its self-test."""

from __future__ import annotations

import json
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dustout.core.paths import bundle_dir, bundled_library
from dustout.core.types import QualityTier


@pytest.fixture
def packaged(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    return tmp_path


def test_source_tree_has_no_bundle() -> None:
    assert bundle_dir() is None
    assert bundled_library("libgf_engine.dylib") == []


def test_packaged_app_uses_its_own_libraries_and_model(packaged: Path, monkeypatch) -> None:
    from dustout.core.native_bridge import _platform_library_name, find_native_library
    from dustout.segmentation.onnx_segmenter import find_person_model

    monkeypatch.delenv("DUSTOUT_ENGINE_LIB", raising=False)
    monkeypatch.delenv("DUSTOUT_PERSON_MODEL", raising=False)
    assert find_person_model() is None
    for name in (f"native/{_platform_library_name()}", "models/person.onnx"):
        (packaged / name).parent.mkdir()
        (packaged / name).touch()
    assert find_native_library() == (packaged / "native" / _platform_library_name()).resolve()
    assert find_person_model() == packaged / "models" / "person.onnx"


def test_windows_person_model_drives_the_live_room(monkeypatch, tmp_path: Path) -> None:
    """The model's contract: 256x256 RGB in 0..1, planes first; one matte back."""
    from dustout.pipeline.live_background import default_person_segmenter
    from dustout.segmentation import mac_vision

    model = tmp_path / "person.onnx"
    model.touch()
    fed: list[np.ndarray] = []

    class Session:
        def __init__(self, path: str, providers: list[str]) -> None:
            assert path == str(model)

        def get_inputs(self):
            return [SimpleNamespace(name="pixel_values", shape=["batch", 3, "height", "width"])]

        def run(self, _outputs, feed):
            fed.append(feed["pixel_values"])
            matte = np.zeros((1, 1, 256, 256), np.float32)
            matte[..., 128:] = 1.0
            return [matte]

    runtime = SimpleNamespace(InferenceSession=Session, get_available_providers=lambda: ["CPUExecutionProvider"])
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    monkeypatch.setenv("DUSTOUT_PERSON_MODEL", str(model))
    monkeypatch.setattr(mac_vision.MacVisionSegmenter, "is_available", lambda self: False)

    segmenter, description = default_person_segmenter()
    assert "ONNX" in description
    mask = segmenter.segment(np.full((360, 640, 3), 255, np.uint8), None, QualityTier.MEDIUM).soft_mask
    assert fed[0].shape == (1, 3, 256, 256) and fed[0].max() == 1.0
    assert mask.shape == (360, 640) and mask[:, 340:].min() > 0.9 and mask[:, :300].max() < 0.1


def test_busy_port_of_another_program_is_not_mistaken_for_dustout() -> None:
    from dustout.app.desktop import _any_free_port, _dustout_running_at, _port_is_free

    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        port = other.getsockname()[1]
        assert not _port_is_free("127.0.0.1", port)
        assert not _dustout_running_at(f"http://127.0.0.1:{port}/")
        assert _any_free_port("127.0.0.1") != port


def test_self_test_reports_a_working_app(tmp_path: Path) -> None:
    from dustout.app.desktop import main

    report = tmp_path / "report.json"
    code = main(["--self-test", str(report), "--width", "640", "--height", "480"])
    result = json.loads(report.read_text("utf-8"))
    checks = result["checks"]
    assert checks["panel"] and checks["video_running"]
    assert code == (0 if all(checks.values()) else 1)
