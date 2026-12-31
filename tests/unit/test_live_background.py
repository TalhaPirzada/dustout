"""Live-room background (no capture) and custom background image."""

from __future__ import annotations

import itertools
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from dustout.core.types import Frame
from dustout.pipeline import CleanPlateManager
from dustout.pipeline.live_background import (
    LiveBackgroundModel,
    LiveBackgroundWorker,
    TapFrameSource,
    decode_image_bytes,
    fit_image_to_frame,
)
from tests.e2e.fixtures.video_gen import generate_person_sequence


class _TruthSegmenter:
    """Returns the synthetic video's exact person mask for the current frame."""

    def __init__(self, masks: list[np.ndarray]) -> None:
        self.masks = masks
        self.index = 0

    def segment(self, frame: np.ndarray, clean: object, quality: object) -> SimpleNamespace:
        mask = self.masks[self.index].astype(np.float32)
        h, w = frame.shape[:2]
        return SimpleNamespace(soft_mask=cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR))


class _BoxSegmenter:
    """Treats a central box as the person (enough to drive app-level flows)."""

    backend_name = "box"

    def is_available(self) -> bool:
        return True

    def segment(self, frame: np.ndarray, clean: object, quality: object) -> SimpleNamespace:
        h, w = frame.shape[:2]
        m = np.zeros((h, w), np.float32)
        m[h // 4 : h, w // 3 : 2 * w // 3] = 1.0
        return SimpleNamespace(soft_mask=m)


@pytest.fixture(scope="module")
def sequence() -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    clean, frames, masks = generate_person_sequence(width=640, height=480, num_frames=40, motion_mode="sway")
    return clean, list(frames), [np.asarray(m) > 0 for m in masks]


def _play(model: LiveBackgroundModel, seg: _TruthSegmenter, frames, masks):
    seg.masks = masks
    for seg.index, frame in enumerate(frames):  # noqa: B020 - the segmenter follows the frame
        out = model.process(frame)
    return out


def _model(width: int = 640, height: int = 480) -> tuple[LiveBackgroundModel, _TruthSegmenter]:
    seg = _TruthSegmenter([])
    return LiveBackgroundModel(width, height, seg), seg


def _textured_room(seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    room = cv2.GaussianBlur(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8), (0, 0), 6)
    return cv2.normalize(room, None, 20, 235, cv2.NORM_MINMAX)


def _with_person(room: np.ndarray, x: int = 240) -> tuple[np.ndarray, np.ndarray]:
    mask = np.zeros(room.shape[:2], bool)
    mask[140:, x : x + 160] = True
    frame = room.copy()
    frame[mask] = (200, 60, 50)
    return frame, mask


EMPTY = np.zeros((480, 640), bool)


def test_person_removed_and_room_stays_live(sequence) -> None:
    clean, frames, masks = sequence
    model, seg = _model()
    _play(model, seg, [clean] * 15, [EMPTY] * 15)  # the room is seen empty first
    assert model.room_seen == 1.0
    room, coverage, person_soft = _play(model, seg, frames, masks)

    person = masks[-1]
    # Every person pixel is fully covered (replaced), nothing of the person is shown.
    assert coverage[person].min() >= 0.99
    # Away from the person the output is exactly the live frame.
    far = coverage < 0.01
    assert far.mean() > 0.3
    assert np.array_equal(room[far], frames[-1][far])
    # Where the person was, the real room is shown.
    assert np.abs(room.astype(int) - clean.astype(int)).mean(axis=2)[person].mean() < 6
    assert person_soft.shape == (480, 640)


def test_clothes_that_detection_misses_are_never_learned_as_room() -> None:
    room = _textured_room()
    frame, mask = _with_person(room)
    patchy = mask.copy()
    patchy[380:] = False  # the lower shirt is often missed...
    holed = mask.copy()
    holed[200:300, 290:340] = False  # ...and sometimes a hole opens up
    masks = [(patchy, mask, holed, patchy)[i % 4] for i in range(80)]
    model, seg = _model()
    out, coverage, _ = _play(model, seg, [frame] * 80, masks)
    assert coverage[mask].min() >= 0.99
    shirt = np.abs(out.astype(int) - (200, 60, 50)).mean(axis=2)[mask]
    assert (shirt < 25).mean() < 0.02, "the person's clothes show through"


def test_unseen_room_is_soft_and_turns_sharp_once_seen() -> None:
    def sharpness(image: np.ndarray) -> float:
        return float(np.abs(cv2.Laplacian(image[:, 500:].astype(np.float32), cv2.CV_32F)).mean())

    room = _textured_room()
    frame, mask = _with_person(room)
    model, seg = _model()
    out, _, _ = _play(model, seg, [frame] * 30, [mask] * 30)
    assert 0.3 < model.room_seen < 0.9
    assert sharpness(out) < 0.4 * sharpness(room)  # the whole picture is defocused, not just the gap
    # No hard edges anywhere, so nothing outlines where the person sits.
    assert np.abs(np.diff(out.astype(int), axis=1)).max() < 25

    _play(model, seg, [room] * 60, [EMPTY] * 60)
    out, coverage, _ = _play(model, seg, [frame] * 40, [mask] * 40)
    assert model.room_seen == 1.0
    assert np.array_equal(out[coverage < 0.01], frame[coverage < 0.01])
    assert np.abs(out.astype(int) - room.astype(int)).mean() < 3


def test_hidden_room_follows_the_light() -> None:
    room = _textured_room()
    model, seg = _model()
    _play(model, seg, [room] * 15, [EMPTY] * 15)
    dimmed = [np.clip(room * g, 0, 255).astype(np.uint8) for g in np.linspace(1.0, 0.6, 40)]
    pairs = [_with_person(r) for r in dimmed + [dimmed[-1]] * 30]
    out, _, _ = _play(model, seg, [f for f, _ in pairs], [m for _, m in pairs])
    mask = pairs[-1][1]
    assert np.abs(out.astype(int) - dimmed[-1].astype(int)).mean(axis=2)[mask].mean() < 8
    assert np.abs(room.astype(int) - dimmed[-1].astype(int)).mean(axis=2)[mask].mean() > 30


def test_room_is_relearned_when_the_camera_moves_but_not_when_someone_walks_past() -> None:
    room = _textured_room()
    frame, mask = _with_person(room)

    model, seg = _model()
    _play(model, seg, [room] * 15, [EMPTY] * 15)
    walk = []
    for i in range(30):
        f = frame.copy()
        f[60:, i * 20 : i * 20 + 90] = (60, 90, 60)
        f[mask] = frame[mask]
        walk.append(f)
    _play(model, seg, walk, [mask] * 30)
    assert model.room_seen == 1.0

    moved, _ = _with_person(np.roll(room, 30, axis=1))
    _play(model, seg, [moved] * 6, [mask] * 6)
    assert model.room_seen < 0.9


def test_something_large_that_keeps_moving_does_not_wipe_the_room() -> None:
    # A plain room with a few edges, and a striped shape swaying in it that is not detected.
    wall = np.full((480, 640, 3), 190, np.uint8)
    cv2.rectangle(wall, (30, 60), (150, 200), (60, 90, 120), -1)
    cv2.rectangle(wall, (500, 50), (610, 300), (90, 60, 45), -1)
    cv2.rectangle(wall, (0, 400), (640, 480), (120, 80, 60), -1)
    frames = []
    for i in range(80):
        frame, x = wall.copy(), int(230 + 25 * np.sin(i / 6))
        for y in range(150, 480, 24):
            cv2.rectangle(frame, (x, y), (x + 180, y + 11), (230, 80, 60), -1)
        frames.append(frame)
    model, seg = _model()
    for i in range(0, 80, 20):
        _play(model, seg, frames[i : i + 20], [EMPTY] * 20)
        assert model.room_seen == 1.0


def test_learned_room_is_remembered_for_the_same_view_only(tmp_path) -> None:
    room = _textured_room()
    frame, mask = _with_person(room)
    path = tmp_path / "ghost" / "room.png"
    model, seg = _model()
    _play(model, seg, [room] * 15, [EMPTY] * 15)
    model.save_room(path)
    assert path.stat().st_mode & 0o077 == 0 or sys.platform == "win32"  # only for this user

    # Next start, in dimmer light, with the person in front from the first frame.
    dim = (frame * 0.7).astype(np.uint8)
    model, seg = _model()
    assert model.load_room(path)
    out, _, _ = _play(model, seg, [dim] * 60, [mask] * 60)
    assert model.room_seen == 1.0
    assert np.abs(out.astype(int) - (room * 0.7).astype(int)).mean(axis=2)[mask].mean() < 8

    # Another room, a camera that has moved, or a bare wall: the old room must not appear.
    wall = np.full_like(room, 180)
    for other in (_textured_room(seed=9), np.roll(room, 30, axis=1), wall):
        other_frame, _ = _with_person(other)
        model, seg = _model()
        assert model.load_room(path)
        _play(model, seg, [other_frame] * 20, [mask] * 20)
        assert model.room_seen < 0.9

    # A damaged file, or one of another size, is ignored.
    assert not LiveBackgroundModel(320, 240, seg).load_room(path)
    path.write_bytes(b"not a picture")
    assert not model.load_room(path)
    assert not model.load_room(tmp_path / "missing.png")


def test_worker_saves_the_room_and_keeps_it_when_restarted(tmp_path) -> None:
    room = _textured_room()
    path = tmp_path / "room.png"
    model, seg = _model()
    seg.masks = [EMPTY]
    count = itertools.count()
    camera = SimpleNamespace(latest=lambda: Frame(room, timestamp_ns=1, seq=next(count)))
    worker = LiveBackgroundWorker(camera, CleanPlateManager(), model, room_path=path)
    worker.start()
    assert _wait(lambda: model.room_seen == 1.0)
    worker.stop()
    assert path.is_file()
    worker.start()
    worker.stop()
    assert model.room_seen == 1.0


def test_room_learned_while_person_steps_aside_is_shown_when_they_return() -> None:
    rng = np.random.default_rng(3)
    room = cv2.GaussianBlur(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8), (0, 0), 3)
    xs = [120 + 15 * i for i in range(20)] + [405 - 15 * i for i in range(20)]  # step right, come back

    masks, frames = [], []
    for x in xs:
        m = np.zeros((480, 640), bool)
        m[120:480, x : x + 140] = True
        f = room.copy()
        f[m] = (200, 60, 50)  # the "person"
        masks.append(m)
        frames.append(f)

    seg = _TruthSegmenter(masks)
    model = LiveBackgroundModel(640, 480, seg)
    for i, frame in enumerate(frames):
        seg.index = i
        out, coverage, _ = model.process(frame)

    person = masks[-1]
    err = np.abs(out.astype(int) - room.astype(int)).mean(axis=2)[person].mean()
    assert err < 12, f"room behind the returned person should be the learned room, MAE {err:.1f}"


def test_worker_publishes_live_room_as_clean_plate(sequence) -> None:
    clean, frames, masks = sequence
    seg = _TruthSegmenter(masks)
    plate = CleanPlateManager()
    model = LiveBackgroundModel(640, 480, seg)
    tap = TapFrameSource.__new__(TapFrameSource)  # no inner source needed for process_frame
    worker = LiveBackgroundWorker(tap, plate, model)
    assert not plate.has_clean_plate
    worker.process_frame(Frame(data=frames[0], timestamp_ns=1, seq=1))
    assert plate.has_clean_plate
    soft, edge = worker.latest_mask()
    assert soft.shape == edge.shape == (480, 640)
    assert soft[masks[0]].min() >= 0.99  # the dust effect erodes all of the person

    worker.set_publish_plate(False)
    before = plate.get_clean_plate()
    seg.index = 5
    worker.process_frame(Frame(data=frames[5], timestamp_ns=2, seq=2))
    assert np.array_equal(plate.get_clean_plate(), before)


def test_fit_image_covers_frame_and_decode_errors() -> None:
    tall = np.zeros((1000, 300, 3), np.uint8)
    tall[:, :, 0] = 200
    fitted = fit_image_to_frame(tall, 640, 480)
    assert fitted.shape == (480, 640, 3) and fitted[..., 0].min() == 200
    ok, png = cv2.imencode(".png", np.full((10, 20, 3), 7, np.uint8))
    assert decode_image_bytes(png.tobytes()).shape == (10, 20, 3)
    with pytest.raises(ValueError):
        decode_image_bytes(b"not an image")
    with pytest.raises(ValueError):
        decode_image_bytes(b"")


def _wait(pred, timeout: float = 4.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.05)
    return False


def test_app_live_mode_needs_no_capture_and_completes() -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from dustout.app import create_app

    app = create_app(background="live", person_segmenter=_BoxSegmenter())
    rt = app.state.runtime
    client = TestClient(app)
    try:
        st = client.get("/api/state").json()
        assert st["background"]["mode"] == "live"
        assert client.post("/api/config", json={"effect_duration": 0.6, "fade_duration": 0.4}).status_code == 200
        rt.ensure_started()
        assert _wait(lambda: client.get("/api/state").json()["has_clean_plate"])  # no capture call
        assert client.post("/api/trigger").json()["mode"] == "disintegrating"
        assert _wait(lambda: client.get("/api/state").json()["mode"] == "disintegrated")
        # Invisible shows the live room (person box replaced), not a frozen photo.
        assert client.post("/api/override", json={"mode": "invisible"}).status_code == 200
        assert client.get("/api/state").json()["mode"] == "invisible"
    finally:
        rt.stop()


def test_app_custom_image_upload_and_mode_switching() -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from dustout.app import create_app

    app = create_app(person_segmenter=_BoxSegmenter())
    rt = app.state.runtime
    client = TestClient(app)
    try:
        # Image mode needs an image first.
        assert client.post("/api/background", json={"mode": "image"}).status_code == 409
        assert client.post("/api/background", json={"mode": "nope"}).status_code == 422
        assert client.post("/api/background/image", content=b"garbage").status_code == 422

        img = np.zeros((300, 400, 3), np.uint8)
        img[:, :, 2] = 230  # blue-ish picture
        ok, png = cv2.imencode(".png", img)
        r = client.post("/api/background/image", content=png.tobytes(), headers={"Content-Type": "image/png"})
        assert r.status_code == 200, r.text
        assert r.json()["background"]["mode"] == "image"
        assert r.json()["background"]["has_custom_image"] is True
        plate = rt.clean_plate.get_clean_plate()
        assert plate.shape == (480, 640, 3) and int(plate[..., 0].max()) > 200  # BGR->RGB handled

        assert client.post("/api/override", json={"mode": "invisible"}).status_code == 200
        assert _wait(lambda: rt._last_output is not None and int(rt._last_output[..., 0].mean()) > 200)

        assert client.post("/api/background", json={"mode": "capture"}).status_code == 200
        assert client.get("/api/state").json()["has_clean_plate"] is False
        assert client.post("/api/background", json={"mode": "live"}).status_code == 200
    finally:
        rt.stop()


def test_live_mode_unavailable_without_person_model() -> None:
    from dustout.app.runtime import BackgroundUnavailableError, DustoutRuntime

    rt = DustoutRuntime()
    rt._person_segmenter, rt._person_segmenter_desc = None, "no model (test)"
    with pytest.raises(BackgroundUnavailableError):
        rt.set_background_mode("live")
    assert rt.background_availability()["live"] is False
