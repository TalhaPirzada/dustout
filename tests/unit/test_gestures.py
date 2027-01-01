"""Hand gestures: open palm to disappear, "call me" to come back."""

from __future__ import annotations

import sys
import time
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dustout.core.config import EffectConfig
from dustout.core.types import Frame, PipelineMode, TriggerSource
from dustout.gestures import (
    HOLD_SECONDS,
    Gesture,
    GestureRecognizer,
    GestureWorker,
    HandPoseError,
    MacHandPoseDetector,
    OnnxHandPoseDetector,
    classify_hand,
)
from dustout.gestures.hand_onnx import _distinct, find_hand_models
from dustout.pipeline.live_background import TapFrameSource

W, H = 640, 480
PALM, CALL = Gesture.OPEN_PALM, Gesture.CALL_ME


def make_hand(
    fingers: str = "1111",
    thumb: bool = True,
    *,
    at: tuple[float, float] = (320.0, 300.0),
    palm: float = 90.0,
    tilt: float = 0.0,
    confidence: float = 0.9,
) -> np.ndarray:
    """A schematic hand. ``fingers`` is index..little, 1 = straight; ``at`` is the wrist in px."""
    pts = np.zeros((21, 2))
    pts[1], pts[2] = (-0.35, -0.25), (-0.55, -0.5)
    pts[3], pts[4] = ((-0.75, -0.7), (-0.95, -0.9)) if thumb else ((-0.4, -0.7), (-0.1, -0.7))
    for i, (x, straight) in enumerate(zip((-0.35, 0.0, 0.25, 0.5), fingers, strict=True)):
        base = 5 + 4 * i
        ys = (-1.0, -1.45, -1.75, -2.0) if straight == "1" else (-1.0, -1.35, -1.05, -0.8)
        for j, y in enumerate(ys):
            pts[base + j] = (x, y)
    c, s = np.cos(np.radians(tilt)), np.sin(np.radians(tilt))
    px = pts @ np.array([[c, s], [-s, c]]) * palm + at
    return np.column_stack([px / (W, H), np.full(21, confidence)]).astype(np.float32)


OPEN = make_hand()
CALL_ME = make_hand("0001")


# ------------------------------------------------------------------ single hands
@pytest.mark.parametrize(
    ("hand", "expected"),
    [
        (OPEN, PALM),
        (make_hand(tilt=25), PALM),
        (make_hand(tilt=-25), PALM),
        (CALL_ME, CALL),
        (make_hand("0001", tilt=60), CALL),
        (make_hand("0000", thumb=False), None),  # fist
        (make_hand("0000"), None),  # thumbs up
        (make_hand("1000"), None),  # pointing
        (make_hand("1100"), None),  # victory
        (make_hand("1001"), None),  # horns
        (make_hand("1111", thumb=False), None),  # four fingers
        (make_hand("0001", thumb=False), None),  # little finger only
        (make_hand(tilt=90), None),  # palm lying sideways
        (make_hand(tilt=180), None),  # fingers down
        (make_hand(palm=15), None),  # far away
        (make_hand(confidence=0.05), None),  # detector is guessing
    ],
)
def test_classify_hand(hand: np.ndarray, expected: Gesture | None) -> None:
    assert classify_hand(hand, W, H) is expected
    mirrored = hand.copy()
    mirrored[:, 0] = 1.0 - mirrored[:, 0]
    assert classify_hand(mirrored, W, H) is expected  # other hand / mirrored camera


def test_call_me_survives_a_misplaced_little_finger_joint() -> None:
    hand = CALL_ME.copy()
    wrist, tip = hand[0, :2] * (W, H), hand[20, :2] * (W, H)
    hand[18, :2] = (wrist + (tip - wrist) * 0.95) / (W, H)  # as Vision really reports it
    assert classify_hand(hand, W, H) is CALL


# ------------------------------------------------------------------ Windows detector
class FakeModel:
    """Stands in for an ONNX session: ``answer`` turns the picture it is shown into outputs."""

    def __init__(self, answer) -> None:
        self.answer, self.seen = answer, []

    def get_inputs(self):
        return [SimpleNamespace(name="input")]

    def run(self, _outputs, inputs):
        picture = inputs["input"][0]
        self.seen.append(picture)
        return self.answer(picture)


def _palm_answer(wrist, middle_base, side: float):
    """Palm model output for one palm, given in pixels of the model's 192x192 picture."""
    points, scores = np.zeros((1, 2016, 18), np.float32), np.full((1, 2016, 1), -20, np.float32)
    anchor = np.array([0.5, 0.5]) / 24 * 192  # the first one
    centre = (np.add(wrist, middle_base)) / 2
    points[0, 0, :4] = *(centre - anchor), side, side
    points[0, 0, 4:] = np.tile(centre - anchor, 7)
    points[0, 0, 4:6], points[0, 0, 8:10] = wrist - anchor, middle_base - anchor
    scores[0, 0] = 5
    return [points, scores]


def _detector(tmp_path: Path, palm, joints) -> OnnxHandPoseDetector:
    for name in ("palm.onnx", "hand.onnx"):
        (tmp_path / name).write_bytes(b"")
    models = {"palm.onnx": FakeModel(palm), "hand.onnx": FakeModel(joints)}
    detector = OnnxHandPoseDetector(tmp_path, session_factory=lambda path: models[Path(path).name])
    detector.models = models  # type: ignore[attr-defined]
    return detector


def _joints_answer(points, score: float = 0.9):
    joints = np.zeros((1, 63), np.float32)
    joints.reshape(21, 3)[:, :2] = points
    return [joints, np.array([[score]]), np.array([[1.0]]), np.zeros((1, 63))]


NO_PALM = [np.zeros((1, 2016, 18), np.float32), np.full((1, 2016, 1), -20, np.float32)]


@pytest.mark.parametrize("tilt", [0.0, 35.0, -120.0])
def test_joints_land_where_the_hand_is(tmp_path: Path, tilt: float) -> None:
    # A 384x384 picture is exactly twice the palm model's, so its pixels are easy to follow.
    up = np.array([np.sin(np.radians(tilt)), -np.cos(np.radians(tilt))])
    wrist, base = np.array([96.0, 96.0]) - 10 * up, np.array([96.0, 96.0]) + 10 * up
    centre_and_above = np.full((21, 2), 112.0) + np.outer(np.arange(21) == 12, [0, -56])
    detector = _detector(
        tmp_path, lambda _p: _palm_answer(wrist, base, 30.0), lambda _p: _joints_answer(centre_and_above)
    )
    (hand,) = detector.detect(np.zeros((384, 384, 3), np.uint8))
    side = 2 * 30 * 2.6  # of the square cut-out, in picture pixels
    middle = np.array([192.0, 192.0]) + up * 0.5 * 2 * 30
    assert hand[0, :2] * 384 == pytest.approx(middle, abs=0.5)
    assert hand[12, :2] * 384 == pytest.approx(middle + up * side / 4, abs=0.5)
    assert hand[:, 2] == pytest.approx(0.9)


def test_small_hands_are_looked_for_in_each_half(tmp_path: Path) -> None:
    frame = np.zeros((180, 320, 3), np.uint8)
    frame[:, 200:] = 255  # only the right square is mostly white

    def palm(picture):
        found = picture.mean() > 0.6
        return _palm_answer(np.array([96.0, 110.0]), np.array([96.0, 90.0]), 30.0) if found else NO_PALM

    detector = _detector(tmp_path, palm, lambda _p: _joints_answer(np.full((21, 2), 112.0)))
    counts = [len(detector.detect(frame)) for _ in range(5)]
    assert counts == [0, 0, 1, 1, 1]  # whole picture, left, right; then it stays there
    x = detector.detect(frame)[0][0, 0] * 320
    assert x == pytest.approx(140 + 90, abs=1)  # the right square starts at column 140


def test_something_that_is_not_a_hand_is_dropped(tmp_path: Path) -> None:
    palm = _palm_answer(np.array([96.0, 110.0]), np.array([96.0, 90.0]), 30.0)
    detector = _detector(tmp_path, lambda _p: palm, lambda _p: _joints_answer(np.zeros((21, 2)), 0.2))
    assert detector.detect(np.zeros((200, 200, 3), np.uint8)).shape == (0, 21, 3)


def test_the_same_hand_is_reported_once() -> None:
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [30, 0, 40, 10], [60, 0, 70, 10]], float)
    assert _distinct(boxes, np.array([1.0, 3.0, 2.0, 0.5]), 2) == [1, 2]


def test_missing_models_are_explained(tmp_path: Path) -> None:
    detector = OnnxHandPoseDetector(tmp_path)
    assert not detector.is_available()
    assert "get_models.py" in (detector.last_error or "")
    with pytest.raises(HandPoseError):
        detector.detect(np.zeros((10, 10, 3), np.uint8))


@pytest.mark.skipif(
    find_hand_models() is None or find_spec("onnxruntime") is None, reason="hand models not installed"
)
def test_real_models_load_and_see_no_hand_in_an_empty_picture() -> None:
    assert len(OnnxHandPoseDetector().detect(np.full((360, 640, 3), 90, np.uint8))) == 0


# ------------------------------------------------------------------ holding
def run(rec: GestureRecognizer, script, start: float = 0.0, step: float = 0.1):
    """Feed ``script`` (a list of hand lists) at 10 Hz; return the gestures fired and times."""
    fired = []
    for i, hands in enumerate(script):
        t = start + i * step
        update = rec.update(hands, W, H, t)
        if update.fired is not None:
            fired.append((update.fired, round(t, 3)))
    return fired


@pytest.mark.parametrize(("hand", "gesture"), [(OPEN, PALM), (CALL_ME, CALL)])
def test_fires_once_after_the_hold_and_not_while_still_held(hand, gesture) -> None:
    fired = run(GestureRecognizer(), [[hand]] * 60)
    assert [g for g, _ in fired] == [gesture]
    assert HOLD_SECONDS[gesture] <= fired[0][1] <= HOLD_SECONDS[gesture] + 0.11


def test_short_showing_does_nothing() -> None:
    assert run(GestureRecognizer(), [[OPEN]] * 6 + [[]] * 10) == []


def test_brief_detection_dropout_is_bridged_but_a_long_one_restarts() -> None:
    assert run(GestureRecognizer(), [[OPEN]] * 5 + [[]] * 2 + [[OPEN]] * 3)
    assert run(GestureRecognizer(), [[OPEN]] * 5 + [[]] * 5 + [[OPEN]] * 5) == []


def test_hold_completes_when_detection_flickers() -> None:
    script = ([[CALL_ME]] * 3 + [[]] * 3) * 4
    assert [g for g, _ in run(GestureRecognizer(), script)] == [CALL]


def test_a_few_stray_glimpses_do_not_fire() -> None:
    assert run(GestureRecognizer(), ([[OPEN]] + [[]] * 3) * 3 + [[]] * 10) == []


@pytest.mark.parametrize("wave_hz", [0.7, 1.5, 2.5])
def test_waving_hello_does_nothing(wave_hz: float) -> None:
    script = [
        [make_hand(tilt=25 * np.sin(2 * np.pi * wave_hz * i * 0.1))] for i in range(60)
    ]
    assert run(GestureRecognizer(), script) == []


def test_small_hand_tremor_still_counts_as_still() -> None:
    rng = np.random.default_rng(1)
    script = [[make_hand(at=tuple((320, 300) + rng.normal(0, 4, 2)))] for _ in range(12)]
    assert [g for g, _ in run(GestureRecognizer(), script)] == [PALM]


def test_hand_must_be_released_before_the_next_gesture() -> None:
    rec = GestureRecognizer()
    assert len(run(rec, [[OPEN]] * 12)) == 1
    # Going straight from one gesture into the other is ignored...
    assert run(rec, [[CALL_ME]] * 20, start=1.2) == []
    # ...but works after dropping the hand.
    fired = run(rec, [[]] * 8 + [[CALL_ME]] * 12, start=3.2)
    assert [g for g, _ in fired] == [CALL]


def test_two_raised_palms_fire_even_if_their_order_flips() -> None:
    left, right = make_hand(at=(160.0, 300.0)), make_hand(at=(480.0, 300.0), palm=91.0)
    script = [[left, right] if i % 2 else [right, left] for i in range(12)]
    assert [g for g, _ in run(GestureRecognizer(), script)] == [PALM]


def test_disappearing_wins_when_hands_disagree() -> None:
    assert [g for g, _ in run(GestureRecognizer(), [[CALL_ME, OPEN]] * 12)] == [PALM]


# ------------------------------------------------------------------ settings
def test_gesture_enabled_setting_round_trips() -> None:
    assert EffectConfig().gesture_enabled is True
    cfg = EffectConfig().with_updates(gesture_enabled=False)
    assert EffectConfig.from_dict(cfg.to_dict()).gesture_enabled is False
    assert cfg.reset_style_overrides().gesture_enabled is False
    with pytest.raises(TypeError, match="gesture_enabled"):
        cfg.gesture_enabled = 1  # type: ignore[assignment]


# ------------------------------------------------------------------ worker
class FakeHands:
    """Stands in for the camera model: returns whatever hands the test holds up."""

    last_error = None

    def __init__(self) -> None:
        self.hands: list[np.ndarray] = []
        self.fail = False

    def is_available(self) -> bool:
        return True

    def detect(self, frame_rgb: np.ndarray) -> list[np.ndarray]:
        if self.fail:
            raise RuntimeError("camera model crashed")
        return self.hands


def _wait(pred, timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_worker_scales_frames_down_and_reports_the_gesture() -> None:
    seen: list[tuple[int, ...]] = []

    class Detector(FakeHands):
        def detect(self, frame_rgb: np.ndarray) -> list[np.ndarray]:
            seen.append(frame_rgb.shape)
            return [OPEN]

    fired: list[Gesture] = []
    worker = GestureWorker(TapFrameSource.__new__(TapFrameSource), Detector(), fired.append)
    frame = np.zeros((720, 1280, 3), np.uint8)
    for i in range(12):
        worker.process_frame(Frame(data=frame, timestamp_ns=i * 100_000_000, seq=i))
    assert fired == [PALM]
    assert set(seen) == {(360, 640, 3)}


# ------------------------------------------------------------------ whole app
class _BoxSegmenter:
    backend_name = "box"

    def is_available(self) -> bool:
        return True

    def segment(self, frame, clean, quality):
        from types import SimpleNamespace

        h, w = frame.shape[:2]
        m = np.zeros((h, w), np.float32)
        m[h // 4 :, w // 3 : 2 * w // 3] = 1.0
        return SimpleNamespace(soft_mask=m)


@pytest.fixture
def app_with_hands():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from dustout.app import create_app

    hands = FakeHands()
    app = create_app(
        background="live", person_segmenter=_BoxSegmenter(), enable_gestures=True, hand_detector=hands
    )
    rt = app.state.runtime
    rt.update_config({"effect_duration": 0.5, "fade_duration": 0.3})
    rt.ensure_started()
    assert _wait(lambda: rt.clean_plate.has_clean_plate)
    try:
        yield hands, rt, TestClient(app)
    finally:
        rt.stop()


def _mode(rt) -> PipelineMode:
    return rt.state_machine.mode


def test_app_palm_disappears_and_call_me_comes_back(app_with_hands) -> None:
    hands, rt, client = app_with_hands
    state = client.get("/api/state").json()["triggers"]["gestures"]
    assert state["listening"] is True and state["expected"] == "open_palm"

    hands.hands = [CALL_ME]  # nothing to come back from
    time.sleep(1.4)
    assert _mode(rt) == PipelineMode.LIVE
    hands.hands = []
    time.sleep(1.0)

    hands.hands = [OPEN]
    assert _wait(lambda: rt.gesture_state()["holding"])
    assert _wait(lambda: _mode(rt) == PipelineMode.DISINTEGRATED)
    assert rt.bus.last_event.source is TriggerSource.GESTURE
    assert rt.gesture_state()["expected"] == "call_me"
    time.sleep(1.2)  # the palm is still up: must not toggle back or re-fire
    assert _mode(rt) == PipelineMode.DISINTEGRATED

    hands.hands = []
    time.sleep(1.0)
    hands.hands = [CALL_ME]
    assert _wait(lambda: _mode(rt) == PipelineMode.LIVE)
    assert rt.bus.last_event.source is TriggerSource.GESTURE


def test_app_gesture_never_lifts_a_shutter_you_chose(app_with_hands) -> None:
    hands, rt, _ = app_with_hands
    rt.override("privacy_shutter")
    assert rt.gesture_state()["expected"] is None
    hands.hands = [CALL_ME]
    time.sleep(1.5)
    assert _mode(rt) == PipelineMode.PRIVACY_SHUTTER

    # But the automatic shutter (no background ready) can be lifted by hand.
    hands.hands = []
    rt.restore()
    rt.set_background_mode("capture")
    rt.trigger()
    assert _mode(rt) == PipelineMode.PRIVACY_SHUTTER
    time.sleep(1.0)
    hands.hands = [CALL_ME]
    assert _wait(lambda: _mode(rt) == PipelineMode.LIVE)


def test_app_gestures_can_be_switched_off_and_survive_errors(app_with_hands) -> None:
    hands, rt, client = app_with_hands
    assert client.post("/api/config", json={"gesture_enabled": False}).status_code == 200
    hands.hands = [OPEN]
    time.sleep(1.3)
    assert _mode(rt) == PipelineMode.LIVE
    assert rt.gesture_state()["listening"] is False

    hands.fail = True
    assert client.post("/api/config", json={"gesture_enabled": True}).status_code == 200
    assert _wait(lambda: "crashed" in (rt.gesture_state()["error"] or ""))
    hands.fail = False
    assert _wait(lambda: _mode(rt) != PipelineMode.LIVE)
    assert rt.gesture_state()["error"] is None


def test_app_without_a_hand_model_says_why() -> None:
    from dustout.app.runtime import DustoutRuntime

    class Missing(FakeHands):
        last_error = "no hand model (test)"

        def is_available(self) -> bool:
            return False

    rt = DustoutRuntime(enable_gestures=True, hand_detector=Missing())
    assert rt.gesture_state()["listening"] is False
    assert rt.gesture_state()["error"] == "no hand model (test)"
    assert DustoutRuntime().gesture_state()["error"] is None  # not asked for


# ------------------------------------------------------------------ the real model
_EMOJI_FONT = Path("/System/Library/Fonts/Apple Color Emoji.ttc")


@pytest.mark.skipif(
    sys.platform != "darwin" or not MacHandPoseDetector().is_available() or not _EMOJI_FONT.exists(),
    reason="needs macOS with the native Vision library built",
)
@pytest.mark.parametrize(("emoji", "expected"), [("✋", PALM), ("🤙", CALL), ("👍", None), ("👊", None)])
def test_apple_vision_reads_drawn_hands(emoji: str, expected: Gesture | None) -> None:
    from PIL import Image, ImageDraw, ImageFont

    glyph = Image.new("RGBA", (220, 220))
    font = ImageFont.truetype(str(_EMOJI_FONT), 160)
    ImageDraw.Draw(glyph).text((20, 20), emoji, font=font, embedded_color=True)
    image = Image.new("RGB", (W, H), (120, 130, 135))
    glyph = glyph.resize((300, 300))
    image.paste(glyph, (170, 90), glyph)
    hands = MacHandPoseDetector().detect(np.asarray(image))
    assert len(hands) == 1
    assert classify_hand(hands[0], W, H) is expected
