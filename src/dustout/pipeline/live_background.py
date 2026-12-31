"""Live-room background: remove the person from the live camera with no empty-room capture.

Instead of a photo of the empty room, a person segmentation model (Apple Vision on macOS,
or an ONNX person model) finds you in every frame. A background model learns the room
from pixels that have stayed clear of you, and paints what it has learned where you are.
The result, live video of the room with you removed, is published as the clean plate, so:

* INVISIBLE shows the live room without you;
* the dust effect dissolves you into that live room;
* after the effect, everything except you keeps moving.

Three things keep the join invisible:

* Learned pixels follow the light around you, so a change in exposure or daylight leaves
  no edge.
* Parts of the room the camera has never seen are filled with a smooth blend of their
  surroundings, and the picture goes softly out of focus towards them. If a lot is unknown,
  the whole room goes out of focus, like a portrait shot.
* As you move and more of the room is seen, the focus comes back.
* The learned room is remembered (``~/.dustout/room.png``) and used again next time, once
  the live picture shows that the camera still looks at the same room.

Privacy trade-off: unlike a captured clean plate, this output is built from live camera
pixels. Anything the person model misses (for example a hand it fails to detect) can show.
The mask is dilated, feathered and held over several frames to make that unlikely, and if
segmentation fails the last good background is kept rather than passing raw video through.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from dustout.core.types import Frame, QualityTier
from dustout.pipeline.clean_plate import CleanPlateManager
from dustout.pipeline.frame_source import FrameSource, SourceCapabilities
from dustout.segmentation.conditioning import compute_edge_distance

log = logging.getLogger("dustout.live_background")

PERSON_THRESHOLD = 0.35
"""Soft-mask value above which a work-resolution pixel counts as the person."""
WORK_WIDTH = 640
"""Segmentation runs on a copy of the frame this wide (Vision MEDIUM: ~16 ms)."""
DILATE_FRACTION = 0.03
"""Safety margin grown around the person, as a fraction of the shorter frame side."""
MASK_HISTORY = 3
"""Covered area is the union of this many recent masks, to cover fast movement."""
LEARN_RATE = 0.12
"""How fast the room model follows changes in uncovered pixels (per processed frame)."""
CLEAR_FRAMES = 12
"""A pixel must stay clear of the person this many frames in a row before it counts as room.
Otherwise a bit of shirt that detection misses now and then is learned, and shown, as room."""
GUARD_FRACTION = 0.05
"""Extra distance from the person, on top of the display margin, before pixels are learned."""
SOFT_FOCUS_START, SOFT_FOCUS_FULL = 0.05, 0.15
"""Share of the frame that is hidden and never seen, where the whole room starts to go out of
focus, and where it is fully soft. Below that only the area around the gap is soft."""
SOFT_FOCUS_SIGMA, GAP_SIGMA = 0.014, 0.04
"""Blur of the soft room, and of the gap itself, as fractions of the frame width."""
SOFT_FOCUS_RATE = 0.12
"""How fast focus changes (per processed frame), so it eases in and out."""
MOVED_FRACTION = 0.0035
"""The camera has moved when the picture sits this far (share of the width) off the room..."""
MOVED_FRAMES = 3
"""...for this many frames in a row. The room is then learned afresh."""


SHIFT_PARTS = (4, 6)
"""Rows and columns the picture is split into to tell a moved camera from movement in the room."""
SAVED_ROOM_TRIES = 150
"""Give up on a remembered room when it has not matched the live picture in this many frames."""
SAVE_WHEN_SEEN = 0.6
"""Remember the room once at least this share of it has been seen."""
SAVE_EVERY_S = 10.0


def _fill_smoothly(image: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Fill where ``weight`` is 0 with a smooth blend of what surrounds it.

    ``image`` is float32 ``(H, W, C)``, ``weight`` float32 ``(H, W)`` in 0..1. Averages known
    pixels down a pyramid, then fills each level from the coarser one ("pull-push"). Unlike
    classic inpainting this never drags streaks across the hole.
    """
    levels = [(image * weight[..., None], weight)]
    while min(levels[-1][1].shape) > 2:
        color, w = levels[-1]
        levels.append((cv2.pyrDown(color), cv2.pyrDown(w)))
    color, w = levels[-1]
    out = color / np.maximum(w, 1e-4)[..., None]
    for color, w in reversed(levels[:-1]):
        up = cv2.resize(out, (w.shape[1], w.shape[0]), interpolation=cv2.INTER_LINEAR)
        # Trust a level fully once a quarter of its neighbourhood is known.
        trust = np.minimum(w * 4.0, 1.0)[..., None]
        out = up + (color / np.maximum(w, 1e-4)[..., None] - up) * trust
    return out


def _picture_shift(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> float | None:
    """Roughly how many pixels ``b`` is shifted against ``a``, looking only where ``valid``.

    At an edge, brightness changes by (steepness x shift), so each edge gives an estimate.
    When a camera moves, the picture shifts everywhere; when something in the room moves, much
    of it stays put. So each part of the picture is measured on its own, and the result is
    what at least 70% of the parts exceed. ``None`` if there are too few edges to tell.
    """
    grey_a, grey_b = a.mean(axis=2), b.mean(axis=2)
    gain = float(np.median((grey_b[valid] + 1.0) / (grey_a[valid] + 1.0)))
    down, across = np.gradient(grey_a)
    steepness = np.hypot(down, across)
    edges = valid & (steepness > 4.0)
    shift = np.abs(grey_b - grey_a * gain) / (np.maximum(steepness, 4.0) * gain)
    h, w = valid.shape
    parts = []
    for y in range(SHIFT_PARTS[0]):
        for x in range(SHIFT_PARTS[1]):
            part = np.s_[
                h * y // SHIFT_PARTS[0] : h * (y + 1) // SHIFT_PARTS[0],
                w * x // SHIFT_PARTS[1] : w * (x + 1) // SHIFT_PARTS[1],
            ]
            if np.count_nonzero(edges[part]) >= 0.02 * edges[part].size:
                parts.append(np.median(shift[part][edges[part]]))
    return float(np.quantile(parts, 0.3)) if len(parts) >= 3 else None


class TapFrameSource(FrameSource):
    """Wraps a FrameSource and remembers the newest frame it delivered.

    The pacer consumes frames from the ring buffer, so a second reader of that buffer
    would miss most of them. Tapping the source lets the live-background worker see every
    captured frame without touching the pacer.
    """

    def __init__(self, inner: FrameSource) -> None:
        self._inner = inner
        self._lock = threading.Lock()
        self._latest: Frame | None = None

    @property
    def inner(self) -> FrameSource:
        return self._inner

    def latest(self) -> Frame | None:
        with self._lock:
            return self._latest

    def forget_latest(self) -> None:
        """Drop the newest frame, for example because it came from another camera."""
        with self._lock:
            self._latest = None

    def open(self, width: int = 640, height: int = 480, fps: int = 30) -> bool:
        return bool(self._inner.open(width, height, fps))

    def read(self, timeout_ms: int = 100) -> Frame | None:
        frame = self._inner.read(timeout_ms=timeout_ms)
        if frame is not None:
            with self._lock:
                self._latest = frame
        return frame

    def close(self) -> None:
        self._inner.close()

    def capabilities(self) -> SourceCapabilities:
        return self._inner.capabilities()

    @property
    def is_open(self) -> bool:
        return bool(getattr(self._inner, "is_open", True))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def default_person_segmenter() -> tuple[Any | None, str]:
    """Return ``(segmenter, description)`` for the best reference-free person model here."""
    try:
        from dustout.segmentation.mac_vision import MacVisionSegmenter

        vision = MacVisionSegmenter()
        if vision.is_available():
            return vision, "Apple Vision person segmentation"
        reason = vision.last_error or "Apple Vision unavailable"
    except Exception as exc:  # noqa: BLE001 - optional backend
        reason = f"Apple Vision unavailable: {exc}"
    try:
        from dustout.segmentation.onnx_segmenter import MODEL_INPUT, OnnxPersonSegmenter, find_person_model

        onnx = OnnxPersonSegmenter(find_person_model(), input_size=MODEL_INPUT)
        if onnx.is_available():
            return onnx, "ONNX person segmentation"
    except Exception:  # noqa: BLE001 - optional backend
        pass
    return None, f"No person-detection model available ({reason})"


class LiveBackgroundModel:
    """Learns the room behind a person and removes the person from live frames."""

    def __init__(
        self,
        width: int,
        height: int,
        segmenter: Any,
        *,
        quality: QualityTier = QualityTier.MEDIUM,
        work_width: int = WORK_WIDTH,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self._segmenter = segmenter
        self._quality = quality
        ww = min(int(work_width), self.width)
        self._work_size = (ww, max(2, int(round(self.height * ww / self.width))))
        wsw, wsh = self._work_size
        # Light, gap filling and soft focus have no fine detail, so they run very small.
        self._tiny_size = (max(2, wsw // 4), max(2, wsh // 4))
        side = min(self._work_size)

        def kernel(shape: int, fraction: float) -> np.ndarray:
            k = max(3, int(round(side * fraction)) * 2 + 1)
            return cv2.getStructuringElement(shape, (k, k))

        self._dilate_kernel = kernel(cv2.MORPH_ELLIPSE, DILATE_FRACTION)
        self._guard_kernel = kernel(cv2.MORPH_RECT, GUARD_FRACTION)  # a box is far faster
        self._feather = self._dilate_kernel.shape[0] | 1
        self._history: deque[np.ndarray] = deque(maxlen=MASK_HISTORY)
        self._bg = np.zeros((self.height, self.width, 3), dtype=np.float32)
        self._seen = np.zeros((wsh, wsw), dtype=bool)
        self._clear_for = np.zeros((wsh, wsw), dtype=np.uint8)
        self._saved: tuple[np.ndarray, np.ndarray] | None = None
        self.reset()

    def reset(self) -> None:
        self._history.clear()
        self._forget_room()
        self._focus_loss: float | None = None
        self.frames_processed = 0

    def save_room(self, path: Path) -> None:
        """Write the learned room as a PNG; the parts never seen are transparent."""
        light = cv2.resize(self._relight, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        room = cv2.multiply(self._bg, light, dtype=cv2.CV_8U)
        seen = cv2.resize(self._seen.astype(np.uint8) * 255, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
        ok, png = cv2.imencode(".png", np.dstack([room[..., ::-1], seen]), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise OSError("could not encode the room picture")
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        part.touch(mode=0o600)
        part.write_bytes(png.tobytes())
        part.replace(path)

    def load_room(self, path: Path) -> bool:
        """Offer a remembered room. It is only used once the live picture matches it."""
        try:
            image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
        except (OSError, cv2.error):
            return False
        if image is None or image.shape != (self.height, self.width, 4):
            return False
        seen = cv2.resize(image[..., 3], self._work_size, interpolation=cv2.INTER_NEAREST) > 127
        self._saved = (image[..., 2::-1].astype(np.float32), seen)
        self._saved_matches = self._saved_tries = 0
        return True

    def _try_saved_room(self, live: np.ndarray, cov: np.ndarray) -> None:
        """Take over the remembered room when three frames in a row agree with it."""
        assert self._saved is not None
        saved, saved_seen = self._saved
        room = cv2.resize(saved, self._tiny_size, interpolation=cv2.INTER_AREA)
        seen = cv2.resize(saved_seen.astype(np.float32), self._tiny_size, interpolation=cv2.INTER_AREA)
        visible = (cov < 0.01) & (seen > 0.99)
        shift = _picture_shift(room, live, visible) if np.count_nonzero(visible) > 0.02 * visible.size else None
        same = shift is not None and shift <= MOVED_FRACTION * visible.shape[1]
        self._saved_matches = self._saved_matches + 1 if same else 0
        self._saved_tries += 1
        if self._saved_matches < 3:
            if self._saved_tries >= SAVED_ROOM_TRIES:
                self._saved = None
            return
        # Bring it to today's light, and use it for whatever has not been seen since the start.
        light = _fill_smoothly(
            np.clip((live + 8.0) / (room + 8.0), 0.25, 4.0),
            cv2.erode(visible.astype(np.float32), np.ones((3, 3), np.uint8)),
        )
        light = cv2.resize(cv2.GaussianBlur(light, (0, 0), 2.0), (self.width, self.height))
        new = saved_seen & ~self._seen
        new_full = cv2.resize(new.astype(np.uint8), (self.width, self.height), interpolation=cv2.INTER_NEAREST)
        cv2.accumulateWeighted(np.minimum(saved * light, 255.0), self._bg, 1.0, mask=new_full)
        self._seen |= new
        self._saved = None

    def _forget_room(self) -> None:
        self._bg.fill(0.0)
        self._seen.fill(False)
        self._clear_for.fill(0)
        tw, th = self._tiny_size
        self._relight = np.ones((th, tw, 3), dtype=np.float32)
        self._moved_for = 0

    @property
    def room_seen(self) -> float:
        """Share of the frame (0..1) where the room has been seen without you."""
        return float(np.count_nonzero(self._seen)) / self._seen.size

    @staticmethod
    def _solid_body(person: np.ndarray) -> np.ndarray:
        """Close holes in the person mask and extend it to the bottom of the frame.

        Webcams see people cut off by the bottom edge, so whatever is below you is you too.
        Dark clothes low in the picture are what detection misses most.
        """
        return np.maximum.accumulate(person, axis=0)

    def _learn(self, live_rgb: np.ndarray, covered: np.ndarray) -> None:
        near = cv2.dilate(covered, self._guard_kernel) > 0
        self._clear_for = np.where(near, 0, np.minimum(self._clear_for, 254) + 1).astype(np.uint8)
        clear = self._clear_for >= CLEAR_FRAMES
        size = (self.width, self.height)

        def full(mask: np.ndarray) -> np.ndarray:
            return cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)

        # A pixel that has just come clear is replaced outright: its old value may be stale.
        fresh = self._clear_for == CLEAR_FRAMES
        cv2.accumulateWeighted(live_rgb, self._bg, LEARN_RATE, mask=full(clear & ~fresh))
        if np.any(fresh):
            cv2.accumulateWeighted(live_rgb, self._bg, 1.0, mask=full(fresh))
            self._seen |= fresh

    def _check_camera_moved(self, live: np.ndarray, room: np.ndarray, visible: np.ndarray) -> None:
        shift = _picture_shift(room, live, visible)
        moved = shift is not None and shift > MOVED_FRACTION * visible.shape[1]
        self._moved_for = self._moved_for + 1 if moved else 0
        if self._moved_for >= MOVED_FRAMES:
            self._forget_room()

    def _match_light(self, live: np.ndarray, room: np.ndarray, cov: np.ndarray, seen: np.ndarray) -> None:
        """Keep hidden pixels in step with the light, judged from the visible room around them.

        ``_relight`` is what to multiply learned pixels by. Visible pixels are relearned all
        the time and need none. Hidden ones collect every change since they were last seen.
        """
        visible = (cov < 0.01) & (seen > 0.99)
        if np.count_nonzero(visible) < 0.02 * visible.size:
            return
        change = np.clip((live + 8.0) / (room * self._relight + 8.0), 0.4, 2.5)
        change = _fill_smoothly(change, cv2.erode(visible.astype(np.float32), np.ones((3, 3), np.uint8)))
        change = cv2.GaussianBlur(change, (0, 0), 2.0)
        clear = cv2.resize(
            (self._clear_for >= CLEAR_FRAMES).astype(np.float32), self._tiny_size, interpolation=cv2.INTER_AREA
        )
        # Relearned pixels move by LEARN_RATE per frame; hidden ones must move just as fast.
        self._relight *= 1.0 + (change - 1.0) * LEARN_RATE
        self._relight[clear > 0.99] = 1.0
        np.clip(self._relight, 0.25, 4.0, out=self._relight)
        self._check_camera_moved(live, room, visible)

    def _soften(self, room: np.ndarray, live: np.ndarray, learned: np.ndarray, cov: np.ndarray) -> np.ndarray:
        """Fill what was never seen, and defocus towards it so the filling doesn't show."""
        gap_small = ((~self._seen) & (self._last_cov > 0.0)).astype(np.float32)
        gap = cv2.resize(gap_small, self._tiny_size, interpolation=cv2.INTER_AREA)
        target = float(np.clip((gap.mean() - SOFT_FOCUS_START) / (SOFT_FOCUS_FULL - SOFT_FOCUS_START), 0, 1))
        target = target * target * (3.0 - 2.0 * target)
        if self._focus_loss is None:
            self._focus_loss = target
        self._focus_loss += (target - self._focus_loss) * SOFT_FOCUS_RATE
        if not gap.any() and self._focus_loss < 0.004:
            return room

        width = self._tiny_size[0]
        is_gap = gap > 0.0
        known = live + (learned - live) * cov[..., None]
        filled = _fill_smoothly(known, (~is_gap).astype(np.float32))
        soft = cv2.GaussianBlur(filled, (0, 0), max(0.8, width * SOFT_FOCUS_SIGMA))
        amount = np.full(gap.shape, self._focus_loss, dtype=np.float32)
        if is_gap.any():
            # 1 across the gap, easing out around it.
            near = cv2.GaussianBlur(cv2.dilate(is_gap.astype(np.float32), np.ones((7, 7), np.uint8)), (0, 0), 1.0)
            halo = np.maximum(near, np.minimum(cv2.GaussianBlur(near, (0, 0), width * GAP_SIGMA) * 2.0, 1.0))
            very_soft = cv2.GaussianBlur(filled, (0, 0), width * GAP_SIGMA)
            soft += (very_soft - soft) * halo[..., None]
            amount = np.maximum(amount, halo)
        full = (self.width, self.height)
        soft = cv2.resize(cv2.convertScaleAbs(np.maximum(soft, 0.0)), full, interpolation=cv2.INTER_CUBIC)
        amount = cv2.resize(amount, full, interpolation=cv2.INTER_LINEAR)
        return cv2.blendLinear(soft, room, amount, 1.0 - amount)

    def process(self, live_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(room_without_person, coverage, person_soft)`` for ``live_rgb``.

        ``coverage`` (0..1, full resolution) is where the person was removed, dilated and
        feathered. ``person_soft`` is the model's own soft mask, for the dust effect.
        """
        h, w = self.height, self.width
        small = cv2.resize(live_rgb, self._work_size, interpolation=cv2.INTER_AREA)
        result = self._segmenter.segment(small, None, self._quality)
        soft_small = np.asarray(result.soft_mask, dtype=np.float32)
        if soft_small.shape != small.shape[:2]:
            soft_small = cv2.resize(soft_small, self._work_size, interpolation=cv2.INTER_LINEAR)

        person = (soft_small > PERSON_THRESHOLD).astype(np.uint8) * 255
        self._history.append(cv2.dilate(self._solid_body(person), self._dilate_kernel))
        covered = np.maximum.reduce(list(self._history))
        feathered = cv2.GaussianBlur(covered, (self._feather, self._feather), 0)
        cov_small = np.minimum(feathered.astype(np.float32) * (2.0 / 255.0), 1.0)

        self._learn(live_rgb, covered)
        self._last_cov = cov_small
        tiny = self._tiny_size
        cov = cv2.resize(cov_small, tiny, interpolation=cv2.INTER_AREA)
        seen = cv2.resize(self._seen.astype(np.float32), tiny, interpolation=cv2.INTER_AREA)
        live = cv2.resize(live_rgb, tiny, interpolation=cv2.INTER_AREA).astype(np.float32)
        room = cv2.resize(self._bg, tiny, interpolation=cv2.INTER_AREA)
        if self._saved is not None:
            self._try_saved_room(live, cov)
        self._match_light(live, room, cov, seen)

        # Live room everywhere, the learned and relit room where you are.
        coverage = cv2.resize(cov_small, (w, h), interpolation=cv2.INTER_LINEAR)
        light = cv2.resize(self._relight, (w, h), interpolation=cv2.INTER_LINEAR)
        behind = cv2.multiply(self._bg, light, dtype=cv2.CV_8U)
        out = cv2.blendLinear(behind, live_rgb, coverage, 1.0 - coverage)
        out = self._soften(out, live, room * self._relight, cov)
        person_soft = cv2.resize(soft_small, (w, h), interpolation=cv2.INTER_LINEAR)
        self.frames_processed += 1
        return out, coverage, person_soft


class LiveBackgroundWorker:
    """Background thread that keeps the clean plate (and person mask) up to date."""

    def __init__(
        self,
        tap: TapFrameSource,
        clean_plate: CleanPlateManager,
        model: LiveBackgroundModel,
        *,
        publish_plate: bool = True,
        on_update: Callable[[], None] | None = None,
        room_path: Path | None = None,
    ) -> None:
        self._tap = tap
        self._room_path = room_path
        self._saved_seen, self._saved_at = 0.0, 0.0
        if room_path is not None:
            model.load_room(room_path)
        self._clean_plate = clean_plate
        self._model = model
        self._publish_plate = publish_plate
        self._on_update = on_update
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_seq: int | None = None
        self._latest_mask: tuple[np.ndarray, np.ndarray] | None = None
        self.last_error: str | None = None
        self.process_ms = 0.0

    @property
    def model(self) -> LiveBackgroundModel:
        return self._model

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def set_publish_plate(self, flag: bool) -> None:
        self._publish_plate = bool(flag)

    def latest_mask(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Most recent ``(soft_mask, edge_distance)`` for the dust effect, if any."""
        with self._lock:
            return self._latest_mask

    def start(self) -> None:
        if self.is_running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="dustout-live-background", daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            self._remember_room(now=True)
        self._thread = None

    def _remember_room(self, *, now: bool = False) -> None:
        """Save the learned room when it has grown, or once more before stopping."""
        seen = self._model.room_seen
        if self._room_path is None or seen < SAVE_WHEN_SEEN:
            return
        if not now and (seen < self._saved_seen + 0.02 or time.monotonic() - self._saved_at < SAVE_EVERY_S):
            return
        self._saved_seen, self._saved_at = seen, time.monotonic()
        try:
            self._model.save_room(self._room_path)
        except OSError as exc:  # remembering is best effort
            log.warning("could not save the learned room: %s", exc)

    def process_frame(self, frame: Frame) -> None:
        """Process one frame synchronously (also used by tests)."""
        t0 = time.perf_counter()
        room, coverage, person_soft = self._model.process(frame.data)
        binary = (np.maximum(person_soft, coverage) >= 0.5).astype(np.uint8)
        edge = compute_edge_distance(binary, quality_tier=QualityTier.LOW)
        with self._lock:
            # The dust effect erodes the whole covered area, so nothing of you is left over.
            self._latest_mask = (np.maximum(person_soft, coverage).astype(np.float32), edge)
        if self._publish_plate:
            self._clean_plate.set_plate(room)
        self.process_ms = (time.perf_counter() - t0) * 1000.0
        self.last_error = None
        if self._on_update is not None:
            self._on_update()

    def _run(self) -> None:
        while not self._stop.is_set():
            frame = self._tap.latest()
            if frame is None or frame.seq == self._last_seq:
                self._stop.wait(0.005)
                continue
            self._last_seq = frame.seq
            try:
                self.process_frame(frame)
                self._remember_room()
            except Exception as exc:  # noqa: BLE001 - keep the last good background
                self.last_error = f"live background: {exc}"
                log.warning(self.last_error)
                self._stop.wait(0.1)


def fit_image_to_frame(image_rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    """Scale and centre-crop ``image_rgb`` to exactly ``width`` x ``height`` (cover fit)."""
    ih, iw = image_rgb.shape[:2]
    scale = max(width / iw, height / ih)
    nw, nh = max(width, int(round(iw * scale))), max(height, int(round(ih * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(image_rgb, (nw, nh), interpolation=interp)
    x0, y0 = (nw - width) // 2, (nh - height) // 2
    return np.ascontiguousarray(resized[y0 : y0 + height, x0 : x0 + width])


def decode_image_bytes(data: bytes) -> np.ndarray:
    """Decode PNG/JPEG/WebP/BMP bytes to an RGB uint8 array (raises ValueError)."""
    if not data:
        raise ValueError("Image is empty")
    buf = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise ValueError("Could not read the image; use a PNG, JPEG, WebP or BMP file")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


__all__ = [
    "LiveBackgroundModel",
    "LiveBackgroundWorker",
    "TapFrameSource",
    "decode_image_bytes",
    "default_person_segmenter",
    "fit_image_to_frame",
]
