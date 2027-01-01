"""Hand landmarks from Google's MediaPipe hand models, run with ONNX Runtime.

This is what Windows uses, where Apple Vision doesn't exist. One small model finds palms in
the whole picture, a second one finds the 21 joints in an upright cut-out of each hand.
``scripts/get_models.py`` installs both.
"""

from __future__ import annotations

from collections.abc import Callable
import importlib
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from dustout.core.paths import REPO_ROOT, bundle_dir
from dustout.gestures.hand_pose import NUM_LANDMARKS, HandPoseError

PALM_MODEL, JOINTS_MODEL = "palm.onnx", "hand.onnx"

_PALM_INPUT, _JOINTS_INPUT = 192, 224
_MIN_PALM_SCORE = 0.5
_MIN_HAND_SCORE = 0.5
_MAX_OVERLAP = 0.3
"""Two palm boxes that share more than this are the same hand."""
_WRIST, _MIDDLE_BASE = 0, 2  # among the seven points the palm model gives
# How MediaPipe turns a palm box into the square holding the whole hand.
_HAND_SCALE, _HAND_SHIFT = 2.6, 0.5


def find_hand_models(folder: str | Path | None = None) -> tuple[Path, Path] | None:
    """The palm and joints models, or ``None`` if they aren't installed."""
    base = Path(folder) if folder is not None else (bundle_dir() or REPO_ROOT) / "models"
    palm, joints = base / PALM_MODEL, base / JOINTS_MODEL
    return (palm, joints) if palm.is_file() and joints.is_file() else None


def _anchors() -> np.ndarray:
    """Centres (0..1) the palm model measures from: two per cell of a 24 grid, six of a 12 grid."""
    grids = []
    for cells, repeat in ((24, 2), (12, 6)):
        y, x = np.mgrid[:cells, :cells]
        grids.append(np.repeat(np.column_stack([x.ravel(), y.ravel()]), repeat, axis=0) + 0.5)
        grids[-1] /= cells
    return np.concatenate(grids).astype(np.float32)


def _distinct(boxes: np.ndarray, scores: np.ndarray, limit: int) -> list[int]:
    """The best ``limit`` boxes (x1, y1, x2, y2) that don't show the same hand."""
    area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    kept: list[int] = []
    for i in np.argsort(-scores):
        if len(kept) == limit:
            break
        size = np.minimum(boxes[i, 2:], boxes[kept, 2:]) - np.maximum(boxes[i, :2], boxes[kept, :2])
        shared = np.prod(np.clip(size, 0, None), axis=1)
        if np.all(shared <= _MAX_OVERLAP * (area[i] + area[kept] - shared)):
            kept.append(int(i))
    return kept


class OnnxHandPoseDetector:
    """Finds hands in an RGB frame on any system with ONNX Runtime."""

    def __init__(
        self,
        model_folder: str | Path | None = None,
        *,
        max_hands: int = 2,
        session_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self._max_hands = int(max_hands)
        self._models = find_hand_models(model_folder)
        self._new_session = session_factory
        self._sessions: tuple[Any, Any] | None = None
        self._view = 0
        self._anchors = _anchors()
        self.last_error: str | None = None
        if self._models is None:
            self.last_error = "Hand gestures need the hand models: run python scripts/get_models.py"
        elif session_factory is None:
            try:
                self._runtime = importlib.import_module("onnxruntime")
                self._new_session = self._open_session
            except (ImportError, OSError) as exc:
                self.last_error = f"Hand gestures need ONNX Runtime: {exc}"

    def _open_session(self, path: str) -> Any:
        options = self._runtime.SessionOptions()
        options.intra_op_num_threads = 2  # leave the processor to the video and the meeting
        return self._runtime.InferenceSession(path, options, providers=["CPUExecutionProvider"])

    def is_available(self) -> bool:
        """Whether detection can be tried. Cheap: the models load on first use."""
        return self.last_error is None

    def detect(self, frame_rgb: np.ndarray) -> np.ndarray:
        """Return ``(hands, 21, 3)`` landmarks: x and y in 0..1 from the top left, confidence.

        The palm model sees the picture at only 192 pixels, where a hand far from the camera is
        too small. So each call looks at one view: the whole picture, its left square or its
        right square. It stays with a view while that shows a hand, and moves on when it doesn't.
        """
        if self._models is None or self._new_session is None:
            raise HandPoseError(self.last_error or "Hand detection is unavailable")
        rgb = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"frame_rgb must have shape (H, W, 3), got {rgb.shape}")
        try:
            if self._sessions is None:
                palm, joints = self._models
                self._sessions = self._new_session(str(palm)), self._new_session(str(joints))
            h, w = rgb.shape[:2]
            views = [(0, w), (0, h), (w - h, w)] if w > 1.2 * h else [(0, w)]
            self._view %= len(views)
            found = [self._joints(rgb, crop) for crop in self._crops(rgb, *views[self._view])]
        except Exception as exc:
            raise HandPoseError(f"Hand detection failed: {exc}") from exc
        hands = [hand for hand in found if hand is not None]
        if not hands:
            self._view += 1
        return np.stack(hands) if hands else np.zeros((0, NUM_LANDMARKS, 3), np.float32)

    @staticmethod
    def _run(session: Any, image: np.ndarray) -> list[np.ndarray]:
        blob = image[np.newaxis].astype(np.float32) / 255.0
        return session.run(None, {session.get_inputs()[0].name: blob})

    def _crops(self, rgb: np.ndarray, start: int, end: int) -> list[np.ndarray]:
        """For each palm between two columns, the 2x3 matrix from an upright hand cut-out to ``rgb``."""
        view = rgb[:, start:end]
        h, w = view.shape[:2]
        scale = _PALM_INPUT / max(h, w)
        small = cv2.resize(
            view, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA
        )
        left, top = (_PALM_INPUT - small.shape[1]) // 2, (_PALM_INPUT - small.shape[0]) // 2
        square = np.zeros((_PALM_INPUT, _PALM_INPUT, 3), np.uint8)
        square[top : top + small.shape[0], left : left + small.shape[1]] = small

        outputs = self._run(self._sessions[0], square)  # type: ignore[index]
        raw = next(o for o in outputs if o.shape[-1] == 18)[0]
        logits = next(o for o in outputs if o.shape[-1] == 1)[0, :, 0]
        likely = np.flatnonzero(logits >= math.log(_MIN_PALM_SCORE / (1.0 - _MIN_PALM_SCORE)))
        if not len(likely):
            return []
        # Centre, size and seven points, in pixels of the picture.
        origin = self._anchors[likely] * _PALM_INPUT - (left, top)
        centre = (raw[likely, :2] + origin) / scale + (start, 0)
        size = raw[likely, 2:4] / scale
        points = (raw[likely, 4:].reshape(-1, 7, 2) + origin[:, None]) / scale + (start, 0)

        crops = []
        boxes = np.hstack([centre - size / 2, centre + size / 2])
        for i in _distinct(boxes, logits[likely], self._max_hands):
            up = points[i, _MIDDLE_BASE] - points[i, _WRIST]
            length = float(np.linalg.norm(up))
            if length < 1e-3:
                continue
            up = up / length
            middle = centre[i] + up * _HAND_SHIFT * size[i, 1]
            step = float(size[i].max()) * _HAND_SCALE / _JOINTS_INPUT
            turn = np.array([[-up[1], -up[0]], [up[0], -up[1]]]) * step
            crops.append(np.column_stack([turn, middle - turn @ np.full(2, _JOINTS_INPUT / 2)]))
        return crops

    def _joints(self, rgb: np.ndarray, crop: np.ndarray) -> np.ndarray | None:
        hand = cv2.warpAffine(
            rgb, crop, (_JOINTS_INPUT, _JOINTS_INPUT), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        )
        # Joints in the cut-out, how sure the model is that this is a hand, then two unused outputs.
        joints, score, *_ = self._run(self._sessions[1], hand)  # type: ignore[index]
        sure = float(score.ravel()[0])
        if sure < _MIN_HAND_SCORE:
            return None
        xy = joints.reshape(NUM_LANDMARKS, 3)[:, :2] @ crop[:, :2].T + crop[:, 2]
        h, w = rgb.shape[:2]
        return np.column_stack([xy / (w, h), np.full(NUM_LANDMARKS, sure)]).astype(np.float32)


__all__ = ["JOINTS_MODEL", "PALM_MODEL", "OnnxHandPoseDetector", "find_hand_models"]
