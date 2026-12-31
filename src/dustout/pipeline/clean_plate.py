"""Empty-room clean-plate capture, averaging, alignment, and management."""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading
from typing import Sequence

import cv2
import numpy as np

from dustout.core.clock import Clock, SystemClock
from dustout.core.state_machine import ModeStateMachine
from dustout.core.types import Frame
from dustout.pipeline.frame_source import FrameSource


@dataclass(frozen=True, slots=True)
class CleanPlate:
    """Immutable reference snapshot of the empty room background."""

    data: np.ndarray
    captured_at_ns: int
    frame_count: int
    alignment_applied: bool = False
    mean_luma: float = 0.0

    @property
    def height(self) -> int:
        return int(self.data.shape[0])

    @property
    def width(self) -> int:
        return int(self.data.shape[1])

    @property
    def shape(self) -> tuple[int, int, int]:
        h, w, c = self.data.shape
        return (int(h), int(w), int(c))


def _extract_valid_rgb_array(item: Frame | np.ndarray, idx: int) -> np.ndarray:
    if isinstance(item, Frame):
        arr = item.data
    elif isinstance(item, np.ndarray):
        arr = item
    else:
        raise TypeError(
            f"frames[{idx}] must be Frame or numpy.ndarray, got {type(item).__name__}"
        )

    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"frames[{idx}] must have shape (H, W, 3), got {arr.shape}")
    if arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"frames[{idx}] dimensions must be positive, got {arr.shape}")
    if arr.dtype != np.uint8:
        raise ValueError(
            f"frames[{idx}] must have dtype uint8 (rejected {arr.dtype})"
        )
    return arr


class CleanPlateManager:
    """Thread-safe manager for capturing, aligning, and querying the clean room plate."""

    def __init__(
        self,
        state_machine: ModeStateMachine | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._state_machine = state_machine
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._plate: CleanPlate | None = None

    @property
    def has_clean_plate(self) -> bool:
        with self._lock:
            return self._plate is not None

    def capture_from_frames(
        self,
        frames: Sequence[np.ndarray | Frame],
        *,
        align: bool = False,
    ) -> CleanPlate:
        """Validate, optionally jitter-align, average, and store an empty-room clean plate."""
        if not frames:
            raise ValueError("frames must be non-empty to capture a clean plate")

        arrays: list[np.ndarray] = []
        expected_shape: tuple[int, int, int] | None = None
        for idx, item in enumerate(frames):
            arr = _extract_valid_rgb_array(item, idx)
            shape = (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2]))
            if expected_shape is None:
                expected_shape = shape
            elif shape != expected_shape:
                raise ValueError(
                    f"frames[{idx}] shape {shape} does not match expected {expected_shape}"
                )
            arrays.append(arr)

        assert expected_shape is not None
        h, w, _ = expected_shape
        acc = arrays[0].astype(np.float32)
        alignment_applied = False

        if align and len(arrays) > 1:
            ref_gray = cv2.cvtColor(arrays[0], cv2.COLOR_RGB2GRAY).astype(np.float32)
            for cur in arrays[1:]:
                cur_gray = cv2.cvtColor(cur, cv2.COLOR_RGB2GRAY).astype(np.float32)
                (dx, dy), _response = cv2.phaseCorrelate(ref_gray, cur_gray)
                if (
                    math.isfinite(dx)
                    and math.isfinite(dy)
                    and abs(dx) <= 4.0
                    and abs(dy) <= 4.0
                    and (abs(dx) > 0.05 or abs(dy) > 0.05)
                ):
                    mat = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
                    warped = cv2.warpAffine(
                        cur.astype(np.float32),
                        mat,
                        (w, h),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                    acc += warped
                    alignment_applied = True
                else:
                    acc += cur.astype(np.float32)
        else:
            for cur in arrays[1:]:
                acc += cur.astype(np.float32)

        mean_f32 = acc / float(len(arrays))
        plate_u8 = np.ascontiguousarray(np.clip(np.rint(mean_f32), 0.0, 255.0).astype(np.uint8))
        plate_u8.setflags(write=False)

        mean_luma = float(
            np.mean(
                0.299 * plate_u8[..., 0].astype(np.float32)
                + 0.587 * plate_u8[..., 1].astype(np.float32)
                + 0.114 * plate_u8[..., 2].astype(np.float32)
            )
        )

        record = CleanPlate(
            data=plate_u8,
            captured_at_ns=self._clock.now_ns(),
            frame_count=len(arrays),
            alignment_applied=alignment_applied,
            mean_luma=mean_luma,
        )

        with self._lock:
            self._plate = record
            if self._state_machine is not None:
                self._state_machine.set_clean_plate_available(True)
        return record

    def set_plate(self, frame_rgb: np.ndarray, *, frame_count: int = 1) -> CleanPlate:
        """Store ``frame_rgb`` directly as the clean plate (no averaging).

        Used for a user-supplied background image and for the continuously updated
        live-room background, where a full ``capture_from_frames`` pass would be wasteful.
        """
        arr = _extract_valid_rgb_array(frame_rgb, 0)
        plate_u8 = np.ascontiguousarray(arr)
        if plate_u8 is arr:
            plate_u8 = arr.copy()
        plate_u8.setflags(write=False)
        sample = plate_u8[::8, ::8].astype(np.float32)
        mean_luma = float(
            np.mean(0.299 * sample[..., 0] + 0.587 * sample[..., 1] + 0.114 * sample[..., 2])
        )
        record = CleanPlate(
            data=plate_u8,
            captured_at_ns=self._clock.now_ns(),
            frame_count=int(frame_count),
            mean_luma=mean_luma,
        )
        with self._lock:
            had_plate = self._plate is not None
            self._plate = record
            if self._state_machine is not None and not had_plate:
                self._state_machine.set_clean_plate_available(True)
        return record

    def capture_from_source(
        self,
        source: FrameSource,
        num_frames: int = 10,
        timeout_ms: int = 200,
        *,
        align: bool = False,
    ) -> CleanPlate:
        """Read up to ``num_frames`` from ``source`` and compute a clean plate."""
        if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames < 1:
            raise ValueError(f"num_frames must be >= 1, got {num_frames!r}")

        collected: list[Frame] = []
        max_attempts = max(num_frames * 3, num_frames + 5)
        for _ in range(max_attempts):
            frame = source.read(timeout_ms=timeout_ms)
            if frame is not None:
                collected.append(frame)
                if len(collected) >= num_frames:
                    break

        if not collected:
            raise ValueError("No frames available from FrameSource to capture clean plate")
        return self.capture_from_frames(collected, align=align)

    def get_clean_plate(self, copy: bool = True) -> np.ndarray | None:
        """Return the stored clean plate RGB24 array, or ``None`` if unset."""
        with self._lock:
            if self._plate is None:
                return None
            return self._plate.data.copy() if copy else self._plate.data

    def get_clean_plate_record(self) -> CleanPlate | None:
        """Return the full ``CleanPlate`` metadata record, or ``None`` if unset."""
        with self._lock:
            return self._plate

    def matches_shape(self, frame: Frame | np.ndarray | tuple[int, ...]) -> bool:
        """Check whether ``frame`` matches the stored clean plate height and width."""
        with self._lock:
            if self._plate is None:
                return False
            if isinstance(frame, Frame):
                h, w = frame.height, frame.width
            elif isinstance(frame, np.ndarray):
                if frame.ndim not in (2, 3):
                    return False
                if frame.ndim == 3 and frame.shape[2] != 3:
                    return False
                h, w = int(frame.shape[0]), int(frame.shape[1])
            elif isinstance(frame, tuple):
                if len(frame) == 2:
                    h, w = int(frame[0]), int(frame[1])
                elif len(frame) == 3:
                    if int(frame[2]) != 3:
                        return False
                    h, w = int(frame[0]), int(frame[1])
                else:
                    return False
            else:
                return False
            return h == self._plate.height and w == self._plate.width

    def clear(self) -> None:
        """Clear the stored clean plate and notify the attached state machine."""
        with self._lock:
            self._plate = None
            if self._state_machine is not None:
                self._state_machine.set_clean_plate_available(False)


__all__ = ["CleanPlate", "CleanPlateManager"]
