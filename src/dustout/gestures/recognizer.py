"""Turn hand landmarks into deliberate, held gestures.

Two gestures, picked to be hard to make by accident and to avoid the ones macOS answers
with its own video effects (thumbs up, victory, heart, horns):

* open palm, facing the camera, fingers up: disappear;
* "call me" (thumb and little finger out, the rest curled): come back.

A gesture counts only when it is held, and an open palm must also be held still, so waving
hello does nothing. After one fires, the hand must drop the gesture before anything can
fire again.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

import numpy as np


class Gesture(StrEnum):
    """Hand gestures Dustout reacts to, highest priority first."""

    OPEN_PALM = "open_palm"
    CALL_ME = "call_me"


HOLD_SECONDS: dict[Gesture, float] = {Gesture.OPEN_PALM: 0.8, Gesture.CALL_ME: 1.0}
"""How long each gesture must be held. Coming back takes longer: a mistake there shows you."""

MAX_GAP_S = 0.5
"""A hold survives detection dropping out for this long: Vision loses hands for a few frames."""
MIN_SIGHTINGS = 5
"""A hold also needs the gesture in this many frames, so a few stray glimpses can't fire it."""
RELEASE_S = 0.6
"""After a gesture fires, no gesture may be seen for this long before the next can start."""
STILL_RADIUS = 0.6
"""How far an open palm's fingertip may drift while held, in palm lengths."""

MIN_CONFIDENCE = 0.2
MIN_PALM_HEIGHT = 0.06
"""Ignore hands whose palm is shorter than this fraction of the frame height."""
EXTENDED_RATIO = 1.2
FOLDED_RATIO = 1.05
"""Fingertip-to-wrist over middle-joint-to-wrist distance. Straight fingers measure about
1.3 to 1.5 and curled ones 0.4 to 0.95; anything in between counts as neither."""
LITTLE_TIP_GAP = 0.6
"""A little finger is also straight when its tip is this far from its base, in palm lengths.
In "call me" Vision often misplaces the little finger's middle joint, which spoils the ratio
above (about 1.05), but the tip and base stay right. Curled little fingers fail both."""

_WRIST, _THUMB_IP, _THUMB_TIP = 0, 3, 4
_INDEX, _MIDDLE, _RING, _LITTLE = 5, 9, 13, 17  # base joints; +1 is the middle joint, +3 the tip
_FINGERS = (_INDEX, _MIDDLE, _RING, _LITTLE)
_USED = [_WRIST, _THUMB_IP, _THUMB_TIP, *(f + j for f in _FINGERS for j in (0, 1, 3))]


def _palm_length(points: np.ndarray) -> float:
    return float(np.linalg.norm(points[_MIDDLE] - points[_WRIST]))


def classify_hand(landmarks: np.ndarray, width: int, height: int) -> Gesture | None:
    """Name the gesture one hand is making, or ``None``.

    ``landmarks`` is ``(21, 3)``: x and y in 0..1 from the top left, then confidence.
    """
    if float(landmarks[_USED, 2].min()) < MIN_CONFIDENCE:
        return None
    p = landmarks[:, :2] * (width, height)

    def dist(a: int, b: int) -> float:
        return float(np.linalg.norm(p[a] - p[b]))

    palm = _palm_length(p)
    if palm < MIN_PALM_HEIGHT * height:
        return None
    # The thumb is out when its tip is clear of the index base and points away from the palm.
    thumb_out = dist(_THUMB_TIP, _INDEX) > 0.5 * palm and dist(_THUMB_TIP, _LITTLE) > 1.05 * dist(
        _THUMB_IP, _LITTLE
    )
    if not thumb_out:
        return None
    reach = [dist(f + 3, _WRIST) / max(dist(f + 1, _WRIST), 1e-6) for f in _FINGERS]

    if min(reach) >= EXTENDED_RATIO:
        fingers_up = p[_WRIST, 1] - p[_MIDDLE, 1] > 0.7 * palm
        facing_camera = dist(_INDEX, _LITTLE) > 0.5 * palm
        return Gesture.OPEN_PALM if fingers_up and facing_camera else None
    little_out = reach[3] >= EXTENDED_RATIO or (
        reach[3] >= 1.0 and dist(_LITTLE + 3, _LITTLE) >= LITTLE_TIP_GAP * palm
    )
    if little_out and max(reach[:3]) <= FOLDED_RATIO:
        return Gesture.CALL_ME
    return None


@dataclass(frozen=True, slots=True)
class GestureUpdate:
    """What the recognizer sees now. ``fired`` is set on the one update that completes a hold."""

    gesture: Gesture | None = None
    progress: float = 0.0
    fired: Gesture | None = None


class GestureRecognizer:
    """Tracks one held gesture over time. Not thread-safe."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._gesture: Gesture | None = None
        self._since = 0.0
        self._last_seen = 0.0
        self._sightings = 0
        self._anchor = np.zeros(2)
        self._armed = True

    def update(self, hands: Iterable[np.ndarray], width: int, height: int, t: float) -> GestureUpdate:
        """Feed the hands seen at time ``t`` (seconds, increasing)."""
        found = [
            (gesture, hand[:, :2] * (width, height))
            for hand in hands
            if (gesture := classify_hand(hand, width, height)) is not None
        ]
        seen: Gesture | None = None
        tip, palm = np.zeros(2), 0.0
        if found:
            # If two hands disagree, disappearing wins.
            seen = min((g for g, _ in found), key=list(Gesture).index)
            hands_px = [points for g, points in found if g is seen]
            if seen is self._gesture:  # keep following the hand that started the hold
                points = min(hands_px, key=lambda q: np.linalg.norm(q[_MIDDLE + 3] - self._anchor))
            else:
                points = max(hands_px, key=_palm_length)
            tip, palm = points[_MIDDLE + 3], _palm_length(points)

        if not self._armed:
            if seen is not None:
                self._last_seen = t
            elif t - self._last_seen >= RELEASE_S:
                self._armed = True
            return GestureUpdate()

        if seen is None:
            if self._gesture is not None and t - self._last_seen > MAX_GAP_S:
                self._gesture = None
            return self._progress(self._last_seen)

        moved = seen is Gesture.OPEN_PALM and np.linalg.norm(tip - self._anchor) > STILL_RADIUS * palm
        if seen is not self._gesture or t - self._last_seen > MAX_GAP_S or moved:
            self._gesture, self._since, self._anchor, self._sightings = seen, t, tip, 0
        self._last_seen = t
        self._sightings += 1
        if t - self._since >= HOLD_SECONDS[seen] and self._sightings >= MIN_SIGHTINGS:
            self._gesture, self._armed = None, False
            return GestureUpdate(seen, 1.0, fired=seen)
        return self._progress(t)

    def _progress(self, t: float) -> GestureUpdate:
        if self._gesture is None:
            return GestureUpdate()
        return GestureUpdate(self._gesture, min(1.0, (t - self._since) / HOLD_SECONDS[self._gesture]))


__all__ = [
    "HOLD_SECONDS",
    "Gesture",
    "GestureRecognizer",
    "GestureUpdate",
    "classify_hand",
]
