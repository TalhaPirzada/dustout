"""Hand gestures: hold an open palm to disappear, a "call me" hand to come back."""

import sys

from dustout.gestures.hand_onnx import OnnxHandPoseDetector
from dustout.gestures.hand_pose import HandPoseError, MacHandPoseDetector
from dustout.gestures.recognizer import (
    HOLD_SECONDS,
    Gesture,
    GestureRecognizer,
    GestureUpdate,
    classify_hand,
)
from dustout.gestures.worker import GestureWorker


def create_hand_detector() -> MacHandPoseDetector | OnnxHandPoseDetector:
    """The hand detector for this system: Apple Vision on a Mac, ONNX models elsewhere."""
    return MacHandPoseDetector() if sys.platform == "darwin" else OnnxHandPoseDetector()


__all__ = [
    "HOLD_SECONDS",
    "Gesture",
    "GestureRecognizer",
    "GestureUpdate",
    "GestureWorker",
    "HandPoseError",
    "MacHandPoseDetector",
    "OnnxHandPoseDetector",
    "classify_hand",
    "create_hand_detector",
]
