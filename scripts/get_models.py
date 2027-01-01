"""Install the detection models that Dustout needs on Windows (8.5 MB).

* person.onnx: MediaPipe Selfie Segmentation,
  https://huggingface.co/onnx-community/mediapipe_selfie_segmentation
* palm.onnx and hand.onnx: MediaPipe hand detection, converted by OpenCV,
  https://huggingface.co/opencv/palm_detection_mediapipe and
  https://huggingface.co/opencv/handpose_estimation_mediapipe

All three have the Apache-2.0 licence, which is saved next to them. A Mac doesn't need them,
because finding people and hands is part of macOS.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[1] / "models"
_SITE = "https://huggingface.co/"
_HAND = "opencv/handpose_estimation_mediapipe/resolve/4b2a0b446e5cf2f11fb6b2c7251091c035d2c1f7/"
# File name: where it comes from (a fixed version) and its SHA-256.
FILES = {
    "person.onnx": (
        "onnx-community/mediapipe_selfie_segmentation/resolve/"
        "be49485c8e027524be38591817fc5cd31bd9d00e/onnx/model.onnx",
        "3241ac4ad8aa35bdaf33946776db29f7c283a413aa0b0dacb9483594b4531aad",
    ),
    "palm.onnx": (
        "opencv/palm_detection_mediapipe/resolve/"
        "233e619dcea1759bf6de707b9b904fe30881ea55/palm_detection_mediapipe_2023feb.onnx",
        "78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c",
    ),
    "hand.onnx": (
        _HAND + "handpose_estimation_mediapipe_2023feb.onnx",
        "db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c",
    ),
    "LICENSE.txt": (_HAND + "LICENSE", "58d1e17ffe5109a7ae296caafcadfdbe6a7d176f0bc4ab01e12a689b0499d8bd"),
}


def _install(name: str) -> bool:
    source, expected = FILES[name]
    target = FOLDER / name
    if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
        print(f"Already installed: {target}")
        return True
    with urllib.request.urlopen(_SITE + source, timeout=60) as reply:
        data = reply.read()
    if hashlib.sha256(data).hexdigest() != expected:
        print(f"{name}: the download is not the expected file, so it was not saved.", file=sys.stderr)
        return False
    FOLDER.mkdir(exist_ok=True)
    target.write_bytes(data)
    print(f"Saved {target}")
    return True


def main() -> int:
    return 0 if all([_install(name) for name in FILES]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
