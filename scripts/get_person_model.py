"""Install the person-detection model that Dustout needs on Windows (462 KB).

MediaPipe Selfie Segmentation in ONNX form, Apache-2.0 licence:
https://huggingface.co/onnx-community/mediapipe_selfie_segmentation
A Mac doesn't need it, because person detection is part of macOS.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

URL = (
    "https://huggingface.co/onnx-community/mediapipe_selfie_segmentation/resolve/"
    "be49485c8e027524be38591817fc5cd31bd9d00e/onnx/model.onnx"
)
SHA256 = "3241ac4ad8aa35bdaf33946776db29f7c283a413aa0b0dacb9483594b4531aad"
TARGET = Path(__file__).resolve().parents[1] / "models" / "person.onnx"


def main() -> int:
    if TARGET.is_file() and hashlib.sha256(TARGET.read_bytes()).hexdigest() == SHA256:
        print(f"Already installed: {TARGET}")
        return 0
    with urllib.request.urlopen(URL, timeout=60) as reply:
        data = reply.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        print("The downloaded model is not the expected file, so it was not saved.", file=sys.stderr)
        return 1
    TARGET.parent.mkdir(exist_ok=True)
    TARGET.write_bytes(data)
    print(f"Saved {TARGET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
