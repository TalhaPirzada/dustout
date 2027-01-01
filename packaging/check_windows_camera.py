"""Prove on a real Windows machine that a browser can see the packaged app's picture.

Run by the build workflow: ``python check_windows_camera.py Dustout.exe``. It starts the app with
its drawn test person before OBS is installed, installs OBS, and then opens "OBS Virtual Camera"
in Chrome the way a web meeting does.
"""

from __future__ import annotations

import base64
import functools
import http.server
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

PORT, PAGE_PORT = 8791, 8792
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
PAGE = """<!doctype html><title>check</title><script>
(async () => {
  const out = {};
  try {
    (await navigator.mediaDevices.getUserMedia({video: true})).getTracks().forEach((t) => t.stop());
    const cameras = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
    out.cameras = cameras.map((d) => d.label);
    const obs = cameras.find((d) => d.label.startsWith("OBS Virtual Camera"));
    const stream = await navigator.mediaDevices.getUserMedia({video: {deviceId: {exact: obs.deviceId}, width: 1280, height: 720}});
    const video = document.createElement("video");
    video.muted = true; video.srcObject = stream; await video.play();
    await new Promise((r) => setTimeout(r, 3000));
    const c = document.createElement("canvas"); c.width = video.videoWidth; c.height = video.videoHeight;
    c.getContext("2d").drawImage(video, 0, 0);
    out.size = [c.width, c.height]; out.picture = c.toDataURL("image/png");
  } catch (e) { out.error = `${e.name}: ${e.message}`; }
  await fetch("/result", {method: "POST", body: JSON.stringify(out)});
})();
</script>"""


def state() -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/state", timeout=5) as reply:
        return json.load(reply)


def wait_for(what: str, test, seconds: float):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            if value := test():
                print(f"OK: {what}", flush=True)
                return value
        except OSError:
            pass
        time.sleep(0.5)
    raise SystemExit(f"FAILED: {what}")


def see_in_chrome() -> dict:
    result: dict = {}
    done = threading.Event()

    class Page(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(PAGE.encode())

        def do_POST(self) -> None:
            result.update(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()
            done.set()

        log_message = functools.partialmethod(lambda *_: None)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", PAGE_PORT), Page)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    profile = tempfile.mkdtemp()
    # The flag answers Chrome's own "use your camera?" question. The camera itself is real.
    chrome = subprocess.Popen(
        [str(CHROME), "--headless=new", "--use-fake-ui-for-media-stream", "--no-first-run",
         f"--user-data-dir={profile}", f"http://127.0.0.1:{PAGE_PORT}/"]
    )
    try:
        if not done.wait(60):
            raise SystemExit("FAILED: Chrome did not answer")
    finally:
        chrome.kill()
        server.shutdown()
        shutil.rmtree(profile, ignore_errors=True)
    return result


def preview_jpeg() -> bytes:
    """What the control panel shows right now."""
    from websockets.sync.client import connect

    with connect(f"ws://127.0.0.1:{PORT}/ws/preview?frames=1", max_size=None) as feed:
        while True:
            if jpeg := json.loads(feed.recv(timeout=10)).get("frame_jpeg"):
                return base64.b64decode(jpeg.split(",")[-1])


def main() -> int:
    import cv2
    import numpy as np

    app = subprocess.Popen(
        [sys.argv[1], "--source", "synthetic", "--background", "capture", "--port", str(PORT), "--no-audio", "--no-hotkeys"]
    )
    try:
        wait_for("the app runs without OBS", lambda: state()["pacer"]["running"], 60)
        problem = wait_for("it says what is missing", lambda: state()["virtualcam"]["problem"], 10)
        print("   ", problem)
        subprocess.run(["choco", "install", "obs-studio", "-y", "--no-progress", "--limit-output"], check=True)
        wait_for("it connected by itself", lambda: state()["virtualcam"]["problem"] is None, 30)
        wait_for("frames are going out", lambda: state()["virtualcam"]["frames_sent"] > 60, 20)
        gestures = state()["triggers"]["gestures"]
        print("    gestures:", gestures)
        if not gestures["listening"] or gestures["error"]:
            raise SystemExit("FAILED: hand gestures are not running")

        seen = see_in_chrome()
        print("    Chrome's cameras:", seen.get("cameras"), seen.get("size"), seen.get("error"))
        if "picture" not in seen:
            raise SystemExit("FAILED: Chrome could not open the OBS Virtual Camera")
        data = base64.b64decode(seen["picture"].split(",")[1])
        Path("seen-by-chrome.png").write_bytes(data)
        picture = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        sent = cv2.imdecode(np.frombuffer(preview_jpeg(), np.uint8), cv2.IMREAD_COLOR)
        small = [cv2.resize(p, (64, 36), interpolation=cv2.INTER_AREA).astype(float) for p in (picture, sent)]
        apart = float(np.abs(small[0] - small[1]).mean())
        print(f"    difference from the picture Dustout sent: {apart:.1f} of 255")
        if apart > 12:
            raise SystemExit("FAILED: Chrome shows a different picture")
        print("OK: Chrome shows Dustout's picture")
    finally:
        app.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
