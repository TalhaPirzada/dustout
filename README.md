# Dustout

**Vanish from video calls in a cloud of dust.**

![A cartoon person at a desk crumbles into dust that blows to the right, leaving the empty room](artifacts/e2e_strips/s3_style_wind_right.png)

Dustout is a virtual webcam for Zoom, Google Meet, Teams and any other video app. It shows
your real camera until you trigger it with a **hand gesture**, a **finger snap**, a **global
hotkey**, or a **button in the control panel**. Then you dissolve into drifting dust and the meeting sees the
room without you. By default the room **stays live**: Dustout finds you in every frame and
removes only you, so there is nothing to capture first. You can also show a **picture of your
choice** instead.

It runs entirely on your machine. No video or audio is recorded or sent anywhere. The only
picture it keeps is your room without you in it (`~/.dustout/room.png`), so it looks right
from the start next time. Delete that file whenever you like.

- Five dust styles: slow cinematic drift (default), wind right, wind left, rising upward, outward explosion.
- Hands-only control: hold up an open palm ✋ to disappear, 🤙 to come back.
- Eleven live controls: duration, density, particle size, wind direction and strength, turbulence, spread, fade, snap sensitivity, snap on/off, gestures on/off.
- Three backgrounds: **Live room** (no setup, the room keeps moving), **My image** (any picture you upload) or **Room photo** (a captured photo of the empty room).
- Instant **Invisible** (show the room without you right away) and **Privacy shutter** (a static card) modes.
- Once you've disappeared, the effect stops reading the camera, so a glitch can't flash your face to the meeting. (Gesture detection still looks for your hand, on your computer only.)
- Quality lowers automatically on slower computers to keep 30 fps.

---

## How it works, in one picture

```
webcam ──► Dustout (finds you, dissolves you, paints the empty room) ──► OBS Virtual Camera ──► Zoom / Meet / Teams
               ▲
   hand gesture · snap · hotkey · browser control panel
```

Dustout doesn't create a camera device itself. It sends frames into the **OBS Virtual
Camera**, which OBS Studio installs. You select that camera in your meeting app.

For the technical design, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Get the app

Download the Mac or Windows app from the [latest release](../../releases/latest), or build it
yourself:

| | Build it with | You get |
|---|---|---|
| **Mac** (Apple silicon, macOS 14+) | `bash scripts/package_mac.sh` | `dist/Dustout-<version>-mac-arm64.dmg`: open it and drag Dustout to Applications |
| **Windows** (10/11, 64-bit) | `powershell -ExecutionPolicy Bypass -File scripts\package_windows.ps1` | `dist\Dustout-<version>-windows-x64.zip`: unzip it and run `Dustout.exe` |

Each app has to be built on its own system. The GitHub workflow **Build apps**
(`.github/workflows/build-apps.yml`) builds both on GitHub's machines, so you don't need a
Windows PC. Pushing a version tag such as `v0.1.0` also publishes both as a release. Every build starts the finished app once and fails if it doesn't work.

The app opens the control panel in its own window. Closing the window turns the camera off.
People who use the app don't need Python, but they do need **OBS Studio 30+** for its virtual
camera (install step 3 below).

The apps aren't signed with a paid developer certificate, so the first start needs an extra step:

- **Mac:** drag Dustout to Applications and open it. When macOS says "Dustout" Not Opened, click
  **Done** (not **Move to Bin**). Then go to System Settings → Privacy & Security, scroll down to
  Security and click **Open Anyway**.
- **Windows:** in the SmartScreen message, choose **More info → Run anyway**.

If the app doesn't start, look in `~/.dustout/dustout.log`.

---

## How to use it

**Once, to set up**

1. Install [OBS Studio](https://obsproject.com) 30 or later, open it and click **Start Virtual Camera**. On a Mac, approve the camera extension when macOS asks. Then quit OBS.
2. Open Dustout, and allow the camera and microphone.
3. Choose your webcam under **Camera**.
4. Step out of view for about 3 seconds, so Dustout learns the room behind you.

**In every call**

1. Open Dustout first and leave it open. Closing it turns the camera off.
2. In Zoom, Meet or Teams, choose **OBS Virtual Camera** as your camera.
3. Disappear and come back in any of these ways:

| | Disappear | Come back |
|---|---|---|
| **Button** | Disintegrate | Restore |
| **Mac shortcut** | Cmd+Shift+D | Cmd+Shift+R |
| **Windows shortcut** | Ctrl+Shift+D | Ctrl+Shift+R |
| **Finger snap** | Snap near the microphone | |
| **Hand sign** | Hold ✋ still for a second | Hold 🤙 for a second |

**Need to hide right now?** **Invisible** removes you without the effect. **Privacy shutter** covers the whole picture with a card, which is the safest choice.

Try it alone in a test meeting before you use it in a real one.

The same steps are in the app under **How to use**. [Use it](#use-it) explains every option.

---

The rest of this page is about running Dustout from its source code.

## Requirements

| | macOS (13+) | Windows (10/11, 64-bit) |
|---|---|---|
| Python | 3.14 | 3.14 (64-bit) |
| Compiler | Xcode Command Line Tools (`xcode-select --install`) | Visual Studio 2022 Build Tools, "Desktop development with C++" |
| Build tool | CMake 3.20+ (`brew install cmake`; Ninja optional) | CMake 3.20+ (`winget install Kitware.CMake`) |
| Virtual camera | OBS Studio 30+ | OBS Studio 30+ |

Windows users: follow [`docs/WINDOWS_SETUP.md`](docs/WINDOWS_SETUP.md). The rest of this README shows macOS commands.

---

## Install (macOS)

**1. Create a virtual environment and install Dustout**

```bash
python3.14 -m venv .venv
```

```bash
.venv/bin/python -m pip install -e ".[dev]"
```

**2. Build the native libraries** (the C++ particle engine, plus the macOS helpers for the microphone, hotkeys, segmentation and hand gestures)

```bash
bash scripts/build_native.sh
```

```bash
bash native/platform/triggers/build_triggers.sh
```

```bash
bash native/platform/vision/build_vision.sh
```

The libraries land in `build/native/`. Dustout finds them there automatically.

**3. Set up the OBS Virtual Camera**

1. Install OBS Studio: `brew install --cask obs`, or download it from obsproject.com.
2. Open OBS once and click **Start Virtual Camera**. macOS asks you to allow the OBS camera
   extension: approve it in **System Settings → General → Login Items & Extensions → Camera
   Extensions**. You can quit OBS afterwards; Dustout doesn't need it running.
3. Install the Python package that writes to the virtual camera:

```bash
.venv/bin/python -m pip install pyvirtualcam
```

**4. Check that everything is found**

```bash
.venv/bin/python -m dustout.app --check
```

This prints JSON diagnostics. Look for:

- `native_engine` shows an ABI version (not an error).
- `hand_gestures.available` is `true`.
- `camera.state` is `granted` (or `not_determined` before the first run).
- `virtualcam.obs_mac` contains `ready=True`. If not, its `limitation_reason` says exactly what's missing.

---

## Use it

### 1. Start Dustout

```bash
.venv/bin/python -m dustout.app
```

Open the control panel at **http://127.0.0.1:8765/**.

The first time, macOS asks for **Camera** and **Microphone** access for your terminal (or
Python). Allow both. Without the microphone, everything except snap detection still works.

### 2. Choose your webcam

If you have more than one camera, choose it under **Camera** in the control panel. You can switch
at any time, and Dustout remembers your choice. **Automatic** prefers a real webcam over a phone,
and a phone over another app's virtual camera. The OBS Virtual Camera isn't listed, because that's
where Dustout sends its own picture.

### 3. Pick the camera in your meeting app

In Zoom / Meet / Teams video settings, choose **OBS Virtual Camera**. You should see yourself,
live. Don't choose your webcam there: Dustout is using it, and on Windows the meeting app then says
that another app is using the camera.

### 4. Choose what's behind you

The control panel's **Behind you** box has three choices:

| Choice | What the meeting sees after you vanish | Setup |
|---|---|---|
| **Live room** (default) | Your real room, still live (a pet or a clock keeps moving). Only you are removed. | None. |
| **My image** | A picture you pick: an office, a beach, a logo. It fades in as you dissolve. | Click **Choose image…**. The picture is cropped to fill the frame and kept in `~/.dustout/background.png` for next time. |
| **Room photo** | A still photo of your empty room. | Step out of view and click **Capture empty room**. |

How **Live room** works: a person-detection model finds you in every frame. Where you are, it
fills in the part of the room it saw when you weren't standing there. The longer Dustout
runs, and the more you move, the more of the room it has seen. While much of it is still
unseen, the whole room is softly out of focus, so nothing gives away where you sit.

For a sharp picture, **step out of view for about 3 seconds**. The panel shows how much of the
room has been seen. You only need to do this once: Dustout remembers the room, adapts it to
the light, and learns it again if the camera has moved.

Live room and My image need person detection: built in on macOS (Apple Vision). On Windows,
the packaged app includes a model; from source, run `python scripts/get_models.py` and
`pip install onnxruntime`. Without it, only Room photo is offered.

> **Privacy note.** In **Live room** mode, the meeting still sees live camera pixels everywhere
> except where you were detected. If the model misses part of you (an arm at the frame edge,
> unusual lighting), that part can show. When you must not be seen at all, use **Room photo**,
> **My image**, or the **Privacy shutter**. Those never show live video once you've vanished.

If you trigger before a background is ready (no photo captured, or Live room has not seen a
frame yet), Dustout shows the privacy shutter card instead, so you're never left visible by
accident.

### 5. Disappear and come back

| Action | Hand gesture | Snap | macOS hotkey | Windows hotkey | Control panel |
|---|---|---|---|---|---|
| Dissolve into dust | Hold an open palm ✋ still for about 1 s | Snap your fingers | Cmd+Shift+D | Ctrl+Shift+D | **Disintegrate** |
| Come back (live camera) | Hold 🤙 for about 1 s | | Cmd+Shift+R | Ctrl+Shift+R | **Restore** |
| Instantly invisible | | | Cmd+Shift+I | Ctrl+Shift+I | **Invisible** |
| Privacy shutter card | | | Cmd+Shift+P | Ctrl+Shift+P | **Privacy shutter** |

**Hand gestures.** Face the camera with your whole hand in view. ✋ is all five fingers
spread and pointing up; 🤙 is thumb and little finger out with the other three curled. The bar
under the preview fills while a gesture is held. Waving doesn't count, because the palm must be
still. Lower your hand between gestures. 🤙 also brings you back from **Invisible**, but not
from a **Privacy shutter** you turned on yourself: lift that with the hotkey or **Restore**.
Thumbs up and ✌️ are not used because macOS can answer them with its own video effects.

Hotkeys work while Zoom or any other app is in front. On macOS they need Dustout to run
in your normal logged-in desktop session (not over SSH). If they don't fire, allow your
terminal under System Settings → Privacy & Security → **Input Monitoring**.

### 6. Tune the effect

Use the panel on the right of the control page. Changes apply immediately.

| Control | Range | What it changes |
|---|---|---|
| Style | 5 presets | Direction and character of the dust |
| Duration | 0.5–8 s | How long the dissolve takes |
| Particle density | 0.1–1 | How much dust you turn into |
| Particle size | 1–12 px | Size of each speck |
| Wind direction | 0–360° | 0 = right, 90 = down, 180 = left, 270 = up |
| Wind intensity | 0–2 | How strongly the wind carries the dust |
| Turbulence | 0–2 | Random swirling |
| Spread | 0.1–1 | Low: crumble from your outline inward. High: holes appear everywhere at once |
| Fade | 0.3–5 s | How long the dust lingers |
| Snap sensitivity | 0–1 | Higher = quieter snaps count; lower = fewer false triggers |
| Trigger on finger snap | on / off | Turn snap detection off in noisy rooms |
| Hand gestures | on / off | Turn off if you talk with your hands and it triggers by mistake |

Stop Dustout with **Ctrl+C** in the terminal.

---

## Command-line options

```bash
.venv/bin/python -m dustout.app --help
```

| Flag | Default | Meaning |
|---|---|---|
| `--source camera\|synthetic` | `camera` | `synthetic` uses a generated test person, so you need no webcam |
| `--sink auto\|obs_mac\|win_vcam\|loopback\|recorder` | `auto` | Where frames go. `auto` uses the OBS camera, and keeps trying while it's missing or busy. `loopback` keeps the picture in memory (no app will see it) |
| `--background live\|image\|capture` | `live` | What replaces you: the live room, your picture, or a captured photo |
| `--background-image PATH` | | Use this picture (PNG/JPEG/WebP). Implies `--background image` |
| `--width`, `--height`, `--fps` | `1280`, `720`, `30` | Output size and frame rate |
| `--host`, `--port` | `127.0.0.1`, `8765` | Control panel address. Keep `127.0.0.1` so only your computer can reach it |
| `--no-audio` | off | Disable the microphone and snap detection |
| `--no-hotkeys` | off | Disable global hotkeys |
| `--no-gestures` | off | Disable hand gestures |
| `--check` | | Print diagnostics and exit |
| `--version` | | Print the version |

Try the whole thing without a camera or OBS:

```bash
.venv/bin/python -m dustout.app --source synthetic --sink loopback --no-audio --no-hotkeys
```

---

## Control it from scripts (HTTP API)

The control panel uses a small local API, which you can also call yourself, for example from
a Stream Deck or a shell alias. Interactive API docs are at **http://127.0.0.1:8765/docs**.

| Method and path | Body | Does |
|---|---|---|
| `GET /api/state` | | Current mode, settings, particle stats, permissions, virtual camera stats |
| `GET /api/cameras` | | Cameras you can choose, the chosen one and the one in use |
| `POST /api/camera` | `{"id": "…"}` from `/api/cameras`, or `{"id": null}` for automatic | Switch camera (409 if it isn't connected or can't be opened) |
| `POST /api/background` | `{"mode": "live"}`, `{"mode": "image"}` or `{"mode": "capture"}` | Choose the background (409 if not available, e.g. no image uploaded yet) |
| `POST /api/background/image` | the raw image file (max 25 MB) | Upload a background picture and switch to it (422 if it isn't an image) |
| `POST /api/clean-plate` | | Capture the empty room photo (switches to `capture`) |
| `POST /api/trigger` | | Start dissolving |
| `POST /api/restore` | | Back to live |
| `POST /api/override` | `{"mode": "invisible"}`, `{"mode": "privacy_shutter"}` or `{"mode": null}` | Switch overrides |
| `POST /api/config` | any subset of the controls, e.g. `{"style": "rising_upward", "effect_duration": 1.5}` | Change settings (422 if a value is out of range) |
| `WebSocket /ws/preview` | | Pushes state on every change; add `?frames=1` for JPEG previews |

```bash
curl -X POST http://127.0.0.1:8765/api/trigger
```

```bash
curl -X POST http://127.0.0.1:8765/api/config -H 'Content-Type: application/json' -d '{"style": "wind_right", "effect_duration": 1.2}'
```

```bash
curl -X POST http://127.0.0.1:8765/api/background/image --data-binary @beach.jpg
```

Style names: `slow_cinematic_drift`, `wind_right`, `wind_left`, `rising_upward`, `outward_explosion`.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| The picture shows another app's message, such as "Please start Iriun Webcam" | Dustout is using that app's virtual camera. Open the app, or connect a webcam and choose it under **Camera**. |
| Meeting app says another app is using the camera | Your webcam is chosen there, and Dustout is already using it. Choose **OBS Virtual Camera** instead. If it isn't in the list, install OBS Studio, then restart the meeting app or browser. |
| Meeting app has no "OBS Virtual Camera" | Approve the OBS camera extension (install step 3), then restart the meeting app. |
| Control panel says meeting apps can't see Dustout yet | Do what the message says: install OBS Studio, or click **Stop Virtual Camera** in OBS. Dustout then connects by itself. If it doesn't, run `--check` and read `limitation_reason` under `virtualcam`. |
| Control panel says "Microphone permission is denied" | Allow your terminal under System Settings → Privacy & Security → Microphone, then restart. Hotkeys and buttons work meanwhile. |
| Snap doesn't trigger | Raise snap sensitivity, snap closer to the mic, and check snap is enabled. |
| Snap triggers by itself | Lower snap sensitivity, or turn snap off and use the hotkey. |
| A gesture isn't recognized | Keep the whole hand, wrist included, in view and evenly lit, a bit away from your face. Hold it until the bar fills, then lower it before the next one. The first gesture after starting can take several seconds while the hand model loads. |
| Control panel says the Vision library is too old or missing | Run `bash native/platform/vision/build_vision.sh` and restart. |
| Live room is out of focus, or has a soft patch where you sit | That part of the room was never seen. Step out of view for about 3 seconds. |
| Live room shows something that is no longer there | It was moved while hidden behind you. Step aside briefly, and that part is learned again. |
| Live room: part of you stays visible | Better, even lighting helps the detector. For guaranteed privacy use My image, Room photo or the privacy shutter. |
| "Live room" and "My image" are greyed out | No person-detection model is available (Windows without an ONNX model). Run `python scripts/get_models.py`, or use Room photo. |
| Room photo: parts of the room dissolve, or bits of you stay | Recapture the empty room with nothing else moved, and keep lighting steady. |
| Dissolve looks choppy | Use `--width 960 --height 540`, lower particle density, or close other heavy apps. Quality also lowers itself automatically. |
| `native_engine` error in `--check` | Re-run `bash scripts/build_native.sh`. To use a library elsewhere, set `DUSTOUT_ENGINE_LIB` to its path. |
| A hotkey doesn't work | Another app owns that shortcut. The control panel's status lists hotkeys it couldn't register. |

Environment variables (optional): `DUSTOUT_ENGINE_LIB`, `DUSTOUT_TRIGGERS_LIB` and
`DUSTOUT_VISION_LIB` point at native libraries in non-standard places, and
`DUSTOUT_PERSON_MODEL` at another ONNX person model.
`DUSTOUT_SEGMENTER` chooses the segmentation backend (`background_ref` by default; also
`vision`, `onnx` or `auto`).

---

## For developers

### Run the tests

```bash
.venv/bin/python -m pytest -q
```

The full suite (424 tests) takes about 5 minutes and needs no camera, microphone or OBS:
everything uses generated video and audio. For quick feedback, run the unit tests:

```bash
.venv/bin/python -m pytest tests/unit -q
```

Tests are tiered: `tests/unit` (single classes), then `tests/e2e` tier 1 (features), tier 2
(edge cases), tier 3 (feature pairs) and tier 4 (full scenarios such as a 30-second snap
session). Speed benchmarks inside the suite can be flaky on a busy machine.

### Project layout

```
src/dustout/
  core/          settings, state machine, clocks, seeded RNG, bridge to the C++ engine
  pipeline/      camera sources, ring buffer, empty-room capture, 30 fps output pacer
  segmentation/  finding the person (background difference, Apple Vision, ONNX)
  particles/     the dust effect and automatic quality tiers
  audio/         microphone streams and finger-snap detection
  gestures/      hand detection (Apple Vision, or ONNX models on Windows) and held-gesture recognition
  triggers/      trigger bus, global hotkeys, OS permission checks
  virtualcam/    OBS virtual camera (macOS/Windows) and test sinks
  app/           runtime wiring, FastAPI control panel and API, command line, desktop window
native/          C/C++ engine (gf_engine) and macOS/Windows helper libraries
scripts/         native build scripts and app packaging for macOS and Windows
packaging/       app icon, PyInstaller recipe and pinned packages for the desktop apps
docs/            architecture, Windows setup
tests/           unit and end-to-end tests with generated fixtures
```

The particle effect exists twice, in Python (`src/dustout/particles/engine.py`, used by
the app) and in C++ (`native/engine/src/engine_api.cpp`, a stable C ABI). If you change a
constant in one, change it in the other, then rebuild with `scripts/build_native.sh`.

### Known limitations

- Hand gestures are tested with drawn hands, simulated movement and still photos of real hands,
  not with recordings of real people.
- Particles render on the CPU. The engine reports the CPU backend; Metal and OpenGL backends
  are not written yet (CMake picks them up automatically if added).
- In Room photo mode, segmentation compares against the empty-room photo, so moving furniture
  or big lighting changes after capture reduce accuracy. Recapture, or use the Vision/ONNX backends.
- Live room can only show what the camera has seen. Until you have stepped aside once, the
  room is out of focus.
- The packaged apps aren't signed or notarised, and the Mac app is for Apple silicon only.
- Tested on macOS with synthetic camera and audio input. Real-device and Windows runs have
  not been verified by the automated tests.

## Licence

The source code is under the [MIT licence](LICENSE).

The built apps also contain other people's packages, and each one's licence is included inside
the app. One of them, [pyvirtualcam](https://github.com/letmaik/pyvirtualcam), is under the GNU
GPL version 2, so the built apps as a whole are shared under the GPLv2. Their source code is
this repository plus the package versions listed in `packaging/requirements.txt`.
