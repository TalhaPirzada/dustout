# Dustout: architecture

Dustout is a virtual camera. It reads your webcam, and when you snap your fingers (or
hold up a hand, press a hotkey, or click a button) it dissolves you into dust and leaves the empty room.
Meeting apps only ever see the virtual camera's output.

```
 webcam ──► FrameSource ──► FrameRingBuffer ──► OutputPacer (fixed 30 fps) ──► VirtualCameraSink ──► Zoom/Meet/Teams
                                                   │  ▲
                                 ModeStateMachine ─┘  │ renderer(ctx)
                                       ▲              │
   mic ─► AudioInputStream ─► SnapDetector ─┐   ForegroundSegmenter ─► ParticleEngine
   camera tap ─► GestureWorker ────────────┤
   hotkeys ─► HotkeyManager ───────────────┼─► TriggerBus                   (Python or gf_engine)
   browser ─► FastAPI /api/* ──────────────┘
```

## Packages (`src/dustout`)

| Package | Responsibility |
|---|---|
| `core` | `EffectConfig` (11 validated controls plus style presets), `ModeStateMachine`, clocks, seeded RNG, and the ctypes bridge to `gf_engine` |
| `pipeline` | Camera / synthetic / fixture `FrameSource`s, `FrameRingBuffer` + `CapturePump`, `CleanPlateManager` (empty-room reference), `OutputPacer`, privacy-shutter card |
| `segmentation` | `ForegroundSegmenter` (default: background-difference against the clean plate; Apple Vision and MediaPipe backends via `SegmenterRouter`), which outputs a soft mask and an edge-distance map |
| `particles` | `ParticleEngine` (the dust effect) and `HardwareDegradationMonitor` (quality tiers) |
| `audio` | Shared-mode mic streams (CoreAudio / WASAPI / fixtures) and the `SnapDetector` transient classifier |
| `gestures` | `MacHandPoseDetector` (Apple Vision landmarks) or, on Windows, `OnnxHandPoseDetector` (MediaPipe models), `GestureRecognizer` (which gesture, held how long) and `GestureWorker` |
| `triggers` | `TriggerBus` (single entry point for snap/gesture/hotkey/UI/API), global hotkeys, OS permission probes |
| `virtualcam` | `VirtualCameraSink` implementations: OBS (macOS/Windows), loopback, recorder |
| `app` | `DustoutRuntime` (wires everything), the FastAPI control plane, the CLI, and `desktop.py` (the packaged app: the panel in a pywebview window) |

## Modes

`live → disintegrating → disintegrated`. Restore always returns to `live`. Two overrides
can be set at any time: `invisible` (show the clean plate) and `privacy_shutter` (a static
card). A trigger with no clean plate goes straight to `privacy_shutter`, so the user never
stays visible when they asked to disappear.

**Zero-leakage rule:** once the effect has finished, `ModeStateMachine.allow_live_frame_read`
returns false, and neither the Python engine nor `gf_engine` touches the live frame. The output
is built from the clean plate only. The same holds in `invisible` and `privacy_shutter`.

## Backgrounds (what replaces the user)

The clean plate is whatever the meeting sees where the user was. `DustoutRuntime` has
three ways to produce it (`background` in `create_app`, `--background` in the CLI, `POST
/api/background`):

| Mode | Clean plate | Mask for the dust effect |
|---|---|---|
| `live` (CLI default) | Published continuously by `LiveBackgroundWorker`: the live frame with the person replaced by a learned room model | Person model (`worker.latest_mask()`) |
| `image` | The uploaded picture, cover-fitted (`fit_image_to_frame`). It cross-fades in over the room while the user dissolves | Person model |
| `capture` (`create_app` default) | Averaged photo of the empty room (`POST /api/clean-plate`) | `ForegroundSegmenter` difference against the plate |

`pipeline/live_background.py`: `TapFrameSource` wraps the camera source, so the worker thread
sees every captured frame without consuming the ring buffer. `LiveBackgroundModel` segments a
640-wide copy (Apple Vision on macOS, ONNX otherwise), thresholds, dilates and unions the last
few masks, then feathers them into a coverage map. Everything below a detected person counts as
that person, because dark clothes low in the picture are what detection misses most. The
composite is `live·(1−coverage) + room·coverage`, where the room comes from four steps:

1. **Learn.** A pixel joins the room model after 12 clear frames in a row, a little away from
   the person, so a patch of clothing that detection misses now and then is never learned.
2. **Relight.** Hidden pixels are multiplied by the change in light measured on the visible room
   around them, so exposure changes leave no edge.
3. **Fill.** Never-seen pixels get a smooth pull-push blend of their surroundings. The picture is
   defocused towards the gap, or as a whole when more than 5 to 15% of the frame is unknown.
4. **Remember.** The model is saved to `~/.dustout/room.png` (camera source only). On the next
   start it is used once three frames in a row line up with it. If the picture shifts against the
   room (the camera moved), the room is forgotten and learned again.

Zero leakage is unchanged in `image` and `capture` modes. In `live` mode the plate itself
contains live pixels outside the person mask, so `invisible` and `disintegrated` still show
the live room. The live *read* gate still holds (the pacer and engine don't read frames), but
detection misses can expose part of the user. The README states this trade-off.

## Choosing a camera

OpenCV only knows cameras by number, and the numbers change when a camera is plugged in.
`pipeline/cameras.py` reads the same list in the same order from AVFoundation or DirectShow, so
`LiveCameraSource` can look up a saved ID each time it opens. `DustoutRuntime.set_camera` reopens
the source while the pacer keeps sending, drops the last camera's frames and learned room, and goes
back to the last camera if the new one fails. The choice is kept in `~/.dustout/settings.json`.

## Hand gestures

`GestureWorker` reads the newest frame from `TapFrameSource` about ten times a second, so it
works in every mode, including after the effect has locked out live reads. Frames go only to
hand detection and never to the output, so the zero-leakage rule is unaffected.

1. **Landmarks.** `gf_vision_detect_hands_rgb` returns 21 points per hand (about 10 ms; the
   first call loads the model and can take several seconds, on the worker thread).
2. **Shape.** `classify_hand` compares each fingertip's distance to the wrist with that of the
   finger's middle joint. Straight fingers measure about 1.3 to 1.5, curled ones 0.4 to 0.95.
   This holds for either hand, any size and most tilts.
3. **Hold.** `GestureRecognizer` fires after 0.8 s (open palm, and the hand must stay still, so
   waving is ignored) or 1.0 s ("call me"), seen in at least five frames. Detection may drop
   out for up to 0.5 s without losing the hold. It then needs 0.6 s without a gesture to re-arm.

An open palm acts only in `live`, "call me" only when hidden, so neither can toggle the wrong
way. "Call me" does not lift a privacy shutter the user chose, only the automatic one.

## The dust effect

1. **Dissolve order.** Each foreground pixel gets a threshold from its distance to the
   silhouette edge, blended with seeded, histogram-equalized coherent noise
   (`disintegration_spread`). Drift and rising styles also add a vertical sweep. A pixel
   erodes to the clean plate once `elapsed / effect_duration` passes its threshold, so you
   dissolve from the outline inward.
2. **Emission.** Pixels crossing their threshold this frame spawn particles in the pixel's
   colour. Spawn probability is density × the quality tier's budget, and pixels outside
   the mask never spawn.
3. **Motion.** Each style (`STYLE_DYNAMICS`) sets launch velocity, wind and lift
   acceleration, drag and turbulence. Screen y points down, so a wind direction of 270° is up.
4. **Fade.** Particles fade over a random fraction of `fade_duration`. All particles are gone
   by `effect_duration + 0.4 × fade_duration`, after which the output equals the clean plate.

The same algorithm is implemented in Python (`particles/engine.py`, used by the app) and in
C++ (`native/engine/src/engine_api.cpp`, the stable C ABI in `gf_engine.h`). Keep the
constants in both files in sync.

## Timing and quality

- `OutputPacer` emits on a fixed 30 fps schedule even when the camera stalls, so the virtual
  camera never disconnects (`reopen_count` and `disconnect_count` stay 0).
- First particles appear within 250 ms of a trigger. `TriggerBus` records the latency.
- `HardwareDegradationMonitor` tracks an EWMA of render time. It drops quickly to MEDIUM
  or LOW when frames run over budget, and climbs back one tier at a time.

## Control plane

`python -m dustout.app` serves a control panel at `/` and these endpoints:

| Endpoint | Purpose |
|---|---|
| `GET /api/state` | Mode, config, effect telemetry, permissions, virtual-camera stats (never audio or pixels) |
| `POST /api/config` | Partial config update; 422 on unknown keys or out-of-range values |
| `POST /api/trigger`, `/api/restore` | Start the effect / go back to live |
| `POST /api/override` | `{"mode": "invisible" \| "privacy_shutter" \| null}` |
| `GET /api/cameras`, `POST /api/camera` | List cameras / switch to one by ID (`{"id": null}` for automatic) |
| `POST /api/clean-plate` | Average recent frames into the empty-room reference |
| `WS /ws/preview` | State on every change plus a heartbeat; `?frames=1` adds JPEG previews |

`create_app()` defaults to a synthetic camera and an in-memory virtual camera, with no mic or
hotkeys, so tests and demos never touch real devices. The CLI enables the real ones.
A lazily started pipeline stops after 30 s with no requests and no preview client, and
restarts on the next control request. The CLI starts the pipeline at launch and keeps it running.

## Native code (`native/`)

- `engine/`: `gf_engine` shared library, C ABI v1.0 (36-byte config struct, 32-byte metrics struct).
- `platform/triggers/`: `gf_triggers`. Covers CoreAudio taps, Carbon hotkeys and TCC permission
  probes on macOS, and WASAPI helpers on Windows.
- `platform/vision/`: Apple Vision person segmentation and hand landmarks (macOS).

Build with `scripts/build_native.sh` (macOS) or `scripts/build_windows.ps1` (Windows).

## Packaged apps (`packaging/`)

`packaging/dustout.spec` is the PyInstaller recipe for both systems, run by
`scripts/package_mac.sh` and `scripts/package_windows.ps1`. `core/paths.py` finds the bundled
libraries and model. The app asks macOS for camera and microphone itself, opts out of App Nap so
video keeps flowing behind the meeting window, and logs to `~/.dustout/dustout.log`.
`Dustout --self-test report.json` runs the pipeline without a window; both scripts use it to
reject a build that doesn't work. If the usual port is taken by another program, the app uses a
free one. If Dustout is already running there, it shows that panel instead.
