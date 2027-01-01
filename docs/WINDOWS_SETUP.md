# Dustout on Windows

Dustout runs on Windows 10 (21H2+) and Windows 11, 64-bit. The Python pipeline is the
same as on macOS. The platform-specific pieces are listed below, each with what it needs.

| Piece | Windows implementation |
|---|---|
| Camera input | OpenCV `VideoCapture` with the DirectShow backend (`CAP_DSHOW`), falling back to Media Foundation (`CAP_MSMF`) |
| Virtual camera output | OBS Studio's DirectShow virtual camera, driven through `pyvirtualcam` (`WinVirtualCamSink`) |
| Snap detection (microphone) | Shared-mode WASAPI capture (`WinWasapiAudioStream`), never exclusive mode, so Zoom/Teams keep the mic |
| Hand gestures | MediaPipe's palm and hand models, run with ONNX Runtime (`OnnxHandPoseDetector`) |
| Global hotkeys | Win32 `RegisterHotKey` on a dedicated message-loop thread (`WinHotkeyManager`) |
| Particle engine | `gf_engine.dll` (CPU simulation); OpenGL is the planned GPU tier on Windows, Metal is macOS-only |

## Build the app

This makes `dist\Dustout-<version>-windows-x64.zip`, which runs on PCs without Python:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\package_windows.ps1
```

It needs the first three prerequisites below, and downloads the Python packages and 8.5 MB of
detection models. No Windows PC? Run the **Build apps** workflow on GitHub. PCs that use
the app need OBS Studio, and the WebView2 runtime that comes with Windows 11 and current
Windows 10. Without WebView2, the control panel opens in the browser.

The rest of this page is about running Dustout from its source code.

## 1. Prerequisites

1. **Python 3.14 (64-bit)** from python.org. Tick "Add python.exe to PATH".
2. **Visual Studio 2022 Build Tools** with the "Desktop development with C++" workload
   (MSVC v143 and the Windows 11 SDK).
3. **CMake 3.20+**: `winget install Kitware.CMake`. Ninja is optional.
4. **OBS Studio 30+**: `winget install OBSProject.OBSStudio`. Its installer registers the
   "OBS Virtual Camera" DirectShow filter that Dustout writes to. You don't need to
   keep OBS open. Open it once and click *Start Virtual Camera* so the filter is
   registered for your user.

## 2. Install

```powershell
git clone <repo> dustout; cd dustout
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]" pyvirtualcam onnxruntime
.venv\Scripts\python.exe scripts\get_models.py
powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1
```

`build_windows.ps1` builds `build\native\gf_engine.dll` and
`build\native\triggers\gf_triggers.dll` with CMake, then runs an ABI smoke test. To use a
DLL from somewhere else, set `DUSTOUT_ENGINE_LIB` / `DUSTOUT_TRIGGERS_LIB`.

## 3. Privacy settings

Open *Settings → Privacy & security*:

- **Camera**: turn on "Let desktop apps access your camera".
- **Microphone**: turn on "Let desktop apps access your microphone". If it is off,
  Dustout keeps running. Snap detection is disabled and the control panel says so, while
  hotkeys and the UI buttons keep working.

## 4. Run

```powershell
.venv\Scripts\python.exe -m dustout.app --check   # diagnostics as JSON
.venv\Scripts\python.exe -m dustout.app           # camera -> OBS Virtual Camera
```

Open <http://127.0.0.1:8765/>. Step out of view for about 3 seconds so Dustout can learn the
room, then sit back down. In Zoom, Teams or Meet, pick **OBS Virtual Camera** as your camera.

Default hotkeys (`RegisterHotKey`, system-wide):

| Action | Shortcut |
|---|---|
| Disintegrate | Ctrl+Shift+D |
| Restore | Ctrl+Shift+R |
| Invisible | Ctrl+Shift+I |
| Privacy shutter | Ctrl+Shift+P |

If another app already owns a combination, `RegisterHotKey` fails for that one action. The
failure shows in `/api/state` under `triggers`, and the UI buttons still work.

## 5. Troubleshooting

- **"OBS Virtual Camera" missing in Zoom**: restart the meeting app after installing OBS.
  `python -m dustout.app --check` shows whether the DirectShow filter CLSID is registered.
- **The meeting app says another app is using the camera**: your webcam is chosen there, and Dustout
  is already using it. Choose **OBS Virtual Camera** instead.
- **The control panel says meeting apps can't see Dustout yet**: OBS isn't installed, or OBS is using
  its virtual camera itself. In OBS click *Stop Virtual Camera*. Dustout tries again every 3 seconds.
- **Black or frozen camera**: another app may hold the webcam exclusively. Close it, or pass
  `--source synthetic` to test the pipeline without a camera.
- **Camera opens slowly**: some drivers are slow with DirectShow. Dustout falls back to
  Media Foundation automatically if DirectShow can't open the device.
- **Snap never triggers**: check the microphone privacy toggle and that WASAPI sees a capture
  device (Sound settings → Input). Raise *Snap sensitivity* in the control panel.
- **Low FPS**: the engine lowers its particle budget (HIGH → MEDIUM → LOW) automatically. Try
  `--width 960 --height 540`.
- **No GPU path yet**: on Windows `gf_engine` reports the CPU backend. An OpenGL compute/point-sprite
  backend can be added as `native/engine/src/gl_backend.cpp`; CMake picks it up automatically.
