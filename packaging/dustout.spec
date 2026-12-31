# PyInstaller recipe for both systems. Use scripts/package_mac.sh or scripts/package_windows.ps1.
import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules, copy_metadata

ROOT = Path(SPECPATH).parent
NATIVE = Path(os.environ["DUSTOUT_NATIVE_DIR"])  # where the build script put the libraries
sys.path.insert(0, str(ROOT / "src"))
from dustout import __version__

MAC = sys.platform == "darwin"
names = (
    ["libgf_engine.dylib", "libgf_triggers.dylib", "libgf_vision.dylib"]
    if MAC
    else ["gf_engine.dll", "gf_triggers.dll"]
)
datas = [
    (str(ROOT / "src/dustout/app/static/index.html"), "dustout/app/static"),
    (str(ROOT / "LICENSE"), "."),
]
# Package metadata holds each bundled package's licence, which has to travel with the app.
bundled = ["pyvirtualcam", "pywebview", "numpy", "opencv-python-headless", "pillow"]
bundled += ["fastapi", "uvicorn", "websockets", "pydantic"] + ([] if MAC else ["onnxruntime"])
for package in bundled:
    datas += copy_metadata(package, recursive=True)
model = ROOT / "models" / "person.onnx"
hidden = collect_submodules("dustout") + collect_submodules("pyvirtualcam")
if not MAC:  # macOS has person detection built in
    if not model.is_file():
        raise SystemExit("models/person.onnx is missing: run scripts/get_person_model.py first")
    datas.append((str(model), "models"))
    hidden.append("onnxruntime")

a = Analysis(
    [str(ROOT / "packaging" / "launch.py")],
    pathex=[str(ROOT / "src")],
    binaries=[(str(NATIVE / name), "native") for name in names],
    datas=datas,
    hiddenimports=hidden,
    excludes=["tkinter", "scipy", "pytest", "matplotlib", "PIL.ImageTk", "IPython"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    exclude_binaries=True,
    name="Dustout",
    console=False,
    upx=False,
    icon=str(ROOT / "packaging" / ("Dustout.icns" if MAC else "Dustout.ico")),
)
files = COLLECT(exe, a.binaries, a.datas, name="Dustout", upx=False)
if MAC:
    app = BUNDLE(
        files,
        name="Dustout.app",
        icon=str(ROOT / "packaging" / "Dustout.icns"),
        bundle_identifier="app.dustout.desktop",
        version=__version__,
        info_plist={
            "NSCameraUsageDescription": "Dustout shows your camera with you removed or turned to dust.",
            "NSMicrophoneUsageDescription": "Dustout listens for a finger snap. Sound never leaves your Mac.",
            "NSAppTransportSecurity": {"NSAllowsLocalNetworking": True},
            "LSMinimumSystemVersion": os.environ["MACOSX_DEPLOYMENT_TARGET"],
            "LSApplicationCategoryType": "public.app-category.video",
            "NSHighResolutionCapable": True,
        },
    )
