#!/usr/bin/env bash
# Build dist/Dustout.app and dist/Dustout-<version>-mac-<chip>.dmg.
# Needs Xcode command line tools, CMake and uv. Runs for the chip of this Mac only.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${ROOT}/build/app"
OUT="${ROOT}/dist"
export MACOSX_DEPLOYMENT_TARGET=14.0 # the oldest macOS that numpy's fast build supports
mkdir -p "${WORK}" "${OUT}"

echo "== Native libraries"
# Built apart from build/native, so a running copy of Dustout isn't disturbed.
export DUSTOUT_NATIVE_DIR="${WORK}/native/out"
BUILD_DIR="${WORK}/native/engine" bash "${ROOT}/scripts/build_native.sh" >/dev/null & engine=$!
BUILD_DIR="${WORK}/native/triggers" bash "${ROOT}/native/platform/triggers/build_triggers.sh" >/dev/null & triggers=$!
BUILD_DIR="${WORK}/native/vision" OUT_DIR="${DUSTOUT_NATIVE_DIR}" bash "${ROOT}/native/platform/vision/build_vision.sh" >/dev/null & vision=$!
wait "${engine}"
wait "${triggers}"
wait "${vision}"
cp -f "${WORK}/native/engine/libgf_engine.dylib" "${WORK}/native/triggers/libgf_triggers.dylib" "${DUSTOUT_NATIVE_DIR}/"

echo "== Python packages"
[[ -x "${WORK}/venv/bin/python" ]] || uv venv -q --python 3.14 "${WORK}/venv"
uv pip install -q --python "${WORK}/venv/bin/python" -r "${ROOT}/packaging/requirements.txt"

echo "== App"
"${WORK}/venv/bin/python" -m PyInstaller --noconfirm --clean --log-level WARN \
    --workpath "${WORK}/pyinstaller" --distpath "${WORK}/dist" "${ROOT}/packaging/dustout.spec"
APP="${WORK}/dist/Dustout.app"
codesign --verify --deep --strict "${APP}"

echo "== Self-test"
REPORT="${WORK}/self-test.json"
if ! "${APP}/Contents/MacOS/Dustout" --self-test "${REPORT}"; then
    cat "${REPORT}"
    echo "The built app does not work, see above." >&2
    exit 1
fi

echo "== Disk image"
VERSION="$(/usr/libexec/PlistBuddy -c 'Print CFBundleShortVersionString' "${APP}/Contents/Info.plist")"
DMG="${OUT}/Dustout-${VERSION}-mac-$(uname -m).dmg"
STAGE="$(mktemp -d "${WORK}/stage.XXXXXX")"
trap 'rm -rf "${STAGE}"' EXIT
ditto "${APP}" "${STAGE}/Dustout.app"
ln -s /Applications "${STAGE}/Applications"
hdiutil create -quiet -ov -volname Dustout -srcfolder "${STAGE}" -format ULFO "${DMG}"
echo "Done: ${DMG} ($(du -h "${DMG}" | cut -f1 | tr -d ' '))"
