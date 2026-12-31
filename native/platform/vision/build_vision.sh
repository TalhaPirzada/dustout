#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

if [[ -d "/opt/homebrew/bin" ]]; then
    export PATH="/opt/homebrew/bin:${PATH}"
fi
if [[ -d "/usr/local/bin" ]]; then
    export PATH="/usr/local/bin:${PATH}"
fi

if ! xcode-select -p >/dev/null 2>&1; then
    if [[ -d "/Library/Developer/CommandLineTools" ]]; then
        export DEVELOPER_DIR="/Library/Developer/CommandLineTools"
    fi
fi

CMAKE_BIN="$(command -v cmake || true)"
if [[ -z "${CMAKE_BIN}" ]]; then
    echo "Error: cmake not found in PATH (${PATH})" >&2
    exit 1
fi

NINJA_BIN="$(command -v ninja || true)"
SDK_PATH="$(xcrun --show-sdk-path)"

BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/build/vision}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/build/native}"
BUILD_TYPE="${BUILD_TYPE:-Release}"

CMAKE_ARGS=(
    -S "${SCRIPT_DIR}"
    -B "${BUILD_DIR}"
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}"
    -DCMAKE_OSX_SYSROOT="${SDK_PATH}"
)

if [[ -n "${NINJA_BIN}" ]]; then
    CMAKE_ARGS+=(-G Ninja -DCMAKE_MAKE_PROGRAM="${NINJA_BIN}")
else
    CMAKE_ARGS+=(-G "Unix Makefiles")
fi

"${CMAKE_BIN}" "${CMAKE_ARGS[@]}"
"${CMAKE_BIN}" --build "${BUILD_DIR}" --parallel

BUILT_DYLIB="${BUILD_DIR}/libgf_vision.dylib"
if [[ ! -f "${BUILT_DYLIB}" ]]; then
    echo "Error: expected Vision library not found at ${BUILT_DYLIB}" >&2
    exit 1
fi

mkdir -p "${OUT_DIR}"
cp -f "${BUILT_DYLIB}" "${OUT_DIR}/libgf_vision.dylib"

echo "Built Vision segmenter library successfully: ${OUT_DIR}/libgf_vision.dylib"
