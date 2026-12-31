<#
.SYNOPSIS
    Build Dustout native libraries on Windows (gf_engine.dll and gf_triggers.dll).

.DESCRIPTION
    Configures and builds native/CMakeLists.txt (gf_engine) and
    native/platform/triggers/CMakeLists.txt (gf_triggers, WASAPI + RegisterHotKey helpers)
    with CMake and the Visual Studio generator (or Ninja when available from a
    "Developer PowerShell for VS" prompt). Outputs land in build\native\ and
    build\native\triggers\, which is where dustout.core.native_bridge and
    dustout.triggers._native look for them.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1
    powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1 -Config Debug -Clean
#>
[CmdletBinding()]
param(
    [ValidateSet("Release", "Debug", "RelWithDebInfo")]
    [string]$Config = "Release",
    [string]$BuildDir = "",
    [switch]$Clean,
    [switch]$SkipTriggers
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
if (-not $BuildDir) { $BuildDir = Join-Path $RepoRoot "build\native" }
$TriggersBuildDir = Join-Path $BuildDir "triggers"

$cmake = Get-Command cmake -ErrorAction SilentlyContinue
if (-not $cmake) {
    Write-Error "cmake not found in PATH. Install CMake 3.20+ (winget install Kitware.CMake) or use a Developer PowerShell for Visual Studio."
}

if ($Clean -and (Test-Path $BuildDir)) {
    Write-Host "Removing $BuildDir"
    Remove-Item -Recurse -Force $BuildDir
}

function Get-GeneratorArgs {
    $ninja = Get-Command ninja -ErrorAction SilentlyContinue
    $haveCompiler = Get-Command cl -ErrorAction SilentlyContinue
    if ($ninja -and $haveCompiler) {
        return @("-G", "Ninja", "-DCMAKE_BUILD_TYPE=$Config")
    }
    # Visual Studio generator: multi-config, 64-bit to match 64-bit Python.
    return @("-A", "x64")
}

function Invoke-CMakeBuild([string]$SourceDir, [string]$OutDir, [string]$LibName) {
    $genArgs = Get-GeneratorArgs
    Write-Host "== Configuring $LibName ($Config) -> $OutDir"
    # Link the C++ runtime in, so the DLL also loads on PCs without the VC++ redistributable.
    # Out-Host keeps cmake's messages on screen instead of in this function's return value.
    & cmake -S $SourceDir -B $OutDir @genArgs '-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded$<$<CONFIG:Debug>:Debug>' | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "cmake configure failed for $LibName" }

    Write-Host "== Building $LibName"
    & cmake --build $OutDir --config $Config --parallel | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "cmake build failed for $LibName" }

    $dll = Join-Path $OutDir "$LibName.dll"
    if (-not (Test-Path $dll)) { throw "Expected native library not found at $dll" }
    Write-Host "Built $dll"
    return $dll
}

$engineDll = Invoke-CMakeBuild (Join-Path $RepoRoot "native") $BuildDir "gf_engine"

if (-not $SkipTriggers) {
    $triggersDll = Invoke-CMakeBuild (Join-Path $RepoRoot "native\platform\triggers") $TriggersBuildDir "gf_triggers"
}

# Quick ABI smoke test through Python, when a venv is present.
$python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (Test-Path $python) {
    $env:DUSTOUT_ENGINE_LIB = $engineDll
    & $python -c "from dustout.core.native_bridge import NativeEngineBridge as B; print('gf_engine ABI', B().version_info())"
    if ($LASTEXITCODE -ne 0) { throw "gf_engine ABI smoke test failed" }
}

Write-Host "Done. Run the app with:  .venv\Scripts\python.exe -m dustout.app"
