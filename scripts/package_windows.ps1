<#
.SYNOPSIS
    Build dist\Dustout-<version>-windows-x64.zip, a folder with Dustout.exe in it.

.DESCRIPTION
    Run on 64-bit Windows with Python 3.14, CMake and the Visual Studio 2022 C++ build tools.
    Downloads the Python packages in packaging\requirements.txt and the person-detection
    model (scripts\get_person_model.py). The finished app is started once to prove it works.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\package_windows.ps1
#>
[CmdletBinding()]
param([string]$Python = "")

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Work = Join-Path $Root "build\app"
$Out = Join-Path $Root "dist"
New-Item -ItemType Directory -Force $Work, $Out | Out-Null

function Invoke-Checked([string]$What, [scriptblock]$Command) {
    Write-Host "== $What"
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit code $LASTEXITCODE)" }
}

Write-Host "== Native libraries"
$NativeBuild = Join-Path $Work "native"
$Libraries = Join-Path $Work "libraries"
& (Join-Path $PSScriptRoot "build_windows.ps1") -BuildDir $NativeBuild
New-Item -ItemType Directory -Force $Libraries | Out-Null
Copy-Item -Force (Join-Path $NativeBuild "gf_engine.dll"), (Join-Path $NativeBuild "triggers\gf_triggers.dll") $Libraries
$env:DUSTOUT_NATIVE_DIR = $Libraries

$Venv = Join-Path $Work "venv"
$VenvPython = Join-Path $Venv "Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    if ($Python) { Invoke-Checked "Python environment" { & $Python -m venv $Venv } }
    else { Invoke-Checked "Python environment" { & py -3.14 -m venv $Venv } }
}
Invoke-Checked "Python packages" { & $VenvPython -m pip install --quiet --disable-pip-version-check -r (Join-Path $Root "packaging\requirements.txt") }
Invoke-Checked "Person model" { & $VenvPython (Join-Path $PSScriptRoot "get_person_model.py") }
Invoke-Checked "App" {
    & $VenvPython -m PyInstaller --noconfirm --clean --log-level WARN `
        --workpath (Join-Path $Work "pyinstaller") --distpath (Join-Path $Work "dist") `
        (Join-Path $Root "packaging\dustout.spec")
}

Write-Host "== Self-test"
$App = Join-Path $Work "dist\Dustout"
$Report = Join-Path $Work "self-test.json"
# A windowed program returns at once unless it is waited for.
$run = Start-Process -FilePath (Join-Path $App "Dustout.exe") -ArgumentList "--self-test", "`"$Report`"" -PassThru
if (-not $run.WaitForExit(120000)) { $run.Kill(); throw "The built app did not finish its self-test" }
if (Test-Path $Report) { Get-Content $Report }
if ($run.ExitCode -ne 0) { throw "The built app does not work, see the report above" }

Write-Host "== Zip"
$env:PYTHONPATH = Join-Path $Root "src"
$Version = & $VenvPython -c "import dustout; print(dustout.__version__)"
$Zip = Join-Path $Out "Dustout-$Version-windows-x64.zip"
if (Test-Path $Zip) { Remove-Item $Zip }
Compress-Archive -Path $App -DestinationPath $Zip
Write-Host "Done: $Zip"
