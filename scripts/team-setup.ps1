# MediFed: one-command setup of a local demo on Windows (PowerShell 5.1 or 7).
#
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
#
# Checks Git, Python 3.12+ and Node.js 20.19+/22.12+, creates .venv, installs the pinned Python packages
# (CPU-only PyTorch) and the web app's packages, and copies backend\.env.example and frontend\.env.example to
# .env files ONLY if those files do not exist yet. It never overwrites an existing .env and needs no secrets:
# the local demo uses the built-in demo accounts. Run it again after `git pull`; it only installs what changed.

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Say($text) { Write-Host "==> $text" -ForegroundColor Cyan }
function Fail($text) {
    Write-Host ""
    Write-Host "SETUP STOPPED: $text" -ForegroundColor Red
    exit 1
}
function Test-Command($name) { return [bool](Get-Command $name -ErrorAction SilentlyContinue) }

# ------------------------------------------------------------------ versions
Say "Checking Git, Python and Node.js"
if (-not (Test-Command git)) { Fail "Git is not installed. Install it from https://git-scm.com/download/win (or: winget install Git.Git), then open a NEW PowerShell window and run this again." }

$Python = $null
$candidates = @(@('py', '-3.13'), @('py', '-3.12'), @('python'), @('python3'))
foreach ($candidate in $candidates) {
    if (-not (Test-Command $candidate[0])) { continue }
    $exe = $candidate[0]
    $pyArgs = @()
    if ($candidate.Count -gt 1) { $pyArgs = $candidate[1..($candidate.Count - 1)] }
    try {
        $version = & $exe @pyArgs -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
    } catch { continue }
    if ($LASTEXITCODE -ne 0 -or -not $version) { continue }
    if ([version]$version -ge [version]'3.12') { $Python = @{ Exe = $exe; Args = $pyArgs; Version = $version }; break }
}
if (-not $Python) {
    Fail ("Python 3.12 or newer was not found (3.13 is recommended). Install it from https://www.python.org/downloads/ " +
          "and tick 'Add python.exe to PATH' (or: winget install Python.Python.3.13), then open a NEW PowerShell window. " +
          "If 'python' opens the Microsoft Store, turn off the python.exe app alias in Settings > Apps > Advanced app settings > App execution aliases.")
}
Write-Host "    Python $($Python.Version)"

if (-not (Test-Command node)) { Fail "Node.js is not installed. Install the LTS version from https://nodejs.org (or: winget install OpenJS.NodeJS.LTS), then open a NEW PowerShell window." }
$nodeVersion = [version]((node --version).TrimStart('v'))
$nodeOk = ($nodeVersion.Major -ge 23) -or ($nodeVersion.Major -eq 22 -and $nodeVersion.Minor -ge 12) -or ($nodeVersion.Major -eq 20 -and $nodeVersion.Minor -ge 19)
if (-not $nodeOk) { Fail "Node.js $nodeVersion is too old: the web app needs 20.19+ or 22.12+. Install the current LTS from https://nodejs.org." }
Write-Host "    Node.js $nodeVersion, npm $(npm --version)"

# ------------------------------------------------------------------ Python packages
$VenvPython = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path $VenvPython)) {
    Say "Creating the Python environment (.venv)"
    & $Python.Exe $Python.Args -m venv .venv
    if ($LASTEXITCODE -ne 0) { Fail "Could not create .venv with Python $($Python.Version)." }
}
$venvVersion = & $VenvPython -c "import sys; print('%d.%d' % sys.version_info[:2])"
if ([version]$venvVersion -lt [version]'3.12') { Fail ".venv uses Python $venvVersion. Delete the .venv folder and run this again." }

Say "Installing the Python packages (the first time downloads PyTorch, about 200 MB)"
& $VenvPython -m pip install --quiet --upgrade pip
& $VenvPython -m pip install --quiet -r backend\requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { Fail "pip could not install backend\requirements.txt. Read the lines above; a slow or blocked network is the usual cause. Run this script again to retry." }
# Prophet and statsmodels: without them the situation report's forecast is not available.
& $VenvPython -m pip install --quiet -r backend\requirements-optional.txt
if ($LASTEXITCODE -ne 0) { Fail "pip could not install backend\requirements-optional.txt (the forecasting packages). Read the lines above, then run this script again." }

# ------------------------------------------------------------------ web app packages
Say "Installing the web app's packages"
Push-Location frontend
try {
    npm install --legacy-peer-deps --no-audit --no-fund
    if ($LASTEXITCODE -ne 0) { Fail "npm install failed. Read the lines above, then run this script again." }
} finally { Pop-Location }

# ------------------------------------------------------------------ settings (never overwritten)
foreach ($pair in @(@('backend\.env.example', 'backend\.env'), @('frontend\.env.example', 'frontend\.env'))) {
    if (Test-Path $pair[1]) {
        Write-Host "    $($pair[1]) already exists: left as it is."
    } else {
        Copy-Item $pair[0] $pair[1]
        Write-Host "    Created $($pair[1]) from $($pair[0])."
    }
}

Say "Done. Start the demo with:  powershell -ExecutionPolicy Bypass -File scripts\team-start.ps1"
