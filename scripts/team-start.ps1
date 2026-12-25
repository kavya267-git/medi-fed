# MediFed: start the local demo (API + web app) on Windows. Run scripts\team-setup.ps1 once first.
#
#   powershell -ExecutionPolicy Bypass -File scripts\team-start.ps1
#
# Opens two windows, "MediFed API" (http://localhost:8000) and "MediFed web app" (http://localhost:5173), waits
# until the API answers and opens the web app in your browser. Close both windows (or press Ctrl+C in each) to stop.

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Fail($text) { Write-Host "NOT STARTED: $text" -ForegroundColor Red; exit 1 }

if (-not (Test-Path '.venv\Scripts\python.exe')) { Fail "No .venv here. Run: powershell -ExecutionPolicy Bypass -File scripts\team-setup.ps1" }
if (-not (Test-Path 'backend\.env') -or -not (Test-Path 'frontend\.env')) { Fail "backend\.env or frontend\.env is missing. Run scripts\team-setup.ps1." }
if (-not (Test-Path 'frontend\node_modules')) { Fail "The web app's packages are missing. Run scripts\team-setup.ps1." }
foreach ($port in 8000, 5173) {
    if (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) {
        Fail "Port $port is already in use (another MediFed still running?). Close it first, or see docs\TEAM_SETUP.md, 'Common problems'."
    }
}

Start-Process powershell -WorkingDirectory $Root -ArgumentList '-NoExit', '-Command', "`$Host.UI.RawUI.WindowTitle = 'MediFed API'; .\.venv\Scripts\python.exe run.py"
Start-Process powershell -WorkingDirectory (Join-Path $Root 'frontend') -ArgumentList '-NoExit', '-Command', "`$Host.UI.RawUI.WindowTitle = 'MediFed web app'; npm run dev"

Write-Host "Waiting for the API (the first start generates the simulated data and takes a minute or two)..."
$deadline = (Get-Date).AddMinutes(3)
do {
    Start-Sleep -Seconds 2
    try { $ok = (Invoke-WebRequest -Uri 'http://localhost:8000/api/health' -UseBasicParsing -TimeoutSec 3).StatusCode -eq 200 } catch { $ok = $false }
} until ($ok -or (Get-Date) -gt $deadline)
if (-not $ok) { Fail "The API did not answer within 3 minutes. Read the 'MediFed API' window for the error." }

Start-Process 'http://localhost:5173'
Write-Host ""
Write-Host "MediFed is running: http://localhost:5173 (opened in your browser)." -ForegroundColor Green
Write-Host "Sign in as admin@fl-healthcare.demo with the password shown on the sign-in page"
Write-Host "(demo-password, unless DEMO_PASSWORD in backend\.env was changed)."
