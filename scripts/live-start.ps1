# MediFed: start the live system on the coordinator laptop (Windows).
#
#   powershell -ExecutionPolicy Bypass -File scripts\live-start.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\live-start.ps1 -Hospitals hospital_a,hospital_c
#
# Starts the API (python run.py, settings from backend\.env), publishes it with Tailscale Funnel, starts the
# built-in hospital nodes listed in -Hospitals on this laptop, and ends with a health check that prints OK or
# what is wrong. Leave out any hospital that a teammate runs on their own laptop: one hospital, one machine.
# Logs go to backend\var\live\. Stop everything with scripts\live-stop.ps1.
# Nothing secret is printed: node tokens are derived from NODE_TOKEN_SECRET and handed to the nodes directly.

param(
    [string[]]$Hospitals = @('hospital_a', 'hospital_b', 'hospital_c', 'hospital_d'),
    [int]$Port = 8000
)

$ErrorActionPreference = 'Stop'
# 'powershell -File' hands -Hospitals a,b over as one string: split it.
$Hospitals = @($Hospitals | ForEach-Object { $_ -split '[,\s]+' } | Where-Object { $_ })
$known = 'hospital_a', 'hospital_b', 'hospital_c', 'hospital_d'
$unknown = @($Hospitals | Where-Object { $known -notcontains $_ })
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Python = Join-Path $Root '.venv\Scripts\python.exe'
$Logs = Join-Path $Root 'backend\var\live'
$PidFile = Join-Path $Logs 'pids.txt'
$Local = "http://127.0.0.1:$Port"

function Say($text) { Write-Host "==> $text" -ForegroundColor Cyan }
function Problem($text) { Write-Host "PROBLEM: $text" -ForegroundColor Red }
function Fail($text) { Problem $text; exit 1 }

function Read-DotEnv($path) {
    $values = @{}
    foreach ($line in Get-Content $path) {
        if ($line -match '^\s*([A-Z0-9_]+)\s*=\s*(.*)\s*$') { $values[$Matches[1]] = $Matches[2].Trim().Trim('"').Trim("'") }
    }
    return $values
}

function Find-Tailscale {
    $command = Get-Command tailscale -ErrorAction SilentlyContinue
    if ($command) { return $command.Source }
    $default = Join-Path $env:ProgramFiles 'Tailscale\tailscale.exe'
    if (Test-Path $default) { return $default }
    return $null
}

function Test-Url($url, $timeout = 10) {
    try { return (Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec $timeout).StatusCode -eq 200 } catch { return $false }
}

# ------------------------------------------------------------------ checks (names only, never values)
if ($unknown) { Fail "Unknown hospital(s): $($unknown -join ', '). Use any of: $($known -join ', ')." }
if (-not (Test-Path $Python)) { Fail "No .venv here. Run scripts\team-setup.ps1 first." }
if (-not (Test-Path 'backend\.env')) { Fail "backend\.env is missing. See docs\deploy.md, section 2." }
$envValues = Read-DotEnv 'backend\.env'
$missing = @()
foreach ($name in 'DEMO_PASSWORD', 'DEMO_JWT_SECRET', 'NODE_TOKEN_SECRET', 'CORS_ORIGINS', 'PUBLIC_API_URL', 'API_BASE_URL') {
    if (-not $envValues[$name]) { $missing += $name }
}
if ($missing) { Fail "backend\.env has no value for: $($missing -join ', ')." }
if ($envValues['HOSPITAL_NODES'] -ne 'external') { Fail "backend\.env: HOSPITAL_NODES must be 'external' for the live system." }
if ($envValues['DEMO_PASSWORD'] -eq 'demo-password') { Fail "backend\.env: DEMO_PASSWORD is still the public default. Set a strong one." }
if ($envValues['CORS_ORIGINS'] -notmatch 'https://[^,]+\.vercel\.app') { Fail "backend\.env: CORS_ORIGINS does not include the Vercel address (https://<project>.vercel.app)." }
if ($envValues['PUBLIC_API_URL'] -notmatch '^https://') { Fail "backend\.env: PUBLIC_API_URL must be the https:// Funnel address." }
$Public = $envValues['PUBLIC_API_URL'].TrimEnd('/')
$Tailscale = Find-Tailscale
if (-not $Tailscale) { Fail "Tailscale is not installed (https://tailscale.com/download/windows)." }

New-Item -ItemType Directory -Force $Logs | Out-Null
$started = @()

# ------------------------------------------------------------------ API
if (Test-Url "$Local/api/health" 3) {
    Say "The API is already running on port $Port; not starting a second one."
} else {
    Say "Starting the API (log: backend\var\live\api.log)"
    $api = Start-Process -FilePath $Python -ArgumentList 'run.py' -WorkingDirectory $Root -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $Logs 'api.log') -RedirectStandardError (Join-Path $Logs 'api.err.log')
    $started += "api $($api.Id)"
    $deadline = (Get-Date).AddSeconds(180)
    while (-not (Test-Url "$Local/api/health" 3)) {
        if ($api.HasExited) { Fail "The API stopped while starting. Last lines of backend\var\live\api.err.log:`n$((Get-Content (Join-Path $Logs 'api.err.log') -Tail 15) -join "`n")" }
        if ((Get-Date) -gt $deadline) { Fail "The API did not answer on $Local within 3 minutes. See backend\var\live\api.err.log." }
        Start-Sleep -Seconds 2
    }
}

# ------------------------------------------------------------------ Funnel
Say "Publishing port $Port with Tailscale Funnel"
& $Tailscale funnel --bg $Port | Out-Null
if ($LASTEXITCODE -ne 0) { Problem "tailscale funnel --bg $Port failed. Run it by hand to see why (the first time it asks you to approve Funnel in the admin console)." }

# ------------------------------------------------------------------ hospital nodes on this laptop
foreach ($hospital in $Hospitals) {
    $line = & $Python scripts\node_token.py $hospital
    $token = ($line -split '\s+')[1]
    if (-not $token) { Fail "Could not derive the node token for $hospital (is NODE_TOKEN_SECRET set?)." }
    Say "Starting node $hospital (log: backend\var\live\$hospital.log)"
    $node = Start-Process -FilePath $Python -WorkingDirectory $Root -WindowStyle Hidden -PassThru `
        -ArgumentList 'scripts\run_hospital_node.py', '--hospital', $hospital, '--server', $Local, '--token', $token `
        -RedirectStandardOutput (Join-Path $Logs "$hospital.log") -RedirectStandardError (Join-Path $Logs "$hospital.err.log")
    $started += "$hospital $($node.Id)"
}
$token = $null
if ($started) { Add-Content -Path $PidFile -Value $started }

# ------------------------------------------------------------------ health check
Say "Health check (waits up to 60 s for the nodes' first heartbeat)"
$problems = @()
if (-not (Test-Url "$Local/api/health")) { $problems += "The API does not answer on $Local." }
$funnel = (& $Tailscale funnel status 2>&1) -join "`n"
if ($funnel -notmatch [regex]::Escape($Public)) { $problems += "Tailscale Funnel is not publishing PUBLIC_API_URL (see: tailscale funnel status)." }
try {
    $body = @{ email = 'admin@fl-healthcare.demo'; password = $envValues['DEMO_PASSWORD'] } | ConvertTo-Json
    $session = Invoke-RestMethod -Method Post -Uri "$Local/api/auth/demo-login" -ContentType 'application/json' -Body $body
    $headers = @{ Authorization = "Bearer $($session.access_token)" }
    $deadline = (Get-Date).AddSeconds(60)
    do {
        $all = @(Invoke-RestMethod -Uri "$Local/api/hospitals" -Headers $headers)
        $offline = @($all | Where-Object { $Hospitals -contains $_.id -and -not $_.online } | ForEach-Object { $_.id })
        if (-not $offline) { break }
        Start-Sleep -Seconds 5
    } while ((Get-Date) -lt $deadline)
    if ($offline) { $problems += "Not online yet: $($offline -join ', '). See backend\var\live\<hospital>.err.log." }
} catch {
    $problems += "Could not sign in as admin to check the hospitals: $($_.Exception.Message)"
} finally { $body = $null; $session = $null; $headers = $null }

if ($problems) {
    foreach ($p in $problems) { Problem $p }
    exit 1
}
Write-Host "OK: API on $Local, published at $Public, hospitals online: $($Hospitals -join ', ')." -ForegroundColor Green
Write-Host "   From another network (e.g. a phone on mobile data), open the Vercel address and sign in."
