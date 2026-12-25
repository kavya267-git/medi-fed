# MediFed: stop the live system started by scripts\live-start.ps1 (Windows).
#
#   powershell -ExecutionPolicy Bypass -File scripts\live-stop.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\live-stop.ps1 -LocalOnly    # after a rehearsal: Funnel left as it is
#
# Stops the hospital nodes first, then the API, then takes the Funnel address offline, so the public address
# stops answering. The database is SQLite and every change is committed as it happens, so nothing is lost. A round
# that was still running stays open; after the next start, once its deadline has passed (10 minutes by default),
# the coordinator drops the hospitals that did not report and either aggregates the updates that arrived, if there
# are enough, or marks the round failed. Then start a new round.

param([int]$Port = 8000, [switch]$LocalOnly)

$Root = Split-Path -Parent $PSScriptRoot
$PidFile = Join-Path $Root 'backend\var\live\pids.txt'

function Say($text) { Write-Host "==> $text" -ForegroundColor Cyan }

function Stop-Started($name, $processId) {
    $process = Get-Process -Id $processId -ErrorAction SilentlyContinue
    if ($process -and $process.ProcessName -like 'python*') {
        Stop-Process -Id $processId -Confirm:$false -ErrorAction SilentlyContinue
        $process.WaitForExit(10000) | Out-Null
        Say "Stopped $name (process $processId)."
    }
}

if (Test-Path $PidFile) {
    $entries = @(foreach ($line in Get-Content $PidFile) {
        if ($line -match '^(\S+) (\d+)$') { [pscustomobject]@{ Name = $Matches[1]; Id = [int]$Matches[2] } }
    })
    foreach ($entry in @($entries | Where-Object { $_.Name -ne 'api' })) { Stop-Started $entry.Name $entry.Id }
    foreach ($entry in @($entries | Where-Object { $_.Name -eq 'api' })) { Stop-Started 'the API' $entry.Id }
    Remove-Item $PidFile -Confirm:$false
} else {
    Say "No processes recorded by live-start.ps1 (backend\var\live\pids.txt)."
}

$listener = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($listener) {
    Write-Host "Something still listens on port $Port (process $($listener[0].OwningProcess)); it was not started by live-start.ps1, so it is left running." -ForegroundColor Yellow
}

$tailscale = Get-Command tailscale -ErrorAction SilentlyContinue
$exe = if ($tailscale) { $tailscale.Source } else { Join-Path $env:ProgramFiles 'Tailscale\tailscale.exe' }
if ($LocalOnly) {
    Say "-LocalOnly: Tailscale Funnel left as it is."
} elseif (Test-Path $exe) {
    & $exe funnel --https=443 off | Out-Null
    Say "Funnel switched off: the public address no longer answers."
}
Write-Host "Stopped." -ForegroundColor Green
