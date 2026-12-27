$ErrorActionPreference = "SilentlyContinue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$PidFile = Join-Path $Root "outputs\sspiano_studio\logs\studio_pids.json"

if (Test-Path $PidFile) {
    $Pids = Get-Content $PidFile | ConvertFrom-Json
    if ($Pids.backend_pid) {
        Stop-Process -Id $Pids.backend_pid -Force
        Write-Host "Stopped backend PID $($Pids.backend_pid)"
    }
    if ($Pids.frontend_pid) {
        Stop-Process -Id $Pids.frontend_pid -Force
        Write-Host "Stopped frontend PID $($Pids.frontend_pid)"
    }
    Remove-Item $PidFile -Force
}

# Also clean up any stray listeners on ports 8000 / 3000 owned by node/uvicorn
foreach ($port in @(8000, 3000)) {
    $conns = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    foreach ($c in $conns) {
        Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue
    }
}
Write-Host "SSPiano Studio stopped."
