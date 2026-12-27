$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$LogDir = Join-Path $Root "outputs\sspiano_studio\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$PythonExe = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    throw "Virtual environment python not found at $PythonExe"
}

Write-Host "Starting SSPiano Studio FastAPI backend on http://localhost:8000 ..."
$BackendProc = Start-Process -FilePath $PythonExe `
    -ArgumentList "-m", "uvicorn", "studio.backend.app:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $Root `
    -RedirectStandardOutput (Join-Path $LogDir "backend.out.log") `
    -RedirectStandardError (Join-Path $LogDir "backend.err.log") `
    -PassThru

Write-Host "Starting SSPiano Studio Next.js frontend on http://localhost:3000 ..."
$FrontendDir = Join-Path $Root "studio\frontend"
$FrontendProc = Start-Process -FilePath "cmd.exe" `
    -ArgumentList "/c", "npm run start -- -p 3000" `
    -WorkingDirectory $FrontendDir `
    -RedirectStandardOutput (Join-Path $LogDir "frontend.out.log") `
    -RedirectStandardError (Join-Path $LogDir "frontend.err.log") `
    -PassThru

@{
    backend_pid = $BackendProc.Id
    frontend_pid = $FrontendProc.Id
    started_at = (Get-Date).ToString("o")
} | ConvertTo-Json | Set-Content -Path (Join-Path $LogDir "studio_pids.json")

Write-Host "SSPiano Studio started (Backend PID: $($BackendProc.Id), Frontend PID: $($FrontendProc.Id))."
Write-Host "Open http://localhost:3000 in your browser."
