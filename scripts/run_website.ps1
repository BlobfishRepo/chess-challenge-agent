[CmdletBinding()]
param(
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$repositoryRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repositoryRoot ".venv\Scripts\python.exe"
$frontend = Join-Path $repositoryRoot "frontend"
$nodeModules = Join-Path $frontend "node_modules"

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw @"
Python environment not found at .venv.

Run this setup once from the repository root:
  python -m venv .venv
  .\.venv\Scripts\python.exe -m pip install -r requirements.txt
"@
}

$npm = Get-Command npm.cmd -ErrorAction SilentlyContinue
if ($null -eq $npm) {
    throw "Node.js/npm was not found. Install Node.js, then run 'npm install' inside the frontend folder."
}

if (-not (Test-Path -LiteralPath $nodeModules -PathType Container)) {
    throw @"
Frontend dependencies are not installed.

Run this setup once:
  cd frontend
  npm install
"@
}

Write-Host "Starting Chess Challenge API at http://127.0.0.1:8000 ..."
$backend = Start-Process `
    -FilePath $python `
    -ArgumentList @("-m", "uvicorn", "chess_app.web.api:app", "--reload", "--host", "127.0.0.1", "--port", "8000") `
    -WorkingDirectory $repositoryRoot `
    -PassThru

try {
    Write-Host "Starting website at http://localhost:5173 ..."
    $frontendProcess = Start-Process `
        -FilePath $npm.Source `
        -ArgumentList @("run", "dev") `
        -WorkingDirectory $frontend `
        -PassThru
} catch {
    Stop-Process -Id $backend.Id -ErrorAction SilentlyContinue
    throw
}

if (-not $NoBrowser) {
    Start-Sleep -Seconds 2
    Start-Process "http://localhost:5173"
}

Write-Host ""
Write-Host "Website started."
Write-Host "  Frontend: http://localhost:5173"
Write-Host "  API docs: http://127.0.0.1:8000/docs"
Write-Host ""
Write-Host "Server process IDs: API $($backend.Id), frontend $($frontendProcess.Id)"
Write-Host "Close those server windows, or stop those processes, when you are finished."

