[CmdletBinding()]
param(
    [switch]$NoBrowser,
    [int]$ApiPort = 8010,
    [int]$FrontendPort = 5174
)

$ErrorActionPreference = "Stop"
$viewerRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$repositoryRoot = Split-Path -Parent $viewerRoot
$python = Join-Path $repositoryRoot ".venv\Scripts\python.exe"
$frontend = Join-Path $viewerRoot "frontend"
$nodeModules = Join-Path $frontend "node_modules"
$logRoot = Join-Path $viewerRoot "logs"
$backend = $null
$frontendProcess = $null
$previousApiPort = $env:DATASET_VIEWER_API_PORT

function Test-PortAvailable([int]$Port) {
    $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $Port)
    try { $listener.Start(); return $true } catch { return $false } finally { try { $listener.Stop() } catch {} }
}

function Find-AvailablePort([int]$PreferredPort, [int]$Attempts = 20) {
    for ($candidate = $PreferredPort; $candidate -lt ($PreferredPort + $Attempts); $candidate++) {
        if (Test-PortAvailable $candidate) { return $candidate }
    }
    throw "No free local port was found from $PreferredPort through $($PreferredPort + $Attempts - 1)."
}

function Wait-Http([string]$Url, [System.Diagnostics.Process]$Process, [int]$Seconds) {
    $deadline = [DateTime]::UtcNow.AddSeconds($Seconds)
    while ([DateTime]::UtcNow -lt $deadline) {
        $Process.Refresh()
        if ($Process.HasExited) { throw "Process exited during startup with code $($Process.ExitCode)." }
        try {
            $response = Invoke-WebRequest -UseBasicParsing -Uri $Url -TimeoutSec 2
            if ($response.StatusCode -ge 200 -and $response.StatusCode -lt 500) { return }
        } catch {}
        Start-Sleep -Milliseconds 300
    }
    throw "Timed out waiting for $Url"
}

function Stop-ViewerProcess([System.Diagnostics.Process]$Process) {
    if ($null -eq $Process -or $Process.HasExited) { return }
    try { Stop-Process -Id $Process.Id -ErrorAction Stop } catch {}
    try { if (-not $Process.WaitForExit(3000)) { Stop-Process -Id $Process.Id -Force -ErrorAction SilentlyContinue } } catch {}
}

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw @"
Python environment not found at .venv.

Run this setup once from the repository root:
  python -m venv .venv
  .\.venv\Scripts\python.exe -m pip install -r requirements.txt
  .\.venv\Scripts\python.exe -m pip install -r chess_app\nlp\requirements.txt
"@
}
$npm = Get-Command npm.cmd -ErrorAction SilentlyContinue
if ($null -eq $npm) { throw "Node.js/npm was not found. Install Node.js and run 'npm install' in dataset_viewer/frontend." }
$node = Get-Command node.exe -ErrorAction SilentlyContinue
if ($null -eq $node) { throw "Node.js was not found. Install Node.js and run 'npm install' in dataset_viewer/frontend." }
if (-not (Test-Path -LiteralPath $nodeModules -PathType Container)) {
    throw @"
Dataset viewer frontend dependencies are not installed.

Run this setup once:
  cd dataset_viewer\frontend
  npm.cmd install
"@
}
if (-not (Test-PortAvailable $ApiPort)) {
    if ($PSBoundParameters.ContainsKey("ApiPort")) { throw "Requested API port $ApiPort is unavailable or already in use." }
    $fallback = Find-AvailablePort ($ApiPort + 1)
    Write-Warning "API port $ApiPort is unavailable or in use; using $fallback instead."
    $ApiPort = $fallback
}
if (-not (Test-PortAvailable $FrontendPort)) {
    if ($PSBoundParameters.ContainsKey("FrontendPort")) { throw "Requested frontend port $FrontendPort is unavailable or already in use." }
    $fallback = Find-AvailablePort ($FrontendPort + 1)
    Write-Warning "Frontend port $FrontendPort is unavailable or in use; using $fallback instead."
    $FrontendPort = $fallback
}

New-Item -ItemType Directory -Path $logRoot -Force | Out-Null
$apiOut = Join-Path $logRoot "api.stdout.log"; $apiErr = Join-Path $logRoot "api.stderr.log"
$webOut = Join-Path $logRoot "frontend.stdout.log"; $webErr = Join-Path $logRoot "frontend.stderr.log"
$env:DATASET_VIEWER_API_PORT = [string]$ApiPort

try {
    Write-Host "Starting dataset viewer API at http://127.0.0.1:$ApiPort ..."
    $backend = Start-Process -FilePath $python `
        -ArgumentList @("-m", "uvicorn", "dataset_viewer.backend.api:app", "--host", "127.0.0.1", "--port", [string]$ApiPort) `
        -WorkingDirectory $repositoryRoot -WindowStyle Hidden -RedirectStandardOutput $apiOut -RedirectStandardError $apiErr -PassThru
    Wait-Http "http://127.0.0.1:$ApiPort/api/health" $backend 30
    $catalogHealth = Invoke-RestMethod -Uri "http://127.0.0.1:$ApiPort/api/health" -TimeoutSec 5
    if ($catalogHealth.datasets -lt 1) {
        throw "The API started but loaded no dataset releases from $($catalogHealth.registry_root)."
    }
    if ($catalogHealth.checkpoints -lt 1) {
        throw "The API started but discovered no compatible FLAN-T5 checkpoints under $($catalogHealth.artifact_root)."
    }
    Write-Host "Loaded $($catalogHealth.datasets) dataset releases and $($catalogHealth.checkpoints) checkpoints."

    Write-Host "Starting dataset viewer at http://127.0.0.1:$FrontendPort ..."
    $viteEntry = Join-Path $nodeModules "vite\bin\vite.js"
    if (-not (Test-Path -LiteralPath $viteEntry -PathType Leaf)) { throw "Vite is missing from dataset_viewer/frontend/node_modules. Run npm.cmd install there." }
    $frontendProcess = Start-Process -FilePath $node.Source `
        -ArgumentList @("`"$viteEntry`"", "--host", "127.0.0.1", "--port", [string]$FrontendPort, "--strictPort") `
        -WorkingDirectory $frontend -WindowStyle Hidden -RedirectStandardOutput $webOut -RedirectStandardError $webErr -PassThru
    Wait-Http "http://127.0.0.1:$FrontendPort" $frontendProcess 30

    if (-not $NoBrowser) { Start-Process "http://127.0.0.1:$FrontendPort" }
    Write-Host ""
    Write-Host "Chess NLP Dataset Viewer is running."
    Write-Host "  Viewer:  http://127.0.0.1:$FrontendPort"
    Write-Host "  API:     http://127.0.0.1:$ApiPort/docs"
    Write-Host "  Logs:    $logRoot"
    Write-Host ""
    Write-Host "Press Ctrl+C to stop both servers."
    while (-not $backend.HasExited -and -not $frontendProcess.HasExited) { Start-Sleep -Seconds 1 }
    if ($backend.HasExited) { throw "The API stopped unexpectedly. See $apiErr" }
    if ($frontendProcess.HasExited) { throw "The frontend stopped unexpectedly. See $webErr" }
}
finally {
    Write-Host "Stopping dataset viewer ..."
    Stop-ViewerProcess $frontendProcess
    Stop-ViewerProcess $backend
    $env:DATASET_VIEWER_API_PORT = $previousApiPort
}

