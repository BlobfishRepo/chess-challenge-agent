<# Separate MCTS pipeline. Exit 2 means validation did not clear the strength gate. #>
param(
    [Parameter(Mandatory = $true)][string]$Output,
    [int]$Iterations = 3,
    [int]$GamesPerIteration = 32,
    [int]$Simulations = 64,
    [int]$Epochs = 8,
    [int]$BootstrapIterations = 1,
    [int]$EvalGames = 40,
    [int]$MaxPlies = 160,
    [double]$MaxGameSeconds = 60,
    [int]$Threads = 2,
    [int]$Seed = 0,
    [string]$Device = 'cpu',
    [string]$InferenceDevice = '',
    [switch]$KnowledgeResidual,
    [string]$TeacherReplay = '',
    [string]$Resume = '',
    [ValidateSet('mixed', 'mates', 'games', 'short')][string]$Curriculum = 'mixed',
    [switch]$TrainOnly,
    [string[]]$Dataset = @(),
    [string[]]$Challenge = @('standard')
)

$ErrorActionPreference = 'Stop'
$mctsRepoRoot = Split-Path -Parent $PSScriptRoot
$mctsExitCode = 0
Push-Location -LiteralPath $mctsRepoRoot
try {
    $mctsCommand = if ($TrainOnly) { 'train' } else { 'pipeline' }
    $mctsArguments = @('-B', '-m', 'chess_app.mcts', $mctsCommand, '--output', $Output,
        '--iterations', $Iterations, '--games-per-iteration', $GamesPerIteration,
        '--simulations', $Simulations, '--epochs', $Epochs, '--bootstrap-iterations', $BootstrapIterations,
        '--max-plies', $MaxPlies, '--threads', $Threads, '--seed', $Seed,
        '--max-game-seconds', $MaxGameSeconds.ToString([Globalization.CultureInfo]::InvariantCulture),
        '--device', $Device, '--curriculum', $Curriculum)
    if (-not $TrainOnly) { $mctsArguments += @('--games', $EvalGames) }
    if ($InferenceDevice) { $mctsArguments += @('--inference-device', $InferenceDevice) }
    if ($KnowledgeResidual) { $mctsArguments += '--knowledge-residual' }
    if ($TeacherReplay) { $mctsArguments += @('--teacher-replay', $TeacherReplay) }
    if ($Resume) { $mctsArguments += @('--resume', $Resume) }
    if ($Dataset.Count) {
        foreach ($mctsDataset in $Dataset) {
            $mctsArguments += @('--dataset', $mctsDataset)
        }
    } else {
        foreach ($mctsChallenge in $Challenge) {
            $mctsArguments += @('--challenge', $mctsChallenge)
        }
    }
    & (Join-Path $mctsRepoRoot '.venv/Scripts/python.exe') @mctsArguments
    $mctsExitCode = $LASTEXITCODE
    if ($mctsExitCode -eq 2) {
        if (Test-Path -LiteralPath (Join-Path $Output 'validation.json') -PathType Leaf) {
            Write-Host 'Validation did not pass. Inspect validation.json and training/summary.json before increasing the budget.'
        }
        else {
            Write-Host 'The pipeline stopped before validation completed. Inspect the error and any saved training diagnostics.'
        }
    }
}
finally {
    Pop-Location
}
exit $mctsExitCode
