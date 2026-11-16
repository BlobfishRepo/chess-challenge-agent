<# Fine-tune our local translator into a NEW output directory. #>
param(
    [Parameter(Mandatory = $true)][string]$Output,
    [string]$Dataset = 'artifacts/nlp/.archive/pilot-v1/dataset',
    [string]$Model = '',
    [int]$Epochs = 20,
    [int]$BatchSize = 8,
    [double]$LearningRate = 0.001,
    [int]$Threads = 2,
    [int]$EvalEveryEpochs = 5,
    [int]$MaxOutputTokens = 384,
    [string]$Device = 'cpu',
    [switch]$AllowSeedData,
    [switch]$AllowAgentLabels,
    [switch]$KnownRules,
    [switch]$Intent,
    [double]$HeadLearningRate = 0.001,
    [switch]$LocalFilesOnly,
    [string]$Dependencies = (Join-Path $env:LOCALAPPDATA 'chess-nlp-libraries/flan-pilot-v1')
)

$ErrorActionPreference = 'Stop'
$nlpTrainingRepoRoot = Split-Path -Parent $PSScriptRoot
$nlpTrainingOldPythonPath = $env:PYTHONPATH
$nlpTrainingExitCode = 0
Push-Location -LiteralPath $nlpTrainingRepoRoot
try {
    if ([string]::IsNullOrWhiteSpace($Model)) {
        $nlpTrainingOriginalConfig = 'artifacts/nlp/flan-sanity-native-v1/configuration.json'
        if (Test-Path -LiteralPath $nlpTrainingOriginalConfig) {
            $nlpTrainingConfig = Get-Content -LiteralPath $nlpTrainingOriginalConfig -Raw | ConvertFrom-Json
            if (Test-Path -LiteralPath $nlpTrainingConfig.model_name -PathType Container) {
                $Model = $nlpTrainingConfig.model_name
                $LocalFilesOnly = $true
            }
        }
        if ([string]::IsNullOrWhiteSpace($Model)) {
            $Model = 'google/flan-t5-small'
        }
    }
    if (Test-Path -LiteralPath $Dependencies) {
        $env:PYTHONPATH = $Dependencies
        if ($nlpTrainingOldPythonPath) {
            $env:PYTHONPATH += [IO.Path]::PathSeparator + $nlpTrainingOldPythonPath
        }
    }
    if ($KnownRules -and $Intent) { throw 'Choose -KnownRules or -Intent for training, not both.' }
    if ($Intent) {
        if ($Device -ne 'cpu') { throw 'The intent trainer currently supports CPU training only.' }
        if (-not (Test-Path -LiteralPath $Model -PathType Container)) { throw 'Intent training requires a local model directory.' }
        $nlpIntentEncoderRate = if ($PSBoundParameters.ContainsKey('LearningRate')) { $LearningRate } else { 0.0001 }
        $nlpTrainingArguments = @('-B', '-m', 'chess_app.nlp.intent_training', '--dataset', $Dataset,
            '--output', $Output, '--model', $Model, '--epochs', $Epochs, '--batch-size', $BatchSize,
            '--threads', $Threads, '--encoder-learning-rate', $nlpIntentEncoderRate.ToString([Globalization.CultureInfo]::InvariantCulture),
            '--head-learning-rate', $HeadLearningRate.ToString([Globalization.CultureInfo]::InvariantCulture))
    }
    elseif ($KnownRules) {
        if ($Device -ne 'cpu') { throw 'The known-rule trainer currently supports CPU training only.' }
        if (-not (Test-Path -LiteralPath $Model -PathType Container)) {
            throw 'Known-rule training requires a local model directory; supply -Model.'
        }
        $nlpTrainingArguments = @('-B', '-m', 'chess_app.nlp.known_training', '--dataset', $Dataset,
            '--output', $Output, '--model', $Model, '--epochs', $Epochs, '--batch-size', $BatchSize,
            '--learning-rate', $LearningRate.ToString([Globalization.CultureInfo]::InvariantCulture),
            '--threads', $Threads, '--eval-every-epochs', $EvalEveryEpochs, '--max-output-tokens', $MaxOutputTokens)
    }
    else {
        $nlpTrainingArguments = @('-B', '-m', 'chess_app.nlp', 'train', '--dataset', $Dataset,
            '--output', $Output, '--model', $Model, '--epochs', $Epochs, '--batch-size', $BatchSize,
            '--learning-rate', $LearningRate.ToString([Globalization.CultureInfo]::InvariantCulture),
            '--torch-threads', $Threads, '--device', $Device, '--tokenizer-mode', 'native',
            '--eval-every-epochs', $EvalEveryEpochs, '--max-output-tokens', $MaxOutputTokens, '--seed', '42')
    }
    if ($AllowSeedData) {
        $nlpTrainingArguments += '--allow-seed-data'
    }
    if ($AllowAgentLabels) {
        $nlpTrainingArguments += '--allow-agent-labels'
    }
    if ($LocalFilesOnly -and -not $KnownRules -and -not $Intent) {
        $nlpTrainingArguments += '--local-files-only'
    }
    & (Join-Path $nlpTrainingRepoRoot '.venv/Scripts/python.exe') @nlpTrainingArguments
    $nlpTrainingExitCode = $LASTEXITCODE
}
finally {
    $env:PYTHONPATH = $nlpTrainingOldPythonPath
    Pop-Location
}
exit $nlpTrainingExitCode
