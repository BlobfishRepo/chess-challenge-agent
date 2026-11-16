<# Inspect a local learned checkpoint; candidates require semantic review. #>
[CmdletBinding(DefaultParameterSetName = 'Single')]
param(
    [Parameter(Mandatory = $true, ParameterSetName = 'Single')][string]$Text,
    [Parameter(Mandatory = $true, ParameterSetName = 'Interactive')][switch]$Interactive,
    [switch]$KnownRules,
    [switch]$ShowRaw,
    [Parameter(ParameterSetName = 'Single')][string]$Output = '',
    [string]$Checkpoint = 'artifacts/nlp/.archive/flan-familiar-native-v1/best',
    [string]$Dependencies = (Join-Path $env:LOCALAPPDATA 'chess-nlp-libraries/flan-pilot-v1'),
    [string]$Python = ''
)

$ErrorActionPreference = 'Stop'
$nlpRepoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($Python)) {
    $Python = Join-Path $nlpRepoRoot '.venv/Scripts/python.exe'
}
$nlpPreviousPythonPath = $env:PYTHONPATH
$nlpExitCode = 0
Push-Location -LiteralPath $nlpRepoRoot
try {
    if (Test-Path -LiteralPath $Dependencies) {
        $env:PYTHONPATH = $Dependencies
        if ($nlpPreviousPythonPath) {
            $env:PYTHONPATH += [IO.Path]::PathSeparator + $nlpPreviousPythonPath
        }
    }
    $nlpModelArguments = @('-B', '-m', 'chess_app.nlp')
    if (Test-Path -LiteralPath (Join-Path $Checkpoint 'intent_configuration.json')) {
        $nlpModelBackend = 'intent'
    }
    else {
        $nlpModelBackend = if ($KnownRules) { 'known-rules' } else { 'seq2seq' }
    }
    if ($Interactive) {
        $nlpModelArguments += @('interactive', '--backend', $nlpModelBackend, '--checkpoint', $Checkpoint)
    }
    else {
        $nlpModelArguments += @('translate', $Text, '--backend', $nlpModelBackend, '--checkpoint', $Checkpoint)
        if ($Output) {
            $nlpModelArguments += @('--output', $Output)
        }
    }
    if ($ShowRaw) {
        $nlpModelArguments += '--show-raw'
    }
    & $Python @nlpModelArguments
    $nlpExitCode = $LASTEXITCODE
}
finally {
    $env:PYTHONPATH = $nlpPreviousPythonPath
    Pop-Location
}
exit $nlpExitCode
