<# Translate with a pretrained API model; no local training or extra packages. #>
param(
    [Parameter(Mandatory = $true)][string]$Text,
    [string]$Model = 'gpt-5.6-terra',
    [string]$Output = '',
    [switch]$ShowRaw
)

$ErrorActionPreference = 'Stop'
$nlpApiRepoRoot = Split-Path -Parent $PSScriptRoot
$nlpApiOldKey = $env:OPENAI_API_KEY
$nlpApiSecureKey = $null
$nlpApiExitCode = 0
Push-Location -LiteralPath $nlpApiRepoRoot
try {
    if ([string]::IsNullOrWhiteSpace($env:OPENAI_API_KEY)) {
        $nlpApiSecureKey = Read-Host 'OpenAI API key (hidden; used only for this command)' -AsSecureString
        $env:OPENAI_API_KEY = [System.Net.NetworkCredential]::new('', $nlpApiSecureKey).Password
    }
    $nlpApiArguments = @('-B', '-m', 'chess_app.nlp', 'translate', $Text,
                         '--backend', 'openai', '--api-model', $Model)
    if ($Output) {
        $nlpApiArguments += @('--output', $Output)
    }
    if ($ShowRaw) {
        $nlpApiArguments += '--show-raw'
    }
    & (Join-Path $nlpApiRepoRoot '.venv/Scripts/python.exe') @nlpApiArguments
    $nlpApiExitCode = $LASTEXITCODE
}
finally {
    $env:OPENAI_API_KEY = $nlpApiOldKey
    if ($nlpApiSecureKey) {
        $nlpApiSecureKey.Dispose()
    }
    Pop-Location
}
exit $nlpApiExitCode
