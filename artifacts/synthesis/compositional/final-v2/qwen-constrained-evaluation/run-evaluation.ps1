$ErrorActionPreference = 'Stop'
$run = 'artifacts/synthesis/compositional/final-v2/qwen-training-v1'
$output = 'artifacts/synthesis/compositional/final-v2/qwen-constrained-evaluation'
$jobs = @(
    @{ Name = 'core'; Population = 'core-nlp'; Epochs = @(1, 2, 3, 4, 5); Count = 60 }
    @{ Name = 'generic'; Population = 'DS000009'; Epochs = @(2, 5); Count = 67 }
    @{ Name = 'expanded'; Population = 'DS000010'; Epochs = @(2, 5); Count = 114 }
    @{ Name = 'familiar'; Population = 'DS000012'; Epochs = @(2, 5); Count = 393 }
    @{ Name = 'compositional'; Population = 'DS000013'; Epochs = @(2, 5); Count = 384 }
)
foreach ($job in $jobs) {
    $destination = Join-Path $output $job.Name
    $pending = @()
    foreach ($epoch in $job.Epochs) {
        $path = Join-Path $destination ('constrained-{0:D3}.json' -f $epoch)
        if (Test-Path -LiteralPath $path) {
            $report = Get-Content -Raw -Encoding UTF8 -LiteralPath $path | ConvertFrom-Json
            if ($report.epoch -ne $epoch -or $report.populations.($job.Population).examples -ne $job.Count) {
                throw "Unexpected existing report at $path"
            }
        } else {
            $pending += [string]$epoch
        }
    }
    if ($pending.Count) {
        Write-Output "Evaluating $($job.Population), epochs $($pending -join ', ')"
        & .\.venv\Scripts\python.exe -B -m scripts.evaluate_qwen_constraints $run --epochs @pending --population $job.Population --output-dir $destination
        if ($LASTEXITCODE -ne 0) { throw "Constrained evaluation failed for $($job.Population)" }
    }
}
Write-Output 'All 13 constrained reports complete.'
