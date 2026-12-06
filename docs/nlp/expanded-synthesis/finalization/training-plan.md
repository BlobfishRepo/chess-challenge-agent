# Base native training comparison

Start from fresh FLAN-T5 Base weights at the same pretrained revision as the Generic Core baseline. Use native tokenization, AdamW at 0.0003, batch size four, seed 20261204, and the existing 256-input and 384-target token limits. The trainer shuffles ordinary supervised examples and uses constrained greedy generation for validation. It computes teacher-forced loss every epoch and generates validation outputs every fifth epoch and at the final epoch.

Checkpoint selection uses Core NLP canonical exact match, then Core NLP status accuracy, then pooled validation token loss. The previous epoch-15 checkpoint measured 27/67 Generic Core and 9/60 Core exact matches, with 125/127 executable. Compare those populations separately. Expanded Synthesis is an additional validation population.

| Budget | Previous Generic Core run | Combined run |
|---|---:|---:|
| Examples per epoch | 599 | 1,629 |
| Optimizer updates per epoch | 150 | 408 |
| Optimizer updates over 30 epochs | 4,500 | 12,240 |

The prior epoch-15 budget of 2,250 updates falls at about combined epoch 5.51. The prior full budget falls at epoch 11.03. The optional 11-epoch run uses approximately 4,488 updates, 12 fewer than the previous full run. Compare the full run and budget-matched run separately.

From the repository root in PowerShell:

```powershell
$py = '.\.venv\Scripts\python.exe'
$report = Get-Content -Raw 'artifacts/nlp/review-evidence/expanded-synthesis/finalization/summary.json' | ConvertFrom-Json
$id = $report.dataset_id

# Inspect the release, reproduce its split and validate composition and tokenization.
& $py -B -m nlp_data.verify_expanded_release

$common = @(
  '--dataset-id','DS000009','--dataset-id',$id,
  '--validation-dataset-id','DS000009','--validation-dataset-id',$id,
  '--validation-dataset-id','core-nlp',
  '--model','google/flan-t5-base','--revision','7bcac572ce56db69c1ea7c8af255c5d7c9672fc2',
  '--tokenizer-mode','native','--device','cuda','--torch-threads','1',
  '--selection-policy','canonical','--selection-dataset','core-nlp',
  '--allow-agent-labels','--allow-seed-data',
  '--batch-size','4','--learning-rate','0.0003','--seed','20261204',
  '--max-input-tokens','256','--max-output-tokens','384','--eval-every-epochs','5'
)

# Primary experiment.
& $py -B -m chess_app.nlp train @common --epochs 30 --output runs/expanded-synthesis-base-native-30ep-v1

# Optional run matched to the previous full 30-epoch update budget.
$updatesPerEpoch = [math]::Ceiling($report.combined.train / 4)
$matchedEpochs = [math]::Round(4500 / $updatesPerEpoch)
& $py -B -m chess_app.nlp train @common --epochs $matchedEpochs --output runs/expanded-synthesis-base-native-budget-matched-v1

# Evaluate the selected checkpoint on each validation population.
foreach ($dataset in 'DS000009',$id,'core-nlp') {
    & $py -B -m chess_app.nlp evaluate --dataset-id $dataset --split validation --checkpoint runs/expanded-synthesis-base-native-30ep-v1/best
}
```

## Diagnostic metrics

Per-epoch reports already retain per-dataset canonical match, translation status, executable output and individual predictions. Parser and static failures can be separated by replaying stored raw generations through the existing contracts. Join Expanded Synthesis predictions to the immutable registered IDs in the split manifest. For unique-grammar macro accuracy, average wording correctness within each grammar, then average those target scores. Group by tier and semantic family using the same manifest.

Report contrast member macro accuracy using the same within-target mean. For complete-family accuracy, count a family as correct only if every evaluated wording of every member is canonically correct. Also report the number of families and wordings so changes in paraphrase multiplicity are visible. These aggregations are evaluation follow-up work. Historical canonical exact match remains the primary accuracy measure.
