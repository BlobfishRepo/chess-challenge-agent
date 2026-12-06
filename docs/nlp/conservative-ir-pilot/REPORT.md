# Conservative IR training pilot

Both arms completed ten epochs. On Core NLP they tied at 8/60 at epoch 5. At epoch 10, IR scored 8/60 and grammar scored 5/60. IR matched the strongest grammar result in this pilot and trailed the historical 11/60 best. Its epoch-10 Core executability was 42/60 (70%), below the roughly 99% target.

Retain the reversible IR prototype for research and use authoritative grammar for the next model-selection pilot. The three-example epoch-10 gain only appeared at the later checkpoint, and the compilation failures limit deployment value. These results reflect unconstrained greedy decoding in both arms.

The pilot compares authoritative grammar against conservative shorthand with matched unconstrained greedy decoding. The typed prefix recognizer would need representation-specific productions, binder-name handling and an IR-aware EOS check. The historical constrained control therefore provides context only. The two pilot arms load the same pinned local pretrained snapshot and train with shuffled batches, fresh constant-rate AdamW and the same seed.

The IR adapter converts only translated targets and compiles completed outputs before the existing evaluator scores them against authoritative references. All 1,629 training and 241 validation rows passed native-tokenizer preflight. The checkpoint configuration records the representation and older checkpoints default to grammar. The targeted regression suite passed 57 tests.

See [checkpoint metrics](checkpoint-comparison.csv), [paired predictions](prediction-comparison.csv), and [summary and training losses](summary.json).

<!-- results:start -->
| Epoch | Population | Grammar | Conservative IR |
|---|---|---:|---:|
| 5 | DS000009 | 25/67 | 21/67 |
| 5 | DS000010 | 102/114 | 84/114 |
| 5 | core-nlp | 8/60 | 8/60 |
| 10 | DS000009 | 21/67 | 24/67 |
| 10 | DS000010 | 104/114 | 107/114 |
| 10 | core-nlp | 5/60 | 8/60 |

## Error analysis

Structural tags are heuristic.

| Epoch | Population | Recovered | Regressed | Both wrong |
|---|---|---:|---:|---:|
| 5 | DS000009 | 4 | 8 | 38 |
| 5 | DS000010 | 4 | 22 | 8 |
| 5 | core-nlp | 4 | 4 | 48 |
| 10 | DS000009 | 5 | 2 | 41 |
| 10 | DS000010 | 4 | 1 | 6 |
| 10 | core-nlp | 5 | 2 | 50 |
<!-- results:end -->

## PowerShell

The training loop is for a fresh launch. If the pilot is already running, use the reporting command to read its completed evaluations. Run the seq2seq checks after the IR `best` checkpoint exists.

```powershell
$model = 'runs/expanded-synthesis-base-native-30ep-v1/model-cache/models--google--flan-t5-base/snapshots/7bcac572ce56db69c1ea7c8af255c5d7c9672fc2'
foreach ($arm in 'grammar','conservative-ir') {
    .\.venv\Scripts\python.exe -B -m chess_app.nlp train --model $model --revision 7bcac572ce56db69c1ea7c8af255c5d7c9672fc2 --local-files-only --dataset-id DS000009 --dataset-id DS000010 --validation-dataset-id DS000009 --validation-dataset-id DS000010 --validation-dataset-id core-nlp --allow-agent-labels --allow-seed-data --selection-policy canonical --selection-dataset core-nlp --epochs 10 --eval-every-epochs 5 --device cuda --seed 20261204 --unconstrained-validation --target-representation $arm --output "runs/conservative-ir-pilot/$arm"
    if ($LASTEXITCODE) { break }
}
.\.venv\Scripts\python.exe -B -m scripts.report_conservative_ir
.\.venv\Scripts\python.exe -B -m chess_app.nlp evaluate --backend seq2seq --dataset-id core-nlp --split validation --checkpoint runs/conservative-ir-pilot/conservative-ir/best --device cuda --unconstrained-decoding
.\.venv\Scripts\python.exe -B -m chess_app.nlp translate 'You cannot capture a knight with a pawn.' --backend seq2seq --checkpoint runs/conservative-ir-pilot/conservative-ir/best --device cuda --unconstrained-decoding
$testTemp = Join-Path ([System.IO.Path]::GetTempPath()) ("chess-ir-pytest-" + [guid]::NewGuid())
.\.venv\Scripts\python.exe -B -m pytest --basetemp $testTemp -p no:cacheprovider tests/test_grounding_ir.py tests/test_nlp_training.py tests/test_constrained_decoding.py -q
```

Evaluation runs at epochs 5 and 10. This launch uses the existing trainer's final model checkpoints and per-epoch diagnostic JSON. The running control has no optimizer-state checkpoint, so exact resumption after an interruption is unavailable. Keep any partial output for diagnosis. Recovering missing validation checkpoints after an interruption would require a fresh arm in a separate output directory.
