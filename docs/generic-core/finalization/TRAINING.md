# Initial Generic Core experiments

Run from the repository root in an environment with the optional NLP requirements installed. These commands use fresh pretrained weights at the pinned revisions, a common seed and hyperparameters, and independent run directories. The existing FLAN-T5 caches establish the tokenizer revisions. A run may need to download the pinned pretrained weights into its own cache. Set the device to CPU if CUDA is unavailable.

```powershell
$nlpPython = '.\.venv\Scripts\python.exe'
$nlpDevice = 'cuda'
$genericCoreArgs = @(
  '--dataset-id', 'DS000009',
  '--validation-dataset-id', 'DS000009',
  '--validation-dataset-id', 'core-nlp',
  '--selection-policy', 'canonical',
  '--selection-dataset', 'core-nlp',
  '--allow-agent-labels', '--allow-seed-data',
  '--epochs', '10', '--batch-size', '4', '--learning-rate', '0.0003',
  '--seed', '20261204', '--device', $nlpDevice,
  '--eval-every-epochs', '1', '--max-input-tokens', '256', '--max-output-tokens', '384'
)

& $nlpPython -B -m chess_app.nlp train @genericCoreArgs --model google/flan-t5-small --revision 0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab --tokenizer-mode native --output runs/generic-core-small-native-20261204
& $nlpPython -B -m chess_app.nlp train @genericCoreArgs --model google/flan-t5-small --revision 0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab --tokenizer-mode grammar --output runs/generic-core-small-grammar-20261204
& $nlpPython -B -m chess_app.nlp train @genericCoreArgs --model google/flan-t5-base --revision 7bcac572ce56db69c1ea7c8af255c5d7c9672fc2 --tokenizer-mode native --output runs/generic-core-base-native-20261204
& $nlpPython -B -m chess_app.nlp train @genericCoreArgs --model google/flan-t5-base --revision 7bcac572ce56db69c1ea7c8af255c5d7c9672fc2 --tokenizer-mode grammar --output runs/generic-core-base-grammar-20261204
```

The two label flags acknowledge the retained agent-authored labels and existing reference-provenance examples. Neither flag bypasses split or active holdout checks. Constrained decoding is the default. Per-epoch reports separate Generic Core's 67 development examples from Core NLP's 60 validation examples. Core NLP validation canonical exact match is the first checkpoint selection criterion, followed by its status accuracy and pooled validation token loss. The training composition contains no test rows.

The trainer logs each phase and progress every 25 training batches or validation examples. Add `--progress-every 1` to see the ID of each validation example as decoding starts, or `--progress-every 0` for epoch summaries only.

After a run, evaluate its selected checkpoint with the same validation views. Replace the checkpoint path and use a fresh output path if saving the result.

```powershell
& $nlpPython -B -m chess_app.nlp evaluate --dataset-id DS000009 --split validation --checkpoint runs/generic-core-small-native-20261204/best
& $nlpPython -B -m chess_app.nlp evaluate --dataset-id core-nlp --split validation --checkpoint runs/generic-core-small-native-20261204/best
```

The final Core benchmark is available as `--dataset-id core-nlp --split test` for a separate evaluation after model selection. The four commands above do not request it.

## Reproduce the release

`nlp_data.publish_generic_core` constructs the membership from the consolidated candidate inventory and the two cached tokenizer files. The paths and hashes are captured in `summary.json`. The split seed is 20261204. A preview requires `--inventory`, `--small-tokenizer`, `--base-tokenizer` and `--output`; omitting `--apply` leaves the registry and destination untouched. To replay a first publication, use the pre-publication registry state. The existing release guard prevents appending a second Generic Core release by accident.
