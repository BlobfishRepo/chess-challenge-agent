# NLP model runs and historical evidence

The authoritative classification and lifecycle catalog is
[`data/nlp/catalog.json`](../../data/nlp/catalog.json). Registry-backed releases
contain only ID references and belong under [datasets](../datasets/). Keep
checkpoints, tokenizers, and run-associated metrics and predictions here.
Existing historical datasets and model evidence are preserved under
[`.archive`](.archive/).

Keep synthesis inventories, fixtures, and realization batches under
[`artifacts/synthesis/`](../synthesis/). Use versioned `final-vN` directories
for compositional baselines and keep resumable intermediate files inside the
relevant run. Standalone NLP diagnostics belong under
[`artifacts/diagnostics/nlp/`](../diagnostics/nlp/). Use a temporary workspace
for disposable previews and debugging replays. Keep permanent instructions
in a README or under `docs/`.

The repository keeps the inputs and evidence needed to inspect the current
translation work. Saved model checkpoints and historical experiment output
remain local and are excluded by the root `.gitignore`.

| Path | Purpose |
| --- | --- |
| [.archive/realistic-dataset-v2](.archive/realistic-dataset-v2/) | Historical materialized training, validation, and test examples |
| [.archive/flan-combined-v1](.archive/flan-combined-v1/) | Historical combined materialized dataset |
| [.archive/synthetic-demo-v4](.archive/synthetic-demo-v4/) | Historical deterministic synthesizer output retained as recipe evidence |
| [.archive/synthetic-demo-v4-unseen-structures](.archive/synthetic-demo-v4-unseen-structures/) | Historical controlled synthetic split |
| [.archive/realistic-intent-v1](.archive/realistic-intent-v1/) | Historical model configuration, predictions, training summary, and verification |
| [.archive/realistic-model-selection-v1.json](.archive/realistic-model-selection-v1.json) | Historical validation-based model-selection decision |
| [.archive/flan-familiar-native-v1](.archive/flan-familiar-native-v1/) | Historical wording splits and baseline results |
| [.archive/pilot-v1/dataset](.archive/pilot-v1/dataset/) | Historical frozen starter dataset |

For historical readable challenge-to-grammar labels, open
[TRANSLATIONS.md](../../annotations/realistic-v2/TRANSLATIONS.md). Those labels
and wording tests are AI-authored evidence, not the active annotation workflow.

A fresh clone does not include trained weights or checkpoint tokenizers. Local
inference commands require a separately supplied compatible checkpoint, and
training can write a new checkpoint into a fresh local output directory.
Historical reports referenced by older experiment guides may be available only
on the machine that ran them.

Grammar strings and tracked datasets were mechanically migrated to canonical
v1.1.0 for repository consistency. The recorded metrics still describe models
trained under the old token/target contract; they were not recomputed. Ignored
checkpoint weights are incompatible with NLP pipeline version 2 and must not be
treated as v1.1.0 models. Retraining is required before local model inference.
