# Versioned NLP data and results

The authoritative classification and lifecycle catalog is
[`data/nlp/catalog.json`](../../data/nlp/catalog.json). Physical paths remain in
their established roots so historical manifests and commands stay reproducible.

The repository keeps the inputs and evidence needed to inspect the current
translation work. Saved model checkpoints and historical experiment output
remain local and are excluded by the root `.gitignore`.

| Path | Purpose |
| --- | --- |
| [realistic-dataset-v2](realistic-dataset-v2/) | Exact current training, validation, and test examples, hashes, and label lineage |
| [realistic-intent-v1](realistic-intent-v1/) | Selected model configuration, full predictions, training summary, and verification |
| [realistic-model-selection-v1.json](realistic-model-selection-v1.json) | Validation-based comparison and model-selection decision |
| [flan-familiar-native-v1](flan-familiar-native-v1/) | Earlier wording splits used to check test-set reuse, plus earlier baseline results |
| [pilot-v1/dataset](pilot-v1/dataset/) | Frozen starter dataset used by the generic training helper |

For readable challenge-to-grammar labels, open
[TRANSLATIONS.md](../../annotations/realistic-v2/TRANSLATIONS.md). The
[training report](../../docs/REALISTIC_TRAINING.md) explains the current model's
quality and evaluation limits. Labels and wording tests are AI-authored.

A fresh clone does not include trained weights or checkpoint tokenizers. Local
inference commands require a separately supplied compatible checkpoint, and
training can write a new checkpoint into a fresh local output directory.
Historical reports referenced by older experiment guides may be available only
on the machine that ran them. New annotation review queues can be created with
`python -B -m chess_app.nlp queue --output path/to/new-review-queue.json`.

Grammar strings and tracked datasets were mechanically migrated to canonical
v1.1.0 for repository consistency. The recorded metrics still describe models
trained under the old token/target contract; they were not recomputed. Ignored
checkpoint weights are incompatible with NLP pipeline version 2 and must not be
treated as v1.1.0 models. Retraining is required before local model inference.
