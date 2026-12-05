# Natural-language pipeline

The central registry under `data/registry/` is the sole authority for challenge
identity, wording variants, grammar translations, provenance, training-example
links, and immutable release membership. New releases store IDs only; training
rows are resolved from the registry in memory.

For the current NLP experiments, start with the
[Generic Core training commands](generic-core/finalization/TRAINING.md).
Generic Core supplies training and development data. The `core-nlp` view of
Core supplies separate checkpoint-selection and final-test data.

Published rows may declare `collection_kind` as `training_release` or
`evaluation_collection`; historical rows without the field remain training
releases. Evaluation collections use the same stable `EX` membership but keep
members `unassigned` rather than inventing train/validation/test splits.
Baseline and Target evaluation roles are development benchmarks, not a claim of
an untouched final test set. They remain excluded from gradient updates and
automatic checkpoint selection, while their results may guide later dataset
curation and training. A separately named evaluation collection can be reserved
for independent final testing. Training releases may use root-grouped
`train_validation_test`, `train_validation`, or `training_only` split modes.

## Interactive registry menu

Launch the lightweight interactive interface with either command:

```powershell
python nlp_data/main.py
python nlp_data/main.py interactive
```

The menu can preview and explicitly apply translation/correction batches, run
registry validation, inspect a challenge's canonical wording and annotation
revision history, and summarize recent applied import batches. Imports always
start as dry-runs and require typing `APPLY` before any registry files change.
Invalid batches cannot be applied. Dry-run results are displayed but are not
persisted; the import-history view uses provenance stored by successful imports.

The menu never synchronizes or modifies the challenge collection and does not
alter immutable dataset releases. Existing commands below remain available for
scripting and automation.

## External translation batches

Create JSON or JSONL with one record per challenge:

```json
[
  {"import_id":"batch-01-001","challenge_id":"CH000001","grammar":"CHALLENGE(FORBID(CAPTURE(T)))"},
  {"import_id":"batch-01-002","challenge_id":"CH000002","reason":"Not representable in Grammar v1.1"}
]
```

`status` is optional: grammar implies `translated`; a reason without grammar
implies `unsupported`. Use `status: "ambiguous"` with a reason when appropriate.
The importer resolves the challenge's canonical wording, parses and type-checks
grammar, reports every invalid row, and applies nothing unless the entire file
is valid.

```powershell
python nlp_data/main.py import-translations path/to/batch.json --batch-id batch-01
python nlp_data/main.py import-translations path/to/batch.json --batch-id batch-01 --apply
```

Identical reimports are no-ops. A correction uses a new `import_id` and
`"replaces":"AN000123"`; the previous annotation remains as superseded history.

Imports remain unapproved by default (`machine_checked`, `human_reviewed:
false`). An explicitly reviewed import may include the complete approval bundle
shown below; partial review metadata is rejected. Agent-generated provenance is
preserved even after human approval.

## Human review exports and approvals

Create a grouped, uploadable review artifact without changing the registry:

```powershell
python nlp_data/main.py export-review --output data/registry/exports/grammar-v1.1-human-review.json
```

After reviewing it, prepare a JSON or JSONL approval manifest containing only
the annotation IDs actually approved. Hashes must be copied from each exported
record's `review_hashes` object so stale text or grammar cannot be approved:

```json
[
  {
    "approval_id": "grammar-review-01-AN000123",
    "annotation_id": "AN000123",
    "reviewer": "mimhoff",
    "approved_at": "2026-11-17T15:30:00-05:00",
    "text_sha256": "...",
    "grammar_sha256": "..."
  }
]
```

Always dry-run first. Application is atomic: one stale, superseded, invalid, or
mismatched entry prevents the entire manifest from being written.

```powershell
python nlp_data/main.py approve-annotations approvals.json --batch-id grammar-review-01
python nlp_data/main.py approve-annotations approvals.json --batch-id grammar-review-01 --apply
```

Applied approvals update review metadata in place and append an immutable audit
row to `data/registry/annotation_reviews.jsonl`. They do not change annotation
provenance, training-example links, or registered dataset releases.

For a newly imported annotation, the same fields plus
`"review_status":"approved"` and `"human_reviewed":true` may be supplied in its
translation row. Approval is never inferred from parse success or from agent
generation.

## External paraphrases

Paraphrase batches contain `import_id`, `challenge_id`, and `text`. The importer
copies the challenge's single active validated grammar and records ancestry. If
a challenge has multiple possible active grammars, provide `source_annotation_id`.

```powershell
python nlp_data/main.py import-paraphrases paraphrases.json --batch-id paraphrases-01 --apply
```

## Synthetic data

The existing grammar-first generator remains available:

```powershell
python -m chess_app.nlp generate-synthetic --count 150 --seed 2026 --output artifacts/nlp/synthetic-new
python nlp_data/main.py ingest-synthetic artifacts/nlp/synthetic-new/examples.json --run-id synthetic-2026-01 --apply
```

Safe human-seeded selection reuses only exact-grammar paraphrases or existing
recipe output with the same parameter-abstract structure:

```powershell
python nlp_data/main.py seed-synthetic artifacts/nlp/synthetic-new/examples.json `
  --annotations AN000123,AN000124 --run-id seeded-2026-01 --apply
```

Unsupported structures are reported rather than approximated. Parameter
changes receive derived challenge identities; paraphrases keep the original
identity.

## Releases, training, and evaluation

Only active, assumption-free, parseable `translated` annotations enter new
positive releases. Unsupported and ambiguous records remain in the registry but
are excluded.

```powershell
python nlp_data/main.py validate
python nlp_data/main.py create-release --seed 2026
python nlp_data/main.py create-release --seed 2026 --output artifacts/datasets/registry-release-v1 --apply
python -m chess_app.nlp train --dataset artifacts/datasets/registry-release-v1 --output artifacts/nlp/nlp-v1
python -m chess_app.nlp evaluate --dataset artifacts/datasets/registry-release-v1 --checkpoint artifacts/nlp/nlp-v1/best --backend seq2seq
```

The first release command is a non-writing preview. `--apply` registers an
immutable release and writes only `manifest.json`; it does not copy split rows.

Historical annotations, materialized datasets, and experiment evidence remain
preserved under `annotations/`, `data/registry/imports`, and
`artifacts/nlp/.archive/`. They are not active editing workflows.
