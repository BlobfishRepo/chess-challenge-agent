# NLP data consolidation inventory

## Decision

The established roots already separate the important data classes. This pass makes
that layout authoritative instead of copying or moving records into a second tree.

| Class | Canonical location | Authority |
| --- | --- | --- |
| Original collection sources | `data/sources.json`, `data/raw_transcripts.json`, `data/challenges.json` | `data/challenges.json` is the reviewed Chess Simp challenge source |
| Legacy editable annotations | `annotations/realistic-v2/labels.json` | Preserved machine/human Grammar v1.1 migration input; 159 records at audit time |
| Current annotation identity and revisions | `data/registry/annotations.jsonl`, `data/registry/training_examples.jsonl` | Primary append-only registry workflow |
| Synthetic generated data | `artifacts/nlp/synthetic-*` | Reproducible derivatives identified by manifests and seeds |
| Prepared datasets | Versioned directories under `artifacts/nlp/` containing split manifests | Derived, never edited as annotations |
| Experiments/checkpoints/results | Versioned directories under `artifacts/nlp/` and local ignored `runs/` | Historical evidence; checkpoints may be ignored/local |
| Central index and local state | `data/nlp/catalog.json`, `data/nlp/state/` | Catalog is tracked; resume state is local and ignored |

## Inventory and exact mapping

No source file was moved, copied, merged, or deleted. The migration is a logical
mapping recorded in `data/nlp/catalog.json` and enforced by `chess_app.nlp.paths`:

- `data/challenges.json` → original challenges (canonical source).
- `annotations/realistic-v2/labels.json` → legacy realistic annotation input, preserved for compatibility.
- `data/registry/annotations.jsonl` and `training_examples.jsonl` → current annotation revisions and explicit example links.
- `artifacts/nlp/.archive/realistic-dataset-v2/` → historical prepared dataset requiring
  Grammar v1.1 semantic re-review; 280/34/37 train/validation/test records.
- `artifacts/nlp/.archive/synthetic-demo-v4/` → 150-example deterministic demonstration and recipe evidence.
- `artifacts/nlp/.archive/synthetic-demo-v4-unseen-structures/` → historical controlled demonstration split.
- `artifacts/nlp/.archive/pilot-v1/dataset/` → historical frozen starter dataset.
- `artifacts/nlp/.archive/flan-familiar-native-v1/` → historical wording splits and baseline results.
- `artifacts/nlp/.archive/realistic-intent-v1/` and
  `artifacts/nlp/.archive/realistic-model-selection-v1.json` → historical experiment evidence.
  Its checkpoint contract predates pipeline version 2 and is not a current Grammar
  v1.1 checkpoint.
- Ignored experiment directories named in `.gitignore` and ignored `runs/` remain
  local historical outputs. Absence from a checkout is not evidence that deletion is safe.

The v1–v3 synthetic demonstrations and controlled splits are cleanup candidates.
They are not authoritative, but this pass does not delete them. The manager reports
their presence and prints the form of an explicit PowerShell cleanup command; removal
requires separate user approval.

## Reproducibility and integrity

Dataset manifests retain grammar versions, hashes, protocols, split counts, and
provenance. Existing noninteractive CLI commands remain available. New code imports
central path constants, while historical documentation continues to show the same
physical paths because those paths did not change.

Prepared dataset construction excludes records explicitly marked
`evaluation_holdout: true` before splitting and displays sources, counts, provenance,
grammar version, and strategy before writing. Output directories must be new. The
annotation manager writes only the canonical annotation ledger, with atomic backups
and superseded machine annotations retained in its history.

The preparation menu offers three explicit selection modes: human-reviewed translated
records, any translated record carrying valid grammar regardless of review provenance,
or all labels including rejection classifications. The manifest summary reports the
chosen mode and provenance counts before confirmation.

A fourth combined mode adds a validated generated synthetic source (default:
`artifacts/nlp/.archive/synthetic-demo-v4`) to all training-ready annotation grammars. It does
not concatenate preexisting train/test partitions. Instead, it performs a fresh
connected-group split over the combined records so identical text, canonical targets,
families, and source groups cannot silently cross partitions. The manifest records
both inputs and their counts.
