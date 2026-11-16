# NLP registry workflow parity

The registry workflow now covers the maintained end-to-end path:

| Capability | Canonical path | Legacy compatibility path | State |
| --- | --- | --- | --- |
| Review and correct annotations | Registry review and append-only revisions | `annotations/realistic-v2/labels.json` editor | Registry parity complete |
| Batch annotations | Registry JSON/JSONL batch import | `registry.bulk.import_pairs` Viewer-pair migration | Registry parity complete; old importer retained for historical inputs |
| Synthetic examples | Registry synthetic ingestion with recipe/run provenance | Materialized `synthetic-demo-*` directories | Registry parity complete |
| Human-seeded synthesis | Exact/same-structure selection from existing recipe output | None | Supported structures only; unsupported seeds are reported |
| Dataset releases | Immutable registry ID membership and manifest-only references | Copied train/validation/test JSON | Registry path preferred |
| Training input | Resolve IDs from the registry in memory | Load copied split JSON | Both supported for reproducibility |
| Viewer/CSV export | One-way registry Viewer export | Annotation-ledger export | Registry path preferred |

The old annotation-ledger preparation, controlled-split, and export commands
remain callable because historical experiments and external consumers may rely
on their file contracts. They are labelled as legacy compatibility workflows
in the menu and should not be used to create new canonical datasets.

All tracked legacy materialized datasets and experiments are preserved under
`artifacts/nlp/.archive/`. No historical IDs, release membership, annotation
records, or artifact contents were deleted. Registry artifact and dataset
location metadata was updated to the archive paths.

Future cleanup can remove a compatibility command only after its known callers
and historical reproduction instructions have been migrated. The one-time
migration remains intentionally available as a dry-run but must not be rerun
against the canonical registry.
