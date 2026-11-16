# Central Challenge Registry

`data/registry/` is the authoritative identity and provenance layer. Legacy
sources remain intact as migration inputs and compatibility data; they are not a
second allocator. Only `chess_app.registry.operations` allocates new challenge
IDs.

## Entities

- `challenges.jsonl`: one semantic challenge per record. Roots use `CHdddddd`;
  descendants use one `-dddd` suffix and record both immediate parent and root.
- `text_variants.jsonl`: exact wordings. Paraphrases retain a challenge ID.
- `annotations.jsonl`: versioned grammar candidates and review provenance. New
  records declare `annotation_state`, `revision_number`, and an optional
  `supersedes_annotation_id`; legacy records remain valid without inferred
  revision metadata.
- `training_examples.jsonl`: explicit input/target links. Creating a registry
  annotation also creates its example link in the same validated operation.
- `datasets.jsonl`: immutable release membership and assigned splits.
- `runs.jsonl` and `artifacts.jsonl`: actual run and artifact provenance.
- `legacy_ids.jsonl`: permanent compatibility mappings.

Source describes where a challenge originated. Generation method describes how
that challenge or wording was produced. Annotation provenance describes who or
what translated it; these fields are intentionally distinct.

## Interactive workflow

Run `python nlp_data/main.py`, choose **Central challenge registry and
provenance**, then use the numbered submenu. It supports search, independent
challenges, semantic modifications, paraphrases, annotations, grouped dataset
releases, validation, migration, and Centralized Viewer export.

The data-collection menu synchronizes `data/challenges.json` after extraction,
review, and editing. Previous canonical wording is retained as a historical
text variant. Cleaning `data/raw_transcripts.json` affects the registry only
after extraction/review updates the challenge record. Collection allocation
reserves all registry roots, so it cannot reuse a manual or synthetic ID.

Migration always shows a dry-run and requires confirmation. It is idempotent and
never deletes or rewrites its legacy inputs. `MO000001` through `MO000004` retain
their permanent mappings; absent or ambiguous records are reported rather than
invented.

## Leakage and releases

New releases split by `root_id`. A root and all descendants, paraphrases, and
examples therefore remain together. Historical split assignments are preserved
as evidence. If an old release violated the new grouping policy, its manifest
contains an explicit legacy override and the crossing roots.

Assigned split belongs to a dataset release. Actual usage belongs to a run.
Neither is stored as mutable global state on a challenge.

Dataset releases are canonical ID membership, not copies of challenge text or
grammar. New training loaders should resolve release example IDs through the
registry in memory. Historical self-contained datasets under `artifacts/nlp/`
remain experiment evidence under `artifacts/nlp/.archive/`. A new trainer
reference directory contains only `manifest.json`; it never writes copied split
rows.

## Annotation revisions

Registry annotation operations support `translated`, `unsupported`, and
`ambiguous`. Translated records require canonical Grammar v1.1; rejection
statuses require a reason and contain no grammar. Human-reviewed annotations
require a reviewer identifier.

Corrections append a new annotation and training-example ID. The new annotation
points to the prior ID with `supersedes_annotation_id`; the prior record is
marked superseded but remains available to immutable historical releases. New
dataset releases omit examples whose annotations are explicitly superseded.
Because migrated records may contain several legacy annotations for one text,
the registry never guesses their order: the annotation being corrected must be
selected explicitly.

### Batch annotation import

Registry submenu option **10** imports a JSON array or JSONL file after showing
a dry-run report. Each object addresses an existing identity and contains:

```json
{"import_id":"review-001","challenge_id":"CH000003","text_variant_id":"TV000001","status":"translated","grammar":"CHALLENGE(FORBID(CAPTURE(T)))","provenance":"human_annotation","human_reviewed":true,"reviewer":"reviewer-name"}
```

`status` may be `translated`, `unsupported`, or `ambiguous`. Rejection statuses
use `reason` instead of `grammar`. Optional fields are `assumptions`, `notes`,
`annotator`, and `provenance`. A correction must provide the active
`supersedes_annotation_id`; it appends a revision rather than changing history.

The stable batch ID entered in the menu and each row's `import_id` form its
provenance key. Reimporting identical content is a no-op. Reusing that key with
different content, repeating an import ID within a file, referring to unknown
registry IDs, or silently replacing an active annotation is rejected. Accepted
rows use the same grammar validation and annotation/example operation as the
interactive reviewer. Import files remain external inputs and are not deleted.

The registry FLAN bridge extends an existing release using explicit `EX` IDs.
It freezes existing test membership, repairs inherited root-family crossings by
excluding the nonselected duplicate, and assigns new root families only to
train or validation. Its output is the ordinary prepared-dataset contract used
by the existing trainer.

## Synthetic ingestion

Registry submenu option **11** ingests output from the existing
`chess_app.nlp.synthetic` generator. It validates the original row contract,
groups paraphrases by meaning, preserves recipes and generation configuration,
and records stable run and source-example provenance. A repeated ingestion is
a no-op. Independent meanings receive root IDs; paraphrases retain identity.

The same option can select output for active, human-reviewed translated
annotations. Exact-grammar recipe output becomes additional wording for the
same challenge. Output with the same parameter-abstract grammar structure but
different parameters becomes a derived semantic modification linked to the
seed challenge. The text and grammar always come from the same existing
generator row. If no compatible output exists, the seed is reported as
unsupported rather than being approximately rendered.

The tracked materialized legacy datasets live under `artifacts/nlp/.archive/`.
New canonical releases use registry ID membership and manifest-only trainer
references; the older materialization and export commands remain labelled as
legacy compatibility workflows.

## Viewer

The Viewer exporter writes under `data/registry/exports/` by default. Each
export contains `centralized_viewer.csv` plus diagnostic JSON files
for provenance, review status, dataset membership, and legacy mappings. The CSV
is suitable for upload to Google Sheets. Export is one-way; repository data
remains authoritative.
