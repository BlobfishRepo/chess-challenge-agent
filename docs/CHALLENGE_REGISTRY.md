# Central Challenge Registry

`data/registry/` is the authoritative identity and provenance layer. Legacy
sources remain intact as migration inputs and compatibility data; they are not a
second allocator. Only `chess_app.registry.operations` allocates new challenge
IDs.

## Entities

- `challenges.jsonl`: one semantic challenge per record. Roots use `CHdddddd`;
  descendants use one `-dddd` suffix and record both immediate parent and root.
- `text_variants.jsonl`: exact wordings. Paraphrases retain a challenge ID.
- `annotations.jsonl`: versioned grammar candidates and review provenance.
- `training_examples.jsonl`: explicit input/target links.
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

The registry FLAN bridge extends an existing release using explicit `EX` IDs.
It freezes existing test membership, repairs inherited root-family crossings by
excluding the nonselected duplicate, and assigns new root families only to
train or validation. Its output is the ordinary prepared-dataset contract used
by the existing trainer.

## Viewer

The Viewer exporter writes under `data/registry/exports/` by default. Each
export contains `centralized_viewer.csv` plus diagnostic JSON files
for provenance, review status, dataset membership, and legacy mappings. The CSV
is suitable for upload to Google Sheets. Export is one-way; repository data
remains authoritative.
