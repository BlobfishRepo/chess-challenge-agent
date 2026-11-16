# Archived NLP experiments

This directory preserves superseded experiment datasets, configurations,
predictions, and training reports. These files are historical evidence, not
current training inputs or model checkpoints.

It also contains every tracked self-contained/materialized NLP dataset from
the legacy workflow, including the combined FLAN dataset, Viewer pair exports,
the realistic prepared dataset, and synthetic demonstration datasets. Their
registered IDs and contents are unchanged; registry location metadata points
to this archive.

New registry dataset releases store only ID membership in
`data/registry/datasets.jsonl`. A trainer reference contains only a manifest and
resolves text and targets from the central registry in memory.
