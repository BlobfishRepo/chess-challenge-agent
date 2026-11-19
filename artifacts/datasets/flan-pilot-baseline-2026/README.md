# FLAN pilot baseline

This is a separate pilot dataset, not an approved registry release. It contains
435 eligible registry examples and 501 structurally checked external
paraphrases. The paraphrases and suggested repairs have not been marked as
human-approved. Some registry examples are also unreviewed or developer seeds.
The source CSV and export hashes and per-split provenance counts are recorded
in `manifest.json`.

`train.json`, `validation.json`, and `test.json` contain 647, 154, and 135
examples. Connected challenge roots, identical canonical meanings, and
normalized wording stay in the same split. This does not detect every possible
semantic equivalence or guarantee unseen template families. The split is
deterministic with seed 2026.

`excluded-candidates.json` lists the 79 omitted candidate rows. Automated
semantic checks are conservative and incomplete; the remaining external
wordings still require manual review for faithful grammar, scope, temporal
boundaries, numerical comparisons and language quality.

The normal dataset loader verifies file hashes, split leakage and equality of
registry-backed rows against the current registry. Registry changes affecting
the selected examples will make this baseline fail validation rather than
silently changing the data. Rebuild it in a new directory if that happens.

No model has been trained. A future training command will require explicit
`--allow-seed-data` and `--allow-agent-labels`, because this pilot includes
those provenance types. Keep this dataset separate from production-approved
training data and do not interpret its validation score as performance on
fully human-reviewed, unseen challenges.
