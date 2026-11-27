# Central challenge registry

`data/registry/` contains the authoritative records:

- `challenges.jsonl`: semantic identities and root/derived ancestry.
- `text_variants.jsonl`: canonical wording and paraphrases.
- `annotations.jsonl`: grammar translations and append-only corrections.
- `training_examples.jsonl`: explicit wording-to-annotation links.
- `datasets.jsonl`: immutable, root-grouped split membership by example ID.
- `runs.jsonl` and `artifacts.jsonl`: historical execution provenance.
- `legacy_ids.jsonl`: permanent migration mappings.

New records are created through batch imports or synthetic ingestion. Translation
corrections append a new annotation whose `supersedes_annotation_id` points to
the previous version. New releases exclude superseded, unsupported, ambiguous,
assumption-bearing, and invalid grammar records.

Use `python nlp_data/main.py --help` for the maintained data operations. The
one-time migration module remains only to reproduce/audit historical registry
construction and must not be run over the canonical registry.

See [NATURAL_LANGUAGE_PIPELINE.md](NATURAL_LANGUAGE_PIPELINE.md) for formats and
end-to-end commands.

[Core (DS000008)](CORE_DATASET_FINAL_CANDIDATE_SELECTION.md) is the current
chess-agent training release. See [registered full-game training](../chess_app/mcts/README.md#registered-full-game-training)
for commands using `--dataset Core`. The previous releases DS000001–DS000007 remain
historical. DS000007 is a possible source for a future parser release, subject
to review for overlap with Core's validation and test sets.
