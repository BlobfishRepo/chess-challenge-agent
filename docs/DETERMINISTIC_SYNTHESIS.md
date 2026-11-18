# Deterministic challenge proposals

`nlp_data/main.py generate-deterministic` renders both grammar ASTs and English
from the same typed parameters. Twenty-one families are available: `move_piece`,
`capture_piece`, `destination_rank`, `destination_file`, `destination_color`,
`distance`, `required_event`, `move_group`, `capture_group`, `forbid_event`,
`end_piece_count`, `end_turn_number`, `periodic_move`, `event_count`,
`within_event`, `before_events`, `sequence_events`, `when_event`,
`within_after_event`, `each_block_event`, and `quantified_board`. Pieces are pawn through king; ranks 1–8,
files a–h, colors light/dark, distances 1–4, and required events capture,
check, and castling. Distance uses the grammar's square distance. Restrictions
support SELF, OPP, and BOTH. Required events support SELF and OPP only: an
unscoped ACHIEVE means either player, not that both players must act. BOTH for
event counting means the combined total across both players; BOTH for periodic
restrictions uses each moving player's own turn number. Board counts and
quantifiers are evaluated on the final SELF-win event. `FORALL` is true for an
empty collection. The end-turn template supports SELF only. Group parameters
are MINOR (knight/bishop), MAJOR (rook/queen), PIECE (non-pawn), and ALL.
Counts use 0, 1, 2, 4, and 8 where applicable, with EQ, LT, LTE, GT, and GTE;
intervals and offsets are bounded template parameters. Temporal rules refer to
individual plies, with trigger and deadline boundaries stated in the text.

The generator filters captures of a king (not legal chess), count predicates
`>= 0` and `< 0`, `<= 0` (equivalent to `= 0`), and integer comparisons that
duplicate another available threshold (`> 0`, `< 1`, `> 1`, and `< 2`). It
also drops the always-true end-turn predicate `>= 1`; player-turn numbering
starts at one. These are parameter exclusions, not a general solvability
filter. The report counts filtered parameter/scope combinations, duplicate
and limit rejections, validation failures, and generated castling-count
requirements above the standard-chess maximum. Such impossible requirements
are retained for explicit review. Other impossible or redundant conditions
may remain. Distance means the larger absolute change in rank or file.

Text is part of each example's identity: unchanged examples retain their IDs;
a wording correction deliberately creates a new ID and text hash so existing
review and provenance records cannot silently refer to altered text.

Generated proposals are pending review; grammar validation is not proof that
the English is faithful. Composition uses two independent top-level rules.
The default is single rules. `--per-grammar 2` permits an explicit BOTH wording
alongside the neutral one. IDs and output are stable for identical inputs and
seed. Duplicate normalized-text/canonical-grammar pairs are rejected against
the registry and the batch. Different wording for the same grammar is kept
up to the configured limit. The report includes scope exclusions and counts.

Preview, or explicitly save a new file (an existing file is never replaced):

```powershell
python nlp_data/main.py generate-deterministic --count 100 --seed 2026
python nlp_data/main.py generate-deterministic --count 100 --seed 2026 --per-family 20 --per-grammar 2 --output proposals.json --apply
python nlp_data/main.py generate-deterministic --variants --per-source 5
python nlp_data/main.py generate-deterministic --compose --families move_piece,capture_piece --scopes SELF,OPP,BOTH
python nlp_data/main.py validate-deterministic proposals.json
python nlp_data/main.py summarize-deterministic proposals.json
```

Existing-challenge variants require an active, approved annotation whose exact
canonical grammar and normalized English match a template. Unmatched approved
annotations are reported rather than reinterpreted. This deliberately strict
rule includes explicitly reviewed wording aliases. `--variants` reports each
active approved annotation as matched or unmatched with a reason. New semantic
variants retain source/root IDs and hashes for stale-source checks. Matching is
conservative and depends on the selected families and scopes; unsupported
wording or grammar is not inferred.

For external paraphrasing, create an export with `--apply`; send its JSON to
the paraphraser and ask it to return the following response format. The batch
ID, source IDs and grammar hashes must be copied from the export. Do not ask it
to translate or change grammars.

```powershell
python nlp_data/main.py export-deterministic-paraphrases proposals.json --count 3 --output paraphrase-export.json --apply
python nlp_data/main.py import-deterministic-paraphrases proposals.json paraphrase-export.json response.json --output paraphrases.json --apply
python nlp_data/main.py merge-deterministic proposals.json paraphrases.json --output combined.json --apply
```

```json
{"schema":"paraphrase-response-v1", "batch_id":"COPY_EXPORT_BATCH_ID", "examples":[
  {"example_id":"COPY_EXAMPLE_ID", "grammar_sha256":"COPY_GRAMMAR_HASH", "paraphrases":["Alternative wording."]}
]}
```

The importer rejects unknown/stale sources and exact or very similar wording,
reports missing records, and copies the original grammar. Accepted text is
still pending human review: these checks do not establish equivalence. Review
each accepted wording against its grammar before approval. To preserve wording
identity, combine a proposal and its paraphrases in one batch before ingestion;
the existing ingestion groups identical meanings together. Preview ingestion
first, then explicitly apply only after inspecting the report:

```powershell
python nlp_data/main.py ingest-deterministic combined.json --run-id my-proposals
python nlp_data/main.py ingest-deterministic combined.json --run-id my-proposals --apply
python nlp_data/main.py export-review --output review.json
python nlp_data/main.py approve-annotations approvals.json --batch-id my-review
python nlp_data/main.py approve-annotations approvals.json --batch-id my-review --apply
```

Use the existing hash-bound approval manifest described in
`NATURAL_LANGUAGE_PIPELINE.md`. Newly ingested deterministic proposals are
excluded from dataset resolution until approved. Historical records retain
their previous eligibility policy. No release or model is created by these
commands. The current implementation does not generate all grammar families,
search for semantic duplicates, or establish paraphrase fidelity automatically.
