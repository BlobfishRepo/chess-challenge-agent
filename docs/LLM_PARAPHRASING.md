# LLM paraphrase preparation and review

The files under `artifacts/datasets/paraphrase-preparation/` are proposals, not a dataset release:
`preview-export.json` contains one source per family for the first inspection;
`preview-sources.json` is its matching source batch. `export.json` and
`sources.json` contain the full balanced batch. The two exports have different
batch IDs: always pair each response with the export and source batch used to
produce it. Export metadata includes the template, scope, generation method,
source identities and source hashes. The original source batch also retains
the complete generation parameters and provenance.

To produce another selection without overwriting existing files:

```powershell
.\.venv\Scripts\python.exe nlp_data\paraphrase_prep.py --output-dir artifacts\datasets\new-paraphrase-batch --seed 2026 --apply
```

Give the model the preview export and this instruction:

> For each source record, propose three natural, substantially distinct chess
> challenge descriptions. Preserve every rule in its grammar exactly. Do not
> change player scope, capture target, piece groups, inclusive or exclusive
> comparisons, event counts, turn numbering, timing boundaries, or whether an
> event is optional. A combined count covers both players together; BOTH in a
> periodic restriction counts each player's own turns. For `WHEN`, the response
> is due on the next SELF turn and a trigger never satisfies its own obligation.
> For `BEFORE`, the second event is optional and the first must be on an earlier
> move. `SEQUENCE` requires both events and disallows the later event first or
> simultaneously with the initial first event. For `WITHIN_AFTER`, the window
> starts after the trigger and includes its deadline; overlapping triggers each
> create an obligation. `EACH_BLOCK` uses consecutive fixed groups from the
> beginning, and an incomplete final group is exempt. `AT_END` applies on the
> final SELF win event. `FORALL` is true for an empty collection. A chess move
> in a global window means one player action, not a pair of actions. Keep any
> needed clarifications, even if they make a sentence less concise. Never
> change a rule to make it achievable. Do not supply or alter grammar. If you
> cannot confidently preserve a rule, return fewer than three wordings for it.
> Return only JSON with the response schema below; copy every example ID and
> grammar hash exactly, and copy the export's batch ID.

```json
{"schema":"paraphrase-response-v1", "batch_id":"COPY_BATCH_ID", "examples":[
  {"example_id":"COPY_ID", "grammar_sha256":"COPY_HASH", "paraphrases":["...", "...", "..."]}
]}
```

Save the response to a new file, then run a non-writing validation first:

```powershell
.\.venv\Scripts\python.exe nlp_data\main.py import-deterministic-paraphrases artifacts\datasets\paraphrase-preparation\preview-sources.json artifacts\datasets\paraphrase-preparation\preview-export.json response.json
.\.venv\Scripts\python.exe nlp_data\main.py import-deterministic-paraphrases artifacts\datasets\paraphrase-preparation\preview-sources.json artifacts\datasets\paraphrase-preparation\preview-export.json response.json --output artifacts\datasets\preview-drafts.json --apply
.\.venv\Scripts\python.exe nlp_data\main.py merge-deterministic artifacts\datasets\paraphrase-preparation\preview-sources.json artifacts\datasets\preview-drafts.json --output artifacts\datasets\preview-combined.json --apply
```

The importer verifies batch and grammar hashes, source IDs, malformed text,
requested counts, and exact/near duplicates against the source batch and the
current registry. It never takes a grammar from the response. Accepted drafts
remain pending review; structural checks do not establish semantic fidelity.
Inspect accepted drafts and rejected/missing records manually before moving to
the full batch. With an explicitly approved later ingestion, use the existing
`ingest-deterministic` and hash-bound `approve-annotations` commands described
in `DETERMINISTIC_SYNTHESIS.md`. Those commands are not run by preparation.

For future evaluation, request the optional
`create-release --split-strategy grouped_by_root_and_grammar` strategy: it
keeps connected source roots, identical normalized wording and canonical grammars in the same
partition, including generated wordings and independent examples. This is a
new release strategy; the historical default remains root grouping. No split
is assigned by this preparation, and no release is created here. Exact grammar
grouping cannot detect all semantically equivalent grammars, nor does it by
itself guarantee separation by template family or parameter variant. Audit
those broader evaluation goals separately. Root and grammar links can also
form large connected groups, so inspect split sizes before relying on them.
