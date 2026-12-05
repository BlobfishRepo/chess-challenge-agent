# Generic Core deterministic synthesis execution

The counts below record the synthesis run at completion. The subsequent [CH000981 investigation and resolution](CH000981-investigation.md) replaced three candidate rows and added one paraphrase. The [final paraphrase integration](../paraphrase-integration/REPORT.md) fulfilled the other 49 targets and brought the live prospective inventory to 772 examples with Core training.

Run `generic-core-det-20261204-v1` used seed **20261204** and generator version `generic-core-profiles-v1`. It accepted and registered **125 unique targets**, including **30 compounds**, with the requested allocation in every family. Three proposals were rejected because a required legal-transition witness could not be found in the fixture set. Their profiles and targets are preserved in the rejection inventory. A failed witness search establishes a validation gap for that proposal.

| Primary family | Accepted | Compound subset |
|---|---:|---:|
| Quantified board states | 18 | 4 |
| Triggered deadlines | 15 | 4 |
| Recurring block objectives | 13 | 3 |
| Ordered milestones | 12 | 3 |
| Cumulative event counts | 15 | 4 |
| Prerequisite relationships | 10 | 3 |
| Conditional responses | 12 | 3 |
| Opening objectives | 10 | 2 |
| Terminal comparisons | 10 | 2 |
| History and periodic restrictions | 10 | 2 |

The profile path extends the existing deterministic CLI with `generate-deterministic --profile-plan generic-core`. It takes `--profile-inventory`, `--profile-tokenizer`, `--profile-run-id`, and the existing `--seed` and output options. Replay uses the same pre-ingestion registry and inventory, because previously accepted grammars are grounds for rejection on a subsequent run. The legacy generation option path and seed behavior remain available.

Typed predicates generate both wording and grammar. Named profile buckets are sampled in seeded rotation within each allocation. The compound profiles pair related obligations deliberately, such as ordered milestones with terminal board state, or a strict prerequisite with a requirement to complete the guarded event. Authored seed references are informative structural provenance. Generated targets were created as independent registry identities.

## Acceptance and ingestion

All accepted targets passed parsing, static validation, reward-machine construction, duplicate and active holdout checks, and both tokenizer budgets. Grammar comparison normalizes top-level order and repetition, commutative operands for the selected operators, and bound-variable names. This is structural identity. Batch maxima were 119 native tokens, 102 grammar-aware tokens, and 194 bytes.

The run recorded **452 behavioral assertions**, including a joint completion trace for each compound and negative cases for individual obligations. Fixtures exercised actor scope, inclusive boundaries, early termination, trigger repetition, quantified board predicates, and prerequisite order where relevant. The traces use locally legal moves on fixture positions and can splice positions or skip plies. Their success does not establish a reachable full game. Deterministic replay produced the same accepted and rejected artifacts before ingestion.

The standard proposal adapter replayed the profile fixture evidence during ingestion. The 125 resulting annotations use machine-checked synthetic provenance. Validation passed after writing, and the dataset releases and approval ledger were verified byte-for-byte. The selected deterministic, CLI, grammar, reward-machine, and registry regression suites passed **122 tests**.

## Prospective pool with Core training

| Metric | Before | After |
|---|---:|---:|
| Examples | 597 | 722 |
| Unique grammars | 240 | 365 |
| Root families | 234 | 359 |
| Compound grammars | 28 | 58 |
| FORBID grammars | 129 | 139 |
| FORBID examples | 345 | 355 |

FORBID now appears in 38% of grammars and 49% of training examples. All nine rule families and all 44 registered functions appear in the updated pool. In unique grammar counts, FORALL rose from 3 to 24, DEFENDED from 8 to 48, COUNT_EVENTS from 13 to 28, SEQUENCE from 6 to 18, and EACH_BLOCK from 7 to 20. Full distributions are in the summary.

| Length across prospective examples | Median | 90th percentile | Maximum |
|---|---:|---:|---:|
| Native tokenizer | 53 | 110 | 370 |
| Grammar-aware tokenizer | 42 | 94 | 336 |
| Serialized bytes | 83 | 177 | 620 |

The inherited NLP-only blockers are CH000253 at 602 bytes and B13 / CH001111 at 620 bytes, including its three paraphrases. Their current shared registry and NLP target contract still rejects those byte lengths. A7 and A8 remain deferred for token length. The batch introduced no new NLP-only items.

## Paraphrase export

The registry-backed export carries **50 distinct existing grammar targets** with stable example, annotation and text variant IDs, exact target strings and hashes, existing wordings, and notes on interpretation. Forty-four selected grammars have zero registered paraphrases. The export fills every requested category, and each target requests one new wording.
