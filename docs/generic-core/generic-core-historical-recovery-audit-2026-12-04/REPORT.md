# Generic Core Historical Training Data Recovery Audit

Generated 2026-12-04. This was a read-only audit: registry, annotations, datasets, grammar/runtime code, and existing artifacts were not changed.

## Executive summary

The audit examined 542 distinct registry examples that appeared in training in DS000001?DS000007, while protecting every root, challenge, example, text variant, and canonical grammar found in any registered or prepared validation/test split. It found **13 newly recoverable challenge identities across 13 root families**, represented by **14 canonical/translation examples and 26 paraphrase examples**. These are candidates, not approvals.

Classification totals: 1. Ready to retain: 1, 2. Requires human approval only: 38, 3. Requires semantic review: 1, 5. Unsupported or ambiguous: 99, 6. Excluded due to holdout contamination: 358, 7. Excluded as redundant: 45.

## Sources inspected

- Registry datasets DS000001 through DS000008 (DS000008 is Core and was used for overlap/protection).
- Authoritative registry challenge, text-variant, annotation, review, training-example, and dataset ledgers.
- `artifacts/generic-core-consolidation/manual-01-02.json`.
- Core manifest and every discoverable `train.json`, `validation.json`, and `test.json` beneath `artifacts/`.
- Historical registry release manifest and archived/current NLP prepared compositions.

Registered split counts:

- DS000001: train 121, validation 31, test 31
- DS000002: train 280, validation 34, test 37
- DS000003: train 105, validation 24, test 21
- DS000004: train 169, validation 33, test 31
- DS000005: train 144, validation 33, test 31
- DS000006: train 145, validation 34, test 31
- DS000007: train 275, validation 89, test 71

## Holdout and provenance

Protected identities include 154 roots and 101 canonical grammars. A training example was excluded if any protected root/family, challenge ID, example ID, text variant, or canonical grammar matched. Mixed train/evaluation history always resolves to exclusion. Unresolved or unsupported annotations remain in the review inventory rather than being assumed safe.

## Prospective pool coverage

| Metric | Before recovery | After recovery |
|---|---:|---:|
| Training examples | 107 | 147 |
| Unique challenges | 107 | 120 |
| Root families | 106 | 119 |
| Unique canonical grammars | 107 | 120 |
| Canonical examples | 106 | 120 |
| Paraphrases | 1 | 27 |
| Compound unique grammars | 15 | 15 |
| Registered functions covered | 44/44 | 44/44 |
| Temporal/historical unique grammars | 33 | 38 |
| Bilateral unique grammars | 26 | 28 |

Top-level rule counts after recovery (unique grammar basis): ACHIEVE=26, AT_END=15, BEFORE=5, EACH_BLOCK=3, FORBID=68, SEQUENCE=4, WHEN=10, WITHIN=2, WITHIN_AFTER=5.

Missing registered functions after recovery: none.

Complexity after recovery: AST size {"count": 120, "min": 6, "p50": 20, "p90": 47, "p95": 58, "max": 108, "mean": 25.22}; AST depth {"count": 120, "min": 4, "p50": 6, "p90": 9, "p95": 9, "max": 12, "mean": 6.58}; grammar-aware tokens {"count": 120, "min": 15, "p50": 52, "p90": 119, "p95": 152, "max": 281, "mean": 64.88}.

## Translation quality and compatibility

- Parsing, static validation, and reward-machine compilation were executed against the current runtime for every translated historical candidate.
- Machine-checked but unapproved translations are retained as ?requires human approval only? when no specific semantic warning exists. Notes, assumptions, or reasons elevate a candidate to semantic review. Invalid or absent grammars are kept in the review inventory.
- Exact SELF/OPP, bilateral, ply/turn, and wording agreement cannot be proven mechanically; candidates with recorded assumptions are explicitly routed to semantic review. No translation was silently corrected.
- UTF-8 byte length and grammar-aware lexical length are recorded per row. The 512-byte agent limit is evaluated independently.
- Native FLAN-T5 token counts and the 384-token flag are null because neither `transformers` nor a local tokenizer checkpoint was available. No network download was attempted. This is the only incomplete requested measurement.

## Recommended workload and expansion

Human review should start with 1 semantic-review examples, then 38 machine-checked examples. Grammar correction/retranslation has 0 examples; unsupported/ambiguous has 99.

The semantic-review item is CH000093 / EX000089: its wording calls for an external Q&A action after a queen lands on the A-file, while the historical grammar encodes that event as `FORBID`, changing it into a loss condition. It must not be approved without clarifying the intended semantics or retranslating it.

After review, generate a staged **75?100 canonical synthetic challenges**, then recompute coverage; the prior ~150 target is no longer justified as a single batch. Prioritize the rarest top-level rules, missing/rare functions, compound temporal/historical constructions, SELF/OPP contrasts, and bilateral variants. Add paraphrases chiefly to semantically dense compound and rare-function examples that currently have none.

## Inventories

- `recovered-translations.json`: eligible canonical/translation examples.
- `recovered-paraphrases.json`: eligible historical paraphrases; not counted as new challenges.
- `requires-review.json`: approval, semantic, correction, and unsupported work queue.
- `all-historical-candidates.json`: complete classified historical training candidate ledger.
- `summary.json`: machine-readable counts, coverage, sources, and recommendations.

All source counts are non-exclusive across superseding dataset releases; uniqueness is enforced by registry example/challenge/root/grammar identity in the reported totals.
