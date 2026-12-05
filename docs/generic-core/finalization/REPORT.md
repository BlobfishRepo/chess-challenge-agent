# Generic Core publication

**Generic Core (DS000009)** is published in the local registry as an immutable NLP training release. It contains **599 training examples and 67 validation examples**, with the validation fraction at 10.1%. Core's ten test examples serve as the final NLP benchmark.

The 772-example combined inventory included 50 Core agent-training examples. The separate Generic Core candidate inventory had 722 rows. Excluding the 51 Core-overlapping rows left 671 independent candidates. Five more rows are deferred under the shared 512-byte contract, leaving 666 published examples. There were no additional holdout conflicts or token-budget exclusions.

## Core evaluation and protection

The `core-nlp` selector exposes zero training rows, 60 validation rows and ten test rows from DS000008. The agent still resolves the original 50/10/10 membership. The existing dataset ledger bytes were preserved, with only the new release appended. The clean agent branch was used as the integration reference.

The two NLP composition paths now check active holdouts before deduplication. All 70 Core rows, published Generic Core validation, and evaluation collections explicitly designated active in registry metadata are automatically protected. Users can still request historical or other holdouts explicitly. Protection covers root and challenge ancestry, variant and example lineage, normalized wording, and structural parsed-grammar identity. Missing required holdouts or splits raise an error. The two Generic Core splits share no protected keys with Core or each other.

## Published coverage

| Metric | Train | Validation |
|---|---:|---:|
| Examples | 599 | 67 |
| Root families | 289 | 18 |
| Canonical grammars | 291 | 19 |
| Compound grammars | 48 | 3 |
| Compound examples | 77 | 3 |
| Paraphrase examples | 276 | 2 |
| Top-level rule families covered | 9 of 9 | 9 of 9 |
| Grammar functions covered | 44 of 44 | 44 of 44 |

| Rule family | Train grammars | Validation grammars |
|---|---:|---:|
| FORBID | 99 | 12 |
| ACHIEVE | 67 | 2 |
| AT_END | 34 | 2 |
| BEFORE | 16 | 1 |
| SEQUENCE | 15 | 1 |
| WHEN | 25 | 1 |
| WITHIN | 20 | 1 |
| WITHIN_AFTER | 21 | 1 |
| EACH_BLOCK | 17 | 1 |

Caps were 256 prompted input tokens and 384 output tokens. The published split maxima were 137/298 (native train), 131/278 (grammar-aware train), 100/190 (native validation), and 94/159 (grammar-aware validation), respectively. Small and base tokenizers gave identical counts within each mode. The longest serialized grammars were 470 bytes in training and 317 bytes in validation. [Full distributions and per-function counts](summary.json)

## Deferrals

CH000253 (602 bytes) and B13 / CH001111 (620 bytes, four wordings) fit the NLP token budgets. The shared length check occurs in the registry, supervised target, and model-response paths. They remain in the prospective inventory with their existing provenance and are deferred from this release pending a separate compatibility change. A7 and A8 remain deferred from the earlier authored pass at 552 native and 402 grammar-aware output tokens each. [Per-row exclusions and holdout matches](excluded-and-deferred.json)

Published Generic Core resolves machine-checked registry labels through the NLP path. These labels remain marked machine-checked, and training still requires its explicit label opt-ins. The agent loader's defaults and observation limits are unchanged.

## Readiness

Deterministic split replay matched the published membership and manifest hash. Both registry and prepared-reference composition resolved the published release. The experiment composition resolved 599 training rows, separate validation memberships of 67 and 60, and zero test rows. All four command preflights reached the model-loading boundary. Two standalone validation command preflights selected exactly the intended rows without model inference.

The four cached Transformers tokenizer configurations passed the training code's exact round-trip and budget checks for all 726 training and validation rows. The grammar-aware preflight exposed two decoding issues: adjacent added tokens could lose the separator between the translated status and the grammar, and added-token spaces could be counted against the serialized grammar cap. The NLP decoder and parser now handle both cases while enforcing the existing canonical-byte limit. Representative and maximum-length target prefixes reached EOS in all four modes. **97 regression tests passed** in the project environment.

[Four experiment commands and release replay instructions](TRAINING.md) · [Registry release manifest](manifest.json) · [Resolved training composition](training-composition.json)
