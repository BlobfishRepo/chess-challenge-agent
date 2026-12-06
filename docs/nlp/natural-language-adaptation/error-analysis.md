# Error analysis

Transition comparisons use the policy-selected trained checkpoints: adaptation 100, control 100. Including update zero in selection chooses baseline for both arms, which would make transition analysis vacuous.

## Correctness transitions

| Population | Adaptation transition | Control transition | Count |
|---|---|---|---:|
| Core NLP | persistent-failure | persistent-failure | 49 |
| Core NLP | persistently-correct | persistently-correct | 9 |
| Core NLP | persistently-correct | regressed | 2 |
| Expanded Synthesis | corrected | corrected | 8 |
| Expanded Synthesis | persistent-failure | persistent-failure | 3 |
| Expanded Synthesis | persistently-correct | persistently-correct | 102 |
| Expanded Synthesis | regressed | regressed | 1 |
| Generic Core | corrected | corrected | 1 |
| Generic Core | corrected | persistent-failure | 1 |
| Generic Core | persistent-failure | corrected | 3 |
| Generic Core | persistent-failure | persistent-failure | 38 |
| Generic Core | persistently-correct | persistently-correct | 24 |

## Automated structural categories

These are lexical/structural tags, kept distinct from verified semantic interpretation.

| Category | Corrected | Regressed | Persistent failures |
|---|---:|---:|---:|
| actor and ownership | 9 | 1 | 81 |
| board-state versus move-event predicates | 0 | 0 | 31 |
| compound requirements | 2 | 0 | 85 |
| history references | 0 | 0 | 7 |
| logic and negation | 2 | 0 | 72 |
| moving versus captured piece | 0 | 0 | 3 |
| quantifiers | 8 | 1 | 23 |
| temporal rules and deadlines | 8 | 1 | 13 |

The paired row-level predictions in `prediction-comparison.csv` identify every corrected, regressed, shared, unique, and persistent case. The experiment did not include an independently validated natural-wording or unseen-subtree label, so apparent category changes must not be interpreted as verified semantic recovery.
