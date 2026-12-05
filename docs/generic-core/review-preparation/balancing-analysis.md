# Prospective balancing strategies

All scenarios use the same 50 Core training examples. Registry retention depends on validity and provenance. Initial release inclusion also depends on the training value of another instance of an already represented pattern.

| Scenario | Examples | Grammars | Paraphrases | FORBID examples | FORBID grammars |
|---|---:|---:|---:|---:|---:|
| Retain the full provisional pool | 454 | 197 | 156 | 300 | 114 |
| Cap repeated FORBID paraphrases | 395 | 197 | 97 | 241 | 114 |
| Keep all grammars and add 38 targeted paraphrases | 492 | 197 | 194 | 300 | 114 |
| Cap and add 38 targeted paraphrases | 433 | 197 | 135 | 241 | 114 |

The two expansion projections allocate 38 distinct new wording slots to non-FORBID targets. Counts for compound and function-based categories overlap because a target may cover several gaps. Per-rule and per-function distributions for the two existing-material scenarios are in the summary. Projected expansion has a fixed overall budget and a primary-priority allocation. Its exact per-rule increments depend on human selection of the anchor grammars.

The cap preserves canonical and alternate wordings and keeps at most one additional FORBID paraphrase per grammar, with Core membership fixed. It is a sensitivity test. During review, retain extra paraphrases when they express the same constraint through substantial changes in syntax or discourse framing. The summary records affected IDs for comparison.

## Structural clusters

The cluster screen masks piece types, square literals, and numeric constants while retaining function nesting and actor symbols. Four repeated templates emerged among single-rule FORBID grammars. This is an exact template screen. Reordered conjuncts and logically equivalent expressions can evade it, so a singleton should not be interpreted as proof of structural novelty.

- Retain pawn versus queen capture restrictions (EX000547 and EX000567). They provide a useful captured-unit contrast. Preserve the OPP major-piece versus ALL distinction (EX000250 and EX000298 families) because group restriction and unrestricted actor behavior differ materially.
- Screen the OPP destination-square families (EX000175 and EX000265 families) for wording and semantic value beyond a square substitution. Keep examples spanning distinct ways to express the same targeting condition and omit redundant variants from the initial release.
- Keep the existing Core anchor for the bilateral destination restriction. EX000691 is a candidate to retain in the registry and omit from the initial release if manual review confirms the destination change adds little. That extra omission would give 394 examples, 196 grammars, and 240 FORBID examples after the cap, or 432 examples after also adding the 38 non-FORBID paraphrases.
- Preserve distinctive FORBID patterns involving history, arithmetic, scope, or board predicates. Targeted reductions should fall on repeated instances of simple templates.

Start with the combined approach and calibrate the paraphrase cap after wording review. Adding 38 examples to the full pool leaves FORBID at about 61% of examples. Applying the cap first reduces that to about 56%, with the same grammar coverage.
