# Decoding and confidence

The constrained greedy decoder produced executable translations on 240 of 241 validation examples at epoch 20. The only unfinished generation was EX000587. Formal validity is rarely what prevents the stored output from matching the reference.

## Teacher-forced diagnostic

Eight selected epoch-20 errors span logic, actor, pieces, quantification, geometry and history. For each, the diagnostic uses the checkpoint's own tokenizer and teacher-forced reference prefix. It intersects the logits with the production prefix callback's allowed set, then compares the reference subtoken with the highest allowed logit at the first retokenized disagreement. EOS is included in reference checks. Full per-reference NLL and local rankings are in `confidence-probe.json`.

| Example | Observed disagreement | Ref rank | Top–ref logit gap |
|---|---|---:|---:|
| EX000097 | CAP versus NOT branch | 2 | 1.32 |
| EX000154 | Piece-group comparator versus capture-first branch | 2 | 3.25 |
| EX000427 | SELF versus OPP | 2 | 0.58 |
| EX000517 | History inequality versus equality continuation | 2 | 3.70 |
| EX000555 | Group-test IN versus EQ branch, before file selection | 3 | 1.26 |
| EX000602 | Quantifier versus AND | 2 | 0.14 |
| EX000661 | Continue the predicate list versus close | 2 | 1.47 |
| EX000671 | BEFORE versus FORBID | 2 | 0.30 |

All reference steps were allowed in these eight rows. At the sampled divergence, the allowed top subtoken agreed with the retokenized stored output in all eight. Reference mean per-token NLL ranged from .038 to .479. NLL averages easy syntax tokens with difficult decisions, so low NLL can coexist with an early semantic mistake. In EX000154 and EX000555 the first token disagreement precedes the final semantic divergence. This diagnostic retokenizes the stored raw string and conditions on the reference history. It does not recover the original token trace and does not establish scores after the generated trajectory diverges. A locally high rank cannot guarantee that a beam keeps the reference alive or ranks it first.

## Implementation readiness

The production `GreedyGrammarLogitsMask` explicitly requires one row and one beam. The underlying `PrefixAllowedTokens` recognizer computes allowed sets from the complete prefix, which enables a beam-compatible adapter. Reconstruct text for each active beam from that beam's IDs. Cache by immutable decoded prefix or token prefix. Beam reordering then requires no separate mutable parser state. Keep loop diagnostics per candidate instead of using shared `last_prefix`. Reset run-local caches and bound prefix cache size.

Use a beam-aware logits processor or prefix callback in the existing generation path, preserving the width-one output as the regression reference. Handle EOS completion and padded or completed beam rows, and track truncation and constraint failure per candidate. Score with masked log probabilities and log normalization settings. Define oracle accuracy over distinct executable canonical candidates. Keep reference comparison in the evaluation layer. Test width-one parity, converging and splitting prefixes, beam reorder, shared-cache correctness, EOS/padding, max length, rejection-status paths, and deterministic ranking and deduplication.

Profile widths 1, 3 and 5 with identical prompts and limits. Wider beams increase decoder state and callback work roughly with live beam count, although shared-prefix caches can amortize recognition. Measure median and p95 latency, memory and distinct candidate counts before enabling it in production.
