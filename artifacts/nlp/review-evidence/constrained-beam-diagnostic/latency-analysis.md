# Inference latency

The matched diagnostic uses the RTX 4080 Laptop GPU with local Transformers 5.22.0 and PyTorch 2.11.0+cu128. It times single-input scored generation, tokenizer decoding and candidate validation. It records seconds per input and computes nearest-rank p95. The sum of these intervals is generation cost. Whole-pass timing also includes bookkeeping, output writes and, for width one, the separate unscored parity decode.

The ordinary greedy timing is recorded separately for width-one parity. It follows the scored call for the same input, so it can reuse prefix entries and does not capture cold-start cost. Use the scored width-one measurements for the matched latency ratios. The first segment used the original prefix traversal and the remainder used the binder shortcut described below. Completed rows were retained on resume.

The unscored parity pass measured mean / median / p95 of 0.80 / 0.65 / 1.55 s on Core, 0.77 / 0.54 / 1.25 s on Generic Core, and 0.55 / 0.47 / 0.99 s on Expanded Synthesis. The scored comparison includes diagnostic logit storage and has different prefix-cache exposure, so the timing difference is not an estimate of scoring overhead alone.

## Identified bottleneck

EX000587 reaches the existing length cap after producing a very long partial quantifier variable. Most vocabulary pieces that extend a bindable identifier keep the prefix valid. The original trie walk repeatedly invoked the full recognizer for those suffixes. In a cold single-prefix microbenchmark on a long version of that partial binder, the original mask lookup took **564 ms** and the optimized lookup took **16 ms**. Both returned the same ordered list of 8,627 allowed IDs. The comparison excludes model execution.

The shortcut applies only when the existing typed chart admits a partial binder. It skips reparsing ASCII-only identifier extensions within the existing byte limit. Punctuation, spaces and other branches still go through the full recognizer. Tests compare both token lists near the byte limit. This preserves the grammar and EOS contracts.

Wider beams expand more distinct prefixes through the typed recognizer and perform more model work per step. Active branches share immutable results by full prefix. Longer alternatives can keep a call running after its top hypothesis would have completed. These costs coexist with vocabulary-score storage required by the backend for returning sequence scores.

## Stopping-policy pilot

The initial four width-three inputs used the conservative `early_stopping="never"` policy. With positive length normalization it estimates the best possible running score using the maximum length. The full diagnostic uses Transformers' standard heuristic, `early_stopping=False`, which uses current length in the estimate. Both use a length penalty of 1.0. The pilot rows are separate from the reported rankings and latency aggregates.

| Core example | Conservative seconds | Standard seconds | Standard decoder steps |
|---|---:|---:|---:|
| EX000358 | 11.59 | 4.11 | 83 |
| EX000507 | 11.78 | 11.92 | 148 |
| EX000511 | 27.08 | 9.41 | 132 |
| EX000517 | 20.98 | 10.10 | 167 |

This pilot shows where stopping policy can dominate latency. It is sequential and too small to estimate the dataset-wide effect. The standard heuristic also makes these results specific to this search configuration.

In the full width-three Core pass, EX000657 took 41.15 s and searched 305 steps, while its rank-one candidate used only 57 output tokens. EX000593 took 32.53 s and searched 287 steps. All three returned candidates used 50 or 51 output tokens. These rows show why returned answer length alone does not explain tail latency.

| Width | Population | Mean seconds | Median seconds | p95 seconds | Total inference seconds |
|---:|---|---:|---:|---:|---:|
| 1 | Core NLP | 1.86 | 1.14 | 3.50 | 111.87 |
| 1 | Generic Core | 1.08 | 0.59 | 2.84 | 72.59 |
| 1 | Expanded Synthesis | 0.70 | 0.49 | 1.64 | 80.23 |
| 3 | Core NLP | 7.70 | 5.43 | 30.20 | 462.19 |
| 3 | Generic Core | 4.36 | 2.04 | 18.14 | 291.90 |
| 3 | Expanded Synthesis | 2.67 | 1.35 | 8.69 | 304.67 |
| 5 | Core NLP | 11.56 | 8.20 | 32.12 | 693.53 |
| 5 | Generic Core | 5.89 | 3.14 | 23.45 | 394.85 |
| 5 | Expanded Synthesis | 4.31 | 3.74 | 12.18 | 491.87 |

Width three took 1,058.9 seconds across the three populations. Its p95 ratios relative to scored greedy were 8.6× Core, 6.4× Generic Core and 5.3× Expanded Synthesis.

Total measured inference was 264.69 s at width one, 1,058.75 s at width three and 1,580.25 s at width five. These sums exclude abandoned attempts, checkpoint loads, warm-up and the second greedy parity pass. The final resumed block of 109 width-five synthetic inputs took 467.8 s wall time after warm-up. Completed runs from the earlier session were reused.

After the first width-five rows, the diagnostic resumed with two bounded recognizer caches for sealed lexical prefixes and variable-scope lookups. A replay of 158 sampled prefixes from stored width-three candidates returned identical ordered token masks and took 1.06 s with those caches versus 2.04 s without them. This is a mask-work measurement, not an end-to-end speedup. Rows after this resume carry `shared_lexical_cache: true` in the prediction log. The full latency table reflects the actual run and mixes timing segments. A fresh run from the final code uses the caches consistently.

### Compare the same inputs within each timing segment

Values are mean / median / p95 seconds. The width-one and width-three columns use only the inputs in each width-five segment. Neither earlier width used the new lexical caches in these recorded rows.

| Population and width-five cache state | Inputs | Width 1 | Width 3 | Width 5 |
|---|---:|---:|---:|---:|
| Core, before cache | 13 | 1.86 / 1.96 / 3.32 | 8.80 / 7.65 / 32.53 | 20.92 / 14.72 / 63.53 |
| Core, cache enabled | 47 | 1.86 / 1.02 / 7.86 | 7.40 / 4.99 / 30.20 | 8.97 / 5.42 / 31.31 |
| Generic Core, cache enabled | 67 | 1.08 / 0.59 / 2.84 | 4.36 / 2.04 / 18.14 | 5.89 / 3.14 / 23.45 |
| Expanded Synthesis, cache enabled | 114 | 0.70 / 0.49 / 1.64 | 2.67 / 1.35 / 8.69 | 4.31 / 3.74 / 12.18 |

The 13-row p95 is the maximum. The two Core segments contain different inputs, and width five was measured at a different time. Their difference is not an estimate of the cache's end-to-end effect. The pre-cache Core segment provides a like-for-like cache-policy comparison across widths, albeit with a small sample. The later segment shows that width five still costs more than width three on the same inputs even with the cache advantage. No completed evaluations were rerun to obtain a final-code, all-width latency comparison.
