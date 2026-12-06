# Constrained beam diagnostic

[Evidence directory](../../../artifacts/nlp/review-evidence/constrained-beam-diagnostic/) · [Latency analysis](../../../artifacts/nlp/review-evidence/constrained-beam-diagnostic/latency-analysis.md) · [Machine-readable summary](../../../artifacts/nlp/review-evidence/constrained-beam-diagnostic/summary.json)

The [raw ranked predictions](../../../artifacts/nlp/review-evidence/constrained-beam-diagnostic/predictions.jsonl) have SHA-256 `bbb13dba8fd80447f8b2524db5443079baee98400e162e0a3ec8613b1a43e57f`.

Core top-1 stayed at 11/60 at every width. Widths three and five each reached 15/60 oracle. On the 47 Core inputs measured with the lexical cache at width five, p95 was 31.31 s versus 30.20 s for width three on those inputs. That comparison uses different cache policies. Keep greedy as the interactive default.

The seq2seq inference API and CLI support configurable beam width and candidate count. Greedy decoding remains the default. Width one uses the existing optimized greedy mask. Widths above one use the installed Transformers beam-search implementation and a row-wise adapter around the existing typed prefix recognizer. Constraints are reconstructed from each current prefix, including after a reorder. Shared cached values are keyed by prefix rather than beam index. Invalid branches receive no finite continuation and incomplete candidates fail the existing EOS check. Both tokenizer modes use the same adapter.

The first width-one sweep exposed a slow partial quantifier binder on the known EX000587 truncation. A chart-guarded identifier extension shortcut cut a representative cold lookup from 564 ms to 16 ms with identical allowed-token order. The diagnostic resumed from the last complete row, and width-one parity remained a gate for wider search. See the latency analysis for timing caveats.

The width-one pass matched all 241 ordinary greedy token sequences, decoded strings, statuses, validity flags and exact-match results. It also matched all 241 stored epoch-20 raw strings and completion flags. Latency is measured separately because the unscored replay ran after the scored call and could reuse prefix cache entries. The focused tests cover reordered prefixes, invalid branches, EOS, canonical deduplication, score ordering and both tokenizers. A live grammar-aware checkpoint smoke test returned three executable candidates. The full evaluation used the native checkpoint and the installed Transformers 5.22.0 runtime. Other Transformers versions were outside the full benchmark.

The evaluation uses the selected expanded FLAN-T5 Base native checkpoint, epoch 20, and the existing Core NLP, Generic Core, and Expanded Synthesis validation memberships. Candidate scores are length-normalized model log probabilities over emitted tokens, including EOS for completed generations. The grammar mask removes forbidden continuations without renormalizing the allowed choices. The evaluator scores original rank-one output and searches distinct executable canonical candidates for oracle exact match. It does not use the reference to rerank or select inference outputs. Syntax and static validity are independently checked on raw strings, so a parseable string without EOS can still be an incomplete, non-executable result.

## Full validation results

| Width | Population | Top-1 exact | Oracle exact | Top-1 status / syntax / static / executable¹ | Top-1 incomplete | Incomplete among all candidates | Mean distinct executable |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Core NLP | 11/60 | 11/60 | 60/60 | 0 | 0/60 | 1.00 |
| 1 | Generic Core | 24/67 | 24/67 | 66/67 | 1 | 1/67 | 0.99 |
| 1 | Expanded Synthesis | 103/114 | 103/114 | 114/114 | 0 | 0/114 | 1.00 |
| 3 | Core NLP | 11/60 | 15/60 | 60/60 | 0 | 0/180 | 2.95 |
| 3 | Generic Core | 26/67 | 30/67 | 67/67 | 0 | 0/201 | 2.88 |
| 3 | Expanded Synthesis | 103/114 | 112/114 | 114/114 | 0 | 0/342 | 2.68 |
| 5 | Core NLP | 11/60 | 15/60 | 60/60 | 0 | 4/300 | 4.87 |
| 5 | Generic Core | 26/67 | 31/67 | 67/67 | 0 | 0/335 | 4.87 |
| 5 | Expanded Synthesis | 103/114 | 113/114 | 114/114 | 0 | 0/570 | 4.55 |

¹ The four independently computed rank-one validity counts happen to be equal for each row. All five incomplete candidates reached the generation cap. Counts and denominators give the corresponding rates. Rank-one executability was 240/241 for greedy and 241/241 at both wider widths.

| Width | Population | Greedy correct preserved | New top-1 correct | Top-1 regressions | Greedy misses recovered below rank one | No reference recovered |
|---:|---|---:|---:|---:|---:|---:|
| 3 | Core NLP | 11 | 0 | 0 | 4 | 45 |
| 3 | Generic Core | 24 | 2 | 0 | 4 | 37 |
| 3 | Expanded Synthesis | 103 | 0 | 0 | 9 | 2 |
| 5 | Core NLP | 11 | 0 | 0 | 4 | 45 |
| 5 | Generic Core | 24 | 2 | 0 | 5 | 36 |
| 5 | Expanded Synthesis | 103 | 0 | 0 | 10 | 1 |

The log contains 723 ranked input rows and 2,169 raw candidates. Oracle scoring preserves historical canonical identity. The analysis also counts normalized structural alternatives separately to gauge superficial variety, without using that normalization for exact match. For Core, the mean structural count is 2.90 at width three and 4.75 at width five. The added alternatives at width five therefore go beyond exact duplicates, yet fail to recover new Core targets. The Core rank-one outputs with repeated identical logical operands fall from two in greedy to one at each wider width. Of the four Core lower-rank references, two are longer than the top answer and two are equal in length, with an average gap of three tokens. Premature closure or omitted predicates explain some cases. There is insufficient evidence to attribute the overall ranking error to length normalization alone.

## Core alternatives at width three

Width three preserved all 11 correct greedy outputs at rank one. It improved oracle exact match by four cases. These are substantive differences between executable candidates.

| Core example | First reference rank | Semantic difference from rank one | Score gap |
|---|---:|---|---:|
| EX000639 | 2 | Triggered deadline is eight plies instead of four | .0131 |
| EX000651 | 3 | The rook milestone also requires check | .0207 |
| EX000661 | 2 | The winning knight move must give checkmate | .0281 |
| EX000674 | 3 | Recurring blocks use 24 plies instead of 12 | .0841 |

Width five recovered the same four Core references at ranks 2, 5, 2 and 3 respectively, in the order shown above. Its rank-one accuracy also stayed at 11/60. The ordered rook-and-check requirement moved from rank 3 to rank 5, illustrating that wider search can add higher-scoring distractors.

The paired recovery flags are overlapping structural diagnostics. Neither width recovered any of the 28 misses flagged for actor or ownership, 21 for piece-role expressions, 24 for logic or negation, 11 for history, 15 for quantifiers, or six with compound references. The two deadline corrections change constants inside already-selected temporal rules. The two event corrections add a check or checkmate condition inside otherwise plausible structure. These are missing semantic requirements even though the prior audit's AST-size heuristic did not flag them as omissions. No recovered case repairs an incorrect board-state interpretation, binder, or combination of top-level rules. See `core-recovery-analysis.csv` for per-input flags and candidate ranks.

## Confidence-probe follow-up

Only two of the eight locally promising continuations survived as complete exact matches at either wider setting. EX000097 (Generic Core) ranked first at both widths. EX000661 (Core) ranked second at both. EX000154, EX000427, EX000517, EX000555, EX000602 and EX000671 remained unrecovered. Teacher-forced next-token rank identified viable local choices but did not predict whether an entire reference would survive pruning and sequence-level scoring.

## Recommendation

Keep greedy as the interactive default and keep beam search available for offline review. Width three clears the Core oracle threshold of three additional targets and preserves executability, but it leaves Core rank-one accuracy unchanged and raises measured p95 from 3.50 s to 30.20 s. Width five adds no further Core recovery. Proceed with the planned short natural-language adaptation as the next experiment. Defer reranking until candidate generation is practical for its intended interface. This diagnostic did not start adaptation or train any model.

## Reproduce

From the repository root in PowerShell, use the local NLP environment and a fresh directory for a repeated diagnostic:

```powershell
$py = '.\.venv\Scripts\python.exe'
$checkpoint = 'runs/expanded-synthesis-base-native-30ep-v1/best'
$text = 'You cannot castle until you have made a capture.'

# Ordinary constrained greedy inference
& $py -B -m chess_app.nlp translate $text --backend seq2seq --checkpoint $checkpoint --device cuda --show-raw

# Constrained beam inference, keeping all three ranked hypotheses
& $py -B -m chess_app.nlp translate $text --backend seq2seq --checkpoint $checkpoint --device cuda --show-raw --beam-width 3 --candidate-count 3

# Beam diagnostic across all three unchanged validation populations
& $py -B -m artifacts.nlp.review-evidence.constrained-beam-diagnostic.run_diagnostic --device cuda --output 'artifacts/nlp/review-evidence/constrained-beam-diagnostic-replay'

# Continue a diagnostic from its existing complete prediction rows
& $py -B -m artifacts.nlp.review-evidence.constrained-beam-diagnostic.run_diagnostic --device cuda --resume

# Regenerate machine-readable reports from the stored predictions
& $py -B -m artifacts.nlp.review-evidence.constrained-beam-diagnostic.run_diagnostic --report-only

# Profile prefix handling and model generation for a single input
& $py -B scripts/profile_constrained_decoding.py --checkpoint $checkpoint --text $text --device cuda --beam-width 3 --candidate-count 3

# One population through the standard evaluation CLI
& $py -B -m chess_app.nlp evaluate --dataset-id core-nlp --split validation --backend seq2seq --checkpoint $checkpoint --device cuda --beam-width 5 --candidate-count 5 --output core-beam5.json

# Regression tests
& $py -B -m pytest -p no:cacheprovider -q tests/test_beam_decoding.py tests/test_constrained_decoding.py tests/test_nlp.py tests/test_nlp_training.py
```
