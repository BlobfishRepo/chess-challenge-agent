# Final Generic Core paraphrase integration

All **49 outstanding submissions** were accepted and registered against the exact target grammars in the latest export. Thirty-eight were imported as supplied and 11 received wording corrections. There were no rejections, deferrals or defective underlying targets identified in this pass. EX001013 remains the previously fulfilled CH000981 paraphrase. Its historical and current examples retained their respective dispositions.

The [verification and ingestion ledger](verification-and-ingestion.json) records each submitted wording, final wording, correction reason, target grammar and hash, source identity, input token lengths, and new registry IDs. The [accepted inventory](accepted-paraphrases.json) contains the 49 new registered examples.

## Wording corrections

| Source | Change and reason |
|---|---|
| EX000753 | Made the two knight captures independently mandatory and clarified that the second capture itself may not give check. |
| EX000651 | Specified a rook move that gives check and made early rook check a failure. |
| EX000642 | Made the player and the strict earlier castling requirement explicit. |
| EX000630 | Specified the next SELF move and how distance is measured. |
| EX000709 | Tied the pawn or non-pawn response to the next turn after each opponent move. |
| EX000733 | Used the explicit opponent-capture trigger and the next queen move to the f-file. |
| EX000762 | Specified a SELF capture ban and a post-move attack observation in each completed block. |
| EX000666 | Specified an attacked pawn on each of the two files in the same post-move position. |
| EX000716 | Made the response conditional on taking another turn. A final pawn move creates no pending objective. |
| EX000718 | Scoped the castling restriction to SELF and made the friendly neighbor requirement explicit. For a non-pawn move with castling excluded, the post-move query around the origin reconstructs pre-move friendly adjacency by ignoring the mover. |
| EX000730 | Specified capture of a friendly queen by the opponent, exact adjacency after a capture, and the exception for the capturing SELF queen. |

## Combined prospective pool

| Metric | Before | After |
|---|---:|---:|
| Examples including Core training | 723 | 772 |
| Unique grammars | 365 | 365 |
| Root families | 359 | 359 |
| Compound grammars | 58 | 58 |
| Compound examples | 78 | 94 |
| FORBID grammars | 139 | 139 |
| FORBID examples | 355 | 378 |
| Paraphrase examples | 256 | 305 |
| Grammars with at least one paraphrase | 96 | 140 |

FORBID appears in 38.1% of unique grammars and 49.0% of prospective examples. Paraphrase coverage rose from 26.3% to 38.4% of unique grammars.

## Verification

The registry-backed import matched active source annotation IDs, exact grammar and wording hashes, and source variant lineage. All submissions cleared normalized and near-duplicate checks and Core holdout checks. The maximum prompted input lengths were 90 native tokens and 86 grammar-aware tokens against the 256-token limit.

All 49 exact targets parsed, passed static validation and compiled. Ten targeted runtime assertions passed for strict ordering of the second knight capture, final pawn moves and next-SELF responses, reconstruction of friendly adjacency, castling scope, and incomplete block handling. Registry integrity passed after ingestion, and **37 regression tests passed**. New records retain external-paraphrase provenance and machine-checked status. The release and approval ledgers were byte-identical across the write.
