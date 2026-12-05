# Family-disjoint split analysis

Seed 2026 and the existing connected-identity splitter assign all wordings of a target, variant lineage and connected contrastive families to one split. Group edges include centralized wording, grammar and lineage keys and a key for each contrast family. The release reuses no training anchors. It assigns 1,030 wordings to train and 114 to validation (9.97%). Ninety-five complete contrastive families are in train and six in validation.

| Tier | Train targets | Train wordings | Validation targets | Validation wordings |
|---|---:|---:|---:|---:|
| Fundamental | 209 | 483 | 8 | 22 |
| Basic composition | 88 | 253 | 2 | 4 |
| Advanced composition | 96 | 227 | 26 | 82 |
| Compound | 23 | 67 | 2 | 6 |
| Total | 416 | 1,030 | 38 | 114 |

The greedy splitter prioritizes broad top-level rule and function coverage and retains training representation of each represented function. It selected validation targets from 16 semantic profile labels. Advanced targets are overrepresented because they expose more distinct rule and function signals within the grouped budget. Basic composition has only two validation targets, so scores for that tier will be noisy. The immutable release records this allocation and the training plan recommends target-weighted diagnostics alongside the aggregate example score.

Validation includes actor, capture pair, logic, endpoint, motion, numerical comparison, board quantification, previous actor, periodic history, conditional response, deadlines, recurring blocks, prerequisites, ordered milestones, move groups, and terminal comparisons. Some specialized contrast dimensions appear only in training. The split keeps complete families together even where this reduces how many distinctions validation can represent.

Both Expanded Synthesis and Generic Core validation are protected before composition deduplication. The Core NLP projection contributes exactly 60 validation examples. The published membership includes no new test assignments, and the three-way validation composition includes no test rows.
