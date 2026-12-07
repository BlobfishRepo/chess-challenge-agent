# Training language and coverage

| Population | Examples | Targets | Mean words | Word types | Repeated masked frame rows | Grammar-like wording proxy |
|---|---:|---:|---:|---:|---:|---:|
| Generic Core train | 599 | 291 | 19.81 | 676 | 22/599 | 185/599 |
| Expanded Synthesis train | 1,030 | 416 | 15.99 | 295 | 763/1,030 | 739/1,030 |
| Generic Core validation | 67 | 19 | 11.82 | 214 | 2/67 | 7/67 |
| Expanded Synthesis validation | 114 | 38 | 19.75 | 195 | 8/114 | 67/114 |
| Core NLP validation | 60 | 60 | 12.10 | 199 | 0/60 | 0/60 |

Words are lowercased alphanumeric spans. Masked frames collapse common actor phrases, piece names, square coordinates and numbers, retaining the rest of the text. Expanded training has 424 resulting frames, compared with 587 in Generic Core training. The grammar-like marker list includes “this condition,” “must satisfy,” and stock failure and obligation frames. It is a narrow proxy, not a general formality classifier. Word-type totals are sensitive to sample size and shared terminology. Expanded training has 295 types in 16,470 word tokens, compared with 676 in 11,866 for Generic Core.

Explicit actor-word markers are present in 983/1,030 expanded train examples, 398/599 Generic Core train, 42/67 Generic Core validation, 85/114 expanded validation and 24/60 Core validation. Temporal-word markers in the same order are 182, 272, 6, 15 and 13. Multiple-sentence proxies are 95, 125, 8, 12 and 9. Markers also capture possessives and ordinary uses of terms, so they do not directly count semantic scope or time constraints. The Core examples often package conditions into short chess idioms, such as “until you've made a capture,” “land on the a-file,” or “touch” for post-move adjacency. Narrative framing (“Chess, but …”) and implied actor or terminal requirements are visible in the manually inspected examples. The audit did not infer narrative intent from provenance labels.

Expanded training comprises 416 deterministic primary wordings, 350 deterministic alternatives and 264 inbox paraphrases. Generic Core training is mixed. Registry labels count 269 agent annotations, 29 human annotations, seven developer references, 145 deterministic synthetic rows without expanded-style proposal metadata, 118 registry proposals with primary synthetic metadata, and 31 external paraphrases. Those annotation labels describe label provenance and do not establish who originally authored every challenge. Core validation has 52 agent labels and eight human labels.

Expanded contributes **63.2% of training wordings and 58.8% of targets**. Its tier counts are 483 fundamental, 253 basic, 227 advanced and 67 compound wordings, versus 209, 88, 96 and 23 targets under published tier definitions. Thus tiers 1–2 contribute 736/1,629 combined examples (45.2%) from expansion alone. The target share of these two tiers is 297/707 (42.0%) from expansion alone. A FORBID rule is counted in 258 expanded train targets, versus 104 Generic Core train targets. Repeated actor, origin/destination and role frames supply useful controlled contrasts, while their large example share also raises the likelihood of a template-shaped output on unfamiliar wording.

## Core coverage diagnosis

All 60 Core targets have their individual functions represented in training. Among the 49 misses, 36 include an unseen abstracted subtree, nine share a full abstract skeleton, 12 have nearest abstract subtree Jaccard at least .75 and three have word Jaccard at least .50. Only one satisfies both descriptive thresholds. These similarity thresholds are triage tools. A close match can still omit a binding or operator, and common words can obscure different meaning.

The probe tier gives priority to compounds, then temporal, historical, quantified or numerical expressions, then distinguishes small from larger stateless trees. It is not the released tier. On Core, baseline→expanded exact counts across these tiers are **1→1 of 1**, **1→0 of 5**, **7→10 of 48**, and **0→0 of 6**. Generic Core counts are **15→14 of 27**, **7→4 of 27**, **2→3 of 10**, and **3→3 of 3**. Detail bins in the summary cover AST size/depth, target length, distinct functions and logic nesting. On Core, temporal-rule references improve 6→8 of 17, arithmetic/comparison references 1→2 of 22, history stays 0/8, and quantifiers stay 0/15. The previous audit used a precedence class, so its quantified and compound class denominators are smaller than the independent flags here.

Prioritize natural paraphrases of precise conditional and compound requirements, or adaptation on existing relatively natural training examples, ahead of new primitive targets. Use abstracted subtree gaps to identify genuinely missing role and temporal interactions. For each candidate structure, verify that it adds more than another constant in a familiar frame.

## Exploratory controlled wording probe

Twelve selected validation examples, including eight Core and four Generic Core, each received one reference-preserving rewrite. The diagnostic makes some dataset conventions explicit, including file A, non-pawn piece groups, counting plies, post-move adjacency and incomplete final blocks. This is a purposive case study. The rewrites were informed by the corresponding reference and should be treated as an upper-bound diagnostic of explicit phrasing, not a deployable recovery strategy.

| Outcome | Baseline | Expanded |
|---|---:|---:|
| Remained correct | 2 | 3 |
| Became correct | 2 | 2 |
| Became incorrect | 1 | 2 |
| Changed while incorrect | 6 | 4 |
| Same incorrect grammar | 1 | 1 |

The baseline improves from 3/12 original to 4/12 rewritten. Expanded is 5/12 on each, with different successes. Expanded recovers the file-A non-pawn restriction and the optional castling prerequisite after explicit rewrites, recovering both of its Core regressions on this sample. It loses the existing material goal and ordered milestone successes. Baseline recovers the opening capture and periodic knight challenges once move counts are stated as 10 and 16 plies. The rewrite changes both the form of the text and the explicitness of unit conventions. The original predictions are stored results, and the rewritten inputs alone were generated with each selected local checkpoint. The probe shows sensitivity and some recoverable mapping errors. It gives no net gain for the expanded checkpoint and does not isolate which wording feature caused each flip.
