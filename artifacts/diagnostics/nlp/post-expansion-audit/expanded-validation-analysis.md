# Expanded Synthesis validation

| Metric | Expanded epoch 15 | Expanded epoch 20 |
|---|---:|---:|
| Example exact match | 112/114 | 103/114 |
| Unique-target macro | 98.25% over 38 | 92.11% over 38 |
| Fundamental | 22/22 | 22/22 |
| Basic composition | 4/4 | 4/4 |
| Advanced | 82/82 | 74/82 |
| Compound | 4/6 | 3/6 |
| Deterministic primary | 38/38 | 35/38 |
| Deterministic alternate | 32/32 | 30/32 |
| Inbox paraphrase | 42/44 | 38/44 |
| Contrast-member macro | 100% over 21 | 90.48% over 21 |
| Complete family, all wordings | 6/6 | 5/6 |
| Complete family, one correct wording sufficient per member | 6/6 | 5/6 |

Macro scores average correctness within a target before averaging targets or family members. The strict complete metric requires all evaluated wordings of every member. Its companion requires at least one correct wording per semantic member, which relaxes the all-wordings penalty and gives each member one vote. It can still benefit from more paraphrases, so both denominators and target macro scores should accompany it. The basic tier has only two targets. The summary provides per-profile metrics at each epoch. At epoch 20 the board profile contributed 55/63, and conditional-board-response-and-castling contributed 0/3. Every other represented profile had all stored rows correct.

The audit uses word-set Jaccard for lexical neighbors, bigram Jaccard over masked wording for frame neighbors, and abstract AST subtree-set Jaccard for rule neighbors. Actor, piece, file, color, bound-variable and literal values are abstracted for the shape comparison. Operator and child order stay intact. This distinguishes exact abstract structure from merely sharing operators. The normalized grammar identity is a separate, stricter leakage check.

- All 38 targets have a same-profile training example. Twenty-nine have an exact abstract skeleton counterpart, covering 93/114 validation wordings. Those cases test new slot values or slot combinations under a seen structure. They may vary actor, type, square or number together, so an abstract match alone cannot label the changed feature.
- Nine targets have a new full abstract shape. Seven of the 38 targets contain at least one abstracted subtree unavailable in training. Two of the nine therefore combine observed subtrees under a held-out full shape. The structural CSV supplies nearest exact-abstract, subtree, profile and frame IDs.
- Eighteen primary wordings have a masked frame present in training. Across all 114 wordings, 41 have an exact frame match. Mean nearest masked-frame bigram similarity is .746, versus .319 for Generic Core and .238 for Core. Different masked frames include both genuine paraphrases and alternate predicate slots that the mask does not collapse.
- No validation grammar matches an exact normalized training identity. Shared profiles and abstract shapes are expected within-distribution similarity. The published split also protects target and contrast-family boundaries.

The high score is meaningful within the synthetic distribution, especially on novel slots and six held-out families. It is weaker evidence of robustness to genuinely new linguistic constructions or deeper compositions, which have smaller denominators.
