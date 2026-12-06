# Post-expansion comparative prediction audit

[Paired predictions, confidence probes, and experiment plan](../../../artifacts/nlp/review-evidence/post-expansion-audit/)

Expanded training improved Core NLP from **9/60 to 11/60**, while Generic Core moved from **27/67 to 24/67**. Shared-validation exact matches fell from 36/127 to 35/127. Expanded Synthesis validation reached **103/114** at the selected epoch and **112/114** at epoch 15. The synthesis results establish generalization to held-out targets and contrast families within the generation distribution. Their transfer to Core is limited.

| Validation population | Baseline selected | Expanded selected | Expanded epoch 15 |
|---|---:|---:|---:|
| Generic Core | 27/67 | 24/67 | 30/67 |
| Core NLP | 9/60 | 11/60 | 4/60 |
| Expanded Synthesis | — | 103/114 | 112/114 |
| Executable, all evaluated | 125/127 | 240/241 | 241/241 |

Three findings explain the discrepancy as far as this experiment allows.

1. **The synthetic holdout is structurally and linguistically close to training.** All 38 targets have a profile counterpart in training, and 29 have an identical abstracted AST skeleton. Across examples, mean nearest subtree and lexical Jaccard similarities were .938 and .767 on Expanded Synthesis, versus .620 and .365 on Core. The comparison found zero shared normalized training targets in any validation population. This is ordinary within-template transfer.
2. **Core needs familiar concepts in unfamiliar combinations and less explicit wording.** All 49 remaining Core misses use observed grammar functions. Thirty-six contain an abstracted subtree absent from combined training, and nine have a full abstracted skeleton match. None of the 60 Core inputs match the audit's grammar-like phrase list. The same probes match 739/1,030 expanded training inputs. Individual primitive coverage therefore overstates the model's opportunities to learn these bindings.
3. **Semantic gains are uneven and checkpoints disagree.** The expanded model learned the reference interpretation of several deadlines, a material goal and a two-event sequence. It lost a previously correct prerequisite and an a-file restriction. It still solved zero of 15 Core targets with quantifiers, zero of eight with explicit history functions, and zero of six with multiple top-level rules. Across the six saved expanded epochs the Core union solves only 16/60. Extra optimization and the expanded training distribution changed together, so this comparison cannot isolate their effects.

The decoder permitted every reference step in the eight-case confidence probe. At the first retokenized disagreement, the reference was ranked second seven times and third once. Those are plausible local alternatives. They establish a case for measuring beam oracle accuracy, with semantic selection and distribution mismatch still evident.

On 12 controlled rewrite pairs, the expanded model recovered two Core errors and lost two previous Core successes, leaving it at 5/12. The baseline improved from 3/12 to 4/12. This supports wording sensitivity but gives no evidence that systematic phrasing alone will close the Core gap. The probe is exploratory and uses reference-informed rewrites.

Implement a small constrained beam diagnostic next, using widths 1, 3 and 5 on the unchanged validations. Then run one short natural-language adaptation experiment from the expanded epoch-20 checkpoint if the budget permits. Prioritize balanced sampling and retention over another broad synthesis run. The experiment plan specifies stopping criteria and a control.

The paired CSV contains all 127 shared validation rows with original wording, registered identity, both saved predictions, statuses and heuristic flags. The structural CSV covers all 241 expanded evaluation rows, with reproducible neighboring training IDs. The summary contains all 30 loss entries per run and the six saved generation evaluations per run. Findings use validation artifacts and bounded local diagnostics. Core test was outside the audit. The audit does not establish arbitrary semantic equivalence or prove that a suggested intervention will improve Core.

Reproduce the descriptive artifacts from the repository root with `.\.venv\Scripts\python.exe -B -m artifacts.nlp.review-evidence.post-expansion-audit.build_audit`. The sibling `probe_confidence` and `probe_wording` modules reproduce the bounded diagnostics with cached checkpoints. Both local loads reported that shared and output embeddings were present with different values and explicitly retained the separate tensors. The diagnostic code left checkpoint files intact.
