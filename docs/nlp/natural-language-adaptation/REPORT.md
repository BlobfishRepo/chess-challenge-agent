# Short natural-language adaptation

**Decision: stop this schedule.** Adaptation peaked at the Core NLP baseline of 11/60, below the 14/60 target. Its two-example lead over control at update 100 suggests less forgetting in this single-seed run. Both arms gained exact matches on Generic Core and Expanded Synthesis.

| Arm/checkpoint | Core NLP | Generic Core | Expanded Synthesis |
|---|---:|---:|---:|
| Baseline (update 0) | 11/60 | 24/67 | 103/114 |
| Adaptation update 100 | 11/60 | 26/67 | 110/114 |
| Control update 100 | 9/60 | 28/67 | 110/114 |
| Adaptation update 200 | 10/60 | 27/67 | 110/114 |
| Control update 200 | 9/60 | 28/67 | 111/114 |
| Adaptation update 300 | 10/60 | 28/67 | 108/114 |
| Control update 300 | 9/60 | 31/67 | 110/114 |

Core NLP exact match, then status accuracy, then pooled token loss select update 0 for both arms. Among trained checkpoints, both select update 100.

## Method

Both arms independently loaded `runs/expanded-synthesis-base-native-30ep-v1/best`, whose metadata identifies epoch 20. Model parameters and the native tokenizer were loaded without reinitialization; each arm created a fresh AdamW optimizer. Both used seed 20261204, batch size 4, 300 updates, constant learning rate 0.00005, gradient-norm clipping at 1.0, CUDA, and constrained greedy validation at updates 0/100/200/300.

Registry composition and existing holdout enforcement produced exactly 599 DS000009 and 1,030 DS000010 training examples, with validation memberships of 67 Generic Core, 114 Expanded Synthesis, and 60 Core NLP. No test population was loaded or evaluated. Target-balanced sampling first selected a dataset, then a canonical target uniformly within it, then one eligible wording uniformly.

Adaptation used 80% Generic Core. Control used the original 36.77% share. Generic Core draws included synthetic examples, so the mixture change only partially isolates natural wording. The adaptation arm resumed from saved update-200 state after a reporting failure.

Adaptation drew 953 Generic Core examples and 247 Expanded Synthesis examples across 1,200 exposures. Control drew 457 and 743, respectively. The paired predictions document corrections and regressions at the selected trained checkpoints.

See the [checkpoint metrics](checkpoint-comparison.csv), [paired predictions](prediction-comparison.csv), and [machine-readable summary](summary.json). The full exposure counts and provenance breakdown are in the summary. Per-update loss histories are in the training run artifacts.

## Reproducible PowerShell commands

```powershell
.\.venv\Scripts\python.exe -m scripts.nlp_adaptation_experiment run-arm --arm adaptation --output runs\natural-language-adaptation-v1\adaptation
.\.venv\Scripts\python.exe -m scripts.nlp_adaptation_experiment run-arm --arm control --output runs\natural-language-adaptation-v1\control
.\.venv\Scripts\python.exe -m scripts.nlp_adaptation_experiment run-arm --arm adaptation --output runs\natural-language-adaptation-v1\adaptation --resume
.\.venv\Scripts\python.exe -m scripts.nlp_adaptation_experiment run-arm --arm control --output runs\natural-language-adaptation-v1\control --resume
.\.venv\Scripts\python.exe -m scripts.build_nlp_adaptation_report
.\.venv\Scripts\python.exe -m pytest tests\test_nlp_adaptation_experiment.py tests\test_nlp_training.py -q
```

Evaluation runs as part of training. The report builder reads the saved evaluations.

## Sampling analysis

Configured mixtures: adaptation 80%/20%; control 599/1629 (36.77%)/1030/1629 (63.23%).

## Adaptation

- Total wording exposures: 1200
- Realized dataset exposures: {'DS000009': 953, 'DS000010': 247}
- Unique canonical dataset-target pairs: 466
- Unique examples: 636
- Provenance exposures: {'DS000009|agent_annotation': 305, 'DS000009|deterministic_synthetic': 541, 'DS000010|deterministic_synthetic': 247, 'DS000009|external_unverified_paraphrase': 51, 'DS000009|human_annotation': 53, 'DS000009|developer_seed': 3}

## Control

- Total wording exposures: 1200
- Realized dataset exposures: {'DS000009': 457, 'DS000010': 743}
- Unique canonical dataset-target pairs: 570
- Unique examples: 795
- Provenance exposures: {'DS000010|deterministic_synthetic': 743, 'DS000009|deterministic_synthetic': 251, 'DS000009|agent_annotation': 151, 'DS000009|human_annotation': 24, 'DS000009|external_unverified_paraphrase': 30, 'DS000009|developer_seed': 1}

Counts include repetitions. The provenance record demonstrates that Generic Core includes deterministic synthetic, agent-annotation, human-annotation, external unverified paraphrase, and developer-seed sources; it is not an all-human natural-language population.

## Error analysis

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

## Training dynamics

| Arm | Update | Mean training loss through update | Pooled validation token loss | Evaluation seconds |
|---|---:|---:|---:|---:|
| adaptation | 0 | n/a | 0.233460 | 245.6 |
| adaptation | 100 | 0.009054 | 0.239514 | 250.0 |
| adaptation | 200 | 0.008055 | 0.256018 | 246.8 |
| adaptation | 300 | 0.006948 | 0.275876 | 253.0 |
| control | 0 | n/a | 0.233460 | 260.3 |
| control | 100 | 0.005103 | 0.249841 | 231.8 |
| control | 200 | 0.003955 | 0.269553 | 241.4 |
| control | 300 | 0.003856 | 0.275557 | 225.3 |

Validation loss increased in both arms despite improvements on the two training-distribution validation populations. Core NLP exact match did not improve beyond baseline. Each scheduled trained checkpoint includes model/tokenizer files; `training-state.pt` contains the latest optimizer and RNG state for exact continuation from the last completed scheduled update.
