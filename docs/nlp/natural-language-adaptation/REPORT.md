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

See the [checkpoint metrics](checkpoint-comparison.csv), [paired predictions](prediction-comparison.csv), [sampling breakdown](sampling-analysis.md), [error analysis](error-analysis.md), [training dynamics](training-dynamics.md), and [machine-readable summary](summary.json).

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
