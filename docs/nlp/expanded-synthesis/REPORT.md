# Expanded deterministic synthesis

[Preview evidence and generation configuration](../../../artifacts/nlp/review-evidence/expanded-synthesis/)

The limited preview produced **100 new normalized targets, 175 wordings, and 14 complete contrastive families**. Contrast families account for 62 of those wordings. The preview exercised all configured families and all four tiers. Two independent runs produced byte-identical proposal batches.

The expanded profile uses the existing typed recipe renderer, deterministic proposal schema, grammar identity, reward-machine fixtures, holdout resolver, and registry preview workflow. Each candidate records AST measurements, both target-token counts, serialization bytes, and its new-target or paraphrase status. Families carry stable IDs, shared and varied parameters, and pairwise fixture evidence. Historical profile selection retains its original path.

The limited registry ingestion dry run proposed all 175 eligible rows and passed registry integrity validation. The dry run returned pre-existing legacy integrity warnings. Core identities were read by the centralized holdout mechanism. Local legal transitions and assembled monitor traces establish specific behavioral distinctions. Full-game reachability, richer paraphrase fidelity, and full-plan quota yields remain unverified.

The focused suite passed 189 tests with zero failures and zero skips. It covered expanded and historical deterministic synthesis, synthetic generation, NLP contracts and CLI, grammar execution, registry validation and ingestion, releases, and modular dataset composition. The preview had zero NLP-only rows, so the over-512-byte path did not appear in the real preview.

## Commands

From the repository root in PowerShell, choose fresh output paths. The generation command's `--apply` saves a local proposal file. Registry ingestion uses its own separate flag.

```powershell
$py = '.\.venv\Scripts\python.exe'
$docs = 'artifacts/nlp/review-evidence/expanded-synthesis'
$inventory = 'docs/generic-core/consolidated-candidates/candidate-inventory.json'
$tokenizer = 'runs/generic-core-base-native-30ep-20261205/best/tokenizer.json'

# 1. Reproduce the limited preview and review exports.
& $py -B -m nlp_data.main generate-deterministic --profile-plan expanded --profile-config "$docs/preview-config.json" --profile-inventory $inventory --profile-tokenizer $tokenizer --profile-run-id expanded-preview-v1 --seed 2026 --output expanded-preview-replay.json --apply
& $py -B -m nlp_data.export_expanded_preview expanded-preview-replay.json expanded-preview-review

# 2. Later, execute the proposed larger run.
& $py -B -m nlp_data.main generate-deterministic --profile-plan expanded --profile-config "$docs/generation-plan.json" --profile-inventory $inventory --profile-tokenizer $tokenizer --profile-run-id expanded-first-pass --seed 2026 --output expanded-first-pass.json --apply

# 3. Validate, inspect, and optionally export targets for paraphrasing.
& $py -B -m nlp_data.main validate-deterministic expanded-preview-replay.json
& $py -B -m nlp_data.main summarize-deterministic expanded-preview-replay.json
& $py -B -m nlp_data.main export-deterministic-paraphrases expanded-preview-replay.json --count 2

# 4. Preview eventual registry ingestion of a registry-eligible batch.
& $py -B -m nlp_data.main ingest-deterministic expanded-first-pass.json --run-id expanded-first-pass
```

If a future run includes targets exceeding 512 serialized bytes, review the rows with `registry_eligible=false` separately and stage only registry-eligible rows. Keep the original batch and family membership metadata when preparing that staging file. Existing-target anchors and external paraphrase review remain follow-up work.
