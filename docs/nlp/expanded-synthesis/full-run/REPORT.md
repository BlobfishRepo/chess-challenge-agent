# Full expanded synthesis run

[Proposal batch, paraphrase export, and review notes](../../../../artifacts/nlp/review-evidence/expanded-synthesis/full-run/)

The final batch contains **454 new normalized semantic targets, 836 wordings, and 101 complete contrastive families**. Fundamental and basic composition together account for 307 targets (67.6%), up from 49% in the limited preview. The run attempted 607 target specifications. It used seed 2026 and run ID `expanded-first-pass`.

| Tier | Requested planning share | Accepted | Accepted share |
|---|---:|---:|---:|
| Fundamental | 45% | 217 | 47.8% |
| Basic composition | 30% | 90 | 19.8% |
| Advanced composition | 20% | 122 | 26.9% |
| Compound | 5% | 25 | 5.5% |

The adjusted 501-target configuration increased the spatial and basic-composition quotas and preserved targeted advanced and compound coverage. Basic composition has only 102 raw specifications across the existing mover-role, capture-pair and logic grids. Nine capture-pair specifications and three mover-role specifications did not survive selection. More useful basic composition would require new combinations such as geometry plus piece role, or an explicit missing-clause contrast.

The initial pass returned 88 families. Actor profiles claimed the same grammars needed by polarity families and some piece-role families. Giving the latter profiles priority yielded five complete polarity families and eight mover-role families. Actor coverage still yielded 14 complete families. In the final run, the only family-quota deficit was mover role, with eight of 11 planned. The endpoint grid was nearly exhausted by the configured quota. Further coverage should focus on distinct conditions and compositions before adding another file, rank, or threshold sweep.

Rejection records include 37 existing normalized grammars, 58 duplicate normalized wordings, 12 holdout collisions, 17 candidates for which a local legal-transition fixture could not be found, and 26 member records from family attempts without a distinguishing trace for every pair. The last group concerns family acceptance. An individually eligible member can still enter as a standalone target. Quota caps also leave some attempted candidates unused.

The inherited wording polish corrected singular ply agreement, malformed personal-turn ordinals and material-count phrasing. A replay sample caught a prefix replacement that also matched “your opponent.” The correction requires a word boundary, and the regression test checks both actors. Historical configurations retain their original renderer and profile ordering.

The focused suite passed 99 tests with zero failures or skips. A subsequent seven-test expanded-profile run also passed and added a regression for priority-based family reservation and the alternate achievement frame. The independent final generation replay was byte-identical.

The 836 wordings consist of 454 primary wordings and 382 additional wordings of the same new targets. There are 72 single-wording targets and zero existing-target paraphrases or NLP-only rows. The targeted paraphrase export includes 216 targets, with two requested alternatives each. Review matched paraphrases for each family together.

The largest accepted target used 121 native tokens, 101 grammar-aware tokens, and 197 serialized bytes at the respective maxima. The target budget is 384 tokens and the registry serialization limit is 512 bytes. The primary targets carry 1,099 local fixture records, including joint completion and individual rule checks for compounds.

The full ingestion dry run validated all 836 eligible rows and proposed 836 additions with zero reused entries. Each prospective registry example retained the complete proposal and family metadata. Existing annotations and release records matched the source snapshot, and registry input hashes were unchanged after the run. The two pre-existing warnings concern duplicate text variants TV000137 and TV001408 and an unparseable legacy label at AN000128. No new warnings appeared.

The batch is ready for targeted paraphrase expansion. Publication should follow wording review, validation of the enriched population, and assignment of family-disjoint splits. Prioritize additional basic compositions and missing-clause contrasts in a future generation pass.

## Reproduction

Run from the repository root in PowerShell. Use fresh output paths. For byte-for-byte replay, use the same tokenizer, prospective inventory and registry state.

```powershell
$py = '.\.venv\Scripts\python.exe'
$source = 'artifacts/nlp/review-evidence/expanded-synthesis/full-run'
$out = 'expanded-first-pass-reproduction'
$inventory = 'docs/generic-core/consolidated-candidates/candidate-inventory.json'
$tokenizer = 'runs/generic-core-base-native-30ep-20261205/best/tokenizer.json'
New-Item -ItemType Directory $out
foreach ($file in 'proposal-batch.json','replay-batch.json') {
    & $py -B -m nlp_data.main generate-deterministic --profile-plan expanded --profile-config "$source/generation-config.json" --profile-inventory $inventory --profile-tokenizer $tokenizer --profile-run-id expanded-first-pass --seed 2026 --output "$out/$file" --apply
}
& $py -B -m nlp_data.main validate-deterministic "$out/proposal-batch.json"
& $py -B -m nlp_data.review_expanded_run $out --tokenizer $tokenizer --inventory $inventory
& $py -B -m nlp_data.main ingest-deterministic "$out/proposal-batch.json" --run-id expanded-first-pass

# Future registry write, after review and explicit authorization.
& $py -B -m nlp_data.main ingest-deterministic "$out/proposal-batch.json" --run-id expanded-first-pass --apply
```

The review command generates the targeted export through the existing deterministic paraphrase exporter. The original `proposal-batch.json` retains complete candidate and rejection evidence. Core test was accessed only by the automated holdout resolver. Local fixture evidence covers particular reward-machine behavior and does not establish full-game reachability.
