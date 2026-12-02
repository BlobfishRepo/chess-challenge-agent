# Saved research evidence

`20261201-completed-policy-evidence.json` preserves twelve completed remote
reports/configurations with their original relative paths and byte-level
SHA-256 hashes: the stronger teacher fit, its split audit, four frozen policy
comparisons, and the matched NNUE-versus-heuristic value control. The original
remote source snapshots and results remain intact.

`20261201-teacher-playing-outcomes.png` shows every planned attempt in the four
teacher-policy comparisons, including unresolved games. It was exported by
`chess_app.mcts.research_reporting` from the preserved v21 results. A lower
teacher loss did not establish better playing strength, and the distilled
checkpoint was not promoted. These development screens are neither Elo tests
nor final Core holdout results.

`20261201-core-training-evidence.json` preserves both completed full-Core fits:
summaries, rule/color coverage, configurations, final progress, CSV histories,
checkpoint hashes and a parameter-change audit. Both fits had active terminal
policy updates; all intended frozen parameters remained unchanged. Full
search-target coverage does not imply full completed-game outcome coverage,
and neither implies a playing-strength gain.

`20261201-trained-playing-evidence.json` and
`20261201-initial-playing-evidence.json` preserve both variants' complete
same-role screens, including configurations and per-game records. The
`20261201-matched-{mcts,hybrid}.json` reports and PNG figures keep ordinary
and Core results separate and retain unresolved-game bounds. The
`20261201-core-terminal-actor.png` figure shows optimization diagnostics,
explicitly labeled as distinct from playing strength.

`20261201-confirmation-evidence.json` and its outcome figure preserve the fresh
ordinary MCTS confirmation: four wins, ten losses and two draws against its
starting policy, all sixteen games completed. The initial positive pilot did
not replicate. See the [verdict](../../archive/mcts-training/MCTS_RESEARCH_VERDICT_20261201.md).

See [experiment history](../../archive/mcts-training/MCTS_LEARNING_RESEARCH.md),
[architecture](../../archive/mcts-training/README_MCTS_ARCHITECTURE.md), and
[remote runs](../REMOTE_RUNS.md).

`20261201-core-nnue-calibration{,-configuration,-scope}.json` and its PNG
preserve audit job 1545136, source `0e16c22`: 3,571 selected positions,
193 replay-verified completed games and 111 cutoffs without outcome labels.
Core-only outcome MSE was 0.77584 for raw NNUE, 0.78723 for heuristic and
0.97761 for zero over 134 completed games. This is policy-dependent rollout
calibration, not minimax truth or proof of search utility. Remote raw JSONL/CSV
and vector figures remain in v28. See [the RM-residual architecture](../TRAINING.md).
