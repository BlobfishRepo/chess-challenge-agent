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

See [experiment history](../MCTS_LEARNING_RESEARCH.md),
[architecture](../README_MCTS_ARCHITECTURE.md), and
[remote runs](../FROZEN_NNUE_RESEARCH_RUNS.md).
