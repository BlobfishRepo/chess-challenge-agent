# MCTS training

The current recipe is frozen Stockfish NNUE board values, our neural policy and
MCTS, and an independent zero-start reward-machine value residual. Ordinary
chess bypasses the residual. Actual controller terminals remain authoritative.
Training improvement is measured separately; this is not a proven strong-chess
recipe.

For an independent setup, start with the [partner quickstart](mcts_training/PARTNER_QUICKSTART.md).
It provides one configuration and check/run/submit/dashboard commands.

For architecture details, read the [training guide](mcts_training/TRAINING.md), then use the
[remote run index](mcts_training/REMOTE_RUNS.md) for the existing allocation and
dashboard. The [frozen-value baseline](mcts_training/BASELINE.md) describes the
control without the RM residual.

For the full Core benchmark, see the [Stockfish evaluation and live dashboard](mcts_training/STOCKFISH_EVALUATION.md).

| Location | Purpose |
| --- | --- |
| `chess_app/mcts_training/` | Isolated training, search, evaluation and reporting code |
| `scripts/mcts_training/` | Current Slurm launcher and static NNUE helper builder |
| `tests/mcts_training/` | Tests for this isolated package |
| [Evidence](mcts_training/evidence/README.md) | Preserved configurations, outcomes and figures |
| [Historical research](archive/mcts-training/MCTS_LEARNING_RESEARCH.md) | Previous experiments and their limitations |
| [Cleanup record](mcts_training/CLEANUP.md) | Migration, preservation rules and merge preparation |

New checkouts use `python -B -m chess_app.mcts_training.core_policy_training`.
The existing `chess_app.mcts` package and its launchers retain main's behavior.
They are a separate, older interface.

The currently running job **1545194** uses immutable source `853bccf` under
`mcts-research-20261201-v29/source`. Its module names are still `chess_app.mcts`.
This local cleanup does not change that source, interrupt training, or relocate
its inputs and outputs. Use the run guide's log path and SSH tunnel to observe it.
