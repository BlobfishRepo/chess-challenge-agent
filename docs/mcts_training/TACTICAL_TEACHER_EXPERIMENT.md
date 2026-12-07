# Fixed teacher with tactical search

Start with the v29 initial policy. Use that same policy throughout data
collection so the student cannot change its own training targets. The teacher
uses the existing MCTS and frozen NNUE. Every 32 leaf expansions it tries a
rule-aware alpha-beta search of up to two plies, 512 nodes, and 0.2 seconds.
It keeps the last completed depth and falls back to the ordinary estimate if
it completes none. The student fits teacher search visits with supervised
replay and a penalty for moving away from the initial policy. Training can
stop early if supervised teacher agreement deteriorates.

Both evaluation candidates use the same original MCTS and frozen NNUE. The
learned rule value adjustment is off. Only our agent follows the challenge.
The 120 planned games cover the ten held-out Core rules, the 1320, 1500 and
1800 Stockfish settings, both colors, and both checkpoints. Each setting
preserves the corresponding rule, color and seed from the earlier evaluation.
This measures the effect of the new policy training recipe as a whole. It does
not identify the effect of the tactical probe alone.

## Save the existing files first

From the experiment checkout on Rutgers:

```bash
research="$HOME/chess-challenge-agent/artifacts/mcts"
backup="$HOME/core-stockfish-backup-$(date +%Y%m%d-%H%M%S).tar.gz"
python3 -B scripts/mcts_training/save_core_stockfish_backup.py --research-root "$research" --output "$backup"
```

The archive contains the v29 initial and final checkpoints, their rule value
sidecars, the frozen NNUE helper, training history and summaries, and the Core
Stockfish configurations, reports and individual game records already on disk.
If an evaluation is still running, take another snapshot after it finishes.
Download the archive over SCP and compare its SHA256 with the checksum printed
by the backup command.

## Submit training and the dependent evaluation

Keep the original evaluation worktrees so their saved source hashes still
match. Run these commands from the experiment checkout after saving the backup.

```bash
research="$HOME/chess-challenge-agent/artifacts/mcts"
experiment=$(mktemp -d "$research/mcts-research-tactical-teacher.XXXXXX")
export CORE_RUN="$experiment/online-core-tactical"
export CORE_EVAL_ROOT="$experiment/eval"

if train=$(sbatch --parsable --account=root --partition=unlimited scripts/mcts_training/train_core_tactical_teacher.slurm); then
  train=${train%%;*}
  echo "Training job: $train"
  CORE_EVAL_POLICY_ONLY=1 CORE_EVAL_UCI_ELO_ONLY=1 CORE_EVAL_SECONDS=10200 \
    sbatch --account=root --partition=unlimited --time=03:00:00 --array=0 \
    --dependency="afterok:$train" --job-name=core-stockfish-tactical \
    scripts/mcts_training/evaluate_core_stockfish.slurm
fi
echo "Outputs: $experiment"
```

Training has a 12-hour Slurm allocation and a collection budget of 11 hours
45 minutes. The evaluation has a 3-hour allocation and a worker budget of 2
hours 50 minutes. It uses 12 workers by default. A game has a 900-second cap.
The worker budget and Slurm limit can leave games pending. Keep those and
game cutoffs visible in the results.

For live results, run the dashboard from this checkout with
`--root "$experiment" --eval-root "$CORE_EVAL_ROOT" --serve --port 8783`, and
forward `18783:127.0.0.1:8783` from your local shell. Results are under
`$CORE_EVAL_ROOT/candidate-only`.
