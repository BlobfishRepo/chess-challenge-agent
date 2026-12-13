# Full Core evaluation against Stockfish

The benchmark compares the initial checkpoint with the trained checkpoint over
all 70 challenges in Core `DS000008`. Train, validation, and test stay visible
in each report. Train measures performance on rules seen in training. Test
measures performance on the registered held-out rules. The evaluation uses the
formal rules directly.

| Array task | Setup | Default games |
| --- | --- | ---: |
| 0 | Only our agent follows the challenge | 1,680 |
| 1 | Both players follow the same rule relative to themselves | 1,680 |
| 2 | Ordinary chess control | 240 |

Each Core rule gets one color pair per checkpoint and Stockfish setting.
Ordinary chess gets ten color pairs per setting and checkpoint, starting from
ten fixed openings. Core games start from the initial board so both rule
monitors have complete history. If a move causes both monitors to fail, the
game is a draw and both rule failures are recorded.

The ladder uses the engine's advertised minimum `UCI_Elo` with a 50%, 75%, or
90% chance of accepting its suggested move. Otherwise it picks uniformly from
the current allowed moves. The remaining settings use the minimum, 1500, and
1800 with a 100% chance of taking its move. Stockfish gets 5,000 nodes and one
thread. In the both-constrained setup only its current move list is filtered.
Stockfish's deeper search assumes ordinary chess. Our agent uses the same 256
simulations and frozen NNUE as in training, and MCTS applies the appropriate
rules at each simulated move. The Stockfish Elo settings identify opponents.
The match protocol and engine randomness affect their effective strength.

## Run on Rutgers Slurm

Submit from a remote checkout containing this evaluation code. The launcher
defaults to the v29 run's `initial.pt` and `final.pt`, their matching RM
sidecars, and the existing static NNUE helper. It uses the same Python
environment as the training launcher. If your files live elsewhere, export
`CORE_RUN`, `CORE_NNUE`, `CORE_STOCKFISH`, or `PYTHON_BIN` before submitting.
To use a fixed numbered trained checkpoint, set `CORE_EVAL_TRAINED` to its
filename stem, including any zero padding.

```bash
export CORE_EVAL_ROOT="$HOME/chess-challenge-agent/artifacts/mcts/core-stockfish-v29"
sbatch --account=root --partition=unlimited scripts/mcts_training/evaluate_core_stockfish.slurm
```

Each array task runs up to 12 games at once. Export `CORE_EVAL_WORKERS` to
choose another worker count. Rutgers rejects requests that specify a CPU count
in Slurm. Use `--dependency=afterok:<training-job-id>` if training still needs to finish.
If the official Stockfish binary is missing, use the pinned install command in
the [ordinary ladder guide](../../chess_app/mcts/README.md) or set
`CORE_STOCKFISH` to an installed Stockfish 18 binary.

Use the same `CORE_EVAL_ROOT` and settings to resume after a wall limit. You can
resubmit only the unfinished task with `--array=0`, `--array=1`, or `--array=2`.
The runner verifies the saved configuration and skips game records already on
disk. An interrupted game is replayed from its starting position. The 900-second
game cap and 1,536-ply cap are recorded as unresolved cutoffs. All planned
games stay in the denominator of the final outcome chart.

## Watch games and collect figures

On `ilab1`, start the updated dashboard from the same checkout. Port 8781 lets
it run alongside the existing dashboard on 8780.

```bash
"$HOME/chess-five-gpu-env-20261119/bin/python" -B \
  -m chess_app.mcts_training.research_reporting \
  --root "$HOME/chess-challenge-agent/artifacts/mcts" \
  --eval-root "$HOME/chess-challenge-agent/artifacts/mcts/core-stockfish-v29" \
  --serve --port 8781
```

From your local machine, keep this tunnel open and visit
<http://localhost:18781>.

```powershell
ssh -N -o ExitOnForwardFailure=yes -L 18781:127.0.0.1:8781 jb2154@ilab1.cs.rutgers.edu
```

The evaluation section refreshes every ten seconds. Each setup shows progress,
outcomes, score, and rule losses by checkpoint, split, and Stockfish setting.
As each setup finishes it exports `outcomes.png`, `outcomes.pdf`, CSV summaries,
and game histories in JSONL and PGN to its own output directory. The dashboard
links to each completed PDF.

## Compare the policies with the rule value adjustment off

This follow-up plays 240 games against the same six Stockfish settings. Both
checkpoints use frozen NNUE and the same MCTS and rule enforcement. The learned
rule value adjustment is off for both checkpoints. The schedule preserves the
ten held-out test rules, seeds, and color pairings from the original one-sided
evaluation. Compare the two policies in this run to isolate the policy update.
Compare its trained row with the original trained row to assess the effect of
the learned adjustment on the final policy.

Fetch the updated branch into a second checkout. The original evaluation verifies
its source hashes on resume, so keep its checkout and output path for that run.

```bash
cd "$HOME/core-stockfish-eval-git"
git fetch origin mcts-core-stockfish-eval
git worktree add --detach "$HOME/core-stockfish-policy-git" FETCH_HEAD
cd "$HOME/core-stockfish-policy-git"
export CORE_EVAL_ROOT="$HOME/chess-challenge-agent/artifacts/mcts/core-stockfish-policy-v29"
CORE_EVAL_POLICY_ONLY=1 sbatch --account=root --partition=unlimited \
  --array=0 --job-name=core-stockfish-policy scripts/mcts_training/evaluate_core_stockfish.slurm
```

The score tables and figures are saved under `$CORE_EVAL_ROOT/candidate-only`.
Start a second dashboard with the same `--root`, `--eval-root "$CORE_EVAL_ROOT"`,
and `--serve --port 8782` to view this run while the original dashboard stays on
8781. Forward `18782:127.0.0.1:8782` from your local machine.
