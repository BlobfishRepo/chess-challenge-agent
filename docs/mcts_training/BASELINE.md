# Selected architecture and full-Core policy training

The selected replacement adds a learned RM residual; read
[CORE_RM_RESIDUAL_TRAINING.md](TRAINING.md) first. The launcher now
defaults to `CORE_RM_RESIDUAL=1`. Set `CORE_RM_RESIDUAL=0` to reproduce the
frozen-value-only baseline documented below. Job 1545101 using that baseline
was stopped cleanly at the user's request before the replacement run.

The selected working baseline is **v7 mate-aware neural policy + our MCTS +
frozen pretrained Stockfish NNUE + authoritative reward machines**. Full-Core
policy training proceeds directly; there are no ordinary/small-Core pilot gates
and no playing-score requirement that blocks training. This adopts a practical
baseline, not a claim that it already plays strong or near-Stockfish chess.

## What remains RM, MCTS and RL

RM controls compliant actions, temporal state, challenge ownership and actual
terminal outcomes. Search clones preserve full history and RM state. NNUE sees
the ordinary board; it does not understand a challenge's nonterminal objective.
Actual controller wins/losses/draws override estimates in search.

Our PUCT MCTS uses neural priors at each actual move's root, heuristic priors
deeper in the tree, exact-history tree reuse, MCTS-Solver and implicit minimax
weight 0.25. The default is **256 new simulations per move**, no move-time cap.
These are working settings, not individually proven optimal settings.

The value backbone is the separately built Stockfish 18 static-only helper:
`0.98 * (2/pi) * atan(cp/400)`, from the player-to-move perspective. It supplies
no moves, PV or Stockfish tree search. Its credited pretrained weights stay
frozen. Our auxiliary value-head parameters are frozen and receive no loss.

RL here is **self-play policy iteration**: play with the current policy plus
MCTS, collect new root visit distributions, then train the policy to reproduce
those search decisions. MCTS uses frozen NNUE estimates and actual terminals;
it is not differentiated. Teacher replay is supervised regularization.

```text
loss = CE(new/replayed MCTS visit target, policy)
     + CE(Stockfish teacher target, policy)
     + 0.25 * KL(frozen initial policy || policy)
```

This is not the v22 terminal-actor/PPO objective: that loss and its neural
behavior mixture are disabled. There is no learned critic, value calibration
gate, or value-from-scratch training. `search_policy_rl_verified` records actual
optimizer batches containing completed self-play trajectories; it does not
claim a direct terminal-return gradient or stronger play.

## Full run recipe

| Setting | Value |
| --- | --- |
| Starting policy | v7 `results/mate_policy/policy.pt` |
| Data scope | All 50 Core training rules, both colors, from full-board starts |
| Ordinary chess | One third of attempted games |
| Collection | Eight concurrent games with one frozen policy per round |
| Optimization | 32 steps/round, batch 128, AdamW learning rate 0.00002 |
| Trainable parameters | Entire policy, including board encoders; value head frozen |
| Replay | Most recent 512 games; sample games equally, then positions |
| Game limits | 1,024 plies / 900 seconds; cutoffs get no terminal labels |
| Exploration | Root noise and visit sampling during the first 12 plies |
| Training budget | 72 hours, or 100,000 rounds if reached first |
| Stopping | Budget, manual/scheduler signal, runtime/nonfinite error |
| Teacher regression | Recorded; does not stop this requested full run |

Core is a registry of constraints that generates episodes, not expert move
trajectories. Teacher replay uses the existing v7 training corpus; its reserved
episodes are measured only. Core validation/final-test rules supply no training
labels. Completed outcomes per rule/color are recorded separately in
`coverage.json`; merely attempting every rule is not complete outcome coverage.

Alpha-beta, quiescence, check extensions, parent FPU and static NNUE root-prior
blending remain off in this run. Optional verified Syzygy advice applies only to
ordinary chess and is credited external knowledge; set `CORE_TABLEBASE` to use
it. It is off by default to keep this baseline simple.

## Run on the remote server

From a checkout containing these changes, on the login node:

```bash
cd ~/chess-challenge-agent
mkdir -p logs
sbatch --account=root --partition=unlimited scripts/mcts_training/train_core_policy.slurm
```

No CPU count is requested because the Rutgers wrapper rejects that option.
The launcher requests one GPU, 32 GB RAM and a 75-hour allocation: 72 hours
training plus up to two one-hour playing measurements and export overhead.
`CORE_SECONDS` overrides the training budget; it does not change Slurm time.
The default output is
`artifacts/mcts/mcts-research-core-policy-JOBID/online-core-policy`. `CORE_RUN`,
`CORE_SOURCE`, `CORE_POLICY`, `CORE_TEACHER` and `CORE_NNUE` accept explicit paths.
Use a new output directory; existing results are preserved.

After training, ordinary matches compare initial/final policies against the
same NNUE-backed parent and heuristic MCTS, eight color pairs per cell. Core
matches compare both policies in the same challenged role, two pairs per
eligible validation rule. Both sides receive matched search/value resources.
Cutoffs remain unresolved. These results do not gate or restart training.
Final Core test rules remain untouched. Set `CORE_EVALUATE=0` to skip matches.

`latest.pt` is refreshed atomically after every optimized round; numbered
checkpoints are retained every 25 rounds. `final.pt` is saved on normal or
cooperative shutdown. These contain weights/optimizer metadata, **not a complete
replay/RNG resume state**. CSV and iteration JSON are flushed during training;
PGN/JSONL retain games and search targets. End-of-run `figures/` contains
PNG/SVG/PDF and CSV exports.

Tail the actual job number:

```bash
tail -F logs/core-policy-JOBID.log
```

For a dashboard on the same host as your SSH tunnel:

```bash
"$HOME/chess-five-gpu-env-20261119/bin/python" -B -m chess_app.mcts_training.research_reporting \
  --root artifacts/mcts --serve --port 8780
```

```powershell
ssh -N -o ExitOnForwardFailure=yes -L 18780:127.0.0.1:8780 jb2154@ilab1.cs.rutgers.edu
```

Open http://localhost:18780. The default directory naming supports automatic
discovery across research snapshots. Custom `CORE_RUN` paths should also sit
inside a `mcts-research-*` directory and use an `online-*` run name.
The dashboard needs this new source version
for live self-play loss curves. No chat-based continuous monitoring is needed.

To stop gracefully, use `scancel --signal=USR1 --batch JOBID`. The wrapper
forwards the signal, saves the final policy and skips the post-training matches.
Previous failed recipes and artifacts remain available in the
[research history](../archive/mcts-training/MCTS_LEARNING_RESEARCH.md).
