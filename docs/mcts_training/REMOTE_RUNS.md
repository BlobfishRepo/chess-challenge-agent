# Frozen NNUE research runs

**Current full run:** job **1545194**, source `853bccf`, snapshot v29,
`online-core-rm-policy`. It trains the policy and a zero-start RM residual over
frozen NNUE, with eight workers, 256 simulations and 72 training hours. No
playing-strength gates block training. Job 1545101 was stopped cleanly first.
Audit 1545136 completed with 134 Core and 59 ordinary labelled games. Read
[the architecture, calibration results and exact live commands](TRAINING.md).
The new dashboard uses port 8780 on ilab1; the local tunnel uses 18780.

The current experimental path uses our neural policy, MCTS and reward-machine
controller with a frozen, pretrained Stockfish 18 big NNUE board evaluator.
The helper's Stockfish search entry points are disabled. The hybrid uses our
own alpha-beta refinement. See [architecture](../archive/mcts-training/README_MCTS_ARCHITECTURE.md) and
[measured experiment history](../archive/mcts-training/MCTS_LEARNING_RESEARCH.md).

## Current remote experiments

Repository: `/common/home/jb2154/chess-challenge-agent`.

| Experiment | Job | Output directory under `artifacts/mcts/` |
| --- | ---: | --- |
| Ordinary MCTS RL + separate evaluation | 1543339 / 1543359 | `mcts-research-20261201-v9/online-mcts`, `screen-online-mcts` |
| Ordinary hybrid RL + separate evaluation | 1543341 / 1543367 | `mcts-research-20261201-v9/online-hybrid`, `screen-online-hybrid` |
| Small-Core MCTS RL + evaluation | 1543825 | `mcts-research-20261201-v11/online-core-mcts`, `screen-core-mcts` |
| Small-Core hybrid RL + evaluation | 1543845 | `mcts-research-20261201-v11/online-core-hybrid`, `screen-core-hybrid` |
| Fixed-node Stockfish, MCTS | 1544338 | `mcts-research-20261201-v12/screen-stockfish-mcts` |
| Fixed-node Stockfish, hybrid | 1544339 | `mcts-research-20261201-v12/screen-stockfish-hybrid` |
| Matched policy, NNUE-versus-heuristic value | 1544344 | `mcts-research-20261201-v12/screen-value-ablation` |
| Anchored output-head RL replay + evaluation | 1544348 | `mcts-research-20261201-v14/results`, `screen-heads` |
| Fresh hybrid policy confirmation | 1544352 | `mcts-research-20261201-v13/screen-confirm-hybrid` |
| Full-Core MCTS pilot + evaluation | 1544359 | `mcts-research-20261201-v15/online-full-core-mcts`, `screen-full-core-mcts` |
| Full-Core hybrid pilot + evaluation | 1544360 | `mcts-research-20261201-v15/online-full-core-hybrid`, `screen-full-core-hybrid` |
| Direct terminal-return Core pair + evaluation | 1544767 | `mcts-research-20261201-v22/online-full-core-*`, `screen-full-core-*` |
| Same-role initial-policy controls, both variants | 1544810 | `mcts-research-20261201-v23/screen-initial-core-*` |
| Failed confirmation launcher, zero games | 1544944 | `mcts-research-20261201-v24/confirmation-job.log` |
| Fresh ordinary MCTS confirmation, eight color pairs | 1545001 | `mcts-research-20261201-v25/screen-confirm-terminal-mcts` |

Job states change. Inspect current states on the remote server:

```bash
squeue --user="$USER" -o "%.18i %.30j %.10T %.12M %R"
```

The v15 jobs were cancelled without running; their source and plans remain
preserved. The replacement v21 jobs 1544673/1544675 were also cancelled before
running. The current bounded Core pair is **1544767**, source `8724b81`, in
`mcts-research-20261201-v22`. It runs both variants inside one allocation,
four game workers each, for eight simultaneous games in total.

Watch the full-Core logs:

```bash
cd ~/chess-challenge-agent
tail -F artifacts/mcts/mcts-research-20261201-v22/core-actor-mcts.log \
  artifacts/mcts/mcts-research-20261201-v22/core-actor-hybrid.log
```

The full-Core pilots start from the mate-aware supervised policy, independently
of unpromoted experimental final policies. Each requests 19 rounds × 8 games
= 152 attempts, with eight updates per round and 128 MCTS simulations. A one-third
ordinary schedule visits all 50 training rules in both colors within the first
150 attempts. Time and teacher-retention stopping can shorten a run.
`coverage.json` checks actual returned trajectories, including whether each
rule/color supplied policy targets. Completion is reported separately.

Ordinary games can use frozen Syzygy finishing advice. Nonempty challenge
grammars skip it. Both sides get identical NNUE/tablebase access in the parent
comparison. The full-Core validation scope has nine eligible constraints plus
ordinary chess; CH000189 is quarantined for a proved opening loss. Registered
test rules do not supply optimization or checkpoint-selection labels here.

These are bounded development pilots. Their completion does not promote a
policy or certify strong chess. The experimental trainer starts a fresh
optimizer/replay from its supplied policy; it currently has no resume CLI.
Existing scripts/outputs use fixed, create-only paths. To reproduce a trial,
use its saved `plan-*.json` with new output/log paths.

## Live dashboard

The read-only research server runs on **ilab1**, port **8778**. From local
PowerShell, keep this tunnel open:

```powershell
ssh -N -o ExitOnForwardFailure=yes -L 18778:127.0.0.1:8778 jb2154@ilab1.cs.rutgers.edu
```

Open **http://localhost:18778**. This server summarizes the separate research
iterations. It is independent of the old stopped learning-pipeline dashboard.
Complete-pair scores omit incomplete pairs; whole-attempt bounds retain known
losses and allow unresolved outcomes to range from a loss to a win. Those
bounds are not statistical confidence intervals.

If the server has stopped, start it on ilab1 from the deployed source snapshot:

```bash
cd ~/chess-challenge-agent/artifacts/mcts/mcts-research-20261201-v22/source
"$HOME/chess-five-gpu-env-20261119/bin/python" -B \
  -m chess_app.mcts_training.research_reporting \
  --root "$HOME/chess-challenge-agent/artifacts/mcts" --serve --port 8778
```

## Saved evidence and figures

Each fit saves input/source hashes, configuration, actual histories and PGNs,
optimizer checkpoints, JSON iteration records, summaries and CSV. Computational
`rl_verified` requires actual terminal-outcome optimizer observations; it is
separate from `playing_strength_validated`. The pretrained NNUE remains frozen.
The auxiliary outcome head receives labels but currently has no search weight.

Initial ordinary learning/outcome figures and endgame controls are saved under
`mcts-research-20261201-v15/figures-ordinary` and
`mcts-research-20261201-v15/figures-endgame-controls`. Exports contain PNG, SVG,
PDF, CSV and provenance where applicable. Incomplete playing cells stay in the
outcome plot/CSV and are excluded from the complete-coverage interval plot.

To export another completed experiment into a **new** directory:

```bash
python -B -m chess_app.mcts_training.research_reporting --online \
  --root /absolute/path/to/research-experiment \
  --output /absolute/path/to/NEW/figures
```

Fixed-node Stockfish tests use the separate official engine at Skill Level 20,
strength limiting disabled, one thread, 16 MB hash and 1,000 nodes/move. Our
agent still chooses its moves using MCTS. These settings do not represent
unrestricted Stockfish or a calibrated human Elo.

The policy-only teacher experiment uses source `e13c43f` in immutable snapshot
`mcts-research-20261201-v19`. Slurm job **1544660** generates roughly 32,768 new
positions at 50,000 nodes with top-four MultiPV, then fits the policy on GPU.
The new episode holdout excludes every board/mirror in the preceding teacher
manifest. `teacher/progress.json` and `distilled/{history,summary}.json` retain
progress and selection evidence. Its stdout is `v19/teacher-job.log`.

Tactical job **1544668** uses source `54cb2eb` in snapshot `v20` and compares
full-width alpha-beta with and without forcing leaf extensions. Both share
the same 4,096-node/0.1-second call budget, three full-width plies, 256 MCTS
simulations and 1,000-node Stockfish opponent. It is a separate playing screen,
not teacher training. Results go to `v20/screen-full-quiescence`.

The updated research dashboard includes teacher-generation progress and live
policy KL curves. To export a completed policy-only teacher fit:

```bash
python -B -m chess_app.mcts_training.research_reporting --teacher \
  --root /absolute/path/to/v19/distilled --output /absolute/path/to/NEW/figures
```

This writes CSV, PNG, SVG, PDF and input-hash provenance. Teacher agreement and
KL are supervised diagnostics; they must not be read as chess playing scores.

Snapshot `v21` (`a398edf`) adds ordinary policy comparisons, job **1544672**:
both starting and distilled policies face Stockfish with identical budgets,
then the distilled policy faces its own starting policy with identical NNUE
access. Each variant uses eight color pairs per comparison. Logs are in
`v21/policy-screen-job.log`; progress is in its `screen-teacher-*` directories.

Frozen policy comparison 1544672 rejected the new teacher policy: MCTS scored
two wins/nine losses/five draws against its starting policy. Against 1,000-node
Stockfish, the starting policy won one/lost fifteen; the distilled policy lost
all sixteen. Both hybrid policies lost fifteen/drew one against Stockfish.
Hybrid head-to-head returned seven wins/five losses/two draws/two cutoffs,
whole-attempt points bounded by 50%-62.5%, so it does not justify promotion.
The current Core pair therefore starts from the earlier v7 supervised policy.

Each requests 152 training attempts: 19 rounds of eight games, 128 simulations,
four workers per variant, one-third ordinary chess, and all 50 Core training rules in both
challenged colours. Restricted context/head updates use learning rate 1e-4,
eight optimizer updates per round, teacher CE weight 1, initial-policy KL weight
0.25 and auxiliary terminal-outcome MSE weight 0.1. Auxiliary outcome gradients
are isolated to the head. The model's board/shared/spatial features and the
external NNUE stay frozen. The v22 recipe additionally uses 10% neural behavior
exploration, terminal actor loss weight 0.5, probability-ratio clipping at
0.8/1.2, and 256-game replay to retain a complete rule/color sweep. Fresh
completed trajectories alone supply the direct terminal-return policy term;
old replay cannot supply actor updates. A per-variant 5,400-second training budget can end
before the requested coverage, so **read `coverage.json` rather than assuming
152 games or full coverage occurred**.

Outputs are `v22/online-full-core-{mcts,hybrid}` and `screen-full-core-*`.
The latter cover nine retained Core validation rules plus ordinary chess,
against the starting policy and heuristic opponent; the first pass has only
one colour pair per condition/opponent. One known forced-opening-loss validation
rule is quarantined. All ten canonical test rules stay outside optimization.
Read complete outcomes and unresolved-game bounds before interpreting scores.

The first completed optimization round had active terminal actor observations
for both variants. This verifies outcome-driven policy optimization, not a
playing gain. The dashboard reports unique collected actor positions and
optimizer observations separately. After both variants finish their frozen
matches, the pair script exports CSV/PNG/SVG/PDF into `v22/figures-core-actor`.
No diagnostic job automatically promotes a model or launches a multi-day run.

## Compare learning under the same challenge

Only the candidate carries the Core constraint in these matches. Its score
against the unconstrained parent is a task-performance measurement, not an
equal-role head-to-head improvement test. Compare trained and initial policies
in the same challenged role, facing the same frozen opponent and seeds.

The following command repeats an existing frozen screen with its initial
policy. It preserves all other CLI arguments and rejects changed search-source
or frozen-resource hashes. Use the same committed search code as the original
screen, a new output path, and a Slurm allocation for the actual matches:

```bash
python -B -m chess_app.mcts_training.initial_policy_control \
  --screen /absolute/path/to/v22/screen-full-core-mcts \
  --output /absolute/path/to/NEW/screen-initial-core-mcts --plan-only
```

Remove `--plan-only` inside the allocation to run it. The control plan and
frozen results are saved separately; the trained screen remains untouched.
For ordinary chess the constraint is empty, so the parent match is already an
equal-role comparison, although one color pair still gives little evidence.

After both screens finish, export their matched comparison with:

```bash
python -B -m chess_app.mcts_training.policy_comparison \
  --initial /absolute/path/to/v23/screen-initial-core-mcts \
  --trained /absolute/path/to/v22/screen-full-core-mcts \
  --output /absolute/path/to/NEW/matched-mcts-figures
```

This validates configurations and each matched game setup, separates ordinary
and Core results, and writes JSON/CSV plus PNG/SVG/PDF. Every planned game stays
in the denominator. Intervals bound unresolved outcomes and do not represent
statistical confidence. The extra initial-policy control pair is job 1544810,
completed after job 1544767; it performed no training. Neither variant's Core
change bounds established an overall gain. Matched exports are in
`v24/matched-mcts` and `v24/matched-hybrid`.

Fresh ordinary confirmation 1545001 completed with four wins, ten losses and
two draws against the starting policy (16/16 completed). It supersedes launcher
job 1544944, which failed before any games because an unguarded wrapper re-ran
under multiprocessing spawn. The replacement invokes the existing guarded
module directly; both the failed and completed snapshots remain preserved.
Confirmation plots are in `v25/figures-confirmation`. No policy was promoted.
Read the [verdict](../archive/mcts-training/MCTS_RESEARCH_VERDICT_20261201.md) before scheduling more training.
