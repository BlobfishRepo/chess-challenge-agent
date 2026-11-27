# Short rollout and reward exploration trial

This is a separate, optional experiment. Do not start another extensive run until
these changes have been compared on meaningful challenge tasks and new data have
been audited. Distillation, inverse-dynamics/action-prediction embeddings, and a
new learned value network are deliberately deferred. Existing checkpoint schemas,
the fixed heuristic evaluator, and the default search behavior remain compatible.

## What was added

Root rollout guidance considers the highest-prior `--rollout-candidates` moves.
For each it plays the candidate move and up to `--rollout-depth` EXTRA plies under
each selected `--rollout-policy`: `policy` (the current evaluator's move policy),
`heuristic`, or `challenge` (heuristic sampling with structural progress advice
and an exact immediate terminal-win check, also for the opponent). All moves use
the authoritative legal/compliant controller. Mutable board and RM state are
isolated from the live game, including repetition history and pending obligations.

Terminal continuations use the exact result, expressed for the root player.
Nonterminal continuations bootstrap from the configured position evaluator; they
are not labelled draws. Optional bounded RM potential-difference advice and a
first-transition training novelty bonus adjust the nonterminal estimate. The
mean across continuation policies adjusts root priors multiplicatively:

`prior(move) *= exp(rollout_weight * mean_estimate(move))`

Priors are renormalized. Unprobed moves retain their original relative weight.
No fake visits or outcome samples are inserted. MCTS then runs its normal
simulation budget and its actual visit distribution remains the policy target.
Exact immediate wins take priority and skip guidance. Multiple rollouts are
samples, not proof of safety or a minimax bound. Mean aggregation can miss a
dangerous response. The same 64 simulations plus rollouts costs MORE than the
baseline: future comparisons must also match elapsed thinking time, not only
simulation count. No GPU move generation or batched tree search was added.

## Reward audit and learning path

| Quantity | Current use |
| --- | --- |
| Terminal win/draw/loss | Exact +1/0/-1 for the relevant player; normal tree backup and unchanged outcome targets |
| RM violation/no compliant moves | Controller terminates the game as a loss for the challenged player |
| Monitor transition rewards | Existing -1 failure, +1 completion, or +0.1 structural-change diagnostics; logged, not added to outcomes |
| Structural progress | Sequence fraction, prerequisite reached, or achievement satisfaction; safety rules do not collect survival points |
| Progress advice | `rm_progress_weight * (Phi(end)-Phi(start))`, root-player sign, nonterminal continuations only |
| Novelty | Small decaying training-only advice for the candidate's first real-state successor |

This is **search advice**, not a claim of policy-invariant reward shaping. The
potential difference is bounded and clipped together with the nonterminal
estimate; it does not implement a new discounted Bellman objective. Terminal
returns always replace, rather than add to, the bonuses. Hard rule enforcement
cannot be bypassed by collecting rewards. Finite rollouts cannot guarantee that
an action avoids a future violation.

The reward path matters: advice changes root priors -> MCTS changes visits ->
cross-entropy trains the neural policy. Merely logging rewards would not train
the policy. With a v4 `value_scale=0` checkpoint, value MSE remains a diagnostic
with no value-head learning. Teacher replay is retained as before. Interrupted
or cutoff games do not create terminal outcomes or optimization samples.

## Novelty and related challenges

The bonus is `weight / sqrt(1+count(key))` for an alive successor. Only real
training states increment counts; speculative search branches and evaluations
do not. Visits are shared across episodes, bounded to 50,000 least-recently-used
entries, and reset on resume. Eviction can make old states novel again.

The key includes board placement/turn/castling/EP, challenged color, structural
rule concepts, and abstract RM progress. Clock changes do not earn novelty.
Numeric rule literals are abstracted so otherwise matching deadline variants can
share experience; actors, predicates, piece symbols, string literals and sequence
order are retained. This is a similarity heuristic, not semantic equivalence or
evidence of generalization. Progress abstraction can alias different obligations.

Terminal/failed states receive zero novelty. Initial states are counted and
actual transitions by BOTH players are recorded; only the challenged player's
candidate transitions receive a bonus. The configured coefficient decays linearly
to zero over the run (a one-iteration trial retains its initial coefficient).
Evaluation factories never receive novelty memory or a novelty coefficient.
Reward curves keep this bonus separate from actual success.

## Short training example

The launcher runs only **2 iterations x 8 short training games**, not a multi-day
job. It resumes a compatible policy checkpoint, retains teacher replay, uses
fixed teacher validation, and derives verified two-/three-ply endgame tasks from
the existing TRAINING split. It exercises delayed objectives, losses, exact
terminal handling and optimization. It does NOT validate all ten challenge
presets, held-out challenge transfer, or full-game strength. Two curve points
are a functional demonstration, not paper-quality experimental evidence.

On the server, after pulling the updated branch and activating the environment:

```bash
sbatch -G 1 --mem=8G --time=01:00:00 \
  --job-name=mcts-short --chdir="$PWD" --output="mcts-short-%j.log" \
  --wrap='exec env PYTHONUNBUFFERED=1 PYTHON_BIN="$PWD/.venv/bin/python" bash scripts/train_mcts_exploration_short.sh artifacts/mcts/overnight-all-1284655/final.pt "artifacts/mcts/exploration-short-${SLURM_JOB_ID}"'
```

This starts from the preserved original parent, not a silently chosen checkpoint
from the stopped run. Substitute a verified compatible iteration checkpoint only
when intentionally comparing from that parent. Both the original and this
experiment keep heuristic position values. The provided suite is the preserved
bootstrap suite; a checkpoint from another suite must provide its own matching
suite with `--suite`. Source checkpoint/teacher/validation hashes are recorded.

For a local CPU example:

```bash
MCTS_DEVICE=cpu MCTS_INFERENCE_DEVICE=cpu PYTHON_BIN=.venv/Scripts/python.exe \
  bash scripts/train_mcts_exploration_short.sh \
  artifacts/mcts/remote-bootstrap-v1/final.pt artifacts/mcts/NEW-short-trial
```

The output directory must be new. Plot dependencies are in
`chess_app/mcts/requirements-plots.txt`. No incoming/canonical data are modified.

Start the usual dashboard against the new run directory. It adds separate task
return, novelty, RM progress/failure, raw monitor-reward and rollout-cost plots.
PNG, SVG, PDF, CSV, source hashes and interpretation notes are exported after each
iteration. Task return is from the challenged player's perspective and excludes
cutoffs. Other trajectory diagnostics include cutoffs. Legacy missing reward
traces remain missing; the dashboard does not fabricate past rewards.

End-of-training exports in `plots/final/` include **individual PNG, editable SVG
and vector PDF figures for all five requested signals**, as well as a six-panel
`reward_overview` and a wins/draws/losses/cutoffs plot:

| Signal | File stem | Definition |
| --- | --- | --- |
| Terminal return | `terminal_return` | Mean exact return over completed games, challenged-player perspective |
| Challenge-failure rate | `challenge_failure_rate` | RM losses divided by all game attempts; cutoffs are unresolved |
| Subgoal completion | `subgoal_completion` | Mean completed structural subgoal fraction among applicable episodes |
| Shaping return | `shaping_return` | Sum of selected-move mean rollout-score shaping contributions on challenged-player turns |
| Novelty bonus | `novelty_bonus` | Mean accumulated real-trajectory training bonus per episode |

The shaping measurement is the marginal contribution after clipping the rollout
estimate and before normalizing root priors. Terminal rollouts, unprobed selected
moves and disabled guidance contribute zero. It is search advice, not an added
terminal payoff or a policy-invariant shaped return. Its definition does not
include the scale factor used to exponentiate the complete rollout estimate.
Pre-instrumentation runs cannot supply this signal and display **not recorded**.
Raw monitor transition rewards remain separately labelled; they are not used as
a substitute for shaping return.

Structural subgoals count sequence stages, prerequisites and one-time objective
satisfaction. Recurring obligations and pure safety rules are excluded from this
denominator. Partial cutoff trajectories can have measured progress while their
terminal outcome remains unknown. `episodes.csv` records both numerator and
denominator. Flat shaping curves are legitimate: these bonuses are applied only
to nonterminal continuations, and a sparse checkmate objective may have no
intermediate progress to reward.

Normal completion automatically produces `plots/final/`. With `--training-plots`,
a handled interrupt after a completed iteration also exports
`plots/interrupted/`, using completed reports only. Force-killing the process
cannot guarantee an export. To export an already stopped run without changing
its checkpoints or reports:

```bash
python -B -m chess_app.mcts.reporting --run RUN_DIRECTORY --output NEW_EXPORT_DIRECTORY
```

## Before scaling

Run controlled comparisons from the SAME checkpoint: baseline, rollouts only,
rollouts + progress, then rollouts + progress + novelty. Keep dataset, openings,
colors, seeds and limits documented; compare equal wall time as well as equal
simulations. For a baseline use the normal trainer with no new flags. Remove
`--novelty-weight` for evaluation; it is a training-only option. Rollout and
progress options must be explicitly repeated on evaluate/validate/compare, since
loading network weights alone does not restore a search algorithm configuration.

Prioritize positions that become trapped with no compliant moves and positions
where the opponent can force a forbidden check. Measure challenge failures,
terminal success, cutoff rate and search time separately. A fixed teacher split
is a development diagnostic, not a blind test. Add genuinely held-out challenge
combinations when the new data arrive. Keep the original parent until a separate
playing-strength comparison supports promotion.

## Local functional experiment, 2026-11-17

Two CPU trials resumed the bundled v4 bootstrap with the same seed, teacher
corpus, starts, limits and training hyperparameters. One used the new advice;
the control used none. They did not resume the remote 902-game checkpoint.

| Measure | Advice trial | Control |
| --- | --- | --- |
| Training attempts / completed | 16 / 16 | 16 / 16 |
| Optimizer updates | 36 | 36 |
| Mate-in-one development accuracy before/after | 100% / 100% | 100% / 100% |
| Eight attacking deadline tasks ending in checkmate | 4 / 8 | 3 / 8 |
| Initial fixed development teacher CE | 2.456015 | 2.456015 |
| Final fixed development teacher CE | 2.460565 | 2.460813 |
| Rollout continuations / extra plies | 141 / 216 | 0 / 0 |
| Total novelty advice, iteration 1 / 2 | 0.15 / 0 | 0 / 0 |

These are TRAINING-trajectory outcomes across different tasks and checkpoints,
not held-out before/after playing-strength results. The single extra solved task
and tiny CE difference are not evidence of an improvement. Both final teacher
validation losses were slightly worse than their starting value. Most optimization
examples in this tiny trial came from retained teacher replay. Eight forced-loss
defending starts are included to exercise real negative side-to-move targets.

Recorded self-play time was about 6.21 seconds with advice and 2.65 seconds
without. Timing was collected while regression tests were also running; this is
illustrative overhead, not a controlled speed benchmark. End-to-end durations
also include startup, diagnostics and, for the advice trial, plotting/font-cache
setup. Do not compare those total times as search throughput.

Local artifacts are `artifacts/mcts/exploration-short-20261117-v1/` (including
`plots/final/index.html`) and `artifacts/mcts/exploration-control-20261117-v1/`.
Artifacts stay local. No full-game strength, unseen-challenge generalization,
novelty ablation benefit or readiness for extensive training has been established.

A subsequent **eight-game visualization check** collected the new subgoal counts
and selected-move shaping measurements in
`artifacts/mcts/reward-signals-short-20261117-v1/`. Its `plots/final/` contains
all five individual signal figures, `terminal_outcomes`, and `reward_overview`,
each as PNG/SVG/PDF, plus the raw CSV/JSON data and captions. Shaping measured
zero in these sparse mate tasks; it was not filled in from raw monitor rewards.
Separate behavioral tests exercise nonzero shaping and verify that old missing
measurements remain missing. These two-iteration figures are functional examples,
not evidence of improvement or a sufficient experiment for a paper.
