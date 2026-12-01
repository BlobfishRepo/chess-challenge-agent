# MCTS learning research

This work investigates the stopped December 1 foundation/RL experiment. It is
an experimental audit and ablation harness, not a proven recipe for strong chess.
The canonical Core dataset and old run outputs are preserved.

## Questions being tested

The first ordinary playing check scored 40.625% against the pre-RL checkpoint
and 21.875% against heuristic MCTS (16 games in each cell). Its combined score
fell from 53.125% to 31.25%. The learned value failed calibration. These small
development matches establish neither an Elo nor a precise lasting regression.

The current hypotheses are distribution mismatch between late curriculum
positions and full-board evaluation, destructive shared-feature updates, and
loss of teacher policy knowledge. The audit first reconstructs every saved
history, actor and terminal label. Incorrect labels must be fixed before tuning.

The bounded offline experiment compares:

| Variant | Trainable parts | Extra supervision |
| --- | --- | --- |
| `joint_uniform` | Existing entire network | Terminal outcomes and search visits |
| `heads_uniform` | Existing policy/value output heads | Same RL data |
| `anchored_heads` | Existing output heads | Teacher policy replay and initial-policy KL anchor |
| `sparse_outcomes` | Policy head and independent accumulator value tower | Same policy anchors; terminal outcomes for value |
| `sparse_mixed` | Same independent architecture | Also teacher value estimates, explicitly supervised |

Every variant begins from the same pre-RL checkpoint. Sampling is equal games,
then uniformly spaced positions, without the old extra terminal-tail mixture.
Whole trajectories are assigned to stable train/development splits. Shared
opening boards may overlap: this is not an unseen-position claim. Existing
calibration games are reported only after checkpoint selection. They never
supply optimization labels. Fresh matches are required after offline fitting.

## Independent accumulator evaluator

`accumulator_value.py` implements an experimental, floating-point, piece-square
network inspired by NNUE. Two 128-dimensional placement accumulators encode
both color perspectives. Their clipped outputs, ordered by the player to move,
join a separate 32-dimensional metadata/RM context encoder and a 64-unit value
head. Its output is `tanh`, with terminal targets in [-1, 1]. It shares no policy
encoder weights, so value optimization cannot change policy features.

The inference cache updates a cached parent placement by subtracting removed
piece features and adding new features. Placement caching never caches turn,
clocks or reward-machine context. Captures, en passant, castling and promotions
are checked against full recomputation. A cache rejects changed or training-mode
weights. This is not Stockfish's HalfKAv2 architecture, quantized implementation,
or pretrained network. It must earn search use through measurements.

## Reproduce the bounded offline experiment

Use a fresh output directory on an allocated compute node:

```bash
python -B -m chess_app.mcts.research_cycle \
  --run /absolute/path/to/stopped/standard-mcts-01 \
  --corpus /absolute/path/to/foundation/teacher/teacher.npz \
  --output /absolute/path/to/NEW/experiment \
  --device cuda --updates 384
```

Outputs include the replay audit, initial/stopped-checkpoint baselines, per-band
value errors, policy KL, reserved teacher imitation, optimizer histories, CSV,
and selected experimental checkpoints. Early/middle/late and last-32 metrics
are equal-game development means. None is labelled as playing strength.

## Primary references

- [Official Stockfish NNUE documentation](https://github.com/official-stockfish/nnue-pytorch/blob/master/docs/nnue.md): sparse accumulators, incremental updates, perspective handling, quantization and king-relative features.
- [AlphaZero paper](https://arxiv.org/abs/1712.01815): MCTS visit-policy and outcome-value learning. Its training scale greatly exceeds the small experiments in this repository; its results are not evidence for this implementation.

Experiment results and the validated deployment architecture will be recorded
after the measured trials. Strong ordinary-chess and Core claims require separate
playing evidence; vanilla Stockfish does not implement the custom RM objective.

## December 1: first measured iteration

Remote job 1542872 completed the replay audit and five 384-update ablations.
All 160 histories replayed, 149 were actually completed, and all saved terminal
labels had the correct actor perspective. There were 40 full-start games.
Sampled training positions averaged 11.50 pieces; calibration averaged 18.87.
The stopped network's reserved teacher-policy KL rose from 0.44858 to 0.86953.
This supports distribution mismatch and teacher forgetting as concerns; it does
not identify a single causal mechanism. Retrospective subsets of the original
experience are NOT held out for the old stopped checkpoints, which trained on
those games. They are game-disjoint for the newly fitted ablations only.

The first independent mixed evaluator reached 0.23003 MSE on the saved calibration
cohort (heuristic 0.34895, zero 0.25). However, in the fresh 16-game screening cells
at 0.1 seconds/move it scored 43.75% versus the parent and 37.5% versus heuristic
MCTS. The outcome-only independent evaluator scored 40.625% versus parent and
56.25% versus heuristic. The unchanged foundation scored 37.5% versus heuristic.
Intervals are wide; no candidate established a reliable improvement over parent.
The low-MSE candidate is NOT promoted. This is precisely why prediction error
alone cannot establish that a value network helps search.

## Second iteration

Further opt-in ablations separate value-only updates from policy changes,
compare win/draw/loss cross-entropy with scalar outcome MSE, test an independent
heuristic residual, and refine the teacher policy separately. The newer tower
can encode grammar bytes as well as runtime RM progress; the initial ordinary
prototype had only the latter. Existing v1 sidecars remain loadable.

The WDL value is `P(win) - P(loss)`; actual terminal outcomes supply categorical
labels. Teacher scalar expectations supply an explicitly supervised MSE term,
never categorical terminal labels. Teacher policy refinement is supervised;
training the independent value on actual self-play results is RL. These must be
reported separately. Policy-only, value-only, and combined matches are required
to attribute any gain. See [Leela's documented heads](https://github.com/LeelaChessZero/lczero-training/blob/master/docs/heads.md)
for the primary reference motivating the WDL comparison.

New whole-game splits may be stratified by condition, result type and full-start
status. Every trial remains adaptive development research. Further reused
calibration improvements require fresh confirmation before any promotion.
