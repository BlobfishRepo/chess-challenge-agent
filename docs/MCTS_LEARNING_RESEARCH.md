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

Job 1542889 completed the second offline sweep (2,048 updates each) in 8m47s.
The WDL value-only candidate retained the exact initial policy weights and
reached 0.2361 saved-calibration MSE. Teacher-policy refinement reached reserved
policy KL 0.4366 versus 0.4486 initially; top-move agreement rose from 28.70% to
29.91%. These are modest diagnostic gains, not a strong-chess result.
Job 1542903 screens the unchanged policy with zero, 25%, and 100% WDL value use,
and the teacher-refined candidate, on new development seeds.

The second sweep's source snapshot is commit `785234a`; it records input and
source hashes in `configuration.json`. Its stratified split is different from
the first sweep's hash-modulo split, so their reserved outcome errors cannot be
compared directly. The saved calibration cohort is unchanged and remains an
adaptive diagnostic. In first-sweep sidecar summaries, `teacher_validation`'s
value MSE refers to the legacy policy model's unused value head; use the separate
calibration/outcome metrics for the sidecar. The second sweep reports the actual
independent value in teacher metrics as well.

## Live research dashboard and exports

The read-only dashboard summarizes offline fits, paired match results and the
replay audit. It binds loopback and refreshes every ten seconds:

```bash
python -B -m chess_app.mcts.research_reporting \
  --root /absolute/path/to/mcts-research-20261201-v2 --serve --port 8778
```

On the local machine, tunnel to the exact host running that server:

```powershell
ssh -N -o ExitOnForwardFailure=yes -L 18778:127.0.0.1:8778 jb2154@ilab1.cs.rutgers.edu
```

Open http://localhost:18778. The research dashboard is separate from the old
stopped pipeline dashboard. Static PNG/SVG/PDF figures and CSV comparison tables
can be exported into a new directory after reports exist:

```bash
python -B -m chess_app.mcts.research_reporting \
  --root /absolute/path/to/mcts-research-20261201-v2 \
  --output /absolute/path/to/NEW/figures
```

No password is stored in the repository or experiment configuration. Source
archives can be transferred through authenticated SSH when the compute host
does not have GitHub credentials. Each experiment uses a separate source tree;
running experiments' imported source is not overwritten.

The second MCTS screen finished with 16 games per opponent/candidate cell:

| Candidate | Versus pre-RL parent | Versus heuristic MCTS |
| --- | ---: | ---: |
| Unchanged foundation | 43.75% | 31.25% |
| Same policy + 25% WDL value | 43.75% | 43.75% |
| Same policy + 100% WDL value | 46.875% | 59.375% |
| Refined teacher policy + 25% WDL value | 46.875% | 68.75% |

These results are promising against the heuristic but inconsistent with a
general gain over the parent. They require further paired confirmation and
value/policy ablations, not a declaration of success. The unchanged foundation's
self-match is not exactly 50% because seeds and wall-clock simulation counts
vary; it is a useful indication of measurement noise.

Two additional checks are prepared. Root-only neural policy guidance retains
MCTS and neural policy decisions at each actual turn while using heuristic
priors inside the tree, to measure the inference-cost tradeoff. Parent mode
must be matched when attributing a value gain. This is an opt-in research agent;
production MCTS is unchanged.

Focused teacher generation can add stronger labels on preserved training
trajectories, with four MultiPV lines instead of all legal moves and a larger
node budget. The original teacher's median reported depth was 8–9. Unsearched
moves receive zero target probability but no fabricated centipawn scores.
Calibration/development/final-test games are not ingested. Original teacher
splits are retained, new whole-game assignments match the RL audit split, and
board duplicates never cross splits. Estimates remain supervised labels.
