# Fixed diagnostics, checkpoint matches, and independent continuation seeds

The extensive heuristic-value launcher now enables these measurements by default.
It resumes the original trained parent, keeps heuristic position values, and
continues training the neural move policy. No remote jobs are submitted by code
changes or local tests.

## What is measured

**Fixed policy curves.** Before self-play and after every iteration, evaluate
cross-entropy, KL and top-move agreement on a fixed reference training set (2,228
positions) and the fixed reserved validation split (598 positions) from
`artifacts/mcts/remote-bootstrap-v1/teacher.npz`. No validation targets reach the
optimizer. Board/EP/turn/castling groups from the reserved split are excluded from
both teacher replay and new self-play optimization, even under different challenge
grammars or SELF colors. Exclusion counts are recorded per iteration.

These are **teacher-imitation development curves**. The split was already used
for earlier model selection, and the earlier remote parent's self-play exposure
has not been audited. Do not describe it as a newly untouched final test set.
Training-reference loss is measured on the fixed teacher training subset; it is
distinct from the changing mixed-replay training loss.

**Checkpoint matches.** Evaluate at iteration 0, then 20, 40, 60, 80 and 100.
Opponents remain the frozen starting parent and heuristic MCTS. Every checkpoint
uses the same benchmark seeds, paired colors, openings, simulations, search depth
and game limits. Each session has:

- 40 standard games against each opponent: 80 total.
- 22 all-preset games against each opponent: 44 total, two per preset per opponent.
- 124 game attempts total, up to 744 across all six sessions per continuation.

The 744 benchmark attempts add up to 62 hours if every game reaches the 300-second cutoff, plus
overhead. Most games may finish earlier; this is not a runtime prediction. The
2,200 training attempts are separate. Six days remains the per-job time cap,
and interrupted jobs may not finish the entire protocol.

The initial benchmark runs **before iteration 1**. Seeing checkpoint-match logs
first is expected. Matches save each completed opponent/scope report immediately;
the completed session summary is written last. A cancelled partial session is not
silently plotted as complete.

Score is `(wins + 0.5 * draws) / all attempts`, assigning cutoffs zero credit.
Plots also expose completion and W/D/L/cutoff counts. Error bars are conservative
**two-sided, pointwise 95% Hoeffding bounds on color-pair means**, not Elo intervals,
not simultaneous curve-wide bounds and not variability across training seeds.
Two games per challenge provide diagnostics with very wide bounds, not reliable
challenge competence claims. Increase final evaluation samples for paper claims.

Both curves reuse development benchmarks. Do a separate final evaluation with
fresh seeds/openings after choosing settings, and do not promote the best-looking
checkpoint automatically. This profile uses a fixed training budget, not automatic
early stopping.

## One extensive continuation

The single-job command in [MCTS_TRAINING_VISUALS.md](MCTS_TRAINING_VISUALS.md)
still applies, and now includes the fixed diagnostics and periodic matches.
The launcher targets 100 x 22 training attempts, all eleven presets, and six
benchmark sessions. Scalars can be overridden, for example
`--checkpoint-eval-every 10` for a denser, more expensive checkpoint curve.

For an execution smoke test append `--iterations 1 --games-per-iteration 2
--curriculum mates --simulations 1 --epochs 1 --max-plies 1
--checkpoint-eval-games 2 --checkpoint-challenge-games 0`. This runs a tiny initial
and final benchmark. Cutoffs will dominate; it does not measure playing strength.
`--checkpoint-eval-every 0` skips matches for a plain execution check.

## Three independent continuation seeds

After pulling the updated branch and installing the existing plotting extras:

```bash
sbatch --chdir="$PWD" scripts/train_mcts_research.sbatch
```

This is a Slurm array of **three separate continuations**, with at most **one GPU
job active at a time** (`0-2%1`). Each starts from the same original parent and
gets its own seed, 2,200 training attempts, benchmarks, checkpoints and graphs.
Seeds are spaced 100,000 apart so their self-play game-seed ranges do not overlap.
They are independent continuations, not independently initialized models trained
from scratch. The array targets **6,600 training attempts and 2,232 benchmark
attempts** in total. It can take substantially longer than a single run; the
six-day limit applies separately to each array task.

Outputs: `artifacts/mcts/research-ARRAY_ID/seed-0`, `seed-1`, `seed-2`.
Logs: `mcts-research-ARRAY_ID_0.log`, etc. Replace `ARRAY_ID` with the submitted
array job number. No model is automatically promoted. A different parent can be
selected by exporting `MCTS_SOURCE_RUN` before submission.

## Figures and aggregation

Each run adds `fixed_policy` and `strength` PNG/SVG/PDF snapshots during training.
Final exports also include `challenge_strength`, `checkpoint_scores.csv`, the
fixed diagnostic columns in `iterations.csv`, raw source hashes, configuration
and captions. The live dashboard shows fixed train/validation curves, match-score
curves and a table of the latest benchmark's outcomes and bounds.

After at least two runs have reached common checkpoints, aggregate them with:

```bash
python -B -m chess_app.mcts.research_report \
  --run PATH_TO_SEED_0 --run PATH_TO_SEED_1 --run PATH_TO_SEED_2 \
  --output NEW_PAPER_DIRECTORY
```

Use actual paths and a new output directory. The reporter requires distinct
training seeds and matching parent/corpus hashes, code, hyperparameters, devices
and benchmark protocol. It uses only exact measured checkpoints present in all
runs, without filling gaps, changing seed count or smoothing. CSV preserves
individual seed values. Thin lines show each seed; thicker lines show the mean;
shading is **mean plus/minus one sample standard deviation**, clipped to score
bounds. It is explicitly not a confidence interval. Three runs can reveal
variability, but do not by themselves support precise statistical claims.
