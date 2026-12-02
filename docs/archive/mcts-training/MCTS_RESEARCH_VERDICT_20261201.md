> Historical research record. Commands refer to their original source snapshots,
> not the current training package. See [current training](../../MCTS_TRAINING.md).

# December 1 MCTS research verdict

**Frozen NNUE is a useful value backbone. Our policy training has not established
a repeatable playing-strength gain. Keep the earlier supervised policy as the
reference; do not launch extensive training on the current formula.**

## What worked

Our MCTS, neural policy and reward-machine controller can use a frozen,
pretrained Stockfish 18 NNUE board evaluator without invoking Stockfish search.
With identical policy/search settings, NNUE leaves beat heuristic leaves by
**11 wins, 1 loss and 4 draws** in a 16-game control. This is credited pretrained
capability, with a small exploratory sample; it is not our own learned value
gain or evidence of Stockfish-level strength.

Both search variants completed actual outcome-driven training over Core:

| Variant | Attempts | Completed games | Optimizer updates | Collected actor positions | Rule/color cells with terminal outcomes |
| --- | ---: | ---: | ---: | ---: | ---: |
| MCTS | 152 | 102 | 152 | 5,924 | 70 / 100 |
| Alpha-beta hybrid | 152 | 91 | 152 | 4,562 | 63 / 100 |

Both supplied search-policy targets for **all 50 training rules in both colors**.
Cutoffs supplied no terminal-return labels. Checkpoint audits verified nonzero
policy changes and exactly zero changes in the intended frozen parameters.
The pretrained NNUE stayed frozen; the auxiliary outcome head has no search
weight. Computational RL verification is separate from playing improvement.

The direct policy objective uses actual terminal returns, a recorded 90% frozen
MCTS / 10% neural behavior mixture, and a clipped fresh-state actor surrogate.
MCTS visit targets, teacher replay and an initial-policy KL anchor remain in
the loss. Only fresh completed trajectories supply actor updates. See the
[architecture README](README_MCTS_ARCHITECTURE.md) for equations and limits.

## What failed playing validation

The larger teacher corpus lowered reserved imitation loss but its regular-MCTS
policy scored **2 wins, 9 losses and 5 draws** against its starting policy. It
was not promoted. Lower training or validation loss did not establish better
chess.

The new terminal-RL MCTS policy initially scored one win/one draw against its
parent in ordinary chess. Fresh confirmation across eight color pairs returned
**4 wins, 10 losses and 2 draws: 31.25% points, all 16 games completed**. The early
lead did not replicate. The hybrid lost both ordinary parent games in its
two-game screen and has no positive confirmation result.

Core requires a different comparison: **only the candidate is challenged**.
We therefore tested the initial and trained policies in the same challenged
role, with the same opponents, conditions, colors, seeds, source and budgets.
Neither variant established an overall Core gain:

| Core opponent | MCTS change bounds | Hybrid change bounds |
| --- | ---: | ---: |
| Frozen initial policy | -13.9 to +25.0 percentage points | -41.7 to +30.6 percentage points |
| Heuristic MCTS | -30.6 to +30.6 percentage points | -44.4 to +38.9 percentage points |

These ranges retain every planned game and allow unresolved outcomes to range
from loss to win. **They are not confidence intervals.** Each cell covers nine
eligible validation rules, one color pair per rule. Ten final Core test rules
remain untouched; CH000189 is quarantined for a proved opening loss. Hybrid
alpha-beta also has a 0.05-second call cap, so fixed seeds do not eliminate
timing sensitivity. Tiny hybrid cells do not give reliable policy attribution.

The accepted earlier policy also lost 15/16 ordinary games against Stockfish
restricted to 1,000 nodes per move in a separate 256-simulation screen. We have
not established near-Stockfish play.

## Working reference and saved artifacts

Use `artifacts/mcts/mcts-research-20261201-v7/results/mate_policy/policy.pt`
with `artifacts/mcts/mcts-research-20261201-v5/static-helper/src/stockfish`
as the research reference. Keep v22's `final.pt` files for analysis.
No new policy is promoted. A strong learned policy for ordinary and constrained
chess remains an open requirement; scaling the unchanged recipe is unsupported
by these results.

The training pair, initial controls and completed confirmation all ran on
Slurm node `rlab2`. All jobs from this pass have exited. No further training
is queued by these experiments.

The [evidence directory](../../mcts_training/evidence/README.md) preserves configurations,
histories, coverage, checkpoint hashes, complete match records and figures.
Remote exports include JSON/CSV and PNG/SVG/PDF. Old snapshots and results were
preserved. See [the run guide](../../mcts_training/REMOTE_RUNS.md) for the dashboard,
commands and exact output directories, and [the experiment history](MCTS_LEARNING_RESEARCH.md)
for measured ablations and rejected changes.
