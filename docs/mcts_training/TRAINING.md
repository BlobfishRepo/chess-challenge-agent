# Core training with a frozen NNUE and learned RM correction

New checkouts use `chess_app.mcts_training` and
`scripts/mcts_training/train_core_policy.slurm`. Existing immutable remote
snapshots still use their original `chess_app.mcts` namespace. The active job's
source is not changed by this reorganization. See the [training index](../MCTS_TRAINING.md).

This is the selected replacement for job 1545101, which was stopped cleanly
before restarting. It keeps our MCTS and policy, preserves the pretrained board
evaluator, and learns an independent correction for the constraint context.
There are no pilot/progression gates. Playing improvement remains an outcome
to measure, not a property guaranteed by the architecture.

## Calibration evidence before the rerun

Audit job **1545136**, source `0e16c22`, replay-verified both v22 training
trajectories before comparing raw static NNUE to actual rollout returns.
It sampled 3,571 nonterminal positions, including 2,239 labelled positions from
193 completed games; 111 cutoffs had predictions but no outcome labels.

| Cohort | Completed games represented | NNUE MSE | Heuristic MSE | Zero MSE |
| --- | ---: | ---: | ---: | ---: |
| Core only | 134 | 0.7758 | 0.7872 | 0.9776 |
| Ordinary | 59 | 0.7575 | 0.8010 | 0.9322 |
| Positions with a restricted action mask | 64 | 0.8244 | 0.8073 | 0.9531 |
| Games ending in RM violation | 50 | 0.8783 | 0.8976 | 1.0000 |

The last two cohorts overlap the first. Errors average positions within games,
then games equally. Some rules were worse than zero, e.g. CH001044 at 1.335 MSE
over four completed games. These small, policy-dependent samples do not prove
NNUE is a search liability; its CP squash is not calibrated win probability.
They support keeping a useful backbone while allowing nontrivial RM corrections.
They do not establish that learning the correction will be easy.

Raw predictions, FENs, context tags, CSV and PNG/SVG/PDF are preserved remotely
under `mcts-research-20261201-v28/value-audit`. The repository contains the
[summary](evidence/20261201-core-nnue-calibration.json) and
[input/source hashes](evidence/20261201-core-nnue-calibration-configuration.json).

## Value and policy

```text
base = frozen static Stockfish NNUE value, from side to move
delta = 4 * tanh(independent_RM_network(board, grammar, RM state, metadata) / 4)
V_task = tanh(atanh(base) + delta)
```

The independent network uses two 64-unit piece-placement accumulators, a grammar
encoder, RM/metadata context and a 64-unit output layer. Its last layer starts
at zero. Inference therefore matches the baseline exactly at initialization.
Ordinary chess bypasses the residual at every update. The old policy value head
and pretrained NNUE receive no optimization; the RM residual is the learned
value component. Actual controller terminals always override estimates.

Policy training starts from v7, with new MCTS visit targets, teacher replay and
the initial-policy KL anchor. MCTS uses solver, exact-history/RM-state reuse and
256 new simulations per move. Alpha-beta, quiescence, check extension, parent
FPU and static NNUE root-prior blending remain off.

Known immediate SELF violations are excluded by the authoritative action mask.
Opponent actions that can cause an RM failure remain legal adversarial actions;
they must not be pruned. This is not a general proof that all future-dead states
can be detected in advance.

## Learning signals and counterfactual replay

Completed factual games supply actual win/draw/loss Monte Carlo targets for the
RM residual. Draws are useful zero labels. Partial trajectories supply one-step
TD targets with a detached EMA residual bootstrap, not a fabricated draw/win.
Terminal transitions use their exact controller return and no bootstrap.

For each game, replay the physical move prefix under **two other Core training
grammars**, recomputing the full monitor/history from the original initial board.
Stop a counterfactual prefix before an unavailable action or at its own terminal.
This generates a restricted form of counterfactual RM transition replay:

- No policy visit distribution is copied into the different RM context.
- No original winner/return is copied into a counterfactual context.
- Counterfactual terminals are recomputed; other transitions use TD bootstraps.
- Only training grammars are used. Validation and final-test rules are excluded.
- Arbitrary synthetic monitor/deadline states are not enumerated. This is sampled
  legal-prefix multitask replay, not the full tabular CRM/Q-learning algorithm.

Factual completed returns have loss weight 1; bootstrapped transitions have
weight 0.25. Sample games equally, then transitions. The residual uses AdamW at
0.0001, gradient clipping 2 and an EMA target update of 0.005 per step. This
function-approximation/off-policy method has no convergence guarantee.

Potential shaping uses the existing bounded structural RM progress potential,
scale 0.1, discount **1**, player-perspective signs, and **zero terminal potential**:

```text
F(s,a,s') = Phi(s') - Phi(s)             # fixed-player perspective
V_shaped(s) = V_task(s) - Phi(s)
```

Training uses shaped coordinates and search receives unshaped task values.
Consistent potential terms can cancel algebraically in the TD error. Shaping
does not create independent outcome information or guarantee faster learning.
Additional partial-game gradients come from TD/counterfactual transitions.
There is no claimed exact distance-to-acceptance potential for every grammar.

References: [potential-based shaping](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf),
[reward machines and counterfactual experience](https://arxiv.org/abs/2010.03950).

## Full run and observation

The [full-Core launcher](BASELINE.md) now enables the RM residual
by default (`CORE_RM_RESIDUAL=1`). Set it to 0 to reproduce the frozen-value-only
baseline. The direct Python CLI requires `--rm-residual` explicitly.

Training keeps the 72-hour budget, all 50 Core training rules in both colors,
one-third ordinary chess, eight workers, eight games per policy snapshot,
32 updates/round and 512 replay games. There is no 152-attempt limit. Eight
games per update is not a claim that thousands of games must be collected before
every optimizer step. Actual throughput and completed coverage are recorded.

Policy and residual sidecars are saved as `latest.pt` / `rm-latest.pt`, numbered
pairs every 25 rounds, and `final.pt` / `rm-final.pt`. Policy metadata binds the
matching residual hash. These are not complete replay/RNG resume snapshots.

The dashboard reports policy/teacher KL, RM fit loss, correction magnitude,
MC/TD/CRM optimizer sample counts and actual rule/color coverage. Optimizer
counts include resampling and are not independent experiences.

After training, compare initial/final agents in the same challenged role on
eligible Core validation rules, with equal simulations and opponent resources.
Record rule satisfaction separately from challenge wins, RM failures and cutoffs.
Unresolved games remain unresolved. A challenge win rate is not a conversion
rate from a proved winning position. Ordinary chess is a separate retention
check. Stockfish is not the constrained-task scoreboard; no ladder is scheduled.

## Current remote run

Job **1545194** was submitted from immutable source `853bccf` in
`artifacts/mcts/mcts-research-20261201-v29/source`; its initial allocation is
on `rlab3`. The output is `.../v29/online-core-rm-policy` (the full directory
name is `mcts-research-20261201-v29`). A live read-only dashboard runs on
`ilab1.cs.rutgers.edu:8780`, with both self-play policy and RM residual curves.

Remote terminal output:

```bash
cd ~/chess-challenge-agent
tail -F artifacts/mcts/mcts-research-20261201-v29/logs/core-rm-policy-1545194.log
```

Local PowerShell tunnel (keep it open):

```powershell
ssh -N -o ExitOnForwardFailure=yes -L 18780:127.0.0.1:8780 jb2154@ilab1.cs.rutgers.edu
```

Open http://localhost:18780. The server performs training and subsequent
measurements independently; continuous chat polling is unnecessary.
