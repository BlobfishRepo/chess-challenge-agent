> Historical research record. Commands refer to their original source snapshots,
> not the current training package. See [current training](../../MCTS_TRAINING.md).

# Bounded next experiment: NNUE-informed policy features

**Deferred:** the user chose direct full-Core training of the existing v7
policy + frozen NNUE architecture instead. See [the selected recipe](../../mcts_training/BASELINE.md).
The ranker proposed here has not been implemented or submitted.

**Proposal only. No compute is submitted and no new architecture is implemented.**
The [completed verdict](MCTS_RESEARCH_VERDICT_20261201.md) remains unchanged.

## Evidence and hypothesis

The frozen NNUE value control was useful, but the current policy's explicit
move features contain material, attacks, checks, castling and geometry; they
do not contain NNUE evaluations (`chess_app/mcts/knowledge.py`, `MOVE_FEATURES`).
The policy must learn positional ranking from its small board encoder and
teacher examples. Direct terminal policy updates executed without validating
stronger play.

Test whether a small learned move-ranking residual can use frozen NNUE board
knowledge more effectively. Supply actor-perspective current and compliant
child NNUE values alongside the existing policy/move features. Keep the old
policy and NNUE frozen initially; fit only the new residual. This is a
hypothesis, not an established diagnosis of the failed recipe. The earlier
fixed NNUE root-prior blend failed, so a fixed blend is not the proposed change.

## First decision gate

Proposed ceiling: **one Slurm allocation-hour, eight workers maximum, then stop
for review**. This is not authorization to run it.

1. Use existing teacher episodes and reserved splits; generate no new teacher
   labels. Limit the first feature cache to 4,096 training and 1,024 reserved
   positions, retaining episode separation, mirror exclusions and provenance.
2. Measure cache generation and inference overhead before fitting. Abort the
   allocation if this bounded diagnostic cannot fit its time limit.
3. Compare the old policy, fixed NNUE advice, and the learned residual on exactly
   the same reserved positions. Select no checkpoint on training loss. Freeze
   the old policy/NNUE, use a new checkpoint schema and preserve legacy loading.
4. A suggested screening threshold is at least 10% lower reserved policy KL
   and five percentage points higher teacher-top-move agreement, without
   exceeding the existing teacher-retention bound. Fix these criteria before
   running; do not relax them after observing results.

Passing this gate establishes imitation improvement only. It does not promote
a chess policy or authorize a long RL run.

## Required later evidence

A separately budgeted playing experiment must compare the frozen new policy
against the unchanged parent over fresh ordinary color pairs. Match the total
NNUE-query work, including feature queries, so extra evaluation work is not
misattributed to learning. Core tests need initial/new policies in the same
challenged role with a common opponent; retain all unresolved-game bounds.
Hybrid comparisons need measured control of their time-sensitive alpha-beta
work. No final Core test rules supply tuning labels.

Only after a repeatable playing gain should the terminal-outcome RL experiment
be repeated, with an unchanged-policy/teacher-only control. Keep our MCTS,
reward machines and frozen NNUE; actual controller terminal returns remain the
RL labels. Every failed gate stops progression. There is no automatic job chain
or multi-day training allocation in this proposal.
