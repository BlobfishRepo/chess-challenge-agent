# Five-challenge pilot results for Monday, November 23, 2026

Three independently seeded continuations showed consistent improvement on a
fixed synthetic constrained-endgame benchmark. All used the same starting
policy, challenge grammars, training/development/test families and evaluation
protocol. The policy learned; the position-value evaluator remained heuristic.

| Seed | Test proven-move agreement, parent to trained | Policy-only wins, parent to trained | MCTS wins, parent to trained |
| --- | ---: | ---: | ---: |
| 2026111801 | 2.5% to 15.0% | 10 to 18 / 40 | 18 to 20 / 40 |
| 2026111802 | 2.5% to 12.5% | 10 to 17 / 40 | 18 to 20 / 40 |
| 2026111803 | 2.5% to 15.0% | 10 to 18 / 40 | 18 to 20 / 40 |

Mean policy-only win rate increased from 25.0% to 44.2%, a **19.2 percentage-point
gain**. Every continuation improved. MCTS-enabled win rate increased from 45.0%
to 50.0% in every continuation, a smaller 5.0-point gain. The policy-only result
is useful evidence because the candidate uses no search in that evaluation.

Mean final-test proven-move agreement increased from 2.5% to 14.2%, a gain of
11.7 percentage points. Across-training-seed sample standard deviation of that
gain was 1.4 points. This is descriptive variation across three continuations,
not a confidence interval over new test positions. Agreement labels one verified
winning witness; it can undercount other winning moves.

For the displayed final seed, policy-only outcomes changed from 10 wins, 1 draw,
7 losses and 22 cutoffs to 18 wins, 3 draws, 6 losses and 13 cutoffs. With MCTS,
outcomes changed from 18 wins, 0 draws, 3 losses and 19 cutoffs to 20 wins,
0 draws, 4 losses and 16 cutoffs. Thus the modest MCTS win gain does not mean
all outcome categories improved. Other seeds' loss/draw counts were not supplied
in the combined text and are not inferred here.

## Scope and interpretation

The run trained on five human-approved challenge grammars applied to generated
four-piece endgames: no king moves except castling; no landing on the a-file;
every second SELF move uses the previously moved piece; no repeated consecutive
movement vector by one player; and no SELF movement leftward in its orientation.
Each challenge had 24 training, 8 development and 8 final-test roots. Proof trees
and source families were separated across splits. Rules were enforced by exact
action masks, so zero violations is not evidence of learned rule enforcement.

Each seed used 24 proof-distillation rounds and 16 rounds of 10 self-play
attempts. Completed games supplied MCTS-policy targets; unfinished games supplied
no invented outcome labels. Development NLL selected the checkpoint before final
evaluation. The displayed seed selected round 25 despite continuing to round 40;
its development curve plateaued while training fit continued to improve.

The three seeds reuse the same **40 test positions**, not 120 independent test
positions. Aggregate win counts alone cannot establish statistical significance;
a paired per-position outcome analysis and additional held-out families would
be needed. Results support preliminary improvement on this benchmark, not Elo,
full-game chess strength, or broad challenge mastery. Search Q is W/N reset on
each search; this experiment does not use TD Q-learning.

## Runtime and provenance

The earlier eight-hour figure was the sum of 30-second game limits across 960
attempts, not a measured duration prediction. Games can finish, or hit their
20-ply limit, much sooner. Actual job duration is not available in the supplied
screenshots/combined text and is deliberately not guessed.

Source: the user's completed `combined-results/RESULTS.md` text for
`artifacts/mcts/five-challenge-gpu-20261119T051703Z`, plus the supplied dashboard
screenshots and final-seed log. Original per-seed JSON files have not yet been
copied into this local workspace, so this is a clearly scoped review of supplied
results rather than an independent audit of all raw measurements.

The day-long continuation is a separate follow-up protocol described in
[FIVE_CHALLENGE_DAY_RUN.md](FIVE_CHALLENGE_DAY_RUN.md). Preserve this pilot as the
completed results package; do not overwrite it with the longer experiment.
