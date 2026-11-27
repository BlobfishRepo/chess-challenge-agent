# Grammar v1.1.0 and Reward Machines

The only accepted document form is `CHALLENGE(rule,...)`; legacy unwrapped
rules are rejected. The supported top-level rules are `FORBID`, `ACHIEVE`,
`AT_END`, `BEFORE`, `SEQUENCE`, `WHEN`, `WITHIN`, `WITHIN_AFTER`, and
`EACH_BLOCK(n,ACHIEVE(condition))`. Each top-level rule compiles to an
independent `RewardMachine`; their states are not combined into a Cartesian
product.

## Events and history

A committed move creates one flat `TurnEvent` with the pre-move board,
post-move board, actor, global ply number, actor-specific turn number, and
terminal outcome. Stored events do not recursively contain history. Historical
evaluation constructs temporary prefix views instead.

`EVER_OCCURRED(C)` and `COUNT_EVENTS(C)` inspect committed history and include
the current completed or hypothetical event. `PREVIOUS_TURN(T,player)` searches
only events before the event at which its expression is evaluated.
Hypothetical events are never appended to committed history.

## Partial values and Boolean evaluation

`PREVIOUS_TURN` is undefined when no matching earlier event exists, and
`CAPTURED_TYPE` is undefined for a non-capture. `DEFINED(expression)` accepts
these partial expressions. `EQ` with an undefined operand is false and `NEQ`
is true. Operations that need a concrete value raise an `EvaluationError` with
an instruction to guard the expression. `AND` and `OR` short-circuit from left
to right, and `NOT` evaluates its operand once, so a `DEFINED` guard can safely
protect a later access.

Literal zero is rejected as a `MOD` divisor during validation. A dynamically
computed zero divisor raises `EvaluationError` at evaluation time.

`MAN(T)` is a `Man` reference at the moving man's post-move destination while
retaining its pre-move type. Thus `ATTACKED(MAN(T))` and `DEFENDED(MAN(T))`
query the post-move attack map, while `TYPE(MAN(T))` remains `PAWN` on a
promotion move. An inconsistent event whose moving man is absent from its
post-move destination raises `EvaluationError`.

## Temporal boundaries

- `BEFORE(A,B)` fails if B occurs before A. A and B on the same event do not
  satisfy “before.”
- `SEQUENCE(A,B,...)` ignores unrelated events, fails if a later stage is
  observed before the current stage, and remains pending until every stage is
  completed. An incomplete sequence fails at terminal finalization.
- Every `WHEN(A,B)` trigger creates a distinct obligation. All obligations
  outstanding at a SELF event require B on that event; one B may satisfy all
  of them. Opponent events do not consume them. Existing obligations are
  resolved before the current event creates a new one, so a triggering event
  never satisfies its own obligation.
- `WITHIN(n,C)` includes global ply `n`.
- Every `WITHIN_AFTER(n,A,B)` trigger at ply `t` creates a deadline at `t+n`.
  The eligible window is plies `t+1` through `t+n`, inclusive. B first
  satisfies every existing obligation, remaining deadlines then expire, and A
  finally creates a new obligation. Thus A and B on the same event cannot
  satisfy that event's new obligation.
- `EACH_BLOCK` checks completed, non-overlapping global-ply blocks. An
  incomplete final block is exempt.

## Preview, commitment, and termination

`ChallengeMonitor.preview` applies an event to cloned machines and returns an
immutable `PreviewResult`. It does not mutate the board, history, rewards, or
committed machines. `ChessGame.compliant_moves` uses this preview for every
legal SELF move, including terminal moves. It excludes immediate `FORBID`,
ordering, active-obligation, deadline, and terminal-objective failures, but
does not exclude a move merely because a nonterminal objective remains pending.

An immediately failing SELF move is rejected before commitment. Opponent moves
are not challenge-masked: they are committed once and may then fail the
challenge. Each committed event transitions every machine exactly once.

Checkmate, stalemate, automatic draws, claimed draws, no-compliant-move states,
and initially terminal positions share terminal finalization. Incomplete
`ACHIEVE` and `WITHIN` rules fail; `AT_END` is evaluated only against the final
SELF-win event; pending `WHEN` and `WITHIN_AFTER` obligations fail; and an
incomplete final `EACH_BLOCK` remains exempt. Finalization is idempotent.
A successful challenge requires both a SELF chess win and satisfied rules.

## Integration constraints

PPO action masks consume `ChessGame.compliant_moves` and use the full temporal
preview behavior. Observation schema v3 includes the canonical grammar and
reward-machine state with eight rule slots. See the [agent documentation](../chess_app/rl/README.md)
for observation and checkpoint compatibility details.
