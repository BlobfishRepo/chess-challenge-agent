# Grammar v1.1.0 and Reward Machines

The only accepted document form is `CHALLENGE(rule,...)`; legacy unwrapped
`FORBID expression` input is rejected. Rules use function-call syntax:
`FORBID`, `ACHIEVE`, `AT_END`, `BEFORE`, `SEQUENCE`, `WHEN`, `WITHIN`,
`WITHIN_AFTER`, and `EACH_BLOCK(n,ACHIEVE(condition))`.

Each top-level rule compiles to an independent `RewardMachine`. Machines are
not combined into a Cartesian product. A committed move produces an immutable
`TurnEvent` containing pre/post boards, actor, global and player ply indices,
history, and terminal outcome. Expressions see the post-move board for board
queries; moving/captured-man queries retain pre-move semantics.

Semantics chosen for potentially ambiguous boundaries:

- `BEFORE(A,B)` rejects/fails B unless A occurred on an earlier event; A and B
  on the same event do not satisfy “before.”
- `SEQUENCE` ignores events matching no stage and fails when a later stage is
  observed before the current stage.
- `WHEN(A,B)` creates one obligation for the next subsequent SELF turn. A new
  trigger does not postpone an already-pending obligation.
- `WITHIN(n,C)` includes ply `n`.
- `WITHIN_AFTER(n,A,B)` checks the following `n` committed plies, excluding the
  triggering ply. Repeated triggers have independent deadlines; a B event
  satisfies all currently pending instances.
- `EACH_BLOCK` checks completed, nonoverlapping blocks only.
- `MANS(player,type)` enumerates matching post-move pieces as scoped `ManRef`
  values. `ATTACKED` means attacked by the opposing color; `DEFENDED` means
  attacked by the man's own color. `EXISTS`/`FORALL` bind their first symbol
  only inside the third argument.
- Historical predicates include the current event. `PREVIOUS_TURN` searches
  committed prior events and excludes the current event.

`FORBID` is preflighted against hypothetical legal moves and a violating move
is not committed. Other temporal/objective machines consume committed events;
a temporal failure therefore records the move and then ends the challenge.
Unmet required objectives can overturn an apparent SELF chess win.

The static PPO observation shape is unchanged, but canonical grammar bytes
changed and the observation schema is now version 2. Existing PPO checkpoints
therefore fail schema validation. RM-state tensors are intentionally deferred.
The NLP pipeline/checkpoint contract is version 2 with grammar `1.1.0`; old
FLAN-T5 and intent-classifier weights are not compatible and were not retrained.
