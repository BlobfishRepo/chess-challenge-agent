# Prediction transitions and semantic errors

| Population | Stayed correct | Improved | Regressed | Stayed incorrect | Net exact matches |
|---|---:|---:|---:|---:|---:|
| Generic Core | 20 | 4 | 7 | 36 | −3 |
| Core NLP | 7 | 4 | 2 | 47 | +2 |
| Shared validation | 27 | 8 | 9 | 83 | −1 |

Among 83 joint failures, 12 have exactly the same serialized wrong grammar. Five other pairs retain the same set of structural flags, 22 have a strict subset of flags after expansion, nine add flags without removing any, and 35 have mixed changes or ties without a clear direction. A smaller flag set is only a review lead. A model can fix one role and still reverse the meaning or scope.

The historical audit used AST and token differences with spot checks. Its counts were multi-label. Its broad “composition” label also included misses with several other structural differences and should not be read as 78 confirmed attachment errors. The new comparison retains the historical labels on baseline rows and scores both checkpoints with the same revised feature rules. Actor counts compare SELF and OPP occurrence, so an ownership change can be flagged as well as an actor change. Piece-role counts compare structural role expression occurrences. Numerical literals and square-like literals are separate. Different top-level rule multisets are flagged separately from temporal operator occurrences. AST-size changes identify possible omissions and additions. The CSV gives rates across all examples and among misses, plus relative changes. The historical headline category counts cannot be substituted for these paired denominators.

| Heuristic flag, pooled | Baseline (91 misses) | Expanded (92 misses) |
|---|---:|---:|
| Top-level rule | 23 | 15 |
| Actor or ownership | 45 | 46 |
| Piece-role expression | 38 | 36 |
| Piece type or group | 40 | 36 |
| Logic or negation | 48 | 45 |
| Event or board predicate | 23 | 27 |
| Numerical constants | 32 | 32 |
| Geometry | 28 | 27 |
| Quantifier occurrences | 17 | 17 |
| Temporal operator occurrences | 7 | 7 |
| History, including count events | 13 | 14 |
| Smaller / larger AST | 27 / 29 | 29 / 29 |
| Invalid or incomplete output | 2 | 1 |

Actor-or-ownership flags fell 30 to 28 on Core and rose 15 to 18 on Generic Core. The aggregate provides little evidence that the balanced actor families transferred reliably. Likewise modest reductions in piece-role and logic flags coexist with new regressions. Quantifier flags stayed flat, and none of the 15 Core quantified references matched. Board predicate and quantifier distinctions were learned much more reliably within the expanded templates. Aggregate counts cannot establish separate causal improvements in attacked/defended, existential/universal or positive/negative distinctions.

## Manually inspected decisions

- **EX000638, temporal improvement.** “Make a capture within your first five moves.” The reference and expanded output are `CHALLENGE(WITHIN(10,AND(EQ(ACTOR(T),SELF),CAPTURE(T))))`. The baseline uses 5 rather than 10 plies. EX000646 has the analogous shift from 20 to the reference 16 in a recurring block.
- **EX000640, material improvement.** “Win with at least one pawn remaining.” Baseline `AT_END(EQ(COUNT_MANS(SELF,PAWN),0))` reverses the material goal. Expanded matches `AT_END(GTE(COUNT_MANS(SELF,PAWN),1))`. In EX000643 the expanded model also removes an extraneous rook constraint from the first milestone and preserves the two separate milestones.
- **EX000671, temporal regression.** “You cannot castle until you've made a capture.” Baseline matches `BEFORE(AND(EQ(ACTOR(T),SELF),CAPTURE(T)),AND(EQ(ACTOR(T),SELF),CASTLE(T)))`. Expanded emits `FORBID(AND(EQ(ACTOR(T),SELF),CASTLE(T)))`. It drops the exception and makes the restriction unconditional.
- **EX000555, role and constant regression.** “Your pieces cannot land on the a-file.” Baseline includes `IN(TYPE(MAN(T)),PIECE)` and `EQ(FILE(TO(T)),A)`, matching the reference. Expanded drops the piece-group restriction and substitutes file C. A broader prediction is semantically different.
- **EX000427, scope regression.** “A pawn of yours taking an enemy unit is a losing action.” Baseline correctly binds the capture to SELF. Expanded binds the pawn mover to OPP and repeats the capture predicate. The explicit mover type alone is insufficient.
- **EX000097, persistent but different logic failures.** “Pacifist challenge: you cannot check or capture.” Reference forbids `OR(CHECK(T),CAPTURE(T))` for SELF. Baseline forbids only check. Expanded includes the two events but uses `OR(CHECK(T),NOT(CAPTURE(T)))`. More reference concepts appear in the tree, yet the new negation rules out quiet moves.
- **EX000154, mixed persistent failure.** “Only capture with pawns.” The reference prohibits SELF captures with non-pawn pieces. Baseline prohibits SELF capturing a pawn. Expanded switches to a pawn mover but prohibits anyone capturing with one. The role edit does not recover actor scope or exclusivity.
- **EX000463, formal regression with redundant operand.** “Neither player's pawns may capture.” The expanded output repeats `CAPTURE(T)` in a conjunction that already requires it. It fails the historical exact match and is semantically redundant in this example. This illustrates why a structural count change does not by itself establish a new behavior error.

The remaining format failure at epoch 20 was EX000587 (“You move your king until you're put in check”), whose stored generation did not reach EOS. Exact match remains the historical metric even for individually reviewed redundancies.
