# Challenge authoring and paraphrase priorities

Use the counts below as the provisional baseline. Counts record the presence of each construct once per grammar or example. A grammar can appear in multiple rows. Representative IDs identify existing examples for reference.

| Gap | Grammars / examples / paraphrases | Reference | Structural direction |
|---|---:|---|---|
| BEFORE | 5 / 9 / 4 | EX000507 | Distinguish a prerequisite from a requirement to complete both events. |
| SEQUENCE | 4 / 6 / 2 | EX000643 | Explore ordered milestones and distinguish skipped, repeated, and out-of-order events. |
| WHEN | 10 / 14 / 4 | EX000536 | Pair a well-defined trigger with a response on the designated actor's next turn. |
| WITHIN | 8 / 20 / 13 | EX000638 | Contrast opening deadlines with deadlines measured from a trigger. |
| WITHIN_AFTER | 7 / 15 / 8 | EX000639 | Specify trigger actor, responder and deadline unit. Consider repeated triggers. |
| EACH_BLOCK | 4 / 6 / 2 | EX000645 | Contrast fixed blocks with sliding windows. Make the treatment of incomplete blocks explicit. |
| Compound rules | 19 / 23 / 4 | EX000511 | Pair a safety constraint with a distinct achievement or terminal condition. |
| FORALL | 1 / 1 / 0 | EX000668 | Contrast universal and existential conditions over a defined side and piece group. Consider empty collections. |
| COUNT_EVENTS | 9 / 9 / 0 | EX000660 | Contrast cumulative qualifying events, current material, event existence and exact count thresholds. |
| PREVIOUS_TURN | 13 / 13 / 0 | EX000517 | Distinguish the previous move overall from the previous move of a chosen actor. Specify what happens without history. |
| PLAYER_TURN_NUMBER | 9 / 9 / 0 | EX000665 | Contrast player-relative parity with global ply parity and explicit move-number conventions. |
| ATTACKED | 6 / 8 / 2 | EX000563 | Scope the threatened unit and when its attacked state is checked. |
| DEFENDED | 6 / 6 / 0 | EX000647 | Contrast own-side defense with enemy attack. Give a clear observation point. |
| Arithmetic | 26 / 45 / 13 | EX000641 | Use arithmetic for a meaningful comparison or relationship. Cover differences, absolute values and parity. |
| Event plus board state | 19 / 23 / 4 | EX000658 | Connect a move event to a board condition and specify whether the state is evaluated before or after the move. |
| History plus quantifier | 2 / 2 / 0 | EX000736 | Combine a historical trigger with a bounded board query. Avoid assuming persistent individual-piece identity. |

The current pool has 104 SELF-only grammars across 225 examples, 31 OPP-only across 87 examples, and 33 explicitly mentioning both across 41 examples. The last category also includes asymmetric interactions. Author actor contrasts that distinguish rules applying to either mover from rules in which one actor triggers an obligation on the other. The 19 grammars with ply deadlines contribute 41 examples. Make the distinction between plies and a player's turns explicit. Before authoring a compound rule, confirm that its individual obligations and the combination are supported by the current runtime.

## Paraphrase allocation

Reserve 3 wording slots for BEFORE, 4 for SEQUENCE, 3 for WHEN, 2 for WITHIN, 4 for WITHIN_AFTER, 4 for EACH_BLOCK and 4 for compound targets. Reserve another 2 each for FORALL, COUNT_EVENTS, PREVIOUS_TURN, PLAYER_TURN_NUMBER, ATTACKED, DEFENDED and arithmetic. Count each new wording once under its primary priority, even when the anchor serves several categories. Start with zero-paraphrase anchors and use an additional slot on a single anchor only when the second wording offers a genuinely different expression.

For temporal targets, vary clause order and deadline phrasing while preserving the interval and actor. For compound targets, try conjunction and separate clauses while keeping both requirements visible. For quantifiers, preserve collection, polarity and scope when varying grammatical form. For arithmetic and counters, convert between equivalent verbal comparisons only after checking threshold inclusivity. For attack and defense, vary subject and object framing while preserving whose unit is evaluated and when.
