# Core dataset candidate revision

Historical draft. See the [registered Core audit](../CORE_DATASET_FINAL_CANDIDATE_SELECTION.md) for the published collection.

Manual-review proposal based on [the preliminary audit](BASE_DATASET_AUDIT.md). It contains 50 training, 10 validation, and 10 test challenges. Ordinary chess is an additional baseline (`CHALLENGE()`).

## Selection decisions

Excluded from this collection by manual review:

- Registry: CH001024, CH001034, CH001035, CH000057-0001, CH000012, CH000039, CH000020, CH000195, CH000139.
- Synthetic: P01, P02, P08, P09, P10, P13, P14, P16, P17, P18, P24, V04.

CH000045 remains in training. P21 becomes an ongoing position restriction. Registry wording is quoted as recorded in the preliminary audit for retained entries and in the registry for new entries. Revised wording is marked where applicable.

Additional provisional replacements:

- CH000099 overlaps with the stricter frozen-queen training challenge. CH000140 and held-out CH000209 both hinge on capturing the last-moved piece, so the latter stays in test and the former drops.
- P22 makes room for board-state objectives. P23 combines a pawn-file ban with castling without a strong strategic connection. P25 duplicates the queen-capture restriction in CH000045.
- E01 overlaps with castling objectives and sequence stages. E02 overlaps with checks on captures in the new test objective N20. E04 is a near variant of V03. E07 shares the triggering event of CH001036 and the forced king-reply idea of CH000045.

### Coverage impact before replacements

After the requested exclusions and P21 revision, training falls from 50 to 30 and validation from 10 to 9. Test stays at 10. Decreases below count distinct training challenges.

- FORBID (top-level) 27→18
- ACHIEVE (top-level) 6→2
- AT_END (top-level) 6→4
- SEQUENCE (top-level) 2→1
- WHEN (top-level) 4→2
- WITHIN (top-level) 2→1
- WITHIN_AFTER (top-level) 3→1
- ACTOR 44→25
- MAN 23→12
- FROM 4→3
- TO 10→8
- CAPTURE 17→10
- CASTLE 5→3
- CHECKMATE 1→0
- EN_PASSANT 1→0
- CAPTURED_TYPE 7→6
- TURN_NUMBER 1→0
- PREVIOUS_TURN 5→4
- TYPE 23→12
- FILE 4→3
- DISTANCE 3→2
- DELTA_FILE 2→1
- DELTA_RANK 2→1
- AND 45→26
- OR 2→1
- NOT 3→1
- EQ 45→26
- NEQ 3→1
- GT 3→2
- LT 2→1
- GTE 4→3
- IN 6→3
- ABS 1→0
- DEFINED 5→4
- MANS 3→2
- DEFENDED 2→1
- EVER_OCCURRED 1→0
- COUNT_EVENTS 1→0
- FORALL 1→0
- T (symbol) 44→25
- SELF (symbol) 50→30
- OPP (symbol) 10→6
- PAWN (symbol) 9→6
- KNIGHT (symbol) 9→4
- BISHOP (symbol) 3→1
- ROOK (symbol) 8→4
- PIECE (symbol) 6→3
- A (symbol) 4→3

The replacement pool was screened from active approved registry annotations first. Selected registry additions bring ongoing threats, piece adjacency, file commitment, central-square movement and a pawn-free winning position. CH000131 was passed over because recurring en passant depends on repeated opponent cooperation. CH000187 asks for complete enemy material removal without losing any unit, and CH000183-0001 calls for eight surviving queens. These are unusually demanding from a standard start. New synthetic proposals fill the remaining temporal and board-state coverage.

## Distribution

A compound has multiple top-level rules. A single temporal rule is classified by what it requires. For example, N09 is a timed board-state objective and N20 is an action-history objective evaluated at the end.

| Category | Train | Validation | Test |
|---|---:|---:|---:|
| Action restriction | 15 | 5 | 4 |
| Action objective or obligation | 11 | 4 | 3 |
| Global board-state restriction | 9 | 0 | 0 |
| Global board-state objective | 10 | 1 | 3 |
| Compound (multiple top-level rules) | 5 | 0 | 0 |

## Revised collections

**Retained** indicates the existing candidate, **Revised** indicates a wording or grammar revision, and **New** indicates a replacement. Synthetic IDs are local to this audit. Registry sources identify the exact annotation and root. Each row gives the canonical grammar and the constructs present.

### Train (50)

**CH000050/AN000503 · Retained** — If a king moves, you lose. Castling doesn't count.
- Source: approved registry; root `CH000050`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KING),NOT(CASTLE(T)))))`
- Constructs: ACTOR, AND, CASTLE, EQ, FORBID, KING, MAN, NOT, SELF, T, TYPE.
- Review: Single rule; assess ordinary-game feasibility and wording during review.

**CH000003-0001/AN000553 · Retained** — Your pieces cannot land on the a-file.
- Source: approved registry; root `CH000003`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),IN(TYPE(MAN(T)),PIECE),EQ(FILE(TO(T)),A))))`
- Constructs: A, ACTOR, AND, EQ, FILE, FORBID, IN, MAN, PIECE, SELF, T, TO, TYPE.
- Review: Single rule; assess ordinary-game feasibility and wording during review.

**CH000064/AN000515 · Retained** — On every second move, you must move the same piece, or pawn, you moved on the previous move.
- Source: approved registry; root `CH000064`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),EQ(MOD(PLAYER_TURN_NUMBER(T),2),0),DEFINED(PREVIOUS_TURN(T,SELF)),NEQ(FROM(T),TO(PREVIOUS_TURN(T,SELF))))))`
- Constructs: ACTOR, AND, DEFINED, EQ, FORBID, FROM, MOD, NEQ, PLAYER_TURN_NUMBER, PREVIOUS_TURN, SELF, T, TO.
- Review: History-dependent; previous SELF origin/destination proxy; can become restrictive.

**CH000199/AN000605 · Retained** — Chess, but your pieces, and pawns, are always right. You cannot move them leftward.
- Source: approved registry; root `CH000199`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),LT(DELTA_FILE(T),0))))`
- Constructs: ACTOR, AND, DELTA_FILE, EQ, FORBID, LT, SELF, T.
- Review: Single rule; assess ordinary-game feasibility and wording during review.

**CH001025/AN000358 · Retained** — Your queen is forbidden from making any move.
- Source: approved registry; root `CH001025`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),QUEEN))))`
- Constructs: ACTOR, AND, EQ, FORBID, MAN, QUEEN, SELF, T, TYPE.
- Review: Single rule; assess ordinary-game feasibility and wording during review.

**CH001032/AN000504 · Revised** — Capture a piece within the first 10 turns.
- Source: approved registry; root `CH001032`. Category: Action objective or obligation.
- Proposed wording: Make a capture by your fifth move.
- Grammar: `CHALLENGE(WITHIN(10,AND(EQ(ACTOR(T),SELF),CAPTURE(T))))`
- Constructs: ACTOR, AND, CAPTURE, EQ, SELF, T, WITHIN.
- Review: Both colors get five opportunities in a standard game. Captures include pawns.

**CH001033/AN000505 · Retained** — Capture a rook before capturing a queen.
- Source: approved registry; root `CH001033`. Category: Action restriction.
- Grammar: `CHALLENGE(BEFORE(AND(EQ(ACTOR(T),SELF),CAPTURE(T),EQ(CAPTURED_TYPE(T),ROOK)),AND(EQ(ACTOR(T),SELF),CAPTURE(T),EQ(CAPTURED_TYPE(T),QUEEN))))`
- Constructs: ACTOR, AND, BEFORE, CAPTURE, CAPTURED_TYPE, EQ, QUEEN, ROOK, SELF, T.
- Review: Capture of queen is optional; rook must be captured earlier if queen captured.

**CH001036/AN000508 · Revised** — Whenever your opponent gives check, you must capture a piece within the following 4 turns.
- Source: approved registry; root `CH001036`. Category: Action objective or obligation.
- Proposed wording: After each check your opponent gives, make a capture on one of your next two moves.
- Grammar: `CHALLENGE(WITHIN_AFTER(4,AND(EQ(ACTOR(T),OPP),CHECK(T)),AND(EQ(ACTOR(T),SELF),CAPTURE(T))))`
- Constructs: ACTOR, AND, CAPTURE, CHECK, EQ, OPP, SELF, T, WITHIN_AFTER.
- Review: A terminal check or lack of a legal capture can defeat the obligation.

**CH001037/AN000509 · Revised** — Never capture with a queen, and capture at least one pawn before winning.
- Source: approved registry; root `CH001037`. Category: Compound (multiple top-level rules).
- Proposed wording: Never capture with a queen, and capture at least one pawn before or on your winning move.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),QUEEN),CAPTURE(T))),ACHIEVE(AND(EQ(ACTOR(T),SELF),CAPTURE(T),EQ(CAPTURED_TYPE(T),PAWN))))`
- Constructs: ACHIEVE, ACTOR, AND, CAPTURE, CAPTURED_TYPE, EQ, FORBID, MAN, PAWN, QUEEN, SELF, T, TYPE.
- Review: The winning move can itself be the required pawn capture.

**CH000079/AN000516 · Retained** — You can only land your pieces, and pawns, on a different color square from where your opponent landed theirs.
- Source: approved registry; root `CH000079`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),DEFINED(PREVIOUS_TURN(T,OPP)),EQ(COLOR(TO(T)),COLOR(TO(PREVIOUS_TURN(T,OPP)))))))`
- Constructs: ACTOR, AND, COLOR, DEFINED, EQ, FORBID, OPP, PREVIOUS_TURN, SELF, T, TO.
- Review: Opponent sets the reference square color; own move restrictions may be severe.

**CH000016/AN000531 · Retained** — Chess, but you have to alternate between moving a pawn and a piece.
- Source: approved registry; root `CH000016`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),DEFINED(PREVIOUS_TURN(T,SELF)),EQ(IN(TYPE(MAN(T)),PIECE),IN(TYPE(MAN(PREVIOUS_TURN(T,SELF))),PIECE)))))`
- Constructs: ACTOR, AND, DEFINED, EQ, FORBID, IN, MAN, PIECE, PREVIOUS_TURN, SELF, T, TYPE.
- Review: Single rule; assess ordinary-game feasibility and wording during review.

**CH000045/AN000534 · Retained** — You have to move your king every time your opponent moves their queen. Also you cannot take their queen.
- Source: approved registry; root `CH000045`. Category: Compound (multiple top-level rules).
- Grammar: `CHALLENGE(WHEN(AND(EQ(ACTOR(T),OPP),EQ(TYPE(MAN(T)),QUEEN)),AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KING))),FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T),EQ(CAPTURED_TYPE(T),QUEEN))))`
- Constructs: ACTOR, AND, CAPTURE, CAPTURED_TYPE, EQ, FORBID, KING, MAN, OPP, QUEEN, SELF, T, TYPE, WHEN.
- Review: Opponent trigger may require an unavailable king move; plus queen-capture restriction.

**CH000013-0001/AN000554 · Retained** — You cannot capture on odd-numbered ranks.
- Source: approved registry; root `CH000013`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T),OR(EQ(RANK(TO(T)),1),EQ(RANK(TO(T)),3),EQ(RANK(TO(T)),5),EQ(RANK(TO(T)),7)))))`
- Constructs: ACTOR, AND, CAPTURE, EQ, FORBID, OR, RANK, SELF, T, TO.
- Review: Single rule; assess ordinary-game feasibility and wording during review.

**CH000207/AN000613 · Retained** — Chess, but your pieces need glasses. They can only capture if the target is right next to them.
- Source: approved registry; root `CH000207`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T),GT(DISTANCE(FROM(T),TO(T)),1))))`
- Constructs: ACTOR, AND, CAPTURE, DISTANCE, EQ, FORBID, FROM, GT, SELF, T, TO.
- Review: Single rule; assess ordinary-game feasibility and wording during review.

**P03 · Retained** — When you win, have at least one pawn remaining.
- Source: synthetic proposal; root `P03`. Category: Global board-state objective.
- Grammar: `CHALLENGE(AT_END(GTE(COUNT_MANS(SELF,PAWN),1)))`
- Constructs: AT_END, COUNT_MANS, GTE, PAWN, SELF.
- Review: End objective; safeguard at least one pawn.

**P04 · Retained** — When you win, have at least one rook or queen remaining.
- Source: synthetic proposal; root `P04`. Category: Global board-state objective.
- Grammar: `CHALLENGE(AT_END(GTE(ADD(COUNT_MANS(SELF,ROOK),COUNT_MANS(SELF,QUEEN)),1)))`
- Constructs: ADD, AT_END, COUNT_MANS, GTE, QUEEN, ROOK, SELF.
- Review: End objective; ADD exercises material sum.

**P05 · Retained** — Do not give check until you have castled on an earlier move; castling is not otherwise required.
- Source: synthetic proposal; root `P05`. Category: Action restriction.
- Grammar: `CHALLENGE(BEFORE(AND(EQ(ACTOR(T),SELF),CASTLE(T)),AND(EQ(ACTOR(T),SELF),CHECK(T))))`
- Constructs: ACTOR, AND, BEFORE, CASTLE, CHECK, EQ, SELF, T.
- Review: Checkmate is check, so castling is required to win by checkmate.

**P06 · Retained** — Move a knight, then move a rook on a later turn; do not move a rook before the knight.
- Source: synthetic proposal; root `P06`. Category: Action objective or obligation.
- Grammar: `CHALLENGE(SEQUENCE(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KNIGHT)),AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),ROOK))))`
- Constructs: ACTOR, AND, EQ, KNIGHT, MAN, ROOK, SELF, SEQUENCE, T, TYPE.
- Review: Both stages required; earlier rook moves fail.

**P07 · Retained** — Whenever the opponent moves a knight, move a pawn on your next turn.
- Source: synthetic proposal; root `P07`. Category: Action objective or obligation.
- Grammar: `CHALLENGE(WHEN(AND(EQ(ACTOR(T),OPP),EQ(TYPE(MAN(T)),KNIGHT)),AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),PAWN))))`
- Constructs: ACTOR, AND, EQ, KNIGHT, MAN, OPP, PAWN, SELF, T, TYPE, WHEN.
- Review: Opponent triggers; next-turn response may be unavailable.

**P11 · Revised** — Move a pawn at least once in each complete ten-move block (moves 1–10, 11–20, and so on).
- Source: synthetic proposal; root `P11`. Category: Action objective or obligation.
- Grammar: `CHALLENGE(EACH_BLOCK(20,ACHIEVE(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),PAWN)))))`
- Constructs: ACTOR, AND, EACH_BLOCK, EQ, MAN, PAWN, SELF, T, TYPE, nested ACHIEVE.
- Review: A numbered move includes both sides. An incomplete final block is exempt. Preserve a movable pawn.

**P12 · Revised** — Move a knight at least once in each complete eight-move block (moves 1–8, 9–16, and so on).
- Source: synthetic proposal; root `P12`. Category: Action objective or obligation.
- Grammar: `CHALLENGE(EACH_BLOCK(16,ACHIEVE(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KNIGHT)))))`
- Constructs: ACTOR, AND, EACH_BLOCK, EQ, KNIGHT, MAN, SELF, T, TYPE, nested ACHIEVE.
- Review: A numbered move includes both sides. An incomplete final block is exempt. Preserve a movable knight.

**P15 · Retained** — When you win, at least one of your knights must be defended.
- Source: synthetic proposal; root `P15`. Category: Global board-state objective.
- Grammar: `CHALLENGE(AT_END(EXISTS(n,MANS(SELF,KNIGHT),DEFENDED(n))))`
- Constructs: AT_END, DEFENDED, EXISTS, KNIGHT, MANS, SELF, n.
- Review: End objective; protect a knight until the winning position.

**P19 · Retained** — When you win, have at least as many pawns as the opponent.
- Source: synthetic proposal; root `P19`. Category: Global board-state objective.
- Grammar: `CHALLENGE(AT_END(GTE(SUB(COUNT_MANS(SELF,PAWN),COUNT_MANS(OPP,PAWN)),0)))`
- Constructs: AT_END, COUNT_MANS, GTE, OPP, PAWN, SELF, SUB.
- Review: End objective; opponent can influence material, not immediate failure.

**P20 · Retained** — Do not move backward by three or more ranks in your own orientation.
- Source: synthetic proposal; root `P20`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),LTE(DELTA_RANK(T),-3))))`
- Constructs: ACTOR, AND, DELTA_RANK, EQ, FORBID, LTE, SELF, T.
- Review: DELTA_RANK is relative to actor; lower bound inclusive.

**P21 · Revised** — Never have any of your rooks on the a-file attacked at any point during the game.
- Source: synthetic proposal; root `P21`. Category: Global board-state restriction.
- Grammar: `CHALLENGE(FORBID(EXISTS(r,MANS(SELF,ROOK),AND(EQ(FILE(SQUARE(r)),A),ATTACKED(r)))))`
- Constructs: A, AND, ATTACKED, EQ, EXISTS, FILE, FORBID, MANS, ROOK, SELF, SQUARE, r.
- Review: Checks every post-move position, including opponent moves. The initial position is not checked. Moving a rook off the file or having no a-file rook satisfies the predicate. Attacks include pinned attackers.

**CH000208/AN000614 · New** — Chess, but you must commit to a file for two turns. Only pieces and pawns that are currently inside that file can be moved.
- Source: Approved registry, root `CH000208`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),EQ(MOD(PLAYER_TURN_NUMBER(T),2),0),DEFINED(PREVIOUS_TURN(T,SELF)),NEQ(FILE(FROM(T)),FILE(FROM(PREVIOUS_TURN(T,SELF)))))))`
- Constructs: ACTOR, AND, DEFINED, EQ, FILE, FORBID, FROM, MOD, NEQ, PLAYER_TURN_NUMBER, PREVIOUS_TURN, SELF, T.
- Review: Review file commitment and the opening mobility it allows.

**CH000023-0001/AN000561 · New** — If your queen is attacked, you lose.
- Source: Approved registry, root `CH000023`. Category: Global board-state restriction.
- Grammar: `CHALLENGE(FORBID(EXISTS(q,MANS(SELF,QUEEN),ATTACKED(q))))`
- Constructs: ATTACKED, EXISTS, FORBID, MANS, QUEEN, SELF, q.
- Review: Approved derived challenge. Queen loss is usually preceded by an attacked position, but the predicate only inspects surviving queens.

**CH000194/AN000600 · New** — Chess, but your pawns are not allowed to touch any of your opponent's pawns.
- Source: Approved registry, root `CH000194`. Category: Global board-state restriction.
- Grammar: `CHALLENGE(FORBID(EXISTS(p,MANS(SELF,PAWN),EXISTS(o,MANS(OPP,PAWN),EQ(DISTANCE(SQUARE(p),SQUARE(o)),1)))))`
- Constructs: DISTANCE, EQ, EXISTS, FORBID, MANS, OPP, PAWN, SELF, SQUARE, o, p.
- Review: Adjacent includes diagonals. Avoid locked pawn contact by choosing openings and capturing before contact when possible.

**CH000200/AN000606 · New** — Chess, but you have wild horses. Another piece, not pawn, must always be touching your horses.
- Source: Approved registry, root `CH000200`. Category: Global board-state restriction.
- Grammar: `CHALLENGE(FORBID(EXISTS(n,MANS(SELF,KNIGHT),NOT(EXISTS(m,MANS(SELF,PIECE),AND(NEQ(SQUARE(n),SQUARE(m)),EQ(DISTANCE(SQUARE(n),SQUARE(m)),1)))))))`
- Constructs: AND, DISTANCE, EQ, EXISTS, FORBID, KNIGHT, MANS, NEQ, NOT, PIECE, SELF, SQUARE, m, n.
- Review: Adjacent includes diagonals. No surviving knights satisfies the rule. Test opening mobility.

**CH000217/AN000623 · New** — All of your pawns must die before the game ends.
- Source: Approved registry, root `CH000217`. Category: Global board-state objective.
- Grammar: `CHALLENGE(AT_END(EQ(COUNT_MANS(SELF,PAWN),0)))`
- Constructs: AT_END, COUNT_MANS, EQ, PAWN, SELF.
- Review: Promotion also removes a pawn from the count. Suggested wording: Win with no pawns remaining.

**CH000185/AN000591 · New** — Chess, but you are Robin Hood. You can only take a piece, or pawn, if it is three tiles away, or further.
- Source: Approved registry, root `CH000185`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T),LT(DISTANCE(FROM(T),TO(T)),3))))`
- Constructs: ACTOR, AND, CAPTURE, DISTANCE, EQ, FORBID, FROM, LT, SELF, T, TO.
- Review: Distance counts the larger file or rank displacement. Suggested wording: Only capture targets at least three squares away.

**N01 · New** — Castle, then give check with a rook on a later move. Do not give rook check before castling.
- Source: Synthetic proposal. Category: Action objective or obligation.
- Grammar: `CHALLENGE(SEQUENCE(AND(EQ(ACTOR(T),SELF),CASTLE(T)),AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),ROOK),CHECK(T))))`
- Constructs: ACTOR, AND, CASTLE, CHECK, EQ, MAN, ROOK, SELF, SEQUENCE, T, TYPE.
- Review: Castling itself is classified as a king move. An earlier rook check fails.

**N02 · New** — After each time you capture with a knight, move a knight on one of your next two moves.
- Source: Synthetic proposal. Category: Action objective or obligation.
- Grammar: `CHALLENGE(WITHIN_AFTER(4,AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KNIGHT),CAPTURE(T)),AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KNIGHT))))`
- Constructs: ACTOR, AND, CAPTURE, EQ, KNIGHT, MAN, SELF, T, TYPE, WITHIN_AFTER.
- Review: A knight capture may satisfy an earlier obligation while creating a new one. Avoid triggering on the winning move.

**N03 · New** — Have a defended bishop on each square color at the same time at some point.
- Source: Synthetic proposal. Category: Global board-state objective.
- Grammar: `CHALLENGE(ACHIEVE(AND(EXISTS(light,MANS(SELF,BISHOP),AND(EQ(COLOR(SQUARE(light)),LIGHT),DEFENDED(light))),EXISTS(dark,MANS(SELF,BISHOP),AND(EQ(COLOR(SQUARE(dark)),DARK),DEFENDED(dark))))))`
- Constructs: ACHIEVE, AND, BISHOP, COLOR, DARK, DEFENDED, EQ, EXISTS, LIGHT, MANS, SELF, SQUARE, dark, light.
- Review: Develop both bishops with support before trading either.

**N04 · New** — Win with more minor pieces than your opponent.
- Source: Synthetic proposal. Category: Global board-state objective.
- Grammar: `CHALLENGE(AT_END(GT(COUNT_MANS(SELF,MINOR),COUNT_MANS(OPP,MINOR))))`
- Constructs: AT_END, COUNT_MANS, GT, MINOR, OPP, SELF.
- Review: Knights and bishops count equally. Choose exchanges accordingly.

**N05 · New** — Never let your opponent have at least two more major pieces than you.
- Source: Synthetic proposal. Category: Global board-state restriction.
- Grammar: `CHALLENGE(FORBID(GTE(SUB(COUNT_MANS(OPP,MAJOR),COUNT_MANS(SELF,MAJOR)),2)))`
- Constructs: COUNT_MANS, FORBID, GTE, MAJOR, OPP, SELF, SUB.
- Review: A difference of two or more fails after either side moves. Queens and rooks count equally.

**N06 · New** — Never leave an attacked minor piece undefended.
- Source: Synthetic proposal. Category: Global board-state restriction.
- Grammar: `CHALLENGE(FORBID(EXISTS(p,MANS(SELF,MINOR),AND(ATTACKED(p),NOT(DEFENDED(p))))))`
- Constructs: AND, ATTACKED, DEFENDED, EXISTS, FORBID, MANS, MINOR, NOT, SELF, p.
- Review: Position can fail after either side moves. Geometric defense can include pinned pieces.

**N07 · New** — Keep at least one pawn on either the d-file or the e-file throughout the game.
- Source: Synthetic proposal. Category: Global board-state restriction.
- Grammar: `CHALLENGE(FORBID(NOT(EXISTS(p,MANS(SELF,PAWN),OR(EQ(FILE(SQUARE(p)),D),EQ(FILE(SQUARE(p)),E))))))`
- Constructs: D, E, EQ, EXISTS, FILE, FORBID, MANS, NOT, OR, PAWN, SELF, SQUARE, p.
- Review: The pawns can change identity. Opponent may capture the last eligible pawn.

**N08 · New** — Never let a surviving rook occupy the same file as one of your knights.
- Source: Synthetic proposal. Category: Global board-state restriction.
- Grammar: `CHALLENGE(FORBID(EXISTS(r,MANS(SELF,ROOK),EXISTS(n,MANS(SELF,KNIGHT),EQ(FILE(SQUARE(r)),FILE(SQUARE(n)))))))`
- Constructs: EQ, EXISTS, FILE, FORBID, KNIGHT, MANS, ROOK, SELF, SQUARE, n, r.
- Review: Starts satisfied. Absence of either piece type satisfies it.

**N09 · New** — By your tenth move, finish one of your moves with a defended knight and a defended bishop, both off either back rank.
- Source: Synthetic proposal. Category: Global board-state objective.
- Grammar: `CHALLENGE(WITHIN(20,AND(EQ(ACTOR(T),SELF),EXISTS(p0,MANS(SELF,KNIGHT),AND(GTE(RANK(SQUARE(p0)),2),LTE(RANK(SQUARE(p0)),7),DEFENDED(p0))),EXISTS(p1,MANS(SELF,BISHOP),AND(GTE(RANK(SQUARE(p1)),2),LTE(RANK(SQUARE(p1)),7),DEFENDED(p1))))))`
- Constructs: ACTOR, AND, BISHOP, DEFENDED, EQ, EXISTS, GTE, KNIGHT, LTE, MANS, RANK, SELF, SQUARE, T, WITHIN, p0, p1.
- Review: Exact requirement is ranks 2–7 for both colors, so the opposite back rank also does not count.

**N10 · New** — Capture en passant or take a rook with a pawn at least once.
- Source: Synthetic proposal. Category: Action objective or obligation.
- Grammar: `CHALLENGE(ACHIEVE(AND(EQ(ACTOR(T),SELF),OR(EN_PASSANT(T),AND(EQ(TYPE(MAN(T)),PAWN),EQ(CAPTURED_TYPE(T),ROOK))))))`
- Constructs: ACHIEVE, ACTOR, AND, CAPTURED_TYPE, EN_PASSANT, EQ, MAN, OR, PAWN, ROOK, SELF, T, TYPE.
- Review: En passant is optional. Seek a pawn fork or a rook capture along a promotion route.

**N11 · New** — Give check at least twice with a bishop before or on the winning move.
- Source: Synthetic proposal. Category: Action objective or obligation.
- Grammar: `CHALLENGE(ACHIEVE(GTE(COUNT_EVENTS(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),BISHOP),CHECK(T))),2)))`
- Constructs: ACHIEVE, ACTOR, AND, BISHOP, CHECK, COUNT_EVENTS, EQ, GTE, MAN, SELF, T, TYPE.
- Review: The moving piece must be a bishop, but the actual check may be discovered.

**N12 · New** — Checkmate with a knight move. Before the mating move, give at least one check with a bishop move.
- Source: Synthetic proposal. Category: Compound (multiple top-level rules).
- Grammar: `CHALLENGE(ACHIEVE(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),BISHOP),CHECK(T))),AT_END(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KNIGHT),CHECKMATE(T))))`
- Constructs: ACHIEVE, ACTOR, AND, AT_END, BISHOP, CHECK, CHECKMATE, EQ, KNIGHT, MAN, SELF, T, TYPE.
- Review: A knight move may give discovered mate. Difficult without a mating net; test both colors.

**N13 · New** — Give check with a rook move before or on the winning move, and win with at least two rooks.
- Source: Synthetic proposal. Category: Compound (multiple top-level rules).
- Grammar: `CHALLENGE(ACHIEVE(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),ROOK),CHECK(T))),AT_END(GTE(COUNT_MANS(SELF,ROOK),2)))`
- Constructs: ACHIEVE, ACTOR, AND, AT_END, CHECK, COUNT_MANS, EQ, GTE, MAN, ROOK, SELF, T, TYPE.
- Review: Promoted rooks count. Requires active rooks without trading down to one.

**N14 · New** — Make a pawn capture before or on the winning move, and keep your pawns from ever becoming outnumbered by more than two.
- Source: Synthetic proposal. Category: Compound (multiple top-level rules).
- Grammar: `CHALLENGE(ACHIEVE(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),PAWN),CAPTURE(T))),FORBID(GT(SUB(COUNT_MANS(OPP,PAWN),COUNT_MANS(SELF,PAWN)),2)))`
- Constructs: ACHIEVE, ACTOR, AND, CAPTURE, COUNT_MANS, EQ, FORBID, GT, MAN, OPP, PAWN, SELF, SUB, T, TYPE.
- Review: Promotion can worsen the pawn count. Both sides' moves can affect the restriction.

**N15 · New** — Never capture with a rook unless it travels at least three squares.
- Source: Synthetic proposal. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),ROOK),CAPTURE(T),LT(ADD(ABS(DELTA_FILE(T)),ABS(DELTA_RANK(T))),3))))`
- Constructs: ABS, ACTOR, ADD, AND, CAPTURE, DELTA_FILE, DELTA_RANK, EQ, FORBID, LT, MAN, ROOK, SELF, T, TYPE.
- Review: For legal rook moves exactly one displacement is nonzero. Ordinary moves are unrestricted.

**N16 · New** — Give check by your 12th move and again on your 16th or 17th move.
- Source: Synthetic proposal. Category: Action objective or obligation.
- Grammar: `CHALLENGE(ACHIEVE(AND(EQ(ACTOR(T),SELF),GT(TURN_NUMBER(T),30),LTE(TURN_NUMBER(T),34),CHECK(T),EVER_OCCURRED(AND(EQ(ACTOR(T),SELF),LTE(PLAYER_TURN_NUMBER(T),12),CHECK(T))))))`
- Constructs: ACHIEVE, ACTOR, AND, CHECK, EQ, EVER_OCCURRED, GT, LTE, PLAYER_TURN_NUMBER, SELF, T, TURN_NUMBER.
- Review: Two separate checks are required. The first check may be earlier than move 12.

**N17 · New** — Never have an attacked pawn on both the b-file and the g-file at the same time.
- Source: Synthetic proposal. Category: Global board-state restriction.
- Grammar: `CHALLENGE(FORBID(AND(EXISTS(p,MANS(SELF,PAWN),AND(EQ(FILE(SQUARE(p)),B),ATTACKED(p))),EXISTS(p,MANS(SELF,PAWN),AND(EQ(FILE(SQUARE(p)),G),ATTACKED(p))))))`
- Constructs: AND, ATTACKED, B, EQ, EXISTS, FILE, FORBID, G, MANS, PAWN, SELF, SQUARE, p.
- Review: A threat on either file alone is allowed. Pawn advances, trades or tactical defense can reduce exposure.

**N18 · New** — Win with at least two surviving pieces or pawns within one square of your king, besides the king itself.
- Source: Synthetic proposal. Category: Global board-state objective.
- Grammar: `CHALLENGE(AT_END(EXISTS(k,MANS(SELF,KING),EXISTS(p,MANS(SELF,ALL),EXISTS(q,MANS(SELF,ALL),AND(NEQ(SQUARE(k),SQUARE(p)),NEQ(SQUARE(k),SQUARE(q)),NEQ(SQUARE(p),SQUARE(q)),EQ(DISTANCE(SQUARE(k),SQUARE(p)),1),EQ(DISTANCE(SQUARE(k),SQUARE(q)),1)))))))`
- Constructs: ALL, AND, AT_END, DISTANCE, EQ, EXISTS, KING, MANS, NEQ, SELF, SQUARE, k, p, q.
- Review: Diagonal neighbors count. Encourages a sheltered king through the finish.

**N19 · New** — Win with at least one minor piece, with all surviving minor pieces defended.
- Source: Synthetic proposal. Category: Global board-state objective.
- Grammar: `CHALLENGE(AT_END(AND(GT(COUNT_MANS(SELF,MINOR),0),FORALL(p,MANS(SELF,MINOR),DEFENDED(p)))))`
- Constructs: AND, AT_END, COUNT_MANS, DEFENDED, FORALL, GT, MANS, MINOR, SELF, p.
- Review: Keep survivors mutually supported or supported by other pieces. The nonempty guard makes loss of all minor pieces fail.

### Validation (10)

**CH000186/AN000592 · Retained** — Every move you make must share a letter, or number, with the previous move.
- Source: approved registry; root `CH000186`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),DEFINED(PREVIOUS_TURN(T,OPP)),AND(NEQ(FILE(TO(T)),FILE(TO(PREVIOUS_TURN(T,OPP)))),NEQ(RANK(TO(T)),RANK(TO(PREVIOUS_TURN(T,OPP))))))))`
- Constructs: ACTOR, AND, DEFINED, EQ, FILE, FORBID, NEQ, OPP, PREVIOUS_TURN, RANK, SELF, T, TO.
- Review: Prior opponent destination comparison; first move exempt.

**CH000189/AN000595 · Retained** — Chess, but you have tunnel vision. You may only move the pieces, or pawns, that are currently within a 3 tile range from what your opponent just moved.
- Source: approved registry; root `CH000189`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),DEFINED(PREVIOUS_TURN(T,OPP)),GT(DISTANCE(FROM(T),TO(PREVIOUS_TURN(T,OPP))),3))))`
- Constructs: ACTOR, AND, DEFINED, DISTANCE, EQ, FORBID, FROM, GT, OPP, PREVIOUS_TURN, SELF, T, TO.
- Review: Prior opponent move limits own origin; may yield no legal move.

**V01 · Retained** — When you win, at least one of your pawns is on e4.
- Source: synthetic proposal; root `V01`. Category: Global board-state objective.
- Grammar: `CHALLENGE(AT_END(EXISTS(p,MANS(SELF,PAWN),EQ(SQUARE(p),e4))))`
- Constructs: AT_END, EQ, EXISTS, MANS, PAWN, SELF, SQUARE, e4, p.
- Review: Absolute square; harder for BLACK, review color balance.

**V02 · Retained** — Make at least one capture with a knight.
- Source: synthetic proposal; root `V02`. Category: Action objective or obligation.
- Grammar: `CHALLENGE(ACHIEVE(AND(EQ(ACTOR(T),SELF),CAPTURE(T),EQ(TYPE(MAN(T)),KNIGHT))))`
- Constructs: ACHIEVE, ACTOR, AND, CAPTURE, EQ, KNIGHT, MAN, SELF, T, TYPE.
- Review: Depends on opponent offering an opportunity.

**V03 · Retained** — Do not castle until after you have captured on an earlier turn; castling is optional.
- Source: synthetic proposal; root `V03`. Category: Action restriction.
- Grammar: `CHALLENGE(BEFORE(AND(EQ(ACTOR(T),SELF),CAPTURE(T)),AND(EQ(ACTOR(T),SELF),CASTLE(T))))`
- Constructs: ACTOR, AND, BEFORE, CAPTURE, CASTLE, EQ, SELF, T.
- Review: Only order guarded; no castle required.

**V05 · Revised** — Castle by your sixth move.
- Source: synthetic proposal; root `V05`. Category: Action objective or obligation.
- Grammar: `CHALLENGE(WITHIN(12,AND(EQ(ACTOR(T),SELF),CASTLE(T))))`
- Constructs: ACTOR, AND, CASTLE, EQ, SELF, T, WITHIN.
- Review: Both colors get six opportunities from the standard start. Opponent pressure can prevent castling.

**V06 · Revised** — After each queen move, move a knight on one of your next three moves.
- Source: synthetic proposal; root `V06`. Category: Action objective or obligation.
- Grammar: `CHALLENGE(WITHIN_AFTER(6,AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),QUEEN)),AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KNIGHT))))`
- Constructs: ACTOR, AND, EQ, KNIGHT, MAN, QUEEN, SELF, T, TYPE, WITHIN_AFTER.
- Review: A winning queen move creates a pending obligation. Win using another piece.

**V07 · Revised** — Move your king at least once in each complete twelve-move block (moves 1–12, 13–24, and so on).
- Source: synthetic proposal; root `V07`. Category: Action objective or obligation.
- Grammar: `CHALLENGE(EACH_BLOCK(24,ACHIEVE(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KING)))))`
- Constructs: ACTOR, AND, EACH_BLOCK, EQ, KING, MAN, SELF, T, TYPE, nested ACHIEVE.
- Review: A numbered move includes both sides. The incomplete final block is exempt. Castling counts.

**V08 · Retained** — Never capture with your king.
- Source: synthetic proposal; root `V08`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T),EQ(TYPE(MAN(T)),KING))))`
- Constructs: ACTOR, AND, CAPTURE, EQ, FORBID, KING, MAN, SELF, T, TYPE.
- Review: Simple voluntary restriction.

**CH000156/AN000551 · New** — Chess, but centralized pieces or pawns must not get out (16 squares).
- Source: Approved registry, root `CH000156`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(AND(OR(EQ(FILE(FROM(T)),C),EQ(FILE(FROM(T)),D),EQ(FILE(FROM(T)),E),EQ(FILE(FROM(T)),F)),GTE(RANK(FROM(T)),3),LTE(RANK(FROM(T)),6)),NOT(AND(OR(EQ(FILE(TO(T)),C),EQ(FILE(TO(T)),D),EQ(FILE(TO(T)),E),EQ(FILE(TO(T)),F)),GTE(RANK(TO(T)),3),LTE(RANK(TO(T)),6))))))`
- Constructs: AND, C, D, E, EQ, F, FILE, FORBID, FROM, GTE, LTE, NOT, OR, RANK, T, TO.
- Review: Applies to both players. A capture can remove a centralized piece because the predicate checks the moving piece’s origin and destination.

### Test (10)

**CH000192/AN000598 · Retained** — Chess, but you move to dark squares on odd moves, or move to light squares on even moves.
- Source: approved registry; root `CH000192`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),OR(AND(EQ(MOD(PLAYER_TURN_NUMBER(T),2),1),NEQ(COLOR(TO(T)),DARK)),AND(EQ(MOD(PLAYER_TURN_NUMBER(T),2),0),NEQ(COLOR(TO(T)),LIGHT))))))`
- Constructs: ACTOR, AND, COLOR, DARK, EQ, FORBID, LIGHT, MOD, NEQ, OR, PLAYER_TURN_NUMBER, SELF, T, TO.
- Review: Move color alternation is strict; potential loss of mobility.

**CH000209/AN000615 · Retained** — Chess, but the only piece, or pawn, you can take is the piece, or pawn, your opponent just moved.
- Source: approved registry; root `CH000209`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T),NOT(AND(DEFINED(PREVIOUS_TURN(T,OPP)),OR(EQ(TO(T),TO(PREVIOUS_TURN(T,OPP))),EN_PASSANT(T)))))))`
- Constructs: ACTOR, AND, CAPTURE, DEFINED, EN_PASSANT, EQ, FORBID, NOT, OPP, OR, PREVIOUS_TURN, SELF, T, TO.
- Review: Special en-passant exception; verify intended target semantics.

**E03 · Retained** — Move a piece or pawn to b5 at least once.
- Source: synthetic proposal; root `E03`. Category: Action objective or obligation.
- Grammar: `CHALLENGE(ACHIEVE(AND(EQ(ACTOR(T),SELF),EQ(TO(T),b5))))`
- Constructs: ACHIEVE, ACTOR, AND, EQ, SELF, T, TO, b5.
- Review: Absolute square; availability differs by side.

**E05 · Retained** — Move a queen, then capture on a later turn; no earlier capture is allowed.
- Source: synthetic proposal; root `E05`. Category: Action objective or obligation.
- Grammar: `CHALLENGE(SEQUENCE(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),QUEEN)),AND(EQ(ACTOR(T),SELF),CAPTURE(T))))`
- Constructs: ACTOR, AND, CAPTURE, EQ, MAN, QUEEN, SELF, SEQUENCE, T, TYPE.
- Review: Early captures fail; both events required.

**E06 · Retained** — When you win, the opponent has at most one rook remaining.
- Source: synthetic proposal; root `E06`. Category: Global board-state objective.
- Grammar: `CHALLENGE(AT_END(LTE(COUNT_MANS(OPP,ROOK),1)))`
- Constructs: AT_END, COUNT_MANS, LTE, OPP, ROOK.
- Review: Requires winning with opponent material reduced; opponent play matters.

**E08 · Retained** — Never capture on a light square.
- Source: synthetic proposal; root `E08`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T),EQ(COLOR(TO(T)),LIGHT))))`
- Constructs: ACTOR, AND, CAPTURE, COLOR, EQ, FORBID, LIGHT, SELF, T, TO.
- Review: Destination color; en passant destination is used.

**N21 · New** — Win with an enemy rook under attack by one of your pieces or pawns.
- Source: Synthetic proposal. Category: Global board-state objective.
- Grammar: `CHALLENGE(AT_END(EXISTS(r,MANS(OPP,ROOK),ATTACKED(r))))`
- Constructs: ATTACKED, AT_END, EXISTS, MANS, OPP, ROOK, r.
- Review: Requires an enemy rook to survive. The rook can be attacked by a pinned piece.

**N20 · New** — Win having given check both on a capture and on a non-capture.
- Source: Synthetic proposal. Category: Action objective or obligation.
- Grammar: `CHALLENGE(AT_END(AND(EVER_OCCURRED(AND(EQ(ACTOR(T),SELF),CAPTURE(T),CHECK(T))),EVER_OCCURRED(AND(EQ(ACTOR(T),SELF),NOT(CAPTURE(T)),CHECK(T))))))`
- Constructs: ACTOR, AND, AT_END, CAPTURE, CHECK, EQ, EVER_OCCURRED, NOT, SELF, T.
- Review: Both checks can occur at any point, including the mating move.

**CH000072/AN000544 · New** — If a piece, not a pawn, moves from the king's side to the queen's side, you lose.
- Source: Approved registry, root `CH000072`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(IN(TYPE(MAN(T)),PIECE),OR(EQ(FILE(FROM(T)),E),EQ(FILE(FROM(T)),F),EQ(FILE(FROM(T)),G),EQ(FILE(FROM(T)),H)),OR(EQ(FILE(TO(T)),A),EQ(FILE(TO(T)),B),EQ(FILE(TO(T)),C),EQ(FILE(TO(T)),D)))))`
- Constructs: A, AND, B, C, D, E, EQ, F, FILE, FORBID, FROM, G, H, IN, MAN, OR, PIECE, T, TO, TYPE.
- Review: Review absolute king-side and queen-side files for both colors.

**N22 · New** — At some point, have a pawn on the h-file while your opponent has no pawn on that file.
- Source: Synthetic proposal. Category: Global board-state objective.
- Grammar: `CHALLENGE(ACHIEVE(AND(EXISTS(p,MANS(SELF,PAWN),EQ(FILE(SQUARE(p)),H)),FORALL(o,MANS(OPP,PAWN),NEQ(FILE(SQUARE(o)),H)))))`
- Constructs: ACHIEVE, AND, EQ, EXISTS, FILE, FORALL, H, MANS, NEQ, OPP, PAWN, SELF, SQUARE, o, p.
- Review: The grammar requires the opposing h-file to be empty of enemy pawns.

## Grammar coverage matrix

Each count is the number of distinct challenges containing the construct. Nested ACHIEVE in EACH_BLOCK is excluded from top-level ACHIEVE. The ordinary-chess baseline is outside the matrix.

| Construct | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| FORBID (top-level) | 25 | 4 | 4 | 33 |
| ACHIEVE (top-level) | 8 | 1 | 2 | 11 |
| AT_END (top-level) | 10 | 1 | 3 | 14 |
| BEFORE (top-level) | 2 | 1 | 0 | 3 |
| SEQUENCE (top-level) | 2 | 0 | 1 | 3 |
| WHEN (top-level) | 2 | 0 | 0 | 2 |
| WITHIN (top-level) | 2 | 1 | 0 | 3 |
| WITHIN_AFTER (top-level) | 2 | 1 | 0 | 3 |
| EACH_BLOCK (top-level) | 2 | 1 | 0 | 3 |
| ACTOR | 32 | 8 | 6 | 46 |
| MAN | 18 | 4 | 2 | 24 |
| FROM | 4 | 2 | 1 | 7 |
| TO | 6 | 3 | 5 | 14 |
| CAPTURE | 11 | 3 | 4 | 18 |
| CHECK | 7 | 0 | 1 | 8 |
| CASTLE | 3 | 2 | 0 | 5 |
| CHECKMATE | 1 | 0 | 0 | 1 |
| EN_PASSANT | 1 | 0 | 1 | 2 |
| CAPTURED_TYPE | 4 | 0 | 0 | 4 |
| TURN_NUMBER | 1 | 0 | 0 | 1 |
| PLAYER_TURN_NUMBER | 3 | 0 | 1 | 4 |
| PREVIOUS_TURN | 4 | 2 | 1 | 7 |
| TYPE | 18 | 4 | 2 | 24 |
| FILE | 6 | 2 | 2 | 10 |
| RANK | 2 | 2 | 0 | 4 |
| COLOR | 2 | 0 | 2 | 4 |
| DISTANCE | 5 | 1 | 0 | 6 |
| DELTA_FILE | 2 | 0 | 0 | 2 |
| DELTA_RANK | 2 | 0 | 0 | 2 |
| AND | 39 | 9 | 8 | 56 |
| OR | 3 | 1 | 3 | 7 |
| NOT | 4 | 1 | 2 | 7 |
| EQ | 41 | 10 | 8 | 59 |
| NEQ | 4 | 1 | 2 | 7 |
| GT | 5 | 1 | 0 | 6 |
| LT | 3 | 0 | 0 | 3 |
| GTE | 7 | 1 | 0 | 8 |
| LTE | 3 | 1 | 1 | 5 |
| IN | 2 | 0 | 1 | 3 |
| ABS | 1 | 0 | 0 | 1 |
| ADD | 2 | 0 | 0 | 2 |
| SUB | 3 | 0 | 0 | 3 |
| MOD | 2 | 0 | 1 | 3 |
| DEFINED | 4 | 2 | 1 | 7 |
| MANS | 13 | 1 | 2 | 16 |
| COUNT_MANS | 9 | 0 | 1 | 10 |
| SQUARE | 9 | 1 | 1 | 11 |
| ATTACKED | 4 | 0 | 1 | 5 |
| DEFENDED | 5 | 0 | 0 | 5 |
| EVER_OCCURRED | 1 | 0 | 1 | 2 |
| COUNT_EVENTS | 1 | 0 | 0 | 1 |
| EXISTS | 12 | 1 | 2 | 15 |
| FORALL | 1 | 0 | 1 | 2 |
| T (symbol) | 32 | 9 | 7 | 48 |
| SELF (symbol) | 50 | 9 | 7 | 66 |
| OPP (symbol) | 9 | 2 | 4 | 15 |
| PAWN (symbol) | 11 | 1 | 1 | 13 |
| KNIGHT (symbol) | 9 | 2 | 0 | 11 |
| BISHOP (symbol) | 4 | 0 | 0 | 4 |
| ROOK (symbol) | 9 | 0 | 2 | 11 |
| QUEEN (symbol) | 6 | 1 | 1 | 8 |
| KING (symbol) | 3 | 2 | 0 | 5 |
| MINOR (symbol) | 3 | 0 | 0 | 3 |
| MAJOR (symbol) | 1 | 0 | 0 | 1 |
| PIECE (symbol) | 3 | 0 | 1 | 4 |
| ALL (symbol) | 1 | 0 | 0 | 1 |
| LIGHT (symbol) | 1 | 0 | 2 | 3 |
| DARK (symbol) | 1 | 0 | 1 | 2 |
| A (symbol) | 2 | 0 | 1 | 3 |
| B (symbol) | 1 | 0 | 1 | 2 |
| C (symbol) | 0 | 1 | 1 | 2 |
| D (symbol) | 1 | 1 | 1 | 3 |
| E (symbol) | 1 | 1 | 1 | 3 |
| F (symbol) | 0 | 1 | 1 | 2 |
| G (symbol) | 1 | 0 | 1 | 2 |
| H (symbol) | 0 | 0 | 2 | 2 |
| e4 (square) | 0 | 1 | 0 | 1 |
| b5 (square) | 0 | 0 | 1 | 1 |

Training covers all 44 registered functions and every top-level rule appears in at least two challenges. Both square colors, all four piece groups and several distinct files appear in training. Constructs with zero counts in individual splits do not imply a training gap.

## Verification and remaining review

- All 70 grammars plus the ordinary baseline passed the main-branch parser, static validator, canonical serialization round-trip, 512-byte ASCII check and eight-top-level-rule cap. The proposed collection has 70 distinct roots and 70 distinct canonical grammars. No held-out top-level rule exactly matches an individual component of a training compound.
- P21 uses the post-move board after either side acts. In runtime probes for both SELF colors, an opponent rook entering the a-file caused immediate failure and a control move leaving the rook unattacked passed. The monitor starts without sampling the initial position. Standard chess starts with neither a-file rook attacked, but an already attacked rook in a custom starting position can escape on the first move without failure. Removing the rook from the a-file also satisfies the rule, and the attack map includes pinned attackers.
- Both sides get the same number of eligible SELF moves in even-length opening windows from the standard position. The engine still counts individual half-moves and can close a window or block on an opponent move. WITHIN_AFTER excludes the trigger, and unresolved obligations fail on termination. CH000045, CH001036 and P07 can demand a legal response that does not exist. Review whether practical anticipation is sufficient.
- P03 and P04 are provisional and may often pass naturally. P06 may resolve through ordinary development. CH000194 and CH000200 can constrain openings sharply, and N12 requires a specific mating move. Review these in representative full games for both colors. No full-game feasibility trials were performed.
- V05 and N01 both reward castling, but N01 adds a required later rook check. V02 and N02 both involve knight captures, but N02 imposes a response only if triggered. E06 and N21 concern enemy rook material or survival within test. CH000186 and CH000189 both reference the last opponent move within validation. These are review targets for semantic overlap. Exact checks do not establish leakage-free splits or independence from older NLP corpora.
- Agent branch compatibility: the local `origin/mcts-remote-training` reward machine starts SEQUENCE satisfied and allows an incomplete sequence at terminal finalization. Main requires completion. P06, N01 and E05 therefore need the main semantics for their stated obligations. This comparison uses the locally recorded branch ref. The observation cap checks do not establish that every history predicate is inferable from the agent observation.
