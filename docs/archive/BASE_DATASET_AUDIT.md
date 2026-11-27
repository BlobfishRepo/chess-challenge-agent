# Base challenge dataset: preliminary collection and grammar coverage audit

Historical draft. See the [registered Core audit](../CORE_DATASET_FINAL_CANDIDATE_SELECTION.md) for the published collection.

Proposals for manual review, not an approved dataset or registered release. Registry snapshot: checked-out main; MCTS reference: locally recorded `origin/mcts-remote-training` full-game value manifest. No fetch, training or registry write performed. Counts below refer to unique challenge records containing a construct, not token occurrences.

## Selection and feasibility caveats

- 50 training, 10 validation, 10 test, plus ordinary chess separately. Training has exactly five multi-top-level challenges. The five full-game value-training annotations are retained in training.
- All registry selections have an active, parseable, human-approved annotation; exact source text is retained even where it needs clarification. Synthetic rows are unapproved proposals. Every proposed grammar was parsed, type-checked, canonicalized, and checked against 512 bytes and eight top-level rules. This is not a proof of achievable play.
- Strict player-control conflict: `WITHIN`, `WITHIN_AFTER`, and `EACH_BLOCK` use global-ply clocks, so a deadline or block can expire on an opponent move. Opponent-triggered `WHEN` can demand an unavailable SELF move. Candidates with these limitations are explicitly flagged for review, not claimed to satisfy strict controllability. Opponent-unaware play does not guarantee an opportunity to capture or castle.
- **Branch incompatibility:** finalized `main` treats `SEQUENCE` as an objective that must finish before game end. The locally recorded MCTS branch treats it as a safety rule and does not fail an incomplete sequence at finalization. Consequently AN000506, P06 and E05 do not have the stated required-completion semantics on that MCTS branch. They are coverage proposals requiring a future branch-alignment decision, not ready-to-train agent examples.
- Splits have no shared root IDs or exact canonical grammars. This is not a proof of semantic non-equivalence or absence of near variants; validation and test include similar motifs with different predicates or constraints and need independent manual leakage review. Do not treat them as finalized holdouts.
- Existing challenge text may describe non-chess actions or use ambiguous "turns"; the formal interpretation is what is being proposed. No ambiguity alone is an automatic rejection.

## Grammar inventory

Top-level: FORBID, ACHIEVE, AT_END, BEFORE, SEQUENCE, WHEN, WITHIN, WITHIN_AFTER, EACH_BLOCK (only nested ACHIEVE allowed in EACH_BLOCK). `CHALLENGE()` is the empty ordinary-chess baseline.

- Event/player: ACTOR, MAN, CAPTURE, CHECK, CASTLE, CHECKMATE, EN_PASSANT, CAPTURED_TYPE, TYPE.
- Square/geometry: FROM, TO, FILE, RANK, COLOR, DISTANCE, DELTA_FILE, DELTA_RANK, SQUARE.
- Board/collections: MANS, COUNT_MANS, ATTACKED, DEFENDED.
- Time/history/partial values: TURN_NUMBER, PLAYER_TURN_NUMBER, PREVIOUS_TURN, EVER_OCCURRED, COUNT_EVENTS, DEFINED.
- Logic/comparison/arithmetic: AND, OR, NOT, EQ, NEQ, GT, LT, GTE, LTE, IN, ABS, ADD, SUB, MOD. Quantifiers: EXISTS, FORALL.
- Constants and values: SELF, OPP, T; PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING; MINOR, MAJOR, PIECE (non-pawn pieces), ALL; LIGHT, DARK; A-H files, a1-h8 squares, numeric literals and bound variables.
- Types: Turn, Player, Man, ManType, ManTypeGroup, Square, File, Number, Boolean, SquareColor, ManCollection, OptionalTurn, OptionalManType and Partial. `DEFINED` guards partial values; AND/OR short-circuit. FORALL over an empty collection is true.
- `FORBID` rejects matching events; `ACHIEVE` requires an event before termination; `AT_END` checks the final SELF-win position. `BEFORE` makes its second event optional but requires an earlier first event if it occurs. `SEQUENCE` requires all stages under finalized main semantics. `WHEN` creates a next-SELF-turn obligation; `WITHIN` uses an inclusive global-ply deadline; `WITHIN_AFTER` starts after its trigger with an inclusive deadline; `EACH_BLOCK` checks fixed complete global-ply blocks and exempts the final incomplete block.
- `EVER_OCCURRED` and `COUNT_EVENTS` include the current event. `PREVIOUS_TURN` excludes it. `CAPTURED_TYPE` and `PREVIOUS_TURN` may be undefined; unsafe operations require guards. `DISTANCE` is the maximum absolute file/rank difference; deltas are actor-relative. `MANS` and `COUNT_MANS` accept a piece type or piece group. The parser accepts signed integer/decimal and board-square literals; Boolean results arise from predicates rather than a listed Boolean constant.

## Existing full-game value-training baseline

CH000050/AN000503, CH000003-0001/AN000553, CH000064/AN000515, CH000199/AN000605, CH001025/AN000358, plus CHALLENGE(). These use only top-level FORBID; constructs present: A, ACTOR, AND, CASTLE, DEFINED, DELTA_FILE, EQ, FILE, FORBID, FROM, IN, KING, LT, MAN, MOD, NEQ, NOT, PIECE, PLAYER_TURN_NUMBER, PREVIOUS_TURN, QUEEN, SELF, T, TO, TYPE. All other rule families and inventory functions not in that set are baseline gaps.

## Proposed candidates

IDs beginning P/V/E are audit-local synthetic proposals, not registry identities. The grammar shown is exact canonical output. `BEFORE` does not require its second event; `WHEN` resolves on the next SELF turn; `WITHIN_AFTER` excludes the trigger and includes the deadline. `AT_END` checks the winning SELF event.

### Train (50)

**CH000050/AN000503** - If a king moves, you lose. Castling doesn't count.
- Source: approved registry; root `CH000050`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KING),NOT(CASTLE(T)))))`
- Constructs: ACTOR, AND, CASTLE, EQ, FORBID, KING, MAN, NOT, SELF, T, TYPE.
- Concern: Single rule; assess ordinary-game feasibility and wording during review.

**CH000003-0001/AN000553** - Your pieces cannot land on the a-file.
- Source: approved registry; root `CH000003`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),IN(TYPE(MAN(T)),PIECE),EQ(FILE(TO(T)),A))))`
- Constructs: A, ACTOR, AND, EQ, FILE, FORBID, IN, MAN, PIECE, SELF, T, TO, TYPE.
- Concern: Single rule; assess ordinary-game feasibility and wording during review.

**CH000064/AN000515** - On every second move, you must move the same piece, or pawn, you moved on the previous move.
- Source: approved registry; root `CH000064`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),EQ(MOD(PLAYER_TURN_NUMBER(T),2),0),DEFINED(PREVIOUS_TURN(T,SELF)),NEQ(FROM(T),TO(PREVIOUS_TURN(T,SELF))))))`
- Constructs: ACTOR, AND, DEFINED, EQ, FORBID, FROM, MOD, NEQ, PLAYER_TURN_NUMBER, PREVIOUS_TURN, SELF, T, TO.
- Concern: History-dependent; previous SELF origin/destination proxy; can become restrictive.

**CH000199/AN000605** - Chess, but your pieces, and pawns, are always right. You cannot move them leftward.
- Source: approved registry; root `CH000199`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),LT(DELTA_FILE(T),0))))`
- Constructs: ACTOR, AND, DELTA_FILE, EQ, FORBID, LT, SELF, T.
- Concern: Single rule; assess ordinary-game feasibility and wording during review.

**CH001025/AN000358** - Your queen is forbidden from making any move.
- Source: approved registry; root `CH001025`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),QUEEN))))`
- Constructs: ACTOR, AND, EQ, FORBID, MAN, QUEEN, SELF, T, TYPE.
- Concern: Single rule; assess ordinary-game feasibility and wording during review.

**CH001024/AN000349** - Every turn of yours must be a non-capturing move.
- Source: approved registry; root `CH001024`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T))))`
- Constructs: ACTOR, AND, CAPTURE, EQ, FORBID, SELF, T.
- Concern: Single rule; assess ordinary-game feasibility and wording during review.

**CH000099/AN000502** - If a queen moves further than 1 square, you lose.
- Source: approved registry; root `CH000099`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),QUEEN),GT(DISTANCE(FROM(T),TO(T)),1))))`
- Constructs: ACTOR, AND, DISTANCE, EQ, FORBID, FROM, GT, MAN, QUEEN, SELF, T, TO, TYPE.
- Concern: Single rule; assess ordinary-game feasibility and wording during review.

**CH001032/AN000504** - Capture a piece within the first 10 turns.
- Source: approved registry; root `CH001032`; class: objective/obligation.
- Grammar: `CHALLENGE(WITHIN(10,AND(EQ(ACTOR(T),SELF),CAPTURE(T))))`
- Constructs: ACTOR, AND, CAPTURE, EQ, SELF, T, WITHIN.
- Concern: Formal deadline is 10 individual plies; original "turns" is ambiguous.

**CH001033/AN000505** - Capture a rook before capturing a queen.
- Source: approved registry; root `CH001033`; class: restriction.
- Grammar: `CHALLENGE(BEFORE(AND(EQ(ACTOR(T),SELF),CAPTURE(T),EQ(CAPTURED_TYPE(T),ROOK)),AND(EQ(ACTOR(T),SELF),CAPTURE(T),EQ(CAPTURED_TYPE(T),QUEEN))))`
- Constructs: ACTOR, AND, BEFORE, CAPTURE, CAPTURED_TYPE, EQ, QUEEN, ROOK, SELF, T.
- Concern: Capture of queen is optional; rook must be captured earlier if queen captured.

**CH001034/AN000506** - Capture a pawn, then a knight, then a bishop, in that order.
- Source: approved registry; root `CH001034`; class: objective/obligation.
- Grammar: `CHALLENGE(SEQUENCE(AND(EQ(ACTOR(T),SELF),CAPTURE(T),EQ(CAPTURED_TYPE(T),PAWN)),AND(EQ(ACTOR(T),SELF),CAPTURE(T),EQ(CAPTURED_TYPE(T),KNIGHT)),AND(EQ(ACTOR(T),SELF),CAPTURE(T),EQ(CAPTURED_TYPE(T),BISHOP))))`
- Constructs: ACTOR, AND, BISHOP, CAPTURE, CAPTURED_TYPE, EQ, KNIGHT, PAWN, SELF, SEQUENCE, T.
- Concern: Three ordered captures are demanding; no later target may occur early.

**CH001035/AN000507** - Whenever your opponent captures a piece, you must capture a piece on your next turn.
- Source: approved registry; root `CH001035`; class: objective/obligation.
- Grammar: `CHALLENGE(WHEN(AND(EQ(ACTOR(T),OPP),CAPTURE(T)),AND(EQ(ACTOR(T),SELF),CAPTURE(T))))`
- Constructs: ACTOR, AND, CAPTURE, EQ, OPP, SELF, T, WHEN.
- Concern: Opponent trigger can create an unavailable next-turn capture obligation.

**CH001036/AN000508** - Whenever your opponent gives check, you must capture a piece within the following 4 turns.
- Source: approved registry; root `CH001036`; class: objective/obligation.
- Grammar: `CHALLENGE(WITHIN_AFTER(4,AND(EQ(ACTOR(T),OPP),CHECK(T)),AND(EQ(ACTOR(T),SELF),CAPTURE(T))))`
- Constructs: ACTOR, AND, CAPTURE, CHECK, EQ, OPP, SELF, T, WITHIN_AFTER.
- Concern: Opponent check may make the response unavailable; global four-ply deadline.

**CH001037/AN000509** - Never capture with a queen, and capture at least one pawn before winning.
- Source: approved registry; root `CH001037`; class: mixed.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),QUEEN),CAPTURE(T))),ACHIEVE(AND(EQ(ACTOR(T),SELF),CAPTURE(T),EQ(CAPTURED_TYPE(T),PAWN))))`
- Constructs: ACHIEVE, ACTOR, AND, CAPTURE, CAPTURED_TYPE, EQ, FORBID, MAN, PAWN, QUEEN, SELF, T, TYPE.
- Concern: Single rule; assess ordinary-game feasibility and wording during review.

**CH000079/AN000516** - You can only land your pieces, and pawns, on a different color square from where your opponent landed theirs.
- Source: approved registry; root `CH000079`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),DEFINED(PREVIOUS_TURN(T,OPP)),EQ(COLOR(TO(T)),COLOR(TO(PREVIOUS_TURN(T,OPP)))))))`
- Constructs: ACTOR, AND, COLOR, DEFINED, EQ, FORBID, OPP, PREVIOUS_TURN, SELF, T, TO.
- Concern: Opponent sets the reference square color; own move restrictions may be severe.

**CH000140/AN000524** - You can't capture a piece (not pawn) the turn after it moves.
- Source: approved registry; root `CH000140`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T),IN(CAPTURED_TYPE(T),PIECE),DEFINED(PREVIOUS_TURN(T,OPP)),EQ(TO(PREVIOUS_TURN(T,OPP)),TO(T)))))`
- Constructs: ACTOR, AND, CAPTURE, CAPTURED_TYPE, DEFINED, EQ, FORBID, IN, OPP, PIECE, PREVIOUS_TURN, SELF, T, TO.
- Concern: En passant is treated by destination square; formal meaning should be reviewed.

**CH000057-0001/AN000526** - Your pieces can only move diagonally.
- Source: approved registry; root `CH000057`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),IN(TYPE(MAN(T)),PIECE),NEQ(ABS(DELTA_FILE(T)),ABS(DELTA_RANK(T))))))`
- Constructs: ABS, ACTOR, AND, DELTA_FILE, DELTA_RANK, EQ, FORBID, IN, MAN, NEQ, PIECE, SELF, T, TYPE.
- Concern: Single rule; assess ordinary-game feasibility and wording during review.

**CH000012/AN000529** - Chess, but you can only capture with pawns.
- Source: approved registry; root `CH000012`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),IN(TYPE(MAN(T)),PIECE),CAPTURE(T))))`
- Constructs: ACTOR, AND, CAPTURE, EQ, FORBID, IN, MAN, PIECE, SELF, T, TYPE.
- Concern: Single rule; assess ordinary-game feasibility and wording during review.

**CH000016/AN000531** - Chess, but you have to alternate between moving a pawn and a piece.
- Source: approved registry; root `CH000016`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),DEFINED(PREVIOUS_TURN(T,SELF)),EQ(IN(TYPE(MAN(T)),PIECE),IN(TYPE(MAN(PREVIOUS_TURN(T,SELF))),PIECE)))))`
- Constructs: ACTOR, AND, DEFINED, EQ, FORBID, IN, MAN, PIECE, PREVIOUS_TURN, SELF, T, TYPE.
- Concern: Single rule; assess ordinary-game feasibility and wording during review.

**CH000039/AN000533** - If you move your pawn or rook, you lose.
- Source: approved registry; root `CH000039`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),OR(EQ(TYPE(MAN(T)),PAWN),EQ(TYPE(MAN(T)),ROOK)))))`
- Constructs: ACTOR, AND, EQ, FORBID, MAN, OR, PAWN, ROOK, SELF, T, TYPE.
- Concern: Single rule; assess ordinary-game feasibility and wording during review.

**CH000045/AN000534** - You have to move your king every time your opponent moves their queen. Also you cannot take their queen.
- Source: approved registry; root `CH000045`; class: mixed.
- Grammar: `CHALLENGE(WHEN(AND(EQ(ACTOR(T),OPP),EQ(TYPE(MAN(T)),QUEEN)),AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KING))),FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T),EQ(CAPTURED_TYPE(T),QUEEN))))`
- Constructs: ACTOR, AND, CAPTURE, CAPTURED_TYPE, EQ, FORBID, KING, MAN, OPP, QUEEN, SELF, T, TYPE, WHEN.
- Concern: Opponent trigger may require an unavailable king move; plus queen-capture restriction.

**CH000139/AN000550** - If your opponent moves a piece, you move a pawn, and vice versa.
- Source: approved registry; root `CH000139`; class: compound obligation.
- Grammar: `CHALLENGE(WHEN(AND(EQ(ACTOR(T),OPP),IN(TYPE(MAN(T)),PIECE)),AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),PAWN))),WHEN(AND(EQ(ACTOR(T),OPP),EQ(TYPE(MAN(T)),PAWN)),AND(EQ(ACTOR(T),SELF),IN(TYPE(MAN(T)),PIECE))))`
- Constructs: ACTOR, AND, EQ, IN, MAN, OPP, PAWN, PIECE, SELF, T, TYPE, WHEN.
- Concern: Two frequent opponent-triggered obligations may be infeasible; review difficulty.

**CH000013-0001/AN000554** - You cannot capture on odd-numbered ranks.
- Source: approved registry; root `CH000013`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T),OR(EQ(RANK(TO(T)),1),EQ(RANK(TO(T)),3),EQ(RANK(TO(T)),5),EQ(RANK(TO(T)),7)))))`
- Constructs: ACTOR, AND, CAPTURE, EQ, FORBID, OR, RANK, SELF, T, TO.
- Concern: Single rule; assess ordinary-game feasibility and wording during review.

**CH000020/AN000560** - You have to move the same piece or pawn as your opponent did last move.
- Source: approved registry; root `CH000020`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),DEFINED(PREVIOUS_TURN(T,OPP)),NEQ(TYPE(MAN(T)),TYPE(MAN(PREVIOUS_TURN(T,OPP)))))))`
- Constructs: ACTOR, AND, DEFINED, EQ, FORBID, MAN, NEQ, OPP, PREVIOUS_TURN, SELF, T, TYPE.
- Concern: Opponent selects required piece type; legal reply may be unavailable.

**CH000195/AN000601** - Chess, but you can only move pieces, and pawns, one square at a time.
- Source: approved registry; root `CH000195`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),GT(DISTANCE(FROM(T),TO(T)),1))))`
- Constructs: ACTOR, AND, DISTANCE, EQ, FORBID, FROM, GT, SELF, T, TO.
- Concern: Very restrictive one-square distance, including knight moves; assess achievable play.

**CH000207/AN000613** - Chess, but your pieces need glasses. They can only capture if the target is right next to them.
- Source: approved registry; root `CH000207`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T),GT(DISTANCE(FROM(T),TO(T)),1))))`
- Constructs: ACTOR, AND, CAPTURE, DISTANCE, EQ, FORBID, FROM, GT, SELF, T, TO.
- Concern: Single rule; assess ordinary-game feasibility and wording during review.

**P01** - Make at least one capture before the game ends.
- Source: synthetic proposal; root `P01`; class: objective/obligation.
- Grammar: `CHALLENGE(ACHIEVE(AND(EQ(ACTOR(T),SELF),CAPTURE(T))))`
- Constructs: ACHIEVE, ACTOR, AND, CAPTURE, EQ, SELF, T.
- Concern: Objective; opponent availability affects opportunity.

**P02** - Move a knight at least once before the game ends.
- Source: synthetic proposal; root `P02`; class: objective/obligation.
- Grammar: `CHALLENGE(ACHIEVE(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KNIGHT))))`
- Constructs: ACHIEVE, ACTOR, AND, EQ, KNIGHT, MAN, SELF, T, TYPE.
- Concern: Objective; can usually be completed early.

**P03** - When you win, have at least one pawn remaining.
- Source: synthetic proposal; root `P03`; class: objective/obligation.
- Grammar: `CHALLENGE(AT_END(GTE(COUNT_MANS(SELF,PAWN),1)))`
- Constructs: AT_END, COUNT_MANS, GTE, PAWN, SELF.
- Concern: End objective; safeguard at least one pawn.

**P04** - When you win, have at least one rook or queen remaining.
- Source: synthetic proposal; root `P04`; class: objective/obligation.
- Grammar: `CHALLENGE(AT_END(GTE(ADD(COUNT_MANS(SELF,ROOK),COUNT_MANS(SELF,QUEEN)),1)))`
- Constructs: ADD, AT_END, COUNT_MANS, GTE, QUEEN, ROOK, SELF.
- Concern: End objective; ADD exercises material sum.

**P05** - Do not give check until you have castled on an earlier move; castling is not otherwise required.
- Source: synthetic proposal; root `P05`; class: restriction.
- Grammar: `CHALLENGE(BEFORE(AND(EQ(ACTOR(T),SELF),CASTLE(T)),AND(EQ(ACTOR(T),SELF),CHECK(T))))`
- Constructs: ACTOR, AND, BEFORE, CASTLE, CHECK, EQ, SELF, T.
- Concern: Checkmate is check, so castling is required to win by checkmate.

**P06** - Move a knight, then move a rook on a later turn; do not move a rook before the knight.
- Source: synthetic proposal; root `P06`; class: objective/obligation.
- Grammar: `CHALLENGE(SEQUENCE(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KNIGHT)),AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),ROOK))))`
- Constructs: ACTOR, AND, EQ, KNIGHT, MAN, ROOK, SELF, SEQUENCE, T, TYPE.
- Concern: Both stages required; earlier rook moves fail.

**P07** - Whenever the opponent moves a knight, move a pawn on your next turn.
- Source: synthetic proposal; root `P07`; class: objective/obligation.
- Grammar: `CHALLENGE(WHEN(AND(EQ(ACTOR(T),OPP),EQ(TYPE(MAN(T)),KNIGHT)),AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),PAWN))))`
- Constructs: ACTOR, AND, EQ, KNIGHT, MAN, OPP, PAWN, SELF, T, TYPE, WHEN.
- Concern: Opponent triggers; next-turn response may be unavailable.

**P08** - Move a knight within the first eight individual plies by either side.
- Source: synthetic proposal; root `P08`; class: objective/obligation.
- Grammar: `CHALLENGE(WITHIN(8,AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KNIGHT))))`
- Constructs: ACTOR, AND, EQ, KNIGHT, MAN, SELF, T, TYPE, WITHIN.
- Concern: Deadline includes ply eight; color changes which side acts at deadline.

**P09** - Whenever you castle, move a rook within the next four individual plies.
- Source: synthetic proposal; root `P09`; class: objective/obligation.
- Grammar: `CHALLENGE(WITHIN_AFTER(4,AND(EQ(ACTOR(T),SELF),CASTLE(T)),AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),ROOK))))`
- Constructs: ACTOR, AND, CASTLE, EQ, MAN, ROOK, SELF, T, TYPE, WITHIN_AFTER.
- Concern: Trigger excluded, deadline inclusive; rook may be blocked; unresolved at game end fails.

**P10** - Whenever your opponent castles, move a bishop within the next four individual plies.
- Source: synthetic proposal; root `P10`; class: objective/obligation.
- Grammar: `CHALLENGE(WITHIN_AFTER(4,AND(EQ(ACTOR(T),OPP),CASTLE(T)),AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),BISHOP))))`
- Constructs: ACTOR, AND, BISHOP, CASTLE, EQ, MAN, OPP, SELF, T, TYPE, WITHIN_AFTER.
- Concern: Opponent-triggered; deadline on opponent move is a strict-control concern.

**P11** - In every complete consecutive block of 20 individual plies, move a pawn at least once; an incomplete final block is exempt.
- Source: synthetic proposal; root `P11`; class: objective/obligation.
- Grammar: `CHALLENGE(EACH_BLOCK(20,ACHIEVE(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),PAWN)))))`
- Constructs: ACHIEVE, ACTOR, AND, EACH_BLOCK, EQ, MAN, PAWN, SELF, T, TYPE.
- Concern: Clock boundary may fall on opponent move; pawn availability can disappear.

**P12** - In every complete consecutive block of 16 individual plies, move a knight at least once; an incomplete final block is exempt.
- Source: synthetic proposal; root `P12`; class: objective/obligation.
- Grammar: `CHALLENGE(EACH_BLOCK(16,ACHIEVE(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KNIGHT)))))`
- Constructs: ACHIEVE, ACTOR, AND, EACH_BLOCK, EQ, KNIGHT, MAN, SELF, T, TYPE.
- Concern: Clock boundary may fall on opponent move; protect a knight.

**P13** - Never capture en passant.
- Source: synthetic proposal; root `P13`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),EN_PASSANT(T))))`
- Constructs: ACTOR, AND, EN_PASSANT, EQ, FORBID, SELF, T.
- Concern: Self-controlled restriction; opportunity need not arise.

**P14** - Do not checkmate before global ply nine.
- Source: synthetic proposal; root `P14`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CHECKMATE(T),LT(TURN_NUMBER(T),9))))`
- Constructs: ACTOR, AND, CHECKMATE, EQ, FORBID, LT, SELF, T, TURN_NUMBER.
- Concern: Restricts early checkmate only; global ply count.

**P15** - When you win, at least one of your knights must be defended.
- Source: synthetic proposal; root `P15`; class: objective/obligation.
- Grammar: `CHALLENGE(AT_END(EXISTS(n,MANS(SELF,KNIGHT),DEFENDED(n))))`
- Constructs: AT_END, DEFENDED, EXISTS, KNIGHT, MANS, SELF, n.
- Concern: End objective; protect a knight until the winning position.

**P16** - When you win, every remaining rook of yours must be defended; having no rooks also satisfies this rule.
- Source: synthetic proposal; root `P16`; class: objective/obligation.
- Grammar: `CHALLENGE(AT_END(FORALL(r,MANS(SELF,ROOK),DEFENDED(r))))`
- Constructs: AT_END, DEFENDED, FORALL, MANS, ROOK, SELF, r.
- Concern: Vacuous truth when no rooks remain; review wording.

**P17** - Do not capture until you have moved a knight; a knight capture itself counts as that move.
- Source: synthetic proposal; root `P17`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T),NOT(EVER_OCCURRED(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KNIGHT)))))))`
- Constructs: ACTOR, AND, CAPTURE, EQ, EVER_OCCURRED, FORBID, KNIGHT, MAN, NOT, SELF, T, TYPE.
- Concern: History includes the current move, so a first knight move that captures satisfies the prerequisite.

**P18** - Make at least two captures before the game ends.
- Source: synthetic proposal; root `P18`; class: objective/obligation.
- Grammar: `CHALLENGE(ACHIEVE(GTE(COUNT_EVENTS(AND(EQ(ACTOR(T),SELF),CAPTURE(T))),2)))`
- Constructs: ACHIEVE, ACTOR, AND, CAPTURE, COUNT_EVENTS, EQ, GTE, SELF, T.
- Concern: Count includes current event; captures depend on opportunities.

**P19** - When you win, have at least as many pawns as the opponent.
- Source: synthetic proposal; root `P19`; class: objective/obligation.
- Grammar: `CHALLENGE(AT_END(GTE(SUB(COUNT_MANS(SELF,PAWN),COUNT_MANS(OPP,PAWN)),0)))`
- Constructs: AT_END, COUNT_MANS, GTE, OPP, PAWN, SELF, SUB.
- Concern: End objective; opponent can influence material, not immediate failure.

**P20** - Do not move backward by three or more ranks in your own orientation.
- Source: synthetic proposal; root `P20`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),LTE(DELTA_RANK(T),-3))))`
- Constructs: ACTOR, AND, DELTA_RANK, EQ, FORBID, LTE, SELF, T.
- Concern: DELTA_RANK is relative to actor; lower bound inclusive.

**P21** - When you win, at least one of your rooks on the a-file must not be attacked.
- Source: synthetic proposal; root `P21`; class: objective/obligation.
- Grammar: `CHALLENGE(AT_END(EXISTS(r,MANS(SELF,ROOK),AND(EQ(FILE(SQUARE(r)),A),NOT(ATTACKED(r))))))`
- Constructs: A, AND, ATTACKED, AT_END, EQ, EXISTS, FILE, MANS, NOT, ROOK, SELF, SQUARE, r.
- Concern: Absolute a-file; retain a rook on that file and avoid an enemy attack at the winning move.

**P22** - Never capture an opponent bishop.
- Source: synthetic proposal; root `P22`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T),EQ(CAPTURED_TYPE(T),BISHOP))))`
- Constructs: ACTOR, AND, BISHOP, CAPTURE, CAPTURED_TYPE, EQ, FORBID, SELF, T.
- Concern: SELF choice; captured type is guarded by capture.

**P23** - Do not move a pawn to the a-file, and castle at least once.
- Source: synthetic proposal; root `P23`; class: mixed.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),PAWN),EQ(FILE(TO(T)),A))),ACHIEVE(AND(EQ(ACTOR(T),SELF),CASTLE(T))))`
- Constructs: A, ACHIEVE, ACTOR, AND, CASTLE, EQ, FILE, FORBID, MAN, PAWN, SELF, T, TO, TYPE.
- Concern: Compound: pawn can already start on a-file; only destinations count.

**P24** - Do not move a rook onto the a-file, and move a knight at least once.
- Source: synthetic proposal; root `P24`; class: mixed.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),ROOK),EQ(FILE(TO(T)),A))),ACHIEVE(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KNIGHT))))`
- Constructs: A, ACHIEVE, ACTOR, AND, EQ, FILE, FORBID, KNIGHT, MAN, ROOK, SELF, T, TO, TYPE.
- Concern: Compound; rook may start on a-file and may move away.

**P25** - Never capture the opponent queen.
- Source: synthetic proposal; root `P25`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T),EQ(CAPTURED_TYPE(T),QUEEN))))`
- Constructs: ACTOR, AND, CAPTURE, CAPTURED_TYPE, EQ, FORBID, QUEEN, SELF, T.
- Concern: SELF restriction; opponent queen may survive to mate.

### Validation (10)

**CH000186/AN000592** - Every move you make must share a letter, or number, with the previous move.
- Source: approved registry; root `CH000186`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),DEFINED(PREVIOUS_TURN(T,OPP)),AND(NEQ(FILE(TO(T)),FILE(TO(PREVIOUS_TURN(T,OPP)))),NEQ(RANK(TO(T)),RANK(TO(PREVIOUS_TURN(T,OPP))))))))`
- Constructs: ACTOR, AND, DEFINED, EQ, FILE, FORBID, NEQ, OPP, PREVIOUS_TURN, RANK, SELF, T, TO.
- Concern: Prior opponent destination comparison; first move exempt.

**CH000189/AN000595** - Chess, but you have tunnel vision. You may only move the pieces, or pawns, that are currently within a 3 tile range from what your opponent just moved.
- Source: approved registry; root `CH000189`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),DEFINED(PREVIOUS_TURN(T,OPP)),GT(DISTANCE(FROM(T),TO(PREVIOUS_TURN(T,OPP))),3))))`
- Constructs: ACTOR, AND, DEFINED, DISTANCE, EQ, FORBID, FROM, GT, OPP, PREVIOUS_TURN, SELF, T, TO.
- Concern: Prior opponent move limits own origin; may yield no legal move.

**V01** - When you win, at least one of your pawns is on e4.
- Source: synthetic proposal; root `V01`; class: objective/obligation.
- Grammar: `CHALLENGE(AT_END(EXISTS(p,MANS(SELF,PAWN),EQ(SQUARE(p),e4))))`
- Constructs: AT_END, EQ, EXISTS, MANS, PAWN, SELF, SQUARE, p.
- Concern: Absolute square; harder for BLACK, review color balance.

**V02** - Make at least one capture with a knight.
- Source: synthetic proposal; root `V02`; class: objective/obligation.
- Grammar: `CHALLENGE(ACHIEVE(AND(EQ(ACTOR(T),SELF),CAPTURE(T),EQ(TYPE(MAN(T)),KNIGHT))))`
- Constructs: ACHIEVE, ACTOR, AND, CAPTURE, EQ, KNIGHT, MAN, SELF, T, TYPE.
- Concern: Depends on opponent offering an opportunity.

**V03** - Do not castle until after you have captured on an earlier turn; castling is optional.
- Source: synthetic proposal; root `V03`; class: restriction.
- Grammar: `CHALLENGE(BEFORE(AND(EQ(ACTOR(T),SELF),CAPTURE(T)),AND(EQ(ACTOR(T),SELF),CASTLE(T))))`
- Constructs: ACTOR, AND, BEFORE, CAPTURE, CASTLE, EQ, SELF, T.
- Concern: Only order guarded; no castle required.

**V04** - Whenever the opponent castles, move your queen on your next turn.
- Source: synthetic proposal; root `V04`; class: objective/obligation.
- Grammar: `CHALLENGE(WHEN(AND(EQ(ACTOR(T),OPP),CASTLE(T)),AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),QUEEN))))`
- Constructs: ACTOR, AND, CASTLE, EQ, MAN, OPP, QUEEN, SELF, T, TYPE, WHEN.
- Concern: Opponent trigger can make the response unavailable.

**V05** - Castle within the first twelve individual plies.
- Source: synthetic proposal; root `V05`; class: objective/obligation.
- Grammar: `CHALLENGE(WITHIN(12,AND(EQ(ACTOR(T),SELF),CASTLE(T))))`
- Constructs: ACTOR, AND, CASTLE, EQ, SELF, T, WITHIN.
- Concern: Opponent can interfere; ply 12 inclusive.

**V06** - Whenever you move your queen, move a knight within the next six individual plies.
- Source: synthetic proposal; root `V06`; class: objective/obligation.
- Grammar: `CHALLENGE(WITHIN_AFTER(6,AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),QUEEN)),AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KNIGHT))))`
- Constructs: ACTOR, AND, EQ, KNIGHT, MAN, QUEEN, SELF, T, TYPE, WITHIN_AFTER.
- Concern: Winning on a queen move creates a pending obligation; mate another way.

**V07** - In each complete block of 24 individual plies, move your king at least once; incomplete final block exempt.
- Source: synthetic proposal; root `V07`; class: objective/obligation.
- Grammar: `CHALLENGE(EACH_BLOCK(24,ACHIEVE(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KING)))))`
- Constructs: ACHIEVE, ACTOR, AND, EACH_BLOCK, EQ, KING, MAN, SELF, T, TYPE.
- Concern: Castling counts as a king move; clock can expire on opponent turn.

**V08** - Never capture with your king.
- Source: synthetic proposal; root `V08`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T),EQ(TYPE(MAN(T)),KING))))`
- Constructs: ACTOR, AND, CAPTURE, EQ, FORBID, KING, MAN, SELF, T, TYPE.
- Concern: Simple voluntary restriction.

### Test (10)

**CH000192/AN000598** - Chess, but you move to dark squares on odd moves, or move to light squares on even moves.
- Source: approved registry; root `CH000192`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),OR(AND(EQ(MOD(PLAYER_TURN_NUMBER(T),2),1),NEQ(COLOR(TO(T)),DARK)),AND(EQ(MOD(PLAYER_TURN_NUMBER(T),2),0),NEQ(COLOR(TO(T)),LIGHT))))))`
- Constructs: ACTOR, AND, COLOR, DARK, EQ, FORBID, LIGHT, MOD, NEQ, OR, PLAYER_TURN_NUMBER, SELF, T, TO.
- Concern: Move color alternation is strict; potential loss of mobility.

**CH000209/AN000615** - Chess, but the only piece, or pawn, you can take is the piece, or pawn, your opponent just moved.
- Source: approved registry; root `CH000209`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T),NOT(AND(DEFINED(PREVIOUS_TURN(T,OPP)),OR(EQ(TO(T),TO(PREVIOUS_TURN(T,OPP))),EN_PASSANT(T)))))))`
- Constructs: ACTOR, AND, CAPTURE, DEFINED, EN_PASSANT, EQ, FORBID, NOT, OPP, OR, PREVIOUS_TURN, SELF, T, TO.
- Concern: Special en-passant exception; verify intended target semantics.

**E01** - Castle at least once before the game ends.
- Source: synthetic proposal; root `E01`; class: objective/obligation.
- Grammar: `CHALLENGE(ACHIEVE(AND(EQ(ACTOR(T),SELF),CASTLE(T))))`
- Constructs: ACHIEVE, ACTOR, AND, CASTLE, EQ, SELF, T.
- Concern: Opponent may prevent castling; no guarantee of opportunity.

**E02** - Never give check on a move that captures.
- Source: synthetic proposal; root `E02`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T),CHECK(T))))`
- Constructs: ACTOR, AND, CAPTURE, CHECK, EQ, FORBID, SELF, T.
- Concern: Checkmate must be on a non-capture.

**E03** - Move a piece or pawn to b5 at least once.
- Source: synthetic proposal; root `E03`; class: objective/obligation.
- Grammar: `CHALLENGE(ACHIEVE(AND(EQ(ACTOR(T),SELF),EQ(TO(T),b5))))`
- Constructs: ACHIEVE, ACTOR, AND, EQ, SELF, T, TO.
- Concern: Absolute square; availability differs by side.

**E04** - Do not castle until after you have moved a knight on an earlier turn; castling is optional.
- Source: synthetic proposal; root `E04`; class: restriction.
- Grammar: `CHALLENGE(BEFORE(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KNIGHT)),AND(EQ(ACTOR(T),SELF),CASTLE(T))))`
- Constructs: ACTOR, AND, BEFORE, CASTLE, EQ, KNIGHT, MAN, SELF, T, TYPE.
- Concern: Castling not required; early knight move enables it.

**E05** - Move a queen, then capture on a later turn; no earlier capture is allowed.
- Source: synthetic proposal; root `E05`; class: objective/obligation.
- Grammar: `CHALLENGE(SEQUENCE(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),QUEEN)),AND(EQ(ACTOR(T),SELF),CAPTURE(T))))`
- Constructs: ACTOR, AND, CAPTURE, EQ, MAN, QUEEN, SELF, SEQUENCE, T, TYPE.
- Concern: Early captures fail; both events required.

**E06** - When you win, the opponent has at most one rook remaining.
- Source: synthetic proposal; root `E06`; class: objective/obligation.
- Grammar: `CHALLENGE(AT_END(LTE(COUNT_MANS(OPP,ROOK),1)))`
- Constructs: AT_END, COUNT_MANS, LTE, OPP, ROOK.
- Concern: Requires winning with opponent material reduced; opponent play matters.

**E07** - Whenever your opponent gives check, move your king on your next turn.
- Source: synthetic proposal; root `E07`; class: objective/obligation.
- Grammar: `CHALLENGE(WHEN(AND(EQ(ACTOR(T),OPP),CHECK(T)),AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KING))))`
- Constructs: ACTOR, AND, CHECK, EQ, KING, MAN, OPP, SELF, T, TYPE, WHEN.
- Concern: Opponent can give a check with no legal king reply; controllability concern.

**E08** - Never capture on a light square.
- Source: synthetic proposal; root `E08`; class: restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T),EQ(COLOR(TO(T)),LIGHT))))`
- Constructs: ACTOR, AND, CAPTURE, COLOR, EQ, FORBID, LIGHT, SELF, T, TO.
- Concern: Destination color; en passant destination is used.

### Ordinary chess (additional baseline)

`CHALLENGE()` - no active rules; registry example CH000163/AN000569 exists. Excluded from the 70 split counts and used only as the separately identified baseline.

## Coverage matrix

Counts are challenges per split containing the construct. Top-level rule counts distinguish a nested EACH_BLOCK ACHIEVE from a top-level ACHIEVE.

| Construct | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| FORBID (top-level) | 27 | 3 | 4 | 34 |
| ACHIEVE (top-level) | 6 | 1 | 2 | 9 |
| AT_END (top-level) | 6 | 1 | 1 | 8 |
| BEFORE (top-level) | 2 | 1 | 1 | 4 |
| SEQUENCE (top-level) | 2 | 0 | 1 | 3 |
| WHEN (top-level) | 4 | 1 | 1 | 6 |
| WITHIN (top-level) | 2 | 1 | 0 | 3 |
| WITHIN_AFTER (top-level) | 3 | 1 | 0 | 4 |
| EACH_BLOCK (top-level) | 2 | 1 | 0 | 3 |
| ACTOR | 44 | 9 | 9 | 62 |
| MAN | 23 | 5 | 3 | 31 |
| FROM | 4 | 1 | 0 | 5 |
| TO | 10 | 2 | 4 | 16 |
| CAPTURE | 17 | 3 | 4 | 24 |
| CHECK | 2 | 0 | 2 | 4 |
| CASTLE | 5 | 3 | 2 | 10 |
| CHECKMATE | 1 | 0 | 0 | 1 |
| EN_PASSANT | 1 | 0 | 1 | 2 |
| CAPTURED_TYPE | 7 | 0 | 0 | 7 |
| TURN_NUMBER | 1 | 0 | 0 | 1 |
| PLAYER_TURN_NUMBER | 1 | 0 | 1 | 2 |
| PREVIOUS_TURN | 5 | 2 | 1 | 8 |
| TYPE | 23 | 5 | 3 | 31 |
| FILE | 4 | 1 | 0 | 5 |
| RANK | 1 | 1 | 0 | 2 |
| COLOR | 1 | 0 | 2 | 3 |
| DISTANCE | 3 | 1 | 0 | 4 |
| DELTA_FILE | 2 | 0 | 0 | 2 |
| DELTA_RANK | 2 | 0 | 0 | 2 |
| AND | 45 | 9 | 9 | 63 |
| OR | 2 | 0 | 2 | 4 |
| NOT | 3 | 0 | 1 | 4 |
| EQ | 45 | 10 | 9 | 64 |
| NEQ | 3 | 1 | 1 | 5 |
| GT | 3 | 1 | 0 | 4 |
| LT | 2 | 0 | 0 | 2 |
| GTE | 4 | 0 | 0 | 4 |
| LTE | 1 | 0 | 1 | 2 |
| IN | 6 | 0 | 0 | 6 |
| ABS | 1 | 0 | 0 | 1 |
| ADD | 1 | 0 | 0 | 1 |
| SUB | 1 | 0 | 0 | 1 |
| MOD | 1 | 0 | 1 | 2 |
| DEFINED | 5 | 2 | 1 | 8 |
| MANS | 3 | 1 | 0 | 4 |
| COUNT_MANS | 3 | 0 | 1 | 4 |
| SQUARE | 1 | 1 | 0 | 2 |
| ATTACKED | 1 | 0 | 0 | 1 |
| DEFENDED | 2 | 0 | 0 | 2 |
| EVER_OCCURRED | 1 | 0 | 0 | 1 |
| COUNT_EVENTS | 1 | 0 | 0 | 1 |
| EXISTS | 2 | 1 | 0 | 3 |
| FORALL | 1 | 0 | 0 | 1 |
| T (symbol) | 44 | 9 | 9 | 62 |
| SELF (symbol) | 50 | 10 | 9 | 69 |
| OPP (symbol) | 10 | 3 | 3 | 16 |
| PAWN (symbol) | 9 | 1 | 0 | 10 |
| KNIGHT (symbol) | 9 | 2 | 1 | 12 |
| BISHOP (symbol) | 3 | 0 | 0 | 3 |
| ROOK (symbol) | 8 | 0 | 1 | 9 |
| QUEEN (symbol) | 7 | 2 | 1 | 10 |
| KING (symbol) | 2 | 2 | 1 | 5 |
| MINOR (symbol) | 0 | 0 | 0 | 0 |
| MAJOR (symbol) | 0 | 0 | 0 | 0 |
| PIECE (symbol) | 6 | 0 | 0 | 6 |
| ALL (symbol) | 0 | 0 | 0 | 0 |
| LIGHT (symbol) | 0 | 0 | 2 | 2 |
| DARK (symbol) | 0 | 0 | 1 | 1 |
| A (symbol) | 4 | 0 | 0 | 4 |
| B (symbol) | 0 | 0 | 0 | 0 |
| C (symbol) | 0 | 0 | 0 | 0 |
| D (symbol) | 0 | 0 | 0 | 0 |
| E (symbol) | 0 | 0 | 0 | 0 |
| F (symbol) | 0 | 0 | 0 | 0 |
| G (symbol) | 0 | 0 | 0 | 0 |
| H (symbol) | 0 | 0 | 0 | 0 |

## Remaining coverage gaps and review priorities

- Training functions with zero coverage: none. Zero-count constants are listed in the matrix; constants are not separate functions.
- Opponent-triggered obligations and global-ply clocks can lead to an opponent event causing a failed obligation. Strict player control and universal temporal-family coverage therefore require a policy decision; these candidates are flagged for review, not presented as fully compliant.
- V01 and E03 use absolute squares in different rules (final pawn occupancy versus ever moving there), and both have color-dependent feasibility. Other related structures may also be near variants. Exact root/grammar checks alone do not establish semantic independence.
- AN000506 requires three ordered captures, AN000601 restricts every move to one square, and AN000550 creates frequent obligations. They may be too hard for the Base tier. P09, P10, P11, P12, V04, V05, V06, V07 and E07 have opportunity, deadline, or response-availability concerns; review before selection.
- AN000504 has an ambiguous natural-language turn unit; the grammar uses ten individual plies. AN000509 and AN000534 are compound; human approval does not prove a formal interpretation is equivalent to its source.
- No game-playing feasibility experiment, semantic-equivalence solver, trained-parser test, or independent duplicate audit was run. Coverage establishes syntax occurrence, not learning or reliable play. Historical query observations are compressed in the agent; exact monitor state remains in simulation.
