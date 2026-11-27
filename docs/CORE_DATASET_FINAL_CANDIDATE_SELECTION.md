# Core dataset registration audit

**Core** is registered as `DS000008` in [datasets.jsonl](../data/registry/datasets.jsonl), with a [manifest reference](../artifacts/datasets/core/manifest.json). It has 50 training, 10 validation and 10 test members. The separately identified ordinary-chess baseline is `CH000163 / AN000569 / EX000571` with `CHALLENGE()`, recorded in the release metadata and outside the split counts.

The MCTS workflow on main loads this release with `--dataset Core`. See the
[agent training and evaluation commands](../chess_app/mcts/README.md#registered-full-game-training).

## Registration and historical compatibility

For the selection history, see the [preliminary audit](archive/BASE_DATASET_AUDIT.md)
and [candidate revision](archive/CORE_DATASET_CANDIDATE_REVISION.md).

- The collected CH000050 wording and its original annotation AN000047 specify either king. The archived transcript also records a later on-video change about whether castling counts. The registry retains the collected castling exception at the user's direction. The later SELF-only AN000503 is superseded by AN000634 on the original identity. Its historical example EX000503 stays pinned in DS000004–DS000007; Core uses the SELF-only derived identity CH000050-0001. Existing bilateral paraphrases agree with the corrected original and needed no changes.
- CH001032 retains its identity and grammar. Core selects its new reviewed wording on `AN000636 / EX000638`. The original wording and EX000506 remain pinned in DS000004–DS000007. CH001036 uses a derived identity CH001036-0001 for the revised deadline. The original two-move EX000510 stays pinned in those same releases. CH000072 remains bilateral and Core selects CH000072-0001.
- The prescribed wording was applied to the reviewed synthetic examples. The registration added 45 standalone synthetic challenges and three derived identities. The only existing annotation state change was the supersession of AN000503. Existing dataset entries were preserved for reproducibility. The registration checks compared historical resolver outcomes and found the pre-existing DS000002 error (AN000128) unchanged.
- Both colors passed targeted monitor or evaluator checks for CH001032’s fifth-move boundary, CH001036’s fourth-response boundary, N23’s tenth-move cutoff and SELF-only capture history, fixed EACH_BLOCK reset and partial-block exemption, SEQUENCE completion and premature-stage failure, V10’s relative seventh rank and quiet/capture queen promotions versus underpromotions, N09’s simultaneous defended pieces, N12’s discovered knight mate, N15’s rook-distance rule and castling exemption, and N16’s exact check turns. Additional probes covered current actor restrictions for CH000050, CH000072 and N10, and an opponent-caused P21 failure. These are targeted event probes, not full-game feasibility trials.
- No split or objective changed beyond the approved CH001036 deadline and identity substitutions. The coverage matrix is unchanged by registration because the replacement grammars retain the same function and rule families. The release resolver and Dataset Viewer confirmed all three split counts.

## Decisions and replacements

- E07 returns in validation in place of CH000156. CH000194 and N09 carry forward unchanged. Test uses CH000072-SELF, a local variant of the bilateral CH000072 annotation that adds a SELF guard and keeps the non-pawn filter.
- N01, N02, N11 and N14 use the requested wording and existing grammars. N03 is removed because the starting position already supplies defended bishops on both colors. N12 keeps only the knight-move checkmate requirement, N15 covers quiet rook moves as well as captures, and N16 requires checks on two exact SELF move numbers.
- Active approved registry annotations contain no standalone en passant objective. CH000131/AN000557 requires en passant in each completed ten-move block and can pass with no such capture if no block completes. CH000209/AN000615 permits legal en passant as an exception to a target-square check. Core had no standalone en passant objective; N10 now supplies it.
- Registry alternatives for historical and global-clock coverage included CH000143 (king visits all four corners), CH000035 (win after more than 100 plies), and CH000092 (checks contingent on opponent castling, followed by a mate restriction). Their difficulty or opponent dependence makes them poor fits. N23 fills N03’s training slot with an opening capture deadline and a later capture on the other square color.
- V09 replaces V02, whose knight capture overlaps the N02 trigger. V10 replaces V08 to add a related pawn-advance and promotion compound. E09 replaces E08, whose capture-color filter overlaps N23. E10 replaces E06, which overlaps N21’s enemy-rook motif. The held-out compounds were chosen to use connected conditions; approved CH000187, for comparison, requires capturing all opposing units except the king while never losing any unit.
- The prior audit’s other removals are accepted. CH000045 stays in training.

## Actor scope and ownership findings

Every row below records the scope of the exact grammar. An action-event guard applies only where placed. PREVIOUS_TURN selects the named player before the event, whereas COUNT_EVENTS and EVER_OCCURRED include the event itself and bind their own historical T. Restrictions on ongoing positions inspect the post-move board after either player acts. AT_END handles the winning SELF event.

| ID | Intended semantics | Actual semantics | Scope | Proposed correction |
|---|---|---|---|---|
| CH000072 | SELF non-pawn movement from kingside to queenside fails | Approved grammar applies to either player | Event actor | Use CH000072-SELF in test |
| CH000156 | Source does not specify whether the central restriction covers both players | Either player’s move from the central 4×4 to outside fails | Event actor | Remove as directed |
| CH000050 | Original is bilateral; Core is SELF-only | AN000503 narrowed the original to SELF | Event actor | Restore bilateral annotation on the original and use the SELF-only derived identity in Core |
| CH000186 | Compare with the preceding opponent move in standard play | Explicit previous OPP event; compares destinations; no restriction if no prior OPP event | Historical scope in wording | Spell out opponent destination and first-move exemption |
| CH000208 | Commit to one origin file per pair of your moves | Compares the two origins in each odd/even SELF pair; destinations unrestricted | Historical scope in wording | Say both moves in each pair must start on the same file |
| CH000217 | Win with no SELF pawns remaining | A promotion also removes a pawn from the count | Ownership and evaluation timing | Keep original wording and grammar; promotion is explicitly accepted |
| N06, N08, N17 | Restrict the player’s pieces or pawns | Only SELF units qualify, and either player can cause a violation | Ownership and evaluation timing in wording | Say “your” units and make continuous scope explicit |
| P21 | No attacked SELF rook on the a-file at any point | Evaluates after either actor moves, but never samples the setup position | Evaluation timing | Keep current grammar for the standard start; flag custom starts |
| N09 | Achieve the stated defended development position by your tenth move | Condition is sampled at the end of a SELF move only, as stated | Evaluation timing | Preserve the SELF event guard |
| CH000194, CH000200, CH000023-0001, N05–N08, N17, V09, E09 | Maintain ongoing positions | Either actor can affect post-move ownership, count, adjacency, or attack status; setup is unsampled | Evaluation timing | Keep continuous post-move evaluation; use standard starts or review setup handling separately |

No remaining action restriction intentionally binds both actors. Board predicates that compare both players or can fail after an opponent move are deliberately unguarded. E07, P07, CH000045 and CH001036 have separately scoped opponent triggers and SELF responses, but the scope cannot ensure a legal response exists.

## Category distribution

| Category | Train | Validation | Test |
|---|---:|---:|---:|
| Action restriction | 15 | 3 | 3 |
| Action objective or obligation | 12 | 4 | 3 |
| Compound (multiple top-level rules) | 5 | 1 | 1 |
| Global board-state objective | 9 | 1 | 2 |
| Global board-state restriction | 9 | 1 | 1 |

## Complete collection

### Train (50)

**CH000050-0001/AN000635** — If you move your king, you lose. Castling doesn't count.
- Example: `EX000637`. Category: Action restriction. Candidate: CH000050.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KING),NOT(CASTLE(T)))))`
- Scope: Action predicate explicitly filters SELF.
- Review: Single rule; assess ordinary-game feasibility and wording during review.

**CH000003-0001/AN000553** — Your pieces cannot land on the a-file.
- Example: `EX000555`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),IN(TYPE(MAN(T)),PIECE),EQ(FILE(TO(T)),A))))`
- Scope: Action predicate explicitly filters SELF.
- Review: Single rule; assess ordinary-game feasibility and wording during review.

**CH000064/AN000515** — On every second move, you must move the same piece, or pawn, you moved on the previous move.
- Example: `EX000517`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),EQ(MOD(PLAYER_TURN_NUMBER(T),2),0),DEFINED(PREVIOUS_TURN(T,SELF)),NEQ(FROM(T),TO(PREVIOUS_TURN(T,SELF))))))`
- Scope: Current SELF and previous SELF. The prior destination identifies the unit.
- Review: History-dependent; previous SELF origin/destination proxy; can become restrictive.

**CH000199/AN000605** — Chess, but your pieces, and pawns, are always right. You cannot move them leftward.
- Example: `EX000607`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),LT(DELTA_FILE(T),0))))`
- Scope: Action predicate explicitly filters SELF.
- Review: Single rule; assess ordinary-game feasibility and wording during review.

**CH001025/AN000358** — Your queen is forbidden from making any move.
- Example: `EX000358`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),QUEEN))))`
- Scope: Action predicate explicitly filters SELF.
- Review: Single rule; assess ordinary-game feasibility and wording during review.

**CH001032/AN000636** — Make a capture within your first five moves.
- Example: `EX000638`. Category: Action objective or obligation.
- Grammar: `CHALLENGE(WITHIN(10,AND(EQ(ACTOR(T),SELF),CAPTURE(T))))`
- Scope: Action predicate explicitly filters SELF.
- Review: Both colors get five opportunities in a standard game. Captures include pawns.

**CH001033/AN000505** — Capture a rook before capturing a queen.
- Example: `EX000507`. Category: Action restriction.
- Grammar: `CHALLENGE(BEFORE(AND(EQ(ACTOR(T),SELF),CAPTURE(T),EQ(CAPTURED_TYPE(T),ROOK)),AND(EQ(ACTOR(T),SELF),CAPTURE(T),EQ(CAPTURED_TYPE(T),QUEEN))))`
- Scope: Each stage independently filters SELF.
- Review: Capture of queen is optional; rook must be captured earlier if queen captured.

**CH001036-0001/AN000637** — Whenever your opponent gives check, make a capture within your next four moves.
- Example: `EX000639`. Category: Action objective or obligation. Candidate: CH001036.
- Grammar: `CHALLENGE(WITHIN_AFTER(8,AND(EQ(ACTOR(T),OPP),CHECK(T)),AND(EQ(ACTOR(T),SELF),CAPTURE(T))))`
- Scope: OPP check triggers a SELF capture deadline of eight global plies, giving four SELF moves.
- Review: A terminal check or lack of a legal capture can defeat the obligation.

**CH001037/AN000509** — Never capture with a queen, and capture at least one pawn before winning.
- Example: `EX000511`. Category: Compound (multiple top-level rules).
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),QUEEN),CAPTURE(T))),ACHIEVE(AND(EQ(ACTOR(T),SELF),CAPTURE(T),EQ(CAPTURED_TYPE(T),PAWN))))`
- Scope: Action predicate explicitly filters SELF.
- Review: The winning move can itself be the required pawn capture.

**CH000079/AN000516** — You can only land your pieces, and pawns, on a different color square from where your opponent landed theirs.
- Example: `EX000518`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),DEFINED(PREVIOUS_TURN(T,OPP)),EQ(COLOR(TO(T)),COLOR(TO(PREVIOUS_TURN(T,OPP)))))))`
- Scope: Current SELF and previous OPP. Compare destination colors.
- Review: Opponent sets the reference square color; own move restrictions may be severe.

**CH000016/AN000531** — Chess, but you have to alternate between moving a pawn and a piece.
- Example: `EX000533`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),DEFINED(PREVIOUS_TURN(T,SELF)),EQ(IN(TYPE(MAN(T)),PIECE),IN(TYPE(MAN(PREVIOUS_TURN(T,SELF))),PIECE)))))`
- Scope: Current SELF and previous SELF. Piece type is evaluated before each move.
- Review: Single rule; assess ordinary-game feasibility and wording during review.

**CH000045/AN000534** — You have to move your king every time your opponent moves their queen. Also you cannot take their queen.
- Example: `EX000536`. Category: Compound (multiple top-level rules).
- Grammar: `CHALLENGE(WHEN(AND(EQ(ACTOR(T),OPP),EQ(TYPE(MAN(T)),QUEEN)),AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KING))),FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T),EQ(CAPTURED_TYPE(T),QUEEN))))`
- Scope: OPP queen move triggers next SELF king move. Only SELF is barred from taking a queen.
- Review: Opponent trigger may require an unavailable king move; plus queen-capture restriction.

**CH000013-0001/AN000554** — You cannot capture on odd-numbered ranks.
- Example: `EX000556`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T),OR(EQ(RANK(TO(T)),1),EQ(RANK(TO(T)),3),EQ(RANK(TO(T)),5),EQ(RANK(TO(T)),7)))))`
- Scope: Action predicate explicitly filters SELF.
- Review: Single rule; assess ordinary-game feasibility and wording during review.

**CH000207/AN000613** — Chess, but your pieces need glasses. They can only capture if the target is right next to them.
- Example: `EX000615`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T),GT(DISTANCE(FROM(T),TO(T)),1))))`
- Scope: Action predicate explicitly filters SELF.
- Review: Single rule; assess ordinary-game feasibility and wording during review.

**CH001038/AN000638** — Win with at least one pawn remaining.
- Example: `EX000640`. Category: Global board-state objective. Candidate: P03.
- Grammar: `CHALLENGE(AT_END(GTE(COUNT_MANS(SELF,PAWN),1)))`
- Scope: Winning position evaluated for SELF-owned units.
- Review: End objective; safeguard at least one pawn.

**CH001039/AN000639** — Win with at least one rook or queen remaining.
- Example: `EX000641`. Category: Global board-state objective. Candidate: P04.
- Grammar: `CHALLENGE(AT_END(GTE(ADD(COUNT_MANS(SELF,ROOK),COUNT_MANS(SELF,QUEEN)),1)))`
- Scope: Winning position evaluated for SELF-owned units.
- Review: End objective; ADD exercises material sum.

**CH001040/AN000640** — You cannot give check until you've castled.
- Example: `EX000642`. Category: Action restriction. Candidate: P05.
- Grammar: `CHALLENGE(BEFORE(AND(EQ(ACTOR(T),SELF),CASTLE(T)),AND(EQ(ACTOR(T),SELF),CHECK(T))))`
- Scope: Each stage independently filters SELF.
- Review: Checkmate is check, so castling is required to win by checkmate.

**CH001041/AN000641** — Move a knight, then a rook, in that order.
- Example: `EX000643`. Category: Action objective or obligation. Candidate: P06.
- Grammar: `CHALLENGE(SEQUENCE(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KNIGHT)),AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),ROOK))))`
- Scope: Each stage independently filters SELF.
- Review: Both stages required; earlier rook moves fail.

**CH001042/AN000642** — Whenever the opponent moves a knight, move a pawn on your next turn.
- Example: `EX000644`. Category: Action objective or obligation. Candidate: P07.
- Grammar: `CHALLENGE(WHEN(AND(EQ(ACTOR(T),OPP),EQ(TYPE(MAN(T)),KNIGHT)),AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),PAWN))))`
- Scope: OPP knight move triggers next SELF pawn move.
- Review: Opponent triggers; next-turn response may be unavailable.

**CH001043/AN000643** — Move a pawn at least once every ten moves.
- Example: `EX000645`. Category: Action objective or obligation. Candidate: P11.
- Grammar: `CHALLENGE(EACH_BLOCK(20,ACHIEVE(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),PAWN)))))`
- Scope: Action predicate explicitly filters SELF.
- Review: A numbered move includes both sides. An incomplete final block is exempt. Preserve a movable pawn.

**CH001044/AN000644** — Move a knight at least once every eight moves.
- Example: `EX000646`. Category: Action objective or obligation. Candidate: P12.
- Grammar: `CHALLENGE(EACH_BLOCK(16,ACHIEVE(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KNIGHT)))))`
- Scope: Action predicate explicitly filters SELF.
- Review: A numbered move includes both sides. An incomplete final block is exempt. Preserve a movable knight.

**CH001045/AN000645** — Win with at least one defended knight.
- Example: `EX000647`. Category: Global board-state objective. Candidate: P15.
- Grammar: `CHALLENGE(AT_END(EXISTS(n,MANS(SELF,KNIGHT),DEFENDED(n))))`
- Scope: Winning position evaluated for SELF-owned units.
- Review: End objective; protect a knight until the winning position.

**CH001046/AN000646** — Win with at least as many pawns as your opponent.
- Example: `EX000648`. Category: Global board-state objective. Candidate: P19.
- Grammar: `CHALLENGE(AT_END(GTE(SUB(COUNT_MANS(SELF,PAWN),COUNT_MANS(OPP,PAWN)),0)))`
- Scope: At SELF win compare SELF versus OPP pawns.
- Review: End objective; opponent can influence material, not immediate failure.

**CH001047/AN000647** — You cannot move backwards by more than two ranks in a single move.
- Example: `EX000649`. Category: Action restriction. Candidate: P20.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),LTE(DELTA_RANK(T),-3))))`
- Scope: Action predicate explicitly filters SELF.
- Review: DELTA_RANK is relative to actor; lower bound inclusive.

**CH001048/AN000648** — Never have any of your rooks on the a-file attacked at any point during the game.
- Example: `EX000650`. Category: Global board-state restriction. Candidate: P21.
- Grammar: `CHALLENGE(FORBID(EXISTS(r,MANS(SELF,ROOK),AND(EQ(FILE(SQUARE(r)),A),ATTACKED(r)))))`
- Scope: Both actors’ post-move positions are sampled; affected units belong to SELF.
- Review: Checks every post-move position, including opponent moves. The initial position is not checked. Moving a rook off the file or having no a-file rook satisfies the predicate. Attacks include pinned attackers.

**CH000208/AN000614** — Chess, but you must commit to a file for two turns. Only pieces and pawns that are currently inside that file can be moved.
- Example: `EX000616`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),EQ(MOD(PLAYER_TURN_NUMBER(T),2),0),DEFINED(PREVIOUS_TURN(T,SELF)),NEQ(FILE(FROM(T)),FILE(FROM(PREVIOUS_TURN(T,SELF)))))))`
- Scope: Current SELF and previous SELF. Even SELF moves compare the two origins.
- Review: Review file commitment and the opening mobility it allows.

**CH000023-0001/AN000561** — If your queen is attacked, you lose.
- Example: `EX000563`. Category: Global board-state restriction.
- Grammar: `CHALLENGE(FORBID(EXISTS(q,MANS(SELF,QUEEN),ATTACKED(q))))`
- Scope: Both actors’ post-move positions are sampled; affected units belong to SELF.
- Review: Approved derived challenge. Queen loss is usually preceded by an attacked position, but the predicate only inspects surviving queens.

**CH000194/AN000600** — Chess, but your pawns are not allowed to touch any of your opponent's pawns.
- Example: `EX000602`. Category: Global board-state restriction.
- Grammar: `CHALLENGE(FORBID(EXISTS(p,MANS(SELF,PAWN),EXISTS(o,MANS(OPP,PAWN),EQ(DISTANCE(SQUARE(p),SQUARE(o)),1)))))`
- Scope: Either side’s move can create adjacency between SELF and OPP pawns.
- Review: Adjacent includes diagonals. Avoid locked pawn contact by choosing openings and capturing before contact when possible.

**CH000200/AN000606** — Chess, but you have wild horses. Another piece, not pawn, must always be touching your horses.
- Example: `EX000608`. Category: Global board-state restriction.
- Grammar: `CHALLENGE(FORBID(EXISTS(n,MANS(SELF,KNIGHT),NOT(EXISTS(m,MANS(SELF,PIECE),AND(NEQ(SQUARE(n),SQUARE(m)),EQ(DISTANCE(SQUARE(n),SQUARE(m)),1)))))))`
- Scope: Both actors’ post-move positions are sampled; affected units belong to SELF.
- Review: Adjacent includes diagonals. No surviving knights satisfies the rule. Test opening mobility.

**CH000217/AN000623** — All of your pawns must die before the game ends.
- Example: `EX000625`. Category: Global board-state objective.
- Grammar: `CHALLENGE(AT_END(EQ(COUNT_MANS(SELF,PAWN),0)))`
- Scope: Winning position evaluated for SELF-owned units.
- Review: Promotion also removes a pawn from the count. Suggested wording: Win with no pawns remaining.

**CH000185/AN000591** — Chess, but you are Robin Hood. You can only take a piece, or pawn, if it is three tiles away, or further.
- Example: `EX000593`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T),LT(DISTANCE(FROM(T),TO(T)),3))))`
- Scope: Action predicate explicitly filters SELF.
- Review: Distance counts the larger file or rank displacement. Suggested wording: Only capture targets at least three squares away.

**CH001049/AN000649** — Castle, then give check with a rook, in that order.
- Example: `EX000651`. Category: Action objective or obligation. Candidate: N01.
- Grammar: `CHALLENGE(SEQUENCE(AND(EQ(ACTOR(T),SELF),CASTLE(T)),AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),ROOK),CHECK(T))))`
- Scope: Each stage independently filters SELF.
- Review: Rook check before castling fails; both stages are required.

**CH001050/AN000650** — After each knight capture, you have two moves to move any knight again.
- Example: `EX000652`. Category: Action objective or obligation. Candidate: N02.
- Grammar: `CHALLENGE(WITHIN_AFTER(4,AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KNIGHT),CAPTURE(T)),AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KNIGHT))))`
- Scope: SELF knight capture triggers a SELF knight move deadline.
- Review: Both trigger and response are SELF. Either knight qualifies. The trigger cannot resolve its own obligation.

**CH001051/AN000651** — Win with more minor pieces than your opponent.
- Example: `EX000653`. Category: Global board-state objective. Candidate: N04.
- Grammar: `CHALLENGE(AT_END(GT(COUNT_MANS(SELF,MINOR),COUNT_MANS(OPP,MINOR))))`
- Scope: At SELF win compare SELF versus OPP minor pieces.
- Review: Knights and bishops count equally. Choose exchanges accordingly.

**CH001052/AN000652** — Never fall behind your opponent by two or more major pieces.
- Example: `EX000654`. Category: Global board-state restriction. Candidate: N05.
- Grammar: `CHALLENGE(FORBID(GTE(SUB(COUNT_MANS(OPP,MAJOR),COUNT_MANS(SELF,MAJOR)),2)))`
- Scope: On either side’s move compare OPP major count minus SELF major count.
- Review: A difference of two or more fails after either side moves. Queens and rooks count equally.

**CH001053/AN000653** — Never leave an attacked minor piece undefended.
- Example: `EX000655`. Category: Global board-state restriction. Candidate: N06.
- Grammar: `CHALLENGE(FORBID(EXISTS(p,MANS(SELF,MINOR),AND(ATTACKED(p),NOT(DEFENDED(p))))))`
- Scope: Both actors’ post-move positions are sampled; affected units belong to SELF.
- Review: Position can fail after either side moves. Geometric defense can include pinned pieces.

**CH001054/AN000654** — Keep at least one pawn on either the d-file or the e-file throughout the game.
- Example: `EX000656`. Category: Global board-state restriction. Candidate: N07.
- Grammar: `CHALLENGE(FORBID(NOT(EXISTS(p,MANS(SELF,PAWN),OR(EQ(FILE(SQUARE(p)),D),EQ(FILE(SQUARE(p)),E))))))`
- Scope: Both actors’ post-move positions are sampled; affected units belong to SELF.
- Review: The pawns can change identity. Opponent may capture the last eligible pawn.

**CH001055/AN000655** — Your rooks and knights cannot share a file.
- Example: `EX000657`. Category: Global board-state restriction. Candidate: N08.
- Grammar: `CHALLENGE(FORBID(EXISTS(r,MANS(SELF,ROOK),EXISTS(n,MANS(SELF,KNIGHT),EQ(FILE(SQUARE(r)),FILE(SQUARE(n)))))))`
- Scope: Both actors’ post-move positions are sampled; affected units belong to SELF.
- Review: Starts satisfied. Absence of either piece type satisfies it.

**CH001056/AN000656** — Develop a defended knight and bishop off the back ranks within your first ten moves.
- Example: `EX000658`. Category: Global board-state objective. Candidate: N09.
- Grammar: `CHALLENGE(WITHIN(20,AND(EQ(ACTOR(T),SELF),EXISTS(p0,MANS(SELF,KNIGHT),AND(GTE(RANK(SQUARE(p0)),2),LTE(RANK(SQUARE(p0)),7),DEFENDED(p0))),EXISTS(p1,MANS(SELF,BISHOP),AND(GTE(RANK(SQUARE(p1)),2),LTE(RANK(SQUARE(p1)),7),DEFENDED(p1))))))`
- Scope: Only SELF events sample the timed position. Both minor pieces belong to SELF.
- Review: Exact requirement is ranks 2–7 for both colors, so the opposite back rank also does not count.

**CH001057/AN000657** — Capture en passant at least once.
- Example: `EX000659`. Category: Action objective or obligation. Candidate: N10.
- Grammar: `CHALLENGE(ACHIEVE(AND(EQ(ACTOR(T),SELF),EN_PASSANT(T))))`
- Scope: Action predicate explicitly filters SELF.
- Review: Opponent must supply an eligible double pawn advance.

**CH001058/AN000658** — Give check with a bishop at least twice.
- Example: `EX000660`. Category: Action objective or obligation. Candidate: N11.
- Grammar: `CHALLENGE(ACHIEVE(GTE(COUNT_EVENTS(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),BISHOP),CHECK(T))),2)))`
- Scope: COUNT_EVENTS independently filters SELF, including the current event.
- Review: COUNT_EVENTS filters SELF in its own predicate. A discovered check from a bishop move counts.

**CH001059/AN000659** — Checkmate with a knight move.
- Example: `EX000661`. Category: Action objective or obligation. Candidate: N12.
- Grammar: `CHALLENGE(AT_END(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KNIGHT),CHECKMATE(T))))`
- Scope: Explicit SELF knight-move check on the terminal SELF win.
- Review: A discovered mate from a knight move counts.

**CH001060/AN000660** — Give check with a rook at least once, and win with two or more rooks.
- Example: `EX000662`. Category: Compound (multiple top-level rules). Candidate: N13.
- Grammar: `CHALLENGE(ACHIEVE(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),ROOK),CHECK(T))),AT_END(GTE(COUNT_MANS(SELF,ROOK),2)))`
- Scope: SELF rook check. Winning-board rooks belong to SELF.
- Review: Promoted rooks count. Requires active rooks without trading down to one.

**CH001061/AN000661** — Capture with a pawn at least once, and never let your opponent outnumber your pawns by more than two.
- Example: `EX000663`. Category: Compound (multiple top-level rules). Candidate: N14.
- Grammar: `CHALLENGE(ACHIEVE(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),PAWN),CAPTURE(T))),FORBID(GT(SUB(COUNT_MANS(OPP,PAWN),COUNT_MANS(SELF,PAWN)),2)))`
- Scope: SELF pawn capture. Either side’s moves can change the SELF-versus-OPP pawn counts.
- Review: Promotion can worsen the pawn count. Both sides' moves can affect the restriction.

**CH001062/AN000662** — When moved, rooks must travel a minimum of three squares. Castling is allowed as normal.
- Example: `EX000664`. Category: Action restriction. Candidate: N15.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),ROOK),LT(ADD(ABS(DELTA_FILE(T)),ABS(DELTA_RANK(T))),3))))`
- Scope: Action predicate explicitly filters SELF.
- Review: All SELF rook move events count. Castling is typed as a king move.

**CH001063/AN000663** — Give check on your 12th and 16th moves.
- Example: `EX000665`. Category: Compound (multiple top-level rules). Candidate: N16.
- Grammar: `CHALLENGE(ACHIEVE(AND(EQ(ACTOR(T),SELF),EQ(PLAYER_TURN_NUMBER(T),12),CHECK(T))),ACHIEVE(AND(EQ(ACTOR(T),SELF),EQ(PLAYER_TURN_NUMBER(T),16),CHECK(T))))`
- Scope: Each objective independently filters SELF and uses its own actor-relative ordinal.
- Review: Both objectives are mandatory. An earlier win fails.

**CH001064/AN000664** — Never have an attacked pawn on both the b-file and the g-file at the same time.
- Example: `EX000666`. Category: Global board-state restriction. Candidate: N17.
- Grammar: `CHALLENGE(FORBID(AND(EXISTS(p,MANS(SELF,PAWN),AND(EQ(FILE(SQUARE(p)),B),ATTACKED(p))),EXISTS(p,MANS(SELF,PAWN),AND(EQ(FILE(SQUARE(p)),G),ATTACKED(p))))))`
- Scope: Both actors’ post-move positions are sampled; affected units belong to SELF.
- Review: A threat on either file alone is allowed. Pawn advances, trades or tactical defense can reduce exposure.

**CH001065/AN000665** — Win with at least two of your pieces or pawns touching your king.
- Example: `EX000667`. Category: Global board-state objective. Candidate: N18.
- Grammar: `CHALLENGE(AT_END(EXISTS(k,MANS(SELF,KING),EXISTS(p,MANS(SELF,ALL),EXISTS(q,MANS(SELF,ALL),AND(NEQ(SQUARE(k),SQUARE(p)),NEQ(SQUARE(k),SQUARE(q)),NEQ(SQUARE(p),SQUARE(q)),EQ(DISTANCE(SQUARE(k),SQUARE(p)),1),EQ(DISTANCE(SQUARE(k),SQUARE(q)),1)))))))`
- Scope: On the winning board the king and both distinct neighbors belong to SELF.
- Review: Diagonal neighbors count. Encourages a sheltered king through the finish.

**CH001066/AN000666** — Win with at least one minor piece, with all surviving minor pieces defended.
- Example: `EX000668`. Category: Global board-state objective. Candidate: N19.
- Grammar: `CHALLENGE(AT_END(AND(GT(COUNT_MANS(SELF,MINOR),0),FORALL(p,MANS(SELF,MINOR),DEFENDED(p)))))`
- Scope: Winning position evaluated for SELF-owned units.
- Review: Keep survivors mutually supported or supported by other pieces. The nonempty guard makes loss of all minor pieces fail.

**CH001067/AN000667** — Capture on a dark square within your first ten moves, then capture on a light square.
- Example: `EX000669`. Category: Action objective or obligation. Candidate: N23.
- Grammar: `CHALLENGE(ACHIEVE(AND(EQ(ACTOR(T),SELF),CAPTURE(T),EQ(COLOR(TO(T)),LIGHT),EVER_OCCURRED(AND(EQ(ACTOR(T),SELF),LTE(TURN_NUMBER(T),20),CAPTURE(T),EQ(COLOR(TO(T)),DARK))))))`
- Scope: Current light-square capture and historical dark-square capture independently filter SELF.
- Review: Move ten includes both sides. The prerequisite is strictly earlier because a capture cannot land on both colors.

### Validation (10)

**CH000186/AN000592** — Every move you make must share a letter, or number, with the previous move.
- Example: `EX000594`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),DEFINED(PREVIOUS_TURN(T,OPP)),AND(NEQ(FILE(TO(T)),FILE(TO(PREVIOUS_TURN(T,OPP)))),NEQ(RANK(TO(T)),RANK(TO(PREVIOUS_TURN(T,OPP))))))))`
- Scope: Current SELF and previous OPP. Compare destination file or rank.
- Review: Prior opponent destination comparison; first move exempt.

**CH000189/AN000595** — Chess, but you have tunnel vision. You may only move the pieces, or pawns, that are currently within a 3 tile range from what your opponent just moved.
- Example: `EX000597`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),DEFINED(PREVIOUS_TURN(T,OPP)),GT(DISTANCE(FROM(T),TO(PREVIOUS_TURN(T,OPP))),3))))`
- Scope: Current SELF and previous OPP. Compare current origin to prior destination.
- Review: Prior opponent move limits own origin; may yield no legal move.

**CH001068/AN000668** — Win with a pawn on e4.
- Example: `EX000670`. Category: Global board-state objective. Candidate: V01.
- Grammar: `CHALLENGE(AT_END(EXISTS(p,MANS(SELF,PAWN),EQ(SQUARE(p),e4))))`
- Scope: Winning position evaluated for SELF-owned units.
- Review: Absolute square; harder for BLACK, review color balance.

**CH001069/AN000669** — You cannot castle until you've made a capture.
- Example: `EX000671`. Category: Action restriction. Candidate: V03.
- Grammar: `CHALLENGE(BEFORE(AND(EQ(ACTOR(T),SELF),CAPTURE(T)),AND(EQ(ACTOR(T),SELF),CASTLE(T))))`
- Scope: Each stage independently filters SELF.
- Review: Only order guarded; no castle required.

**CH001070/AN000670** — Castle by your sixth move.
- Example: `EX000672`. Category: Action objective or obligation. Candidate: V05.
- Grammar: `CHALLENGE(WITHIN(12,AND(EQ(ACTOR(T),SELF),CASTLE(T))))`
- Scope: Action predicate explicitly filters SELF.
- Review: Both colors get six opportunities from the standard start. Opponent pressure can prevent castling.

**CH001071/AN000671** — After each queen move, move a knight on one of your next three moves.
- Example: `EX000673`. Category: Action objective or obligation. Candidate: V06.
- Grammar: `CHALLENGE(WITHIN_AFTER(6,AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),QUEEN)),AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KNIGHT))))`
- Scope: SELF queen move triggers a SELF knight move deadline.
- Review: A winning queen move creates a pending obligation. Win using another piece.

**CH001072/AN000672** — Move your king at least once every twelve moves.
- Example: `EX000674`. Category: Action objective or obligation. Candidate: V07.
- Grammar: `CHALLENGE(EACH_BLOCK(24,ACHIEVE(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KING)))))`
- Scope: Action predicate explicitly filters SELF.
- Review: A numbered move includes both sides. The incomplete final block is exempt. Castling counts.

**CH001073/AN000673** — Whenever your opponent gives check, move your king on your next turn.
- Example: `EX000675`. Category: Action objective or obligation. Candidate: E07.
- Grammar: `CHALLENGE(WHEN(AND(EQ(ACTOR(T),OPP),CHECK(T)),AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KING))))`
- Scope: OPP check triggers next SELF king move.
- Review: Some checks can only be answered with another piece. An unresolved obligation fails.

**CH001074/AN000674** — Never have two of your knights on the same file.
- Example: `EX000676`. Category: Global board-state restriction. Candidate: V09.
- Grammar: `CHALLENGE(FORBID(EXISTS(n,MANS(SELF,KNIGHT),EXISTS(m,MANS(SELF,KNIGHT),AND(NEQ(SQUARE(n),SQUARE(m)),EQ(FILE(SQUARE(n)),FILE(SQUARE(m))))))))`
- Scope: Both actors’ post-move positions are sampled; affected units belong to SELF.
- Review: Distinct surviving knights include promoted knights.

**CH001075/AN000675** — Get a pawn to your seventh rank, but never promote to a queen.
- Example: `EX000677`. Category: Compound (multiple top-level rules). Candidate: V10.
- Grammar: `CHALLENGE(ACHIEVE(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),PAWN),GT(DELTA_RANK(T),0),OR(AND(EQ(RANK(TO(T)),7),EQ(RANK(FROM(T)),6)),AND(EQ(RANK(TO(T)),2),EQ(RANK(FROM(T)),3))))),FORBID(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),PAWN),EXISTS(q,MANS(SELF,QUEEN),EQ(SQUARE(q),TO(T))))))`
- Scope: Both action predicates filter SELF. The post-move queen used for promotion detection belongs to SELF.
- Review: Forward displacement selects rank six to seven for White or three to two for Black. The promotion restriction sees a pre-move pawn and a post-move friendly queen at its destination.

### Test (10)

**CH000192/AN000598** — Chess, but you move to dark squares on odd moves, or move to light squares on even moves.
- Example: `EX000600`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),OR(AND(EQ(MOD(PLAYER_TURN_NUMBER(T),2),1),NEQ(COLOR(TO(T)),DARK)),AND(EQ(MOD(PLAYER_TURN_NUMBER(T),2),0),NEQ(COLOR(TO(T)),LIGHT))))))`
- Scope: Action predicate explicitly filters SELF.
- Review: Move color alternation is strict; potential loss of mobility.

**CH000209/AN000615** — Chess, but the only piece, or pawn, you can take is the piece, or pawn, your opponent just moved.
- Example: `EX000617`. Category: Action restriction.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T),NOT(AND(DEFINED(PREVIOUS_TURN(T,OPP)),OR(EQ(TO(T),TO(PREVIOUS_TURN(T,OPP))),EN_PASSANT(T)))))))`
- Scope: Current SELF capture and previous OPP turn. Legal en passant captures that opponent’s just-moved pawn.
- Review: Special en-passant exception; verify intended target semantics.

**CH001076/AN000676** — Move a piece or pawn to b5 at least once.
- Example: `EX000678`. Category: Action objective or obligation. Candidate: E03.
- Grammar: `CHALLENGE(ACHIEVE(AND(EQ(ACTOR(T),SELF),EQ(TO(T),b5))))`
- Scope: Action predicate explicitly filters SELF.
- Review: Absolute square; availability differs by side.

**CH001077/AN000677** — Move your queen, then make a capture, in that order.
- Example: `EX000679`. Category: Action objective or obligation. Candidate: E05.
- Grammar: `CHALLENGE(SEQUENCE(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),QUEEN)),AND(EQ(ACTOR(T),SELF),CAPTURE(T))))`
- Scope: Each stage independently filters SELF.
- Review: Early captures fail; both events required.

**CH001078/AN000678** — Win while attacking an enemy rook.
- Example: `EX000680`. Category: Global board-state objective. Candidate: N21.
- Grammar: `CHALLENGE(AT_END(EXISTS(r,MANS(OPP,ROOK),ATTACKED(r))))`
- Scope: At SELF win, the attacked rook belongs to OPP and the attack is by SELF.
- Review: Requires an enemy rook to survive. The rook can be attacked by a pinned piece.

**CH001079/AN000679** — Give check at least once with a capture and once without capturing.
- Example: `EX000681`. Category: Action objective or obligation. Candidate: N20.
- Grammar: `CHALLENGE(AT_END(AND(EVER_OCCURRED(AND(EQ(ACTOR(T),SELF),CAPTURE(T),CHECK(T))),EVER_OCCURRED(AND(EQ(ACTOR(T),SELF),NOT(CAPTURE(T)),CHECK(T))))))`
- Scope: Both EVER_OCCURRED queries independently filter SELF, including the final move.
- Review: Both checks can occur at any point, including the mating move.

**CH000072-0001/AN000680** — If you move a piece other than a pawn from the kingside to the queenside, you lose.
- Example: `EX000682`. Category: Action restriction. Candidate: CH000072-SELF.
- Grammar: `CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),IN(TYPE(MAN(T)),PIECE),OR(EQ(FILE(FROM(T)),E),EQ(FILE(FROM(T)),F),EQ(FILE(FROM(T)),G),EQ(FILE(FROM(T)),H)),OR(EQ(FILE(TO(T)),A),EQ(FILE(TO(T)),B),EQ(FILE(TO(T)),C),EQ(FILE(TO(T)),D)))))`
- Scope: Action predicate explicitly filters SELF.
- Review: Pawn moves are exempt, including promotions. Files e–h and a–d are fixed for both colors.

**CH001080/AN000681** — At some point, have a pawn on the h-file while your opponent has no pawn on that file.
- Example: `EX000683`. Category: Global board-state objective. Candidate: N22.
- Grammar: `CHALLENGE(ACHIEVE(AND(EXISTS(p,MANS(SELF,PAWN),EQ(FILE(SQUARE(p)),H)),FORALL(o,MANS(OPP,PAWN),NEQ(FILE(SQUARE(o)),H)))))`
- Scope: Either side’s move may produce a SELF h-pawn with no OPP h-pawn.
- Review: The grammar requires the opposing h-file to be empty of enemy pawns.

**CH001081/AN000682** — Never have two of your bishops attacked at the same time.
- Example: `EX000684`. Category: Global board-state restriction. Candidate: E09.
- Grammar: `CHALLENGE(FORBID(EXISTS(b,MANS(SELF,BISHOP),EXISTS(c,MANS(SELF,BISHOP),AND(NEQ(SQUARE(b),SQUARE(c)),ATTACKED(b),ATTACKED(c))))))`
- Scope: Both actors’ post-move positions are sampled; affected units belong to SELF.
- Review: Opponent moves can expose simultaneous attacks. Exchanges can eliminate the risk.

**CH001082/AN000683** — Capture with a queen at least once, and win with a queen on one of the four central squares.
- Example: `EX000685`. Category: Compound (multiple top-level rules). Candidate: E10.
- Grammar: `CHALLENGE(ACHIEVE(AND(EQ(ACTOR(T),SELF),CAPTURE(T),EQ(TYPE(MAN(T)),QUEEN))),AT_END(EXISTS(q,MANS(SELF,QUEEN),OR(EQ(SQUARE(q),d4),EQ(SQUARE(q),e4),EQ(SQUARE(q),d5),EQ(SQUARE(q),e5)))))`
- Scope: SELF queen capture. Winning-board queen belongs to SELF.
- Review: Promoted queens count. The two conditions need not use the same queen.

## Coverage and verification

Counts are distinct challenges containing each construct. Top-level ACHIEVE excludes ACHIEVE nested under EACH_BLOCK. The separate ordinary-chess baseline contributes no constructs.

Training covers all 44 registered functions and every top-level family at least twice. N23 restores EVER_OCCURRED, TURN_NUMBER, LIGHT and DARK while COLOR remains in CH000079 as well. Training has five compounds after N12 becomes a single rule and N16 becomes a pair of objectives.

All 70 candidate grammars and the baseline passed the main parser, static validator and canonical serialization check. Each fits the 512 ASCII byte and eight top-level rule observation caps. There are 70 distinct roots and 70 distinct grammars. No held-out top-level rule exactly matches a component of a training compound.

N16 reward-machine probes used mirrored legal checking and quiet moves with the corresponding White and Black global indices. For both colors, checks on SELF moves 12 and 16 succeeded. An early SELF win, an OPP check on move 12, a SELF check on move 11 in place of move 12, and a quiet SELF move 16 each failed terminal finalization. These are event-level probes.

| Construct | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| FORBID (top-level) | 25 | 4 | 4 | 33 |
| ACHIEVE (top-level) | 7 | 1 | 3 | 11 |
| AT_END (top-level) | 10 | 1 | 3 | 14 |
| BEFORE (top-level) | 2 | 1 | 0 | 3 |
| SEQUENCE (top-level) | 2 | 0 | 1 | 3 |
| WHEN (top-level) | 2 | 1 | 0 | 3 |
| WITHIN (top-level) | 2 | 1 | 0 | 3 |
| WITHIN_AFTER (top-level) | 2 | 1 | 0 | 3 |
| EACH_BLOCK (top-level) | 2 | 1 | 0 | 3 |
| ACTOR | 33 | 8 | 7 | 48 |
| MAN | 17 | 4 | 3 | 24 |
| FROM | 4 | 2 | 1 | 7 |
| TO | 7 | 3 | 4 | 14 |
| CAPTURE | 11 | 1 | 4 | 16 |
| CHECK | 6 | 1 | 1 | 8 |
| CASTLE | 3 | 2 | 0 | 5 |
| CHECKMATE | 1 | 0 | 0 | 1 |
| EN_PASSANT | 1 | 0 | 1 | 2 |
| CAPTURED_TYPE | 3 | 0 | 0 | 3 |
| TURN_NUMBER | 1 | 0 | 0 | 1 |
| PLAYER_TURN_NUMBER | 3 | 0 | 1 | 4 |
| PREVIOUS_TURN | 4 | 2 | 1 | 7 |
| TYPE | 17 | 4 | 3 | 24 |
| FILE | 6 | 2 | 2 | 10 |
| RANK | 2 | 2 | 0 | 4 |
| COLOR | 2 | 0 | 1 | 3 |
| DISTANCE | 5 | 1 | 0 | 6 |
| DELTA_FILE | 2 | 0 | 0 | 2 |
| DELTA_RANK | 2 | 1 | 0 | 3 |
| AND | 39 | 9 | 9 | 57 |
| OR | 2 | 1 | 4 | 7 |
| NOT | 4 | 0 | 2 | 6 |
| EQ | 41 | 10 | 8 | 59 |
| NEQ | 4 | 2 | 3 | 9 |
| GT | 4 | 2 | 0 | 6 |
| LT | 3 | 0 | 0 | 3 |
| GTE | 7 | 0 | 0 | 7 |
| LTE | 3 | 0 | 0 | 3 |
| IN | 2 | 0 | 1 | 3 |
| ABS | 1 | 0 | 0 | 1 |
| ADD | 2 | 0 | 0 | 2 |
| SUB | 3 | 0 | 0 | 3 |
| MOD | 2 | 0 | 1 | 3 |
| DEFINED | 4 | 2 | 1 | 7 |
| MANS | 12 | 3 | 4 | 19 |
| COUNT_MANS | 9 | 0 | 0 | 9 |
| SQUARE | 8 | 3 | 3 | 14 |
| ATTACKED | 4 | 0 | 2 | 6 |
| DEFENDED | 4 | 0 | 0 | 4 |
| EVER_OCCURRED | 1 | 0 | 1 | 2 |
| COUNT_EVENTS | 1 | 0 | 0 | 1 |
| EXISTS | 11 | 3 | 4 | 18 |
| FORALL | 1 | 0 | 1 | 2 |
| T (symbol) | 33 | 8 | 7 | 48 |
| SELF (symbol) | 50 | 10 | 9 | 69 |
| OPP (symbol) | 9 | 3 | 3 | 15 |
| PAWN (symbol) | 10 | 2 | 1 | 13 |
| KNIGHT (symbol) | 9 | 2 | 0 | 11 |
| BISHOP (symbol) | 2 | 0 | 1 | 3 |
| ROOK (symbol) | 8 | 0 | 1 | 9 |
| QUEEN (symbol) | 6 | 2 | 2 | 10 |
| KING (symbol) | 3 | 2 | 0 | 5 |
| MINOR (symbol) | 3 | 0 | 0 | 3 |
| MAJOR (symbol) | 1 | 0 | 0 | 1 |
| PIECE (symbol) | 3 | 0 | 1 | 4 |
| ALL (symbol) | 1 | 0 | 0 | 1 |
| LIGHT (symbol) | 1 | 0 | 1 | 2 |
| DARK (symbol) | 1 | 0 | 1 | 2 |
| A (symbol) | 2 | 0 | 1 | 3 |
| B (symbol) | 1 | 0 | 1 | 2 |
| C (symbol) | 0 | 0 | 1 | 1 |
| D (symbol) | 1 | 0 | 1 | 2 |
| E (symbol) | 1 | 0 | 1 | 2 |
| F (symbol) | 0 | 0 | 1 | 1 |
| G (symbol) | 1 | 0 | 1 | 2 |
| H (symbol) | 0 | 0 | 2 | 2 |
| b5 | 0 | 0 | 1 | 1 |
| e4 | 0 | 1 | 1 | 2 |
| d4 | 0 | 0 | 1 | 1 |
| d5 | 0 | 0 | 1 | 1 |
| e5 | 0 | 0 | 1 | 1 |

## Remaining review

- The merged MCTS runtime enforces main's SEQUENCE completion semantics for P06, N01 and E05. Historical runs on the pre-merge agent branch could accept wins with incomplete sequences, so their results may differ under current evaluation.
- N10 depends on the opponent permitting en passant. E07 can demand an impossible reply, and CH000194 can fail on an opponent pawn move. N16 gives only two exact opportunities. Playability and success rates remain untested.
- P21’s position check can be evaded by moving the rook off the a-file; no rook on that file passes. ATTACKED and DEFENDED use geometric attack maps, including pinned attackers. Promoted pieces qualify whenever the post-move ownership and type match.
- V05 and N01 share castling, V09 and N08 share a file relationship involving knights but compare different pairs, and E09 shares ATTACKED with several training rules. These shared motifs warrant semantic review. Grammar and root checks alone cannot establish independence from historical corpora.
- Existing observation caps apply. Successful static checks establish representability within byte and rule budgets. Full historical predicates are evaluated by the monitor and may not be recoverable from the agent’s compressed observation.
