# Realistic challenge labels

AI-authored labels using the user's semantics. Machine checked; **not human-approved**.

159 unique texts; 153 attachment lines and 8 user-table rows covered.

The attachment's 134 eligible repository texts are included. Excluded/ineligible source matches are labeled only because the user explicitly supplied them in the attachment. Source files were not rewritten.

CH000111 in the repo is global (`Pawns cannot capture.`); USER:CH000111 is SELF-only (`Your pawns cannot capture.`). Odd destination ranks use OR comparisons because literal sets are not parsed.

## CH000001 — unsupported

If a piece or a pawn lands on d3, the video goes 3D. Then if a piece or a pawn lands on d2, the video goes 2D. Then if a piece or a pawn lands on d5, the game changes to 5D Chess with Multiverse Time Travel.

Requires external events, clocks, chat, drawing/actions, or altered game rules outside grammar v1.

Display changes are not loss predicates, and 5D chess changes standard legality. No FORBID approximation.

## CH000002 — unsupported

When your opponent's piece or pawn lands on a column, you must play a piece or a pawn on the same column.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000003 — translated

If a piece, not a pawn, lands on the a-file, you lose.

```text
CHALLENGE(FORBID(AND(IN(TYPE(MAN(T)),PIECE),EQ(FILE(TO(T)),A))))
```

22 distinguishing legal-move fixtures, including both colors/perspectives where applicable.

No actor guard: either player's non-pawn unit landing on file A causes SELF to lose.

## CH000005 — unsupported

Good evening Agent, this is an emergency. Our army has been fighting way over aggressively in our recent battles. Your mission, should you choose to accept it: you have to retreat a piece back to its starting position every time a capture happens. Good luck Agent.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000006 — unsupported

If a piece, not a pawn, lands on the g-file, you must clean your garbage.

Requires external events, clocks, chat, drawing/actions, or altered game rules outside grammar v1.

## CH000007 — unsupported

If my opponent blunders, you lose.

Requires engine analysis or an external move-quality classification outside grammar v1.

## CH000008 — ambiguous

If a piece, or a pawn, lands on a randomized file, you lose.

The randomized parameter, selection procedure, and when it changes must be supplied before translation.

## CH000009 — unsupported

You're hungry. Your pieces and pawns must capture at least one piece and one pawn each before they can check the enemy king.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000010 — unsupported

Chess, but you always have to move your pieces in a specific order: pawn, knight, bishop, rook, queen, and king.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000011 — ambiguous

Chess but your queen acts like a second king.

The trigger or operational meaning must be clarified before a faithful rule can be written.

## CH000012 — translated

Chess, but you can only capture with pawns.

```text
CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),IN(TYPE(MAN(T)),PIECE),CAPTURE(T))))
```

17 distinguishing legal-move fixtures, including both colors/perspectives where applicable.

Exact turn-local restriction; actor scope follows the complete source text.

## CH000013 — ambiguous

If a piece or a pawn is captured on an uneven numbered rank, you lose.

Clarify destination rank versus the captured unit's square; en passant makes these interpretations different.

Do not reuse the user's destination-rank example as the label for this captured-square wording.

## CH000014 — unsupported

If my opponent plays the best move, you lose.

Requires engine analysis or an external move-quality classification outside grammar v1.

## CH000015 — unsupported

If someone spends more than 20 seconds on a single move, you lose.

Requires external events, clocks, chat, drawing/actions, or altered game rules outside grammar v1.

## CH000016 — unsupported

Chess, but you have to alternate between moving a pawn and a piece.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000017 — unsupported

If neither player's pawn structure contains a tetris piece, you lose.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000018 — unsupported

If my opponent moves his queen on an even numbered move, you lose.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000019 — unsupported

You have to take any pieces or pawns when it is possible for you to do so.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

CHALLENGE(FORBID(NOT(CAPTURE(T)) would wrongly lose when no capture exists. Conditional forced captures need alternative-move queries.))

## CH000020 — unsupported

You have to move the same piece or pawn as your opponent did last move.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000021 — unsupported

If a blunder of a piece, not a pawn, is not a blunder to Stockfish, you lose.

Requires engine analysis or an external move-quality classification outside grammar v1.

## CH000022 — unsupported

If your piece, not pawn, is a knight's distance away from your opponent's same piece, you lose.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000023 — unsupported

If your queen is attacked, you lose. Also your queen must be beyond your pawn rank since move 2.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000024 — unsupported

If a piece, not a pawn, is not defended, you lose.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000025 — unsupported

You have to predict your opponent's move or else you lose. You have 4 predictions.

Requires external events, clocks, chat, drawing/actions, or altered game rules outside grammar v1.

## CH000026 — ambiguous

If a hanging piece, not pawn, is not free, you lose.

The trigger or operational meaning must be clarified before a faithful rule can be written.

## CH000027 — unsupported

If your opponent can't check your king starting from move 3, you lose.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000028 — ambiguous

You cannot capture a piece normally. It must be through some sort of tactic.

The trigger or operational meaning must be clarified before a faithful rule can be written.

## CH000029 — ambiguous

If your opponent moves a piece, not pawn, over the middle of the board, you lose.

The trigger or operational meaning must be clarified before a faithful rule can be written.

Define whether 'over the middle' means entering a half, crossing a boundary, or visiting a central region.

## CH000030 — unsupported

If my opponent can blunder a piece, not a pawn, you lose.

Requires engine analysis or an external move-quality classification outside grammar v1.

## CH000031 — unsupported

If you can't play the best move or a book move, you lose.

Requires engine analysis or an external move-quality classification outside grammar v1.

## CH000033 — ambiguous

If my opponent plays a very aggressive move, you lose.

The trigger or operational meaning must be clarified before a faithful rule can be written.

## CH000034 — unsupported

If your opponent gets a question mark from the engine, you answer a question from the comment section.

Requires engine analysis or an external move-quality classification outside grammar v1.

## CH000035 — unsupported

You have to extend the game to over 100 turns.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000036 — unsupported

If my opponent types in chat, you lose.

Requires external events, clocks, chat, drawing/actions, or altered game rules outside grammar v1.

## CH000037 — ambiguous

If you can't over analyze a move from your opponent, you lose.

The trigger or operational meaning must be clarified before a faithful rule can be written.

## CH000038 — unsupported

If a draw offer is accepted, you need to show your drawing skill. You must offer draw on every move.

Requires external events, clocks, chat, drawing/actions, or altered game rules outside grammar v1.

## CH000039 — translated

If you move your pawn or rook, you lose.

```text
CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),OR(EQ(TYPE(MAN(T)),PAWN),EQ(TYPE(MAN(T)),ROOK)))))
```

19 distinguishing legal-move fixtures, including both colors/perspectives where applicable.

Exact turn-local restriction; actor scope follows the complete source text.

## CH000041 — ambiguous

You randomize which piece or pawn you have to move.

The randomized parameter, selection procedure, and when it changes must be supplied before translation.

## CH000042 — unsupported

If your opponent plays a move that has never been played before, you lose.

Requires external events, clocks, chat, drawing/actions, or altered game rules outside grammar v1.

## CH000043 — unsupported

If your opponent pre-moves, you lose.

Requires external events, clocks, chat, drawing/actions, or altered game rules outside grammar v1.

## CH000044 — unsupported

If an equal trade of pieces, not pawns, happens, you lose.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000045 — unsupported

You have to move your king every time your opponent moves their queen. Also you cannot take their queen.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000046 — unsupported

If you can't tell whether a move is a book move, best, move, excellent move, or so on, you lose.

Requires engine analysis or an external move-quality classification outside grammar v1.

## CH000047 — unsupported

You can only capture if your opponent blunders.

Requires engine analysis or an external move-quality classification outside grammar v1.

## CH000048 — translated

If a piece, not a pawn, changes its square color, you lose.

```text
CHALLENGE(FORBID(AND(IN(TYPE(MAN(T)),PIECE),OR(NEQ(COLOR(FROM(T)),COLOR(TO(T))),AND(CASTLE(T),EQ(FILE(TO(T)),C))))))
```

21 distinguishing legal-move fixtures, including both colors/perspectives where applicable.

Only non-pawns, both actors. Queenside castling also changes the rook's square color (A->D), although the king keeps its color; that secondary movement is included. Kingside castling preserves both colors.

## CH000049 — unsupported

If a piece or pawn gets captured, identical pieces or pawns can't move any more.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000050 — translated

If a king moves, you lose. Castling doesn't count.

```text
CHALLENGE(FORBID(AND(EQ(TYPE(MAN(T)),KING),NOT(CASTLE(T)))))
```

18 distinguishing legal-move fixtures, including both colors/perspectives where applicable.

Exact turn-local restriction; actor scope follows the complete source text.

## CH000051 — unsupported

If a piece or pawn is attacked, it gets immobilized.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000052 — unsupported

You can only make 3 best moves.

Requires engine analysis or an external move-quality classification outside grammar v1.

## CH000053 — translated

If a pawn only moves one square in its first move, you lose.

```text
CHALLENGE(FORBID(AND(EQ(TYPE(MAN(T)),PAWN),EQ(DISTANCE(FROM(T),TO(T)),1),OR(AND(EQ(RANK(FROM(T)),2),EQ(RANK(TO(T)),3)),AND(EQ(RANK(FROM(T)),7),EQ(RANK(TO(T)),6))))))
```

18 distinguishing legal-move fixtures, including both colors/perspectives where applicable.

In standard chess, pawns cannot return to their initial rank. Direction-sensitive rank 2->3 or 7->6 identifies a one-square first move, including a first capture. Rank 7->8 White and 2->1 Black promotions are not first moves.

## CH000054 — ambiguous

If a piece, not pawn, is sacrificed, you lose.

The trigger or operational meaning must be clarified before a faithful rule can be written.

## CH000055 — ambiguous

If a move is not very aggressive, you lose.

The trigger or operational meaning must be clarified before a faithful rule can be written.

## CH000056 — unsupported

You need to teach your opponent how to enpassant.

Requires external events, clocks, chat, drawing/actions, or altered game rules outside grammar v1.

## CH000057 — translated

You can only move diagonally. Knights are fine.

```text
CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),NEQ(TYPE(MAN(T)),KNIGHT),NEQ(ABS(DELTA_FILE(T)),ABS(DELTA_RANK(T))))))
```

21 distinguishing legal-move fixtures, including both colors/perspectives where applicable.

Applies to SELF's pawns too; knights are the sole exception. Unlike the user's non-pawn-only diagonal example.

## CH000058 — unsupported

No one can move their queens, or eat their opponent's queen.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

The queen-capture clause needs victim information; do not silently translate only the queen-movement clause.

## CH000059 — unsupported

Each series of 8 moves has to be on a unique file.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000060 — unsupported

If two consecutive moves of one player are of the same vector, you lose.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000061 — translated

If a piece, or pawn, lands on b4, you go back in time (you lose).

```text
CHALLENGE(FORBID(EQ(TO(T),b4)))
```

17 distinguishing legal-move fixtures, including both colors/perspectives where applicable.

The explicit '(you lose)' makes time-travel wording flavor: the trigger is TO(T)=b4 for either actor.

## CH000062 — translated

If a piece, or pawn, lands on the G-file, you go to jail (you lose).

```text
CHALLENGE(FORBID(EQ(FILE(TO(T)),G)))
```

25 distinguishing legal-move fixtures, including both colors/perspectives where applicable.

The explicit '(you lose)' makes jail wording flavor: any unit of either actor landing on file G.

## CH000063 — unsupported

Once you develop a piece, not pawn, you must use that piece until it gets captured.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000064 — unsupported

On every second move, you must move the same piece, or pawn, you moved on the previous move.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000065 — unsupported

If a player makes a move that undoes their previous move, the video ends.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000066 — unsupported

When the opponent's piece or pawn moves, you must move any pieces or pawns which has the same or more value than it.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000067 — ambiguous

If my opponent follows my lead, you lose.

The trigger or operational meaning must be clarified before a faithful rule can be written.

## CH000068 — unsupported

You have to pre-move every 7th move.

Requires external events, clocks, chat, drawing/actions, or altered game rules outside grammar v1.

## CH000069 — translated

100 rated chess, but all captures have to be within 1 square radius. Diagonal counts.

```text
CHALLENGE(FORBID(AND(CAPTURE(T),GT(DISTANCE(FROM(T),TO(T)),1))))
```

18 distinguishing legal-move fixtures, including both colors/perspectives where applicable.

The rating is context. 'All captures' applies to either player; Chebyshev distance 1 includes diagonals and en passant.

## CH000070 — translated

If a piece, not a pawn, moves only 1 square, you lose.

```text
CHALLENGE(FORBID(AND(IN(TYPE(MAN(T)),PIECE),EQ(DISTANCE(FROM(T),TO(T)),1))))
```

21 distinguishing legal-move fixtures, including both colors/perspectives where applicable.

Exact turn-local restriction; actor scope follows the complete source text.

## CH000071 — unsupported

100 rated chess, but for every second your opponent spends, you spend 5.

Requires external events, clocks, chat, drawing/actions, or altered game rules outside grammar v1.

## CH000072 — translated

If a piece, not a pawn, moves from the king's side to the queen's side, you lose.

```text
CHALLENGE(FORBID(AND(IN(TYPE(MAN(T)),PIECE),OR(EQ(FILE(FROM(T)),E),EQ(FILE(FROM(T)),F),EQ(FILE(FROM(T)),G),EQ(FILE(FROM(T)),H)),OR(EQ(FILE(TO(T)),A),EQ(FILE(TO(T)),B),EQ(FILE(TO(T)),C),EQ(FILE(TO(T)),D)))))
```

21 distinguishing legal-move fixtures, including both colors/perspectives where applicable.

King's side is files E-H and queen's side A-D, for either player. Only E-H -> A-D moves by non-pawns are forbidden; reverse moves remain allowed.

## CH000073 — unsupported

If none of my pieces, and pawns, are attacked, I lose.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000074 — unsupported

Chess, but you play against bot. Also, you have to win without losing any material.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000075 — ambiguous

You use a random number generator for how many steps that your pieces, or pawns, have to move. Number between 1 and 5.

The randomized parameter, selection procedure, and when it changes must be supplied before translation.

## CH000076 — ambiguous

You can't move a piece, not pawn, until its brother is dead.

The trigger or operational meaning must be clarified before a faithful rule can be written.

## CH000078 — ambiguous

If the opponent makes an aggressive move, you play a passive move and vice-versa.

The trigger or operational meaning must be clarified before a faithful rule can be written.

## CH000079 — unsupported

You can only land your pieces, and pawns, on a different color square from where your opponent landed theirs.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000080 — unsupported

Chess, but you only have six hundred and ninety dollars, and you pay your soldiers for every moves. King: $0. Pawn: $10. Bishop: $30. Knight: $30. Rook: $50. Queen: $90.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000081 — ambiguous

If your opponent's queen is in front of their king, you lose.

The trigger or operational meaning must be clarified before a faithful rule can be written.

## CH000082 — unsupported

If a piece attacks three pieces or pawns at the same time, you lose.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000083 — unsupported

If someone loses the right to castle, you lose.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

CASTLE(T) is not a castling-rights predicate. Returning an already-moved rook to its initial square must not recreate rights.

## CH000084 — unsupported

If your opponent pieces, not pawns, see 20 squares or more, you lose.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000085 — unsupported

If the opponent rejects en passant, you lose. If possible, you must always offer an en passant.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000086 — unsupported

You must take if it is possible.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

Forcing captures only when possible requires comparison with other legal moves.

## CH000087 — unsupported

If stockfish thinks that the game is balanced (less than 1.0 advantage to either player), you lose.

Requires engine analysis or an external move-quality classification outside grammar v1.

## CH000088 — ambiguous

If someone lifts a rook, you show your muscles (lose).

The trigger or operational meaning must be clarified before a faithful rule can be written.

## CH000089 — unsupported

If a pawn dies, you lose.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000090 — unsupported

Chess, but you keep your king in the center (middle 4x4 squares).

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000091 — unsupported

If a piece, not pawn, dies, you have to draw it.

Requires external events, clocks, chat, drawing/actions, or altered game rules outside grammar v1.

## CH000092 — unsupported

You don't check until your opponent is catled, and you don't checkmate until all of their pieces are captured.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000093 — unsupported

If a queen lands on the A file, you do a QnA. For example, Qa6 means doing a QnA with 6 questions.

Requires external events, clocks, chat, drawing/actions, or altered game rules outside grammar v1.

## CH000094 — translated

If someone moves a bishop, you draw an elephant (lose).

```text
CHALLENGE(FORBID(EQ(TYPE(MAN(T)),BISHOP)))
```

17 distinguishing legal-move fixtures, including both colors/perspectives where applicable.

The explicit '(lose)' is executable: either player's bishop move triggers SELF's loss.

## CH000095 — unsupported

You must tell your opponent when he blunders and let him keep that piece.

Requires engine analysis or an external move-quality classification outside grammar v1.

## CH000096 — unsupported

If stockfish sees a 1.0 material advantage, you go fishing (lose).

Requires engine analysis or an external move-quality classification outside grammar v1.

## CH000097 — unsupported

Chess, but you have to take a pawn first, then you can take knights, then you can take bishops, continuing with rooks, queens, and finally checkmate.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000098 — unsupported

You can only move your king. Challenge starts on move 2.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000099 — translated

If a queen moves further than 1 square, you lose.

```text
CHALLENGE(FORBID(AND(EQ(TYPE(MAN(T)),QUEEN),GT(DISTANCE(FROM(T),TO(T)),1))))
```

18 distinguishing legal-move fixtures, including both colors/perspectives where applicable.

Exact turn-local restriction; actor scope follows the complete source text.

## CH000100 — unsupported

Your opponent has to have a missed win, before you can win.

Requires engine analysis or an external move-quality classification outside grammar v1.

## CH000101 — translated

Pacifist challenge: you cannot check or capture.

```text
CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),OR(CHECK(T),CAPTURE(T)))))
```

22 distinguishing legal-move fixtures, including both colors/perspectives where applicable.

Exact turn-local restriction; actor scope follows the complete source text.

## CH000102 — unsupported

If anyone has a missed win, you lose.

Requires engine analysis or an external move-quality classification outside grammar v1.

## CH000103 — unsupported

Xmas special: you give away any pieces (not pawns), when possible, but if the opponent doesn't take it, you lose.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000104 — unsupported

If the same piece, or pawn, captures twice, you lose.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000105 — unsupported

Chess but, you can only move pawns until you are checked. Additionally, you have to move pawns 2 squares forward on their first move.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000106 — translated

If a piece, or pawn, let's their king down (gets captured with Check), Risk Astley sings "Never Gonna Let you Down" (you lose).

```text
CHALLENGE(FORBID(AND(CAPTURE(T),CHECK(T))))
```

21 distinguishing legal-move fixtures, including both colors/perspectives where applicable.

A legal capture that gives check triggers the loss, including en passant discovered checks and capture-promotions.

## CH000107 — ambiguous

If a pawn is stopped, you lose.

The trigger or operational meaning must be clarified before a faithful rule can be written.

## CH000108 — unsupported

New year chess: you give away 2 pawns, 0 rooks, 2 bishops, and 2 knights, but if the opponent refuses you lose.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000109 — unsupported

If a rook can move, you lose.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000110 — unsupported

If your king is in check and cannot move out of check, you lose.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000111 — translated

Pawns cannot capture.

```text
CHALLENGE(FORBID(AND(EQ(TYPE(MAN(T)),PAWN),CAPTURE(T))))
```

19 distinguishing legal-move fixtures, including both colors/perspectives where applicable.

Canonical repo/attachment wording is global. The user's 'Your pawns' variant is a separate SELF-only example.

## CH000112 — ambiguous

If a bishop goes to a long diagonal, you lose.

The trigger or operational meaning must be clarified before a faithful rule can be written.

## CH000114 — ambiguous

Neither woman can kill, unless their man is next to them.

The trigger or operational meaning must be clarified before a faithful rule can be written.

## CH000115 — unsupported

If a piece, not pawn, doesn't protect anything, you lose.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000116 — unsupported

Chess, but every time a bishUP moves, you move your king up. You cannot take your opponent's bishops.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000117 — unsupported

The pieces, not pawns, can only make the longest available move in that direction.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000118 — unsupported

Checks are forced.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

CHALLENGE(FORBID(NOT(CHECK(T)) would incorrectly require check even when no checking move exists.))

## CH000119 — unsupported

If a kind of piece goes extinct for one side, you lose.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000120 — unsupported

All pieces, and pawns, must be adjacent all the time. The first move doesn't count.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000121 — ambiguous

If your opponent sacrifices a knight or a bishop, you lose.

The trigger or operational meaning must be clarified before a faithful rule can be written.

## CH000122 — unsupported

If something attacks a knight, you lose.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000123 — unsupported

Every time your opponent blunders a piece, not pawn, you counter-blunder back with the same valued piece.

Requires engine analysis or an external move-quality classification outside grammar v1.

## CH000124 — unsupported

Your king is riding your opponent's horses. If they go up, your king will go up. If they go down, your king will go down.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000125 — unsupported

Chess, but your queen is always in the center (middle 4x4 squares). Challenge starts on move 2.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000126 — unsupported

Chess, but your opponent's pawns caught covid. If a piece, or pawn, is next to a pawn, it can't move anymore.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000127 — unsupported

If your opponent moves a piece or pawn twice in a row, you lose.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000128 — unsupported

You can't take the unprotected pieces and pawns.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000129 — unsupported

You and your opponent cannot capture a piece, or pawn, with the same kind of piece, or pawn.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000130 — unsupported

Your queen is blind: make sure she doesn't see any of your opponent's pieces, or pawns.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000131 — unsupported

You have to do en passant every 10 moves.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000132 — unsupported

If your pawn can move, it has to.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000133 — unsupported

IF a piece or pawn captures a piece of higher value, you lose.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000134 — unsupported

Chess, but queens are always protected. You cannot take your opponent's queen, or lose your own queen.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000135 — unsupported

Every third move has to be a blunder, according to Stockfish.

Requires engine analysis or an external move-quality classification outside grammar v1.

## CH000136 — unsupported

If any piece or pawn is attacked from its back, you lose.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000137 — unsupported

You blunder your queen every time your opponent blunders a piece, not pawn.

Requires engine analysis or an external move-quality classification outside grammar v1.

## CH000138 — unsupported

If you can blunder a pawn, you have to.

Requires engine analysis or an external move-quality classification outside grammar v1.

## CH000139 — unsupported

If your opponent moves a piece, you move a pawn, and vice versa.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000140 — unsupported

You can't capture a piece (not pawn) the turn after it moves.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000141 — unsupported

You cannot capture a piece, or pawn, unless it has captured a piece, or pawn, of yours.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000142 — unsupported

Valentine chess, if you can feed your opponent's queen with a piece, or pawn, you have to. You cannot take your opponent's queen.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000143 — unsupported

You cannot checkmate until your king visits all four corners of the board.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000144 — unsupported

Chess, but open files and half-open files paralyze any pieces, and pawns, on that same file.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000145 — unsupported

The enemy queen is an ice queen. All of your pieces, or pawns, in the line of sight of the queen cannot move.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000146 — unsupported

Your king is a commander. You can only move something if your king can see it.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000148 — unsupported

Your queen has to stay next to an opponent's piece. Not pawn. Mission starts on move 5.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000149 — unsupported

If a protected piece, not pawn, dies, all of its protectors also have to die, as soon as possible. Only applies to your own pieces.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000151 — unsupported

If a queen is forked, the challenge is forked (you lose).

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000152 — unsupported

You do not let your opponent enter your half of the board.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

A general SELF-relative half-board/occupancy rule needs a player-color or board-perspective predicate. Do not assume SELF is White or substitute a weaker crossing-only interpretation.

## CH000153 — unsupported

You must stat ein chat what your next move will be before taking your current move.

Requires external events, clocks, chat, drawing/actions, or altered game rules outside grammar v1.

## CH000154 — unsupported

If your opponent blunders a piece, not pawn, you have to undo your last move. Does not apply to the king.

Requires engine analysis or an external move-quality classification outside grammar v1.

## CH000155 — unsupported

Any of your pieces, or pawns, who capture an enemy piece, or pawn, become heroes. If a hero dies, you lose.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000156 — translated

Chess, but centralized pieces or pawns must not get out (16 squares).

```text
CHALLENGE(FORBID(AND(AND(OR(EQ(FILE(FROM(T)),C),EQ(FILE(FROM(T)),D),EQ(FILE(FROM(T)),E),EQ(FILE(FROM(T)),F)),GTE(RANK(FROM(T)),3),LTE(RANK(FROM(T)),6)),NOT(AND(OR(EQ(FILE(TO(T)),C),EQ(FILE(TO(T)),D),EQ(FILE(TO(T)),E),EQ(FILE(TO(T)),F)),GTE(RANK(TO(T)),3),LTE(RANK(TO(T)),6))))))
```

22 distinguishing legal-move fixtures, including both colors/perspectives where applicable.

Centralized means currently in the middle 4x4 (files C-F, ranks 3-6). A move from inside to outside loses; a move entering the region is allowed. No persistent identity predicate is needed for this boundary condition.

## CH000157 — unsupported

Bishops must never see the same square.

Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1.

## CH000158 — unsupported

You haev to move your piece, not pawn, 3 times before moving another one, not pawn.

Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1.

## CH000159 — unsupported

You have to blunder every piece, not pawn, at least once, for the true 100-elo experience.

Requires engine analysis or an external move-quality classification outside grammar v1.

## CH000160 — unsupported

If you can blunder any checkmate, you have to. You must play the Hyper Bongcloud opening.

Requires engine analysis or an external move-quality classification outside grammar v1.

## USER:CH000012 — translated

Only capture with pawns.

```text
CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),IN(TYPE(MAN(T)),PIECE),CAPTURE(T))))
```

17 distinguishing legal-move fixtures, including both colors/perspectives where applicable.

User-provided semantics; AI checked. User's Pending flags were not converted into human approval. PIECE membership excludes pawns and includes kings; equivalent to non-pawn captures for legal standard moves.

## USER:CH000101 — translated

Pacifist: cannot check or capture.

```text
CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),OR(CHECK(T),CAPTURE(T)))))
```

22 distinguishing legal-move fixtures, including both colors/perspectives where applicable.

User-provided semantics; AI checked. User's Pending flags were not converted into human approval.

## USER:CH000111 — translated

Your pawns cannot capture.

```text
CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),PAWN),CAPTURE(T))))
```

18 distinguishing legal-move fixtures, including both colors/perspectives where applicable.

User-provided semantics; AI checked. User's Pending flags were not converted into human approval. SELF-only; distinct from canonical CH000111's global wording.

## USER:MO000001 — translated

Your pieces cannot land on the a-file.

```text
CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),IN(TYPE(MAN(T)),PIECE),EQ(FILE(TO(T)),A))))
```

20 distinguishing legal-move fixtures, including both colors/perspectives where applicable.

User-provided semantics; AI checked. User's Pending flags were not converted into human approval.

## USER:MO000003 — translated

Your pieces can only move diagonally.

```text
CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),IN(TYPE(MAN(T)),PIECE),NEQ(ABS(DELTA_FILE(T)),ABS(DELTA_RANK(T))))))
```

20 distinguishing legal-move fixtures, including both colors/perspectives where applicable.

User-provided semantics; AI checked. User's Pending flags were not converted into human approval.

## USER:MO000004 — translated

You cannot capture on odd-numbered ranks.

```text
CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T),OR(EQ(RANK(TO(T)),1),EQ(RANK(TO(T)),3),EQ(RANK(TO(T)),5),EQ(RANK(TO(T)),7)))))
```

21 distinguishing legal-move fixtures, including both colors/perspectives where applicable.

User-provided semantics; AI checked. User's Pending flags were not converted into human approval. Literal rank set expanded into OR of four EQ predicates; destination rank interpretation.
