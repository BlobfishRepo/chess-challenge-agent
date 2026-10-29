"""Developer-authored starter references, separate from collected human labels."""

from __future__ import annotations

import chess

from chess_app.nlp.contracts import TranslationResult, text_hash


def fixture(fen: str, move: str, violated: bool, self_color: str = "white") -> dict:
    return {"fen": fen, "move": move, "self_color": self_color, "violated": violated}


START = chess.STARTING_FEN
PAWN_CAPTURE = "4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1"
KNIGHT_CAPTURE = "4k3/8/8/3p4/5N2/8/8/4K3 w - - 0 1"
QUEEN = "4k3/8/8/8/3Q4/8/8/4K3 w - - 0 1"
ROOK = "4k3/8/8/8/3R4/8/8/4K3 w - - 0 1"
CASTLE = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
CHECK = "4k3/8/8/8/8/8/3R4/4K3 w - - 0 1"
EP = "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1"


def _mirrored(case: dict) -> dict:
    board = chess.Board(case["fen"]).mirror()
    move = chess.Move.from_uci(case["move"])
    reflected = chess.Move(chess.square_mirror(move.from_square), chess.square_mirror(move.to_square), promotion=move.promotion)
    return fixture(board.fen(), reflected.uci(), case["violated"],
                   "black" if case["self_color"] == "white" else "white")


def seed_examples() -> list[dict]:
    """All expected fixture labels are explicit; none are inferred by the evaluator."""
    cases: list[tuple[str, list[str], str, list[dict]]] = [
        ("self_pawn_captures", ["Your pawns cannot capture.", "You cannot capture with pawns.", "Pawn captures are forbidden for you."],
         "AND(EQ(ACTOR(T),SELF),AND(EQ(TYPE(MAN(T)),PAWN),CAPTURE(T)))",
         [fixture(START, "e2e4", False), fixture(PAWN_CAPTURE, "e4d5", True),
          fixture(KNIGHT_CAPTURE, "f4d5", False), fixture(PAWN_CAPTURE, "e4d5", False, "black"),
          fixture(EP, "e5d6", True), fixture("4k2r/6P1/8/8/8/8/8/4K3 w - - 0 1", "g7h8q", True)]),
        ("pawn_captures_only", ["Only capture with pawns.", "You can only capture with pawns.", "Only your pawns may capture."],
         "AND(EQ(ACTOR(T),SELF),AND(NEQ(TYPE(MAN(T)),PAWN),CAPTURE(T)))",
         [fixture(START, "g1f3", False), fixture(PAWN_CAPTURE, "e4d5", False),
          fixture(KNIGHT_CAPTURE, "f4d5", True), fixture(KNIGHT_CAPTURE, "f4d5", False, "black")]),
        ("pieces_a_file", ["Your pieces cannot land on the a-file.", "Your pieces may not land on the a-file."],
         "AND(EQ(ACTOR(T),SELF),AND(IN(TYPE(MAN(T)),PIECE),EQ(FILE(TO(T)),A)))",
         [fixture(ROOK, "d4a4", True), fixture(ROOK, "d4b4", False),
          fixture(START, "a2a3", False), fixture(ROOK, "d4a4", False, "black")]),
        ("queen_distance", ["If a queen moves further than 1 square, you lose.", "If a queen moves more than 1 square, you lose."],
         "AND(EQ(TYPE(MAN(T)),QUEEN),GT(DISTANCE(FROM(T),TO(T)),1))",
         [fixture(QUEEN, "d4d5", False), fixture(QUEEN, "d4d6", True), fixture(QUEEN, "d4f6", True, "black")]),
        ("piece_diagonals", ["Your pieces can only move diagonally.", "Your pieces must move diagonally."],
         "AND(EQ(ACTOR(T),SELF),AND(IN(TYPE(MAN(T)),PIECE),NEQ(ABS(DELTA_FILE(T)),ABS(DELTA_RANK(T)))))",
         [fixture(QUEEN, "d4e5", False), fixture(QUEEN, "d4d5", True),
          fixture(START, "e2e4", False), fixture(START, "g1f3", True)]),
        ("king_castle_exception", ["If a king moves, you lose. Castling doesn't count.", "Neither king may move except when castling."],
         "AND(EQ(TYPE(MAN(T)),KING),NOT(CASTLE(T)))",
         [fixture(CASTLE, "e1g1", False), fixture(CASTLE, "e1f1", True), fixture(CASTLE, "e1f1", True, "black")]),
        ("odd_rank_capture", ["You cannot capture on odd-numbered ranks.", "You may not capture on odd ranks."],
         "AND(EQ(ACTOR(T),SELF),AND(CAPTURE(T),OR(EQ(RANK(TO(T)),1),EQ(RANK(TO(T)),3),EQ(RANK(TO(T)),5),EQ(RANK(TO(T)),7))))",
         [fixture(PAWN_CAPTURE, "e4d5", True), fixture(EP, "e5d6", False),
          fixture("4k3/8/8/8/3p4/4P3/8/4K3 w - - 0 1", "e3d4", False), fixture(START, "g1f3", False)]),
        ("pacifist", ["Pacifist: you cannot check or capture.", "You cannot capture or give check.", "You may not check or capture."],
         "AND(EQ(ACTOR(T),SELF),OR(CHECK(T),CAPTURE(T)))",
         [fixture(CHECK, "d2e2", True), fixture(CHECK, "d2d3", False),
          fixture(PAWN_CAPTURE, "e4d5", True), fixture(CHECK, "d2e2", False, "black")]),
        ("no_queen", ["Do not move your queen.", "Your queens cannot move.", "You may not move your queen."],
         "AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),QUEEN))",
         [fixture(QUEEN, "d4d5", True), fixture(START, "e2e4", False), fixture(QUEEN, "d4d5", False, "black")]),
        ("no_castling", ["You cannot castle.", "You may not castle.", "You must not castle."],
         "AND(EQ(ACTOR(T),SELF),CASTLE(T))",
         [fixture(CASTLE, "e1g1", True), fixture(CASTLE, "e1f1", False), fixture(CASTLE, "e1g1", False, "black")]),
        ("no_captures", ["You cannot capture.", "You may not capture.", "You must not capture."],
         "AND(EQ(ACTOR(T),SELF),CAPTURE(T))",
         [fixture(PAWN_CAPTURE, "e4d5", True), fixture(START, "e2e4", False), fixture(PAWN_CAPTURE, "e4d5", False, "black")]),
        ("opponent_pawn_captures", ["Your opponent's pawns cannot capture.", "Your opponent's pawns may not capture."],
         "AND(EQ(ACTOR(T),OPP),AND(EQ(TYPE(MAN(T)),PAWN),CAPTURE(T)))",
         [fixture(PAWN_CAPTURE, "e4d5", True, "black"), fixture(PAWN_CAPTURE, "e4d5", False), fixture(START, "e2e4", False, "black")]),
        ("both_pawn_captures", ["Neither player's pawns may capture.", "Both players' pawns cannot capture.", "Pawns cannot capture."],
         "AND(EQ(TYPE(MAN(T)),PAWN),CAPTURE(T))",
         [fixture(PAWN_CAPTURE, "e4d5", True), fixture(PAWN_CAPTURE, "e4d5", True, "black"), fixture(START, "e2e4", False)]),
        ("no_pawn_or_rook", ["If you move your pawn or rook, you lose.", "Your pawns and rooks cannot move."],
         "AND(EQ(ACTOR(T),SELF),OR(EQ(TYPE(MAN(T)),PAWN),EQ(TYPE(MAN(T)),ROOK)))",
         [fixture(START, "e2e4", True), fixture(ROOK, "d4d5", True), fixture(START, "g1f3", False)]),
        ("opponent_no_check", ["Your opponent cannot give check.", "Your opponent may not give check."],
         "AND(EQ(ACTOR(T),OPP),CHECK(T))",
         [fixture(CHECK, "d2e2", True, "black"), fixture(CHECK, "d2e2", False), fixture(CHECK, "d2d3", False, "black")]),
    ]
    examples = []
    for group, texts, condition, fixtures in cases:
        # Rank parity is absolute: mirroring rank 5 gives rank 4, reversing that label.
        if group != "odd_rank_capture":
            fixtures = fixtures + [_mirrored(case) for case in fixtures]
        result = TranslationResult("translated", ("CHALLENGE(FORBID(" + condition + "))",))
        examples.extend(_example(group, index, text, result, fixtures) for index, text in enumerate(texts))
    rejections = [
        ("history", "unsupported", ["Match your opponent's last move distance.", "Move the same piece twice."], "Requires turn history outside grammar v1."),
        ("objective", "unsupported", ["Reach the back rank before move 20.", "Keep both bishops alive."], "Requires temporal objectives or board-state predicates outside grammar v1."),
        ("engine", "unsupported", ["If my opponent blunders, you lose.", "Never blunder according to Stockfish."], "Requires engine analysis outside grammar v1."),
        ("unclear", "ambiguous", ["Play nicely.", "Your queen acts like a second king."], "The requested restriction is not defined precisely."),
        ("unclear_safety", "ambiguous", ["Only make safe captures.", "Do not play too aggressively."], "Safe or aggressive requires a precise operational definition."),
        ("unclear_reference", "ambiguous", ["Do not move that piece.", "You may move only there."], "The referenced unit or destination is unspecified."),
    ]
    for group, status, texts, reason in rejections:
        examples.extend(_example(group, index, text, TranslationResult(status, reason=reason), []) for index, text in enumerate(texts))
    return examples


def _example(group: str, index: int, text: str, result: TranslationResult, fixtures: list[dict]) -> dict:
    return {"example_id": f"seed:{group}:{index}", "group_id": group,
            "text": text, "text_sha256": text_hash(text), "provenance": "developer_seed",
            "review_status": "reference", "reviewer": None, "target": result.to_dict(), "fixtures": fixtures}
