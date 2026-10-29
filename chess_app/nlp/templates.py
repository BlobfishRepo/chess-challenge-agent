"""Conservative full-sentence template baseline. Never drop unmatched clauses."""

from __future__ import annotations

import re

from chess_app.nlp.contracts import TranslationResult, normalize_text


def _result(condition: str, actor: str | None = "SELF") -> TranslationResult:
    if actor:
        condition = f"AND(EQ(ACTOR(T),{actor}),{condition})"
    return TranslationResult("translated", ("CHALLENGE(FORBID(" + condition + "))",))


def _type(name: str) -> str:
    name = name.removesuffix("s")
    return {"pawn": "PAWN", "knight": "KNIGHT", "bishop": "BISHOP", "rook": "ROOK",
            "queen": "QUEEN", "king": "KING"}[name]


class TemplateTranslator:
    """Interpretable lower baseline; not a general natural-language model."""

    def translate(self, text: str) -> TranslationResult:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Challenge text cannot be blank")
        value = normalize_text(text).rstrip(".! ")
        value = re.sub(r"^chess,? but\s+", "", value)
        value = re.sub(r"^pacifist(?: challenge)?:\s*", "", value)
        value = re.sub(r"^neither player's (\w+) may capture$", r"neither player's \1 cannot capture", value)
        if re.search(r"\b(previous|last move|twice|every second|before move|after move|until|already|keep both|blunders?|stockfish)\b", value):
            return TranslationResult("unsupported", reason="Requires history, objectives, board-state predicates, or engine analysis outside grammar v1.")
        if value in {"you cannot check or capture", "you may not check or capture", "you cannot capture or give check"}:
            return _result("OR(CHECK(T),CAPTURE(T))")
        match = re.fullmatch(r"(you|your opponent|either player) (?:cannot|may not|must not) (capture|give check|castle)", value)
        if match:
            actor = {"you": "SELF", "your opponent": "OPP", "either player": None}[match[1]]
            return _result({"capture": "CAPTURE(T)", "give check": "CHECK(T)", "castle": "CASTLE(T)"}[match[2]], actor)
        match = re.fullmatch(r"(your|my|your opponent's|neither player's|both players') (pawns|knights|bishops|rooks|queens|kings) (?:cannot|may not|must not) (capture|move)", value)
        if match:
            actor = {"your": "SELF", "my": "SELF", "your opponent's": "OPP", "neither player's": None, "both players'": None}[match[1]]
            condition = f"EQ(TYPE(MAN(T)),{_type(match[2])})"
            if match[3] == "capture":
                condition = f"AND({condition},CAPTURE(T))"
            return _result(condition, actor)
        if value == "pawns cannot capture":
            return _result("AND(EQ(TYPE(MAN(T)),PAWN),CAPTURE(T))", None)
        if value in {"you cannot capture with pawns", "you may not capture with a pawn", "pawn captures are forbidden for you"}:
            return _result("AND(EQ(TYPE(MAN(T)),PAWN),CAPTURE(T))")
        if value in {"only capture with pawns", "you can only capture with pawns", "you may capture only with pawns", "only your pawns may capture"}:
            return _result("AND(NEQ(TYPE(MAN(T)),PAWN),CAPTURE(T))")
        match = re.fullmatch(r"(?:do not|don't|you cannot|you may not) move (?:your |a |any )?(pawn|knight|bishop|rook|queen|king)", value)
        if match:
            return _result(f"EQ(TYPE(MAN(T)),{_type(match[1])})")
        if value in {"you cannot move your pawn or rook", "if you move your pawn or rook, you lose", "your pawns and rooks cannot move"}:
            return _result("OR(EQ(TYPE(MAN(T)),PAWN),EQ(TYPE(MAN(T)),ROOK))")
        match = re.fullmatch(r"your pieces (?:cannot|may not) land on the ([a-h])-file", value)
        if match:
            return _result(f"AND(IN(TYPE(MAN(T)),PIECE),EQ(FILE(TO(T)),{match[1].upper()}))")
        if value in {"your pieces can only move diagonally", "your pieces must move diagonally"}:
            return _result("AND(IN(TYPE(MAN(T)),PIECE),NEQ(ABS(DELTA_FILE(T)),ABS(DELTA_RANK(T))))")
        if value in {"if a king moves, you lose. castling doesn't count", "neither king may move except when castling"}:
            return _result("AND(EQ(TYPE(MAN(T)),KING),NOT(CASTLE(T)))", None)
        match = re.fullmatch(r"if a queen moves (?:further|farther|more) than (\d+) square[s]?, you lose", value)
        if match:
            return _result(f"AND(EQ(TYPE(MAN(T)),QUEEN),GT(DISTANCE(FROM(T),TO(T)),{int(match[1])}))", None)
        if value in {"you cannot capture on odd-numbered ranks", "you may not capture on odd ranks"}:
            ranks = ",".join(f"EQ(RANK(TO(T)),{rank})" for rank in (1, 3, 5, 7))
            return _result(f"AND(CAPTURE(T),OR({ranks}))")
        return TranslationResult("ambiguous", reason="No complete baseline pattern matched. Clarify or annotate the full challenge; no partial rule was emitted.")
