"""Versioned, explicitly AI-authored labels for the user's realistic corpus.

No model predictions are used as labels. Executable references are checked
against a separately implemented chess predicate; unsupported and unclear
sentences retain their complete text and a capability/clarification label.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import chess

from chess_app.grammar import EvaluationContext, evaluate_challenge
from chess_app.nlp.benchmark import seed_examples
from chess_app.nlp.contracts import (GRAMMAR_VERSION, PIPELINE_VERSION, TranslationResult,
                                     meaning_key, normalize_text, text_hash)
from chess_app.nlp.dataset import eligible, source_records, validate_example
from chess_app.nlp.io import new_directory, write_json
from chess_app.nlp.paths import ORIGINAL_CHALLENGES


# Each source ID was read in full; these are curation decisions, not a keyword
# classifier. Missing/overlapping decisions stop corpus creation.
SOURCE_RULES = {
    3: "global_pieces_a_file", 12: "pawn_captures_only", 39: "no_pawn_or_rook",
    48: "global_piece_color_change", 50: "king_castle_exception",
    53: "global_first_pawn_single", 57: "self_diagonal_except_knights",
    61: "global_b4", 62: "global_g_file", 69: "global_capture_radius_one",
    70: "global_piece_distance_one", 72: "global_kingside_to_queenside",
    94: "global_bishop_moves", 99: "queen_distance", 101: "pacifist",
    106: "global_capture_check", 111: "both_pawn_captures", 156: "global_center_exit",
}

REASONS = {
    "engine": ("unsupported", "Requires engine analysis or an external move-quality classification outside grammar v1."),
    "history": ("unsupported", "Requires turn history, counters, persistent unit identity, or a temporal objective outside grammar v1."),
    "board": ("unsupported", "Requires board-wide queries, captured-unit information, or comparisons with alternative legal moves outside grammar v1."),
    "external": ("unsupported", "Requires external events, clocks, chat, drawing/actions, or altered game rules outside grammar v1."),
    "unclear": ("ambiguous", "The trigger or operational meaning must be clarified before a faithful rule can be written."),
    "random": ("ambiguous", "The randomized parameter, selection procedure, and when it changes must be supplied before translation."),
    "capture_rank": ("ambiguous", "Clarify destination rank versus the captured unit's square; en passant makes these interpretations different."),
}

SOURCE_CATEGORIES = {
    "engine": "7 14 21 30 31 34 46 47 52 87 95 96 100 102 123 135 137 138 154 159 160",
    "history": "2 5 9 10 16 18 20 35 44 45 49 59 60 63 64 65 66 79 80 92 97 98 103 104 105 108 116 120 124 125 127 129 131 139 140 141 143 148 149 155 158",
    "board": "17 19 22 23 24 27 51 58 73 74 82 83 84 85 86 89 90 109 110 115 117 118 119 122 126 128 130 132 133 134 136 142 144 145 146 151 152 157",
    "external": "1 6 15 25 36 38 42 43 56 68 71 91 93 153",
    "unclear": "11 26 28 29 33 37 54 55 67 76 78 81 88 107 112 114 121",
    "random": "8 41 75",
    "capture_rank": "13",
}

NOTES = {
    1: "Display changes are not loss predicates, and 5D chess changes standard legality. No FORBID approximation.",
    3: "No actor guard: either player's non-pawn unit landing on file A causes SELF to lose.",
    13: "Do not reuse the user's destination-rank example as the label for this captured-square wording.",
    19: "CHALLENGE(FORBID(NOT(CAPTURE(T)) would wrongly lose when no capture exists. Conditional forced captures need alternative-move queries.))",
    29: "Define whether 'over the middle' means entering a half, crossing a boundary, or visiting a central region.",
    48: "Only non-pawns, both actors. Queenside castling also changes the rook's square color (A->D), although the king keeps its color; that secondary movement is included. Kingside castling preserves both colors.",
    53: "In standard chess, pawns cannot return to their initial rank. Direction-sensitive rank 2->3 or 7->6 identifies a one-square first move, including a first capture. Rank 7->8 White and 2->1 Black promotions are not first moves.",
    57: "Applies to SELF's pawns too; knights are the sole exception. Unlike the user's non-pawn-only diagonal example.",
    58: "The queen-capture clause needs victim information; do not silently translate only the queen-movement clause.",
    61: "The explicit '(you lose)' makes time-travel wording flavor: the trigger is TO(T)=b4 for either actor.",
    62: "The explicit '(you lose)' makes jail wording flavor: any unit of either actor landing on file G.",
    69: "The rating is context. 'All captures' applies to either player; Chebyshev distance 1 includes diagonals and en passant.",
    72: "King's side is files E-H and queen's side A-D, for either player. Only E-H -> A-D moves by non-pawns are forbidden; reverse moves remain allowed.",
    83: "CASTLE(T) is not a castling-rights predicate. Returning an already-moved rook to its initial square must not recreate rights.",
    86: "Forcing captures only when possible requires comparison with other legal moves.",
    94: "The explicit '(lose)' is executable: either player's bishop move triggers SELF's loss.",
    106: "A legal capture that gives check triggers the loss, including en passant discovered checks and capture-promotions.",
    111: "Canonical repo/attachment wording is global. The user's 'Your pawns' variant is a separate SELF-only example.",
    118: "CHALLENGE(FORBID(NOT(CHECK(T)) would incorrectly require check even when no checking move exists.))",
    152: "A general SELF-relative half-board/occupancy rule needs a player-color or board-perspective predicate. Do not assume SELF is White or substitute a weaker crossing-only interpretation.",
    156: "Centralized means currently in the middle 4x4 (files C-F, ranks 3-6). A move from inside to outside loses; a move entering the region is allowed. No persistent identity predicate is needed for this boundary condition.",
}

USER_ROWS = [
    ("CH000111", "Your pawns cannot capture.", "self_pawn_captures"),
    ("CH000012", "Only capture with pawns.", "pawn_captures_only"),
    ("MO000001", "Your pieces cannot land on the a-file.", "pieces_a_file"),
    ("CH000099", "If a queen moves further than 1 square, you lose.", "queen_distance"),
    ("MO000003", "Your pieces can only move diagonally.", "piece_diagonals"),
    ("CH000050", "If a king moves, you lose. Castling doesn't count.", "king_castle_exception"),
    ("MO000004", "You cannot capture on odd-numbered ranks.", "odd_rank_capture"),
    ("CH000101", "Pacifist: cannot check or capture.", "pacifist"),
]


def _and(*conditions: str) -> str:
    return conditions[0] if len(conditions) == 1 else "AND(" + ",".join(conditions) + ")"


def _central(square: str) -> str:
    files = "OR(" + ",".join(f"EQ(FILE({square}),{file})" for file in "CDEF") + ")"
    return _and(files, f"GTE(RANK({square}),3)", f"LTE(RANK({square}),6)")


def reference(key: str) -> TranslationResult:
    actor = "SELF"
    rules = {
        "self_pawn_captures": ["EQ(TYPE(MAN(T)),PAWN)", "CAPTURE(T)"],
        "pawn_captures_only": ["IN(TYPE(MAN(T)),PIECE)", "CAPTURE(T)"],
        "pieces_a_file": ["IN(TYPE(MAN(T)),PIECE)", "EQ(FILE(TO(T)),A)"],
        "piece_diagonals": ["IN(TYPE(MAN(T)),PIECE)", "NEQ(ABS(DELTA_FILE(T)),ABS(DELTA_RANK(T)))"],
        "odd_rank_capture": ["CAPTURE(T)", "OR(" + ",".join(f"EQ(RANK(TO(T)),{r})" for r in (1, 3, 5, 7)) + ")"],
        "pacifist": ["OR(CHECK(T),CAPTURE(T))"],
        "no_queen": ["EQ(TYPE(MAN(T)),QUEEN)"],
        "no_castling": ["CASTLE(T)"],
        "no_captures": ["CAPTURE(T)"],
        "opponent_pawn_captures": ["EQ(TYPE(MAN(T)),PAWN)", "CAPTURE(T)"],
        "no_pawn_or_rook": ["OR(EQ(TYPE(MAN(T)),PAWN),EQ(TYPE(MAN(T)),ROOK))"],
        "opponent_no_check": ["CHECK(T)"],
        "queen_distance": ["EQ(TYPE(MAN(T)),QUEEN)", "GT(DISTANCE(FROM(T),TO(T)),1)"],
        "king_castle_exception": ["EQ(TYPE(MAN(T)),KING)", "NOT(CASTLE(T))"],
        "both_pawn_captures": ["EQ(TYPE(MAN(T)),PAWN)", "CAPTURE(T)"],
        "global_pieces_a_file": ["IN(TYPE(MAN(T)),PIECE)", "EQ(FILE(TO(T)),A)"],
        "global_piece_color_change": ["IN(TYPE(MAN(T)),PIECE)", "OR(NEQ(COLOR(FROM(T)),COLOR(TO(T))),AND(CASTLE(T),EQ(FILE(TO(T)),C)))"],
        "global_first_pawn_single": ["EQ(TYPE(MAN(T)),PAWN)", "EQ(DISTANCE(FROM(T),TO(T)),1)",
            "OR(AND(EQ(RANK(FROM(T)),2),EQ(RANK(TO(T)),3)),AND(EQ(RANK(FROM(T)),7),EQ(RANK(TO(T)),6)))"],
        "self_diagonal_except_knights": ["NEQ(TYPE(MAN(T)),KNIGHT)", "NEQ(ABS(DELTA_FILE(T)),ABS(DELTA_RANK(T)))"],
        "global_b4": ["EQ(TO(T),b4)"],
        "global_g_file": ["EQ(FILE(TO(T)),G)"],
        "global_capture_radius_one": ["CAPTURE(T)", "GT(DISTANCE(FROM(T),TO(T)),1)"],
        "global_piece_distance_one": ["IN(TYPE(MAN(T)),PIECE)", "EQ(DISTANCE(FROM(T),TO(T)),1)"],
        "global_kingside_to_queenside": ["IN(TYPE(MAN(T)),PIECE)",
            "OR(" + ",".join(f"EQ(FILE(FROM(T)),{f})" for f in "EFGH") + ")",
            "OR(" + ",".join(f"EQ(FILE(TO(T)),{f})" for f in "ABCD") + ")"],
        "global_bishop_moves": ["EQ(TYPE(MAN(T)),BISHOP)"],
        "global_capture_check": ["CAPTURE(T)", "CHECK(T)"],
        "global_center_exit": [_central("FROM(T)"), "NOT(" + _central("TO(T)") + ")"],
    }
    if key.startswith("global_") or key in {"queen_distance", "king_castle_exception", "both_pawn_captures"}:
        actor = None
    elif key.startswith("opponent_"):
        actor = "OPP"
    conditions = rules[key]
    if actor:
        conditions = [f"EQ(ACTOR(T),{actor})"] + conditions
    return TranslationResult("translated", ("CHALLENGE(FORBID(" + _and(*conditions) + "))",))


def independent_violation(key: str, board: chess.Board, move: chess.Move, self_color: bool) -> bool:
    """Reference semantics written without parsing or evaluating grammar ASTs."""
    unit = board.piece_type_at(move.from_square)
    nonpawn = unit != chess.PAWN
    capture = board.is_capture(move)
    fx, fy = chess.square_file(move.from_square), chess.square_rank(move.from_square) + 1
    tx, ty = chess.square_file(move.to_square), chess.square_rank(move.to_square) + 1
    distance = max(abs(tx - fx), abs(ty - fy))
    diagonal = abs(tx - fx) == abs(ty - fy)
    actor = None if key.startswith("global_") or key in {"queen_distance", "king_castle_exception", "both_pawn_captures"} else (not self_color if key.startswith("opponent_") else self_color)
    if actor is not None and board.turn != actor:
        return False
    if key in {"self_pawn_captures", "opponent_pawn_captures", "both_pawn_captures"}: return unit == chess.PAWN and capture
    if key == "pawn_captures_only": return nonpawn and capture
    if key in {"pieces_a_file", "global_pieces_a_file"}: return nonpawn and tx == 0
    if key == "piece_diagonals": return nonpawn and not diagonal
    if key == "self_diagonal_except_knights": return unit != chess.KNIGHT and not diagonal
    if key == "odd_rank_capture": return capture and ty % 2 == 1
    if key == "no_queen": return unit == chess.QUEEN
    if key == "no_castling": return board.is_castling(move)
    if key == "no_captures": return capture
    if key == "no_pawn_or_rook": return unit in (chess.PAWN, chess.ROOK)
    if key == "queen_distance": return unit == chess.QUEEN and distance > 1
    if key == "king_castle_exception": return unit == chess.KING and not board.is_castling(move)
    if key == "global_piece_color_change":
        return nonpawn and (((fx + fy) % 2 != (tx + ty) % 2) or board.is_queenside_castling(move))
    if key == "global_first_pawn_single":
        return unit == chess.PAWN and distance == 1 and ((board.turn == chess.WHITE and fy == 2) or (board.turn == chess.BLACK and fy == 7))
    if key == "global_b4": return move.to_square == chess.B4
    if key == "global_g_file": return tx == 6
    if key == "global_capture_radius_one": return capture and distance > 1
    if key == "global_piece_distance_one": return nonpawn and distance == 1
    if key == "global_kingside_to_queenside": return nonpawn and fx >= 4 and tx < 4
    if key == "global_bishop_moves": return unit == chess.BISHOP
    if key == "global_center_exit": return 2 <= fx <= 5 and 3 <= fy <= 6 and not (2 <= tx <= 5 and 3 <= ty <= 6)
    if key in {"pacifist", "opponent_no_check", "global_capture_check"}:
        after = board.copy(stack=False)
        after.push(move)
        check = after.is_check()
        if key == "pacifist": return capture or check
        if key == "opponent_no_check": return check
        return capture and check
    raise ValueError(f"Missing independent semantics: {key}")


def fixture_bank() -> list[chess.Board]:
    fens = [
        chess.STARTING_FEN,
        "4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1",
        "4k3/8/8/3p4/5N2/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/3Q4/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/3R4/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/3B4/8/8/4K3 w - - 0 1",
        "7k/8/8/8/4Q3/8/8/4K3 w - - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "4k3/8/8/8/8/8/3R4/4K3 w - - 0 1",
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
        "4k2r/6P1/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/3p4/4P3/4K3 w - - 0 1",
        "4k3/8/8/8/8/4P3/8/4K3 w - - 0 1",
        "k7/8/8/8/8/8/3p4/7K b - - 0 1",
        "4k3/8/3P4/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/3Rp3/4K3 w - - 0 1",
        "8/8/8/k2pP2R/8/8/8/4K3 w - d6 0 1",
    ]
    boards = [chess.Board(fen) for fen in fens]
    boards += [board.mirror() for board in list(boards)]
    for board in boards:
        if not board.is_valid():
            raise ValueError(f"Invalid reference fixture position: {board.fen()}")
    return boards


def checked_fixtures(key: str) -> tuple[list[dict], int]:
    result = reference(key)
    rules = result.compile()
    pool = []
    for board in fixture_bank():
        for move in sorted(board.legal_moves, key=lambda m: m.uci()):
            for color in (chess.WHITE, chess.BLACK):
                expected = bool(independent_violation(key, board, move, color))
                actual = evaluate_challenge(rules, EvaluationContext(board, move, color)).violated
                if expected != actual:
                    raise ValueError(f"Independent semantics disagree for {key}: {board.fen()} {move}")
                pool.append(({"fen": board.fen(), "move": move.uci(), "self_color": "white" if color else "black", "violated": expected},
                             board.turn, color, board.piece_type_at(move.from_square), board.is_en_passant(move), board.is_castling(move), bool(move.promotion)))
    selected = []
    def add(predicate):
        item = next((entry[0] for entry in pool if predicate(entry) and entry[0] not in selected), None)
        if item is not None:
            selected.append(item)
    for expected in (True, False):
        for mover in (chess.WHITE, chess.BLACK):
            for perspective in (chess.WHITE, chess.BLACK):
                add(lambda e, w=expected, m=mover, p=perspective: e[0]["violated"] == w and e[1] == m and e[2] == p)
        for special in (4, 5, 6):
            add(lambda e, w=expected, s=special: e[0]["violated"] == w and e[s])
        for unit in range(1, 7):
            add(lambda e, w=expected, u=unit: e[0]["violated"] == w and e[3] == u)
    if {case["violated"] for case in selected} != {True, False}:
        raise ValueError(f"Missing distinguishing fixtures: {key}")
    return selected, len(pool)


def source_decision(number: int) -> tuple[str, TranslationResult, str]:
    if number in SOURCE_RULES:
        key = SOURCE_RULES[number]
        return key, reference(key), NOTES.get(number, "Exact turn-local restriction; actor scope follows the complete source text.")
    matches = [name for name, ids in SOURCE_CATEGORIES.items() if number in {int(s) for s in ids.split()}]
    if len(matches) != 1:
        raise ValueError(f"Need exactly one explicit label for CH{number:06d}: {matches}")
    category = matches[0]
    status, reason = REASONS[category]
    return "capability:" + category, TranslationResult(status, reason=reason), NOTES.get(number, reason)


def _agent_row(identifier: str, text: str, group: str, target: TranslationResult,
               fixtures: list[dict], origin: str, note: str) -> dict:
    return {"example_id": identifier, "group_id": group, "text": text, "text_sha256": text_hash(text),
            "provenance": "agent_annotation", "review_status": "machine_checked", "annotator": "Codex",
            "annotation_origin": origin, "human_reviewed": False, "reviewer": None,
            "target": target.to_dict(), "fixtures": deepcopy(fixtures), "label_notes": note}


def build_labels(sources: Path, attachment: Path, output: Path) -> tuple[list[dict], dict]:
    if output.exists():
        raise ValueError("Choose a new annotation output directory")
    records = source_records(sources)
    lookup = {normalize_text(r["challengeText"]): r for r in records if isinstance(r.get("challengeText"), str)}
    lines = [(n, text.strip()) for n, text in enumerate(attachment.read_text(encoding="utf-8-sig").splitlines(), 1) if text.strip()]
    by_text = {}
    coverage = []
    fixtures_by_group = {}
    checks = {}
    def fixtures(group, target):
        if target.status != "translated": return []
        if group not in fixtures_by_group:
            fixtures_by_group[group], checks[group] = checked_fixtures(group)
        return fixtures_by_group[group]
    for line, text in lines:
        source = lookup.get(normalize_text(text))
        if source is None:
            raise ValueError(f"Attachment line {line} needs an explicit independent label")
        number = int(source["challengeId"][2:])
        group, target, note = source_decision(number)
        origin = "collected" if eligible(source) else "user_attachment"
        row = _agent_row(source["challengeId"], text, group, target, fixtures(group, target), origin, note)
        row.update(source_video_id=source.get("sourceVideoId"), source_challenge_id=source["challengeId"],
                   source_review_status=source.get("reviewStatus"), source_text_sha256=text_hash(source["challengeText"]),
                   attachment_line=line, input_references=[f"attachment:{line}", source["challengeId"]])
        by_text[normalize_text(text)] = row
        coverage.append({"origin": "user_attachment", "line": line, "example_id": row["example_id"]})
    for source in records:
        if eligible(source) and normalize_text(source["challengeText"]) not in by_text:
            raise ValueError(f"Eligible source missing from explicit labels: {source['challengeId']}")
    for identifier, text, group in USER_ROWS:
        target = reference(group)
        key = normalize_text(text)
        if key in by_text:
            row = by_text[key]
            if meaning_key(TranslationResult.from_dict(row["target"])) != meaning_key(target):
                raise ValueError("Conflicting duplicate text in user table")
            row["input_references"].append("user_table:" + identifier)
        else:
            note = "User-provided semantics; AI checked. User's Pending flags were not converted into human approval."
            if identifier == "CH000111": note += " SELF-only; distinct from canonical CH000111's global wording."
            if identifier == "MO000004": note += " Literal rank set expanded into OR of four EQ predicates; destination rank interpretation."
            if identifier == "CH000012": note += " PIECE membership excludes pawns and includes kings; equivalent to non-pawn captures for legal standard moves."
            row = _agent_row("USER:" + identifier, text, group, target, fixtures(group, target), "user_table", note)
            row["input_references"] = ["user_table:" + identifier]
            by_text[key] = row
        coverage.append({"origin": "user_table", "supplied_id": identifier, "example_id": row["example_id"]})
    labels = sorted(by_text.values(), key=lambda r: r["example_id"])
    for row in labels:
        validate_example(row)
    manifest = {"pipeline_version": PIPELINE_VERSION, "grammar_version": GRAMMAR_VERSION,
                "label_author": "Codex (AI)", "human_reviewed": False,
                "authorization": "User explicitly requested agent labeling of supplied and repository challenges followed by training.",
                "source_path": str(sources), "source_sha256": hashlib.sha256(sources.read_bytes()).hexdigest(),
                "attachment_path": str(attachment), "attachment_sha256": hashlib.sha256(attachment.read_bytes()).hexdigest(),
                "attachment_lines": len(lines), "user_table_rows": len(USER_ROWS), "eligible_source_records": sum(eligible(r) for r in records),
                "unique_labels": len(labels), "status_counts": dict(Counter(r["target"]["status"] for r in labels)),
                "independent_legal_move_checks": sum(checks.values()), "checks_by_translated_group": checks,
                "input_coverage": coverage,
                "notes": "Attachment-only texts corresponding to excluded/ineligible repository records are retained as explicitly supplied user inputs. Repository eligibility and human approval are not changed. No partial restrictions substituted for complete unsupported challenges."}
    new_directory(output)
    write_json(output / "labels.json", labels)
    write_json(output / "manifest.json", manifest)
    with (output / "TRANSLATIONS.md").open("x", encoding="utf-8") as stream:
        stream.write("# Realistic challenge labels\n\nAI-authored labels using the user's semantics. Machine checked; **not human-approved**.\n\n")
        stream.write(f"{len(labels)} unique texts; {len(lines)} attachment lines and {len(USER_ROWS)} user-table rows covered.\n\n")
        stream.write("The attachment's 134 eligible repository texts are included. Excluded/ineligible source matches are labeled only because the user explicitly supplied them in the attachment. Source files were not rewritten.\n\n")
        stream.write("CH000111 in the repo is global (`Pawns cannot capture.`); USER:CH000111 is SELF-only (`Your pawns cannot capture.`). Odd destination ranks use OR comparisons because literal sets are not parsed.\n\n")
        for row in labels:
            target = TranslationResult.from_dict(row["target"])
            stream.write(f"## {row['example_id']} — {target.status}\n\n{row['text']}\n\n")
            if target.status == "translated":
                stream.write("```text\n" + target.grammar + "\n```\n\n")
                stream.write(f"{len(row['fixtures'])} distinguishing legal-move fixtures, including both colors/perspectives where applicable.\n\n")
            else:
                stream.write(target.reason + "\n\n")
            note = row["label_notes"].strip()
            if note and (target.status == "translated" or note != target.reason.strip()):
                stream.write(note + "\n\n")
    return labels, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=ORIGINAL_CHALLENGES)
    parser.add_argument("--attachment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        _, manifest = build_labels(args.sources, args.attachment, args.output)
        print(json.dumps({key: manifest[key] for key in ("unique_labels", "status_counts", "independent_legal_move_checks")}, indent=2))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
