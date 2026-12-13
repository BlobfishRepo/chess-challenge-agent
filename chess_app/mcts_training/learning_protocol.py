"""Explicit experiment scopes and bounded adversarial playability checks.

This constructs derived schedules only; canonical registry data is never edited.
A depth-two check proves some opening losses, not general winnability.
"""
from copy import deepcopy
import hashlib
import json
import chess

from chess_app.core import ChessGame
from chess_app.mcts_training.state import clone_game


SMALL_TRAIN = {"CH001038", "CH001047", "CH001062"}
SMALL_VALIDATION = {"CH001073", "CH001074"}


def trajectory_digest(record):
    key = (record["challenge"], record["challenged_color"], record.get("initial_fen", chess.STARTING_FEN), tuple(record["moves"]))
    return hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()


def opening_audit(name, grammar):
    witnesses = {}
    for color in (True, False):
        game = ChessGame(grammar, color)
        label = "white" if color else "black"
        if game.is_over:
            if game.result.winner == (not color):
                witnesses[label] = {"initial_loss": game.result.reason.value}
            continue
        moves = sorted(game.compliant_moves(), key=lambda m: m.uci())
        replies = {}
        for move in moves:
            child = clone_game(game)
            child.submit_move(move.uci())
            if child.is_over:
                loses = child.result.winner == (not color)
                witness = []
            elif not color:
                loses, witness = False, []  # Only the opponent's first ply is checked for Black.
            else:
                loses, witness = False, []
                for reply in sorted(child.compliant_moves(), key=lambda m: m.uci()):
                    leaf = clone_game(child)
                    leaf.submit_move(reply.uci())
                    if leaf.is_over and leaf.result.winner is False:
                        loses, witness = True, [reply.uci()]
                        break
            if loses:
                replies[move.uci()] = witness
                if not color:  # Opponent needs just one winning opening move.
                    break
        if (not color and replies) or (color and moves and len(replies) == len(moves)):
            witnesses[label] = replies
    return {"challenge": name, "forced_opening_loss": bool(witnesses), "witnesses": witnesses,
            "scope": "Black: opponent first ply; White: every first move has an immediate losing reply; no general solvability claim"}


def scoped_dataset(document, scope, audit=False):
    result = deepcopy(document)
    if scope != "core":
        for split, entries in result["splits"].items():
            allowed = SMALL_TRAIN if split == "train" else SMALL_VALIDATION if split == "validation" else set()
            result["splits"][split] = [r for r in entries if scope == "core-small" and r["name"] in allowed]
        result["include_standard_chess"] = True
    reports = []
    if audit:
        for split in ("train", "validation"):
            kept = []
            for row in result["splits"][split]:
                report = opening_audit(row["name"], row["grammar"])
                reports.append(dict(report, split=split))
                if not report["forced_opening_loss"]:
                    kept.append(row)
            result["splits"][split] = kept
    if scope != "core" or audit:
        result["experiment_scope"] = scope
        result["opening_quarantine"] = [r["challenge"] for r in reports if r["forced_opening_loss"]]
    return result, reports


def learning_evidence(state, score_delta):
    baseline = next((p for p in state["probes"] if p.get("adequate")), None)
    improvements = [p for p in state["probes"] if baseline and p.get("adequate")
                    and p.get("attempts", 0) > 0 and not p.get("stage_interrupted")
                    and p["score"] > baseline["score"] + score_delta
                    and p["ordinary_score"] >= baseline["ordinary_score"] - .05]
    passed = bool(state.get("neural_value_games", 0) and state["value_observations"]
                  and state["optimizer_updates"] and len(improvements) >= 2)
    return {"passed": passed, "neural_value_self_play_games": state.get("neural_value_games", 0),
            "adequate_improving_checks": len(improvements), "required_improving_checks": 2,
            "scope": "pilot progression signal on adaptive development games; no significance, Elo or general-strength claim"}
