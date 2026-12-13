"""Framework-independent match execution and serializable records."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

import chess

from chess_app.agents.registry import AgentRegistry, agent_registry
from chess_app.core.game import ChessGame
from chess_app.grammar import challenge_text, rule_text
from chess_app.nlp.contracts import GRAMMAR_VERSION


MATCH_RECORD_SCHEMA_VERSION = 2


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _color_name(color: chess.Color | None) -> str | None:
    if color is None:
        return None
    return "white" if color == chess.WHITE else "black"


def _rule_text(rule: Any) -> str:
    return rule_text(rule)


def _json_value(value: Any) -> Any:
    """Convert immutable progress metadata into deterministic JSON values."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    raise TypeError(f"unsupported RM progress value {type(value).__name__}")


def _serialize_progress(snapshot: Any, ply: int) -> dict[str, Any]:
    rules: list[dict[str, Any]] = []
    for index, item in enumerate(snapshot.challenge_progress):
        progress = {key: _json_value(value) for key, value in item.progress}
        if item.rule.kind == "WITHIN" and isinstance(progress.get("deadline"), int):
            progress["remaining_plies"] = max(0, progress["deadline"] - ply)
        elif item.rule.kind == "WITHIN_AFTER" and isinstance(progress.get("deadlines"), list):
            progress["remaining_plies"] = [max(0, deadline - ply) for deadline in progress["deadlines"]]
        elif item.rule.kind == "EACH_BLOCK" and isinstance(progress.get("block_size"), int):
            size = progress["block_size"]
            progress.update(current_block=ply // size + 1, block_position=ply % size,
                            remaining_plies=size - (ply % size))
        status = "failed" if item.failed else ("satisfied" if item.state == "satisfied" else
                 ("pending" if item.pending else "active"))
        rules.append({
            "index": index,
            "rule_id": item.rule_id,
            "kind": item.rule.kind,
            "expression": rule_text(item.rule),
            "state": item.state,
            "status": status,
            "pending": item.pending,
            "satisfied": item.satisfied,
            "failed": item.failed,
            "progress": progress,
            "reward": item.reward,
        })
    return {
        "ply": ply,
        "fen": snapshot.fen,
        "challenge_failed": snapshot.challenge_failed,
        "challenge_satisfied": snapshot.challenge_satisfied,
        "rules": rules,
    }


def _cleanup(agent: Any) -> None:
    close = getattr(agent, "close", None)
    if callable(close):
        close()


def search_perspective(game, mirrored: bool):
    if not mirrored or game.board.turn == chess.WHITE:
        return game
    view = game.clone_for_search(lambda controller: controller)
    view.candidate, view.opponent = view.opponent, view.candidate
    return view


def inspect_agent(agent, game, should_stop, *, static=False):
    if hasattr(agent, "inspect_move"):
        return agent.inspect_move(game, should_stop, static=static)
    if hasattr(agent, "search"):
        from chess_app.orchestration.search_report import search_report
        return search_report(agent.search(game, should_stop=should_stop))
    return {"move": agent.choose_move(game.snapshot()), "candidates": []}


def run_match(
    *,
    challenge: str,
    challenged_color: chess.Color | None,
    both_constrained: bool = False,
    white_config: dict[str, Any],
    black_config: dict[str, Any],
    seed: int | None = None,
    max_plies: int = 500,
    initial_fen: str = chess.STARTING_FEN,
    batch_id: str | None = None,
    game_id: str | None = None,
    registry: AgentRegistry = agent_registry,
    on_progress=None,
    should_stop=lambda: False,
) -> dict[str, Any]:
    if max_plies < 1:
        raise ValueError("max_plies must be positive")
    game_id = game_id or str(uuid4())
    started_at = _now()
    if both_constrained:
        from chess_app.mcts_training.mirrored_game import MirroredChallengeGame
        game = MirroredChallengeGame(challenge, chess.WHITE, initial_fen)
    else:
        game = ChessGame(challenge if challenged_color is not None else "CHALLENGE()",
                         challenged_color, initial_fen)
    canonical_challenge = challenge_text(game.challenge)
    initial_snapshot = game.snapshot()
    challenge_rules = [{"index": index, "rule_id": progress.rule_id, "kind": progress.rule.kind,
                        "expression": rule_text(progress.rule)}
                       for index, progress in enumerate(initial_snapshot.challenge_progress)]
    progress_by_ply = [_serialize_progress(initial_snapshot, 0)]
    black_progress = [_serialize_progress(game.opponent.snapshot(), 0)] if both_constrained else None
    agents: dict[chess.Color, Any] = {}
    moves: list[dict[str, Any]] = []
    rejected_attempt: dict[str, Any] | None = None
    error: str | None = None
    termination_reason: str | None = None
    winner: str | None = None
    result_code: str | None = None
    status = "running"
    def record():
        return {
            "id": game_id,
            "batch_id": batch_id,
            "created_at": started_at,
            "completed_at": None if status == "running" else _now(),
            "status": status,
            "initial_fen": initial_fen,
            "record_schema_version": MATCH_RECORD_SCHEMA_VERSION,
            "grammar_version": GRAMMAR_VERSION,
            "challenge": canonical_challenge,
            "challenge_rules": challenge_rules,
            "challenge_progress_by_ply": progress_by_ply,
            "black_challenge_progress_by_ply": black_progress,
            "challenged_color": "both" if both_constrained else _color_name(challenged_color),
            "white_agent": white_config,
            "black_agent": black_config,
            "seed": seed,
            "max_plies": max_plies,
            "moves": moves,
            "ply_count": len(moves),
            "winner": winner,
            "result": result_code,
            "termination_reason": termination_reason,
            "violated_rules": (rejected_attempt["violated_rules"] if rejected_attempt else
                               ([_rule_text(rule) for rule in game.result.violated_rules]
                                if game.result is not None else [])),
            "rejected_attempt": rejected_attempt,
            "error": error,
        }

    try:
        if on_progress:
            on_progress(record())
        agents[chess.WHITE] = registry.create(white_config, seed=seed)
        agents[chess.BLACK] = registry.create(black_config, seed=None if seed is None else seed + 1)
        while not game.is_over and len(moves) < max_plies:
            if should_stop():
                break
            state = game.snapshot()
            actor = state.turn
            if both_constrained and actor == chess.BLACK:
                state = game.opponent.snapshot()
            player = agents[actor]
            search = None
            if hasattr(player, "inspect_move") or hasattr(player, "search"):
                search = inspect_agent(player, search_perspective(game, both_constrained), should_stop)
                search["excluded"] = sorted(set(state.legal_moves) - set(state.compliant_moves))
            uci = search["move"] if search else player.choose_move(state)
            if should_stop():
                break
            move = chess.Move.from_uci(uci)
            before = game.board
            san = before.san(move)
            fen_before = before.fen()
            outcome = game.submit_move(move)
            if outcome.committed:
                moves.append({
                    "ply": len(moves) + 1,
                    "color": _color_name(actor),
                    "uci": uci,
                    "san": san,
                    "fen_before": fen_before,
                    "fen_after": game.board.fen(),
                    "in_check": game.board.is_check(),
                    "check_square": chess.square_name(game.board.king(game.board.turn)) if game.board.is_check() else None,
                    **({"search": search} if search else {}),
                })
                progress_by_ply.append(_serialize_progress(game.snapshot(), len(moves)))
                if black_progress is not None:
                    black_progress.append(_serialize_progress(game.opponent.snapshot(), len(moves)))
                if on_progress:
                    on_progress(record())
            else:
                rejected_attempt = {
                    "color": _color_name(actor), "uci": uci, "san": san,
                    "fen_before": fen_before,
                    "violated_rules": [_rule_text(rule) for rule in outcome.result.violated_rules],
                }
        if game.result is not None:
            status = "complete"
            termination_reason = game.result.reason.value
            winner = _color_name(game.result.winner)
            result_code = game.result.result_code
        elif should_stop():
            status = "cancelled"
            termination_reason = "cancelled"
        elif len(moves) >= max_plies:
            status = "incomplete"
            termination_reason = "maximum_plies"
    except InterruptedError:
        status = "cancelled"
        termination_reason = "cancelled"
    except Exception as exc:  # Agent failures become records rather than killing a batch.
        status = "error"
        termination_reason = "agent_error"
        error = f"{type(exc).__name__}: {exc}"
    finally:
        for agent in agents.values():
            try:
                _cleanup(agent)
            except Exception as exc:
                error = error or f"agent cleanup failed: {exc}"
                status = "error"
                termination_reason = "agent_error"
    return record()
