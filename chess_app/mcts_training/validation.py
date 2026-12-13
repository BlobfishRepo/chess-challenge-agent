"""Reproducible diagnostics and a conservative, explicit gate before scaling."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
from time import perf_counter

import chess

from chess_app.core import ChessGame, TerminationReason
from chess_app.mcts_training.search import MCTSAgent
from chess_app.rl.opponents import make_opponent


def data_status(root: Path) -> dict:
    files = {}
    annotations = []
    for name in ("challenges", "annotations", "training_examples", "datasets"):
        path = root / "data" / "registry" / f"{name}.jsonl"
        if not path.is_file():
            files[name] = {"present": False}
            continue
        raw = path.read_bytes()
        rows = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
        files[name] = {"present": True, "records": len(rows), "sha256": hashlib.sha256(raw).hexdigest()}
        if name == "annotations":
            annotations = rows
    return {"files": files,
            "annotation_versions": dict(Counter(str(row.get("grammar_version")) for row in annotations)),
            "annotation_review": dict(Counter(str(row.get("review_status")) for row in annotations)),
            "human_reviewed_annotations": sum(row.get("human_reviewed") is True for row in annotations),
            "external_sync_verified": False,
            "training_use": "Explicit presets/custom grammar only; registry annotations are not auto-approved or ingested."}


def choose(agent, game: ChessGame) -> str:
    return agent.search(game).move if isinstance(agent, MCTSAgent) else agent.choose_move(game.snapshot())


def evaluate_mates(agent, positions) -> dict:
    rows = []
    for position in positions:
        board = chess.Board(position.fen)
        game = ChessGame("CHALLENGE()", board.turn, position.fen)
        started = perf_counter()
        move = choose(agent, game)
        if move not in game.snapshot().legal_moves:
            raise RuntimeError("agent returned an illegal tactical move")
        # Verify against python-chess, independently of labels/search estimates.
        board.push_uci(move)
        rows.append({"name": position.name, "fen": position.fen, "move": move,
                     "correct": board.is_checkmate(), "seconds": perf_counter() - started})
    return {"positions": len(rows), "correct": sum(row["correct"] for row in rows),
            "accuracy": sum(row["correct"] for row in rows) / len(rows) if rows else None,
            "seconds": sum(row["seconds"] for row in rows), "cases": rows,
            "scope": "synthetic mate-in-one diagnostic, not general chess strength"}


def summarize_games(records: list[dict]) -> dict:
    outcomes = Counter(row["outcome"] for row in records)
    completed = outcomes["win"] + outcomes["loss"] + outcomes["draw"]
    score = outcomes["win"] + .5 * outcomes["draw"]
    # Treat each paired color reversal as one bounded independent observation.
    # Cutoffs get zero credit in this gate, but remain explicitly truncated.
    pairs = len(records) // 2
    mean = score / len(records) if records else 0.0
    margin = math.sqrt(math.log(1 / .05) / (2 * pairs)) if pairs else 1.0
    return {"games": len(records), "completed": completed, "wins": outcomes["win"],
            "losses": outcomes["loss"], "draws": outcomes["draw"], "truncated": outcomes["truncated"],
            "agent_errors": sum(row.get("agent_error") is not None for row in records),
            "completion_rate": completed / len(records) if records else 0.0,
            "score_completed": score / completed if completed else None,
            "score_all": mean, "score_lower_bound_95": max(0.0, mean - margin),
            "confidence_method": "one-sided Hoeffding bound on color-pair scores; cutoffs earn zero credit",
            "termination_reasons": dict(Counter(row["reason"] for row in records)),
            "challenge_failures": sum(row["reason"] in {"challenge_violation", "no_compliant_moves"} for row in records),
            "mean_plies": sum(len(row["moves"]) for row in records) / len(records) if records else 0.0,
            "seconds": sum(row["seconds"] for row in records),
            "search_statistics": summarize_search(records)}


def summarize_search(records):
    result = {}
    for actor in ("candidate", "opponent"):
        rows = [row["search_statistics"][actor] for row in records if "search_statistics" in row]
        totals = {key: sum(row[key] for row in rows) for key in ("decisions", "simulations", "seconds")}
        result[actor] = totals | {"simulations_per_decision": totals["simulations"] / totals["decisions"] if totals["decisions"] else None,
            "simulations_per_second": totals["simulations"] / totals["seconds"] if totals["seconds"] else None}
        counters=Counter()
        for row in rows:counters.update(row.get('diagnostics',{}))
        result[actor]['diagnostics']=dict(counters)
    return result


def evaluate_matches(candidate_factory, challenges, *, opponent: str = "material", games: int = 40,
                     max_plies: int = 200, seed: int = 100000, opening_plies: int = 4,
                     fen: str | None = None, verbose: bool = True, max_seconds: float = 60.0,
                     opponent_factory=None, stop_requested=None, opening_sequences=None,
                     candidate_color=None, both_constrained=False, allow_terminal_start=False) -> dict:
    if candidate_color is None and (games < 2 or games % 2):
        raise ValueError("games must be even and at least two for paired colors")
    if candidate_color is not None and games != 1:
        raise ValueError("An explicit candidate color requires one game")
    if max_plies < 1 or opening_plies < 0 or not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("max_plies must be positive; opening_plies must be nonnegative")
    if opening_sequences is not None:
        if not opening_sequences or any(challenge.challenge.rules for challenge in challenges):
            raise ValueError("Explicit opening sequences require ordinary chess and a nonempty opening suite")
    records = []
    for episode in range(games):
        if stop_requested is not None and stop_requested():
            break
        pair = episode // 2
        challenge = challenges[pair % len(challenges)]
        color = (chess.WHITE if episode % 2 == 0 else chess.BLACK) if candidate_color is None else candidate_color
        if both_constrained:
            from chess_app.mcts_training.mirrored_game import MirroredChallengeGame
            game = MirroredChallengeGame(challenge.challenge, color, fen)
        else:
            game = ChessGame(challenge.challenge, color, fen)
        if game.is_over and not allow_terminal_start:
            raise ValueError("evaluation setup ends before play")
        # Standard-game pairs share the same reproducible legal opening.
        # Challenge games start with complete monitor history and no book moves.
        opening = []
        if not challenge.challenge.rules:
            rng = random.Random(seed + pair)
            sequence = opening_sequences[pair % len(opening_sequences)] if opening_sequences is not None else None
            for index in range(len(sequence) if sequence is not None else opening_plies):
                if game.is_over:
                    raise ValueError("evaluation opening reached a terminal game")
                move = chess.Move.from_uci(sequence[index]) if sequence is not None else rng.choice(sorted(game.legal_moves(), key=lambda item: item.uci()))
                if move not in game.legal_moves():
                    raise ValueError("Illegal move in evaluation opening sequence")
                game.submit_move(move)
                opening.append(move.uci())
            if game.is_over:
                raise ValueError("evaluation opening reached a terminal game; use a different seed or fewer opening plies")
        candidate = candidate_factory(seed + episode)
        other = opponent_factory(seed + pair) if opponent_factory else make_opponent(opponent, seed + pair)
        moves = list(opening)
        error = None
        violation_actor = None
        started = perf_counter()
        cutoff = "ply_limit"
        statistics = {actor: {"decisions": 0, "simulations": 0, "seconds": 0.}
                      for actor in ("candidate", "opponent")}
        for _ in range(max_plies):
            if stop_requested is not None and stop_requested():
                cutoff = "run_stop_requested"
                break
            if game.is_over:
                break
            if perf_counter() - started >= max_seconds:
                cutoff = "wall_time_limit"
                break
            actor = game.board.turn
            player = candidate if actor == color else other
            try:
                search_started = perf_counter()
                move = choose(player, game)
                measured = statistics["candidate" if actor == color else "opponent"]
                measured["seconds"] += perf_counter() - search_started
                measured["decisions"] += 1
                measured["simulations"] += player.last_result.simulations if isinstance(player, MCTSAgent) else 0
                if isinstance(player,MCTSAgent):
                    counters=Counter(measured.get('diagnostics',{}))
                    counters.update({key:value for key,value in player.last_result.diagnostics.items()
                        if key.startswith('ab_') or key in ('check_extension_expansions',
                            'neutralized_checked_initial_values','nnue_prior_evaluations','tablebase_hits','solver_root_proof')})
                    measured['diagnostics']=dict(counters)
                allowed = {item.uci() for item in game.compliant_moves()}
                if move not in allowed:
                    raise ValueError(f"move {move} is outside the allowed moves")
                result = game.submit_move(move)
                if result.committed:
                    moves.append(move)
                if result.result and result.result.reason == TerminationReason.CHALLENGE_VIOLATION:
                    violation_actor = "candidate" if actor == color else "opponent"
            except (ValueError, RuntimeError) as exc:
                if actor != color:
                    raise
                error = str(exc)
                break
        if error:
            outcome, reason = "loss", "agent_error"
        elif not game.is_over:
            outcome, reason = "truncated", cutoff
        else:
            outcome = "draw" if game.result.winner is None else ("win" if game.result.winner == color else "loss")
            reason = game.result.reason.value
        record = {"seed": seed + pair, "candidate_seed": seed + episode, "color": chess.COLOR_NAMES[color],
                  "challenge": challenge.name, "initial_fen": game.snapshot().initial_fen,
                  "opening": opening, "moves": moves, "outcome": outcome, "reason": reason,
                  "agent_error": error, "violation_actor": violation_actor,
                  "challenge_satisfied": game.snapshot().challenge_satisfied,
                  "rm_rules_satisfied": game._monitor.satisfied if game.rules else None,
                  "rm_failed": bool(game._monitor.failed_rules) if game.rules else None,
                  "rm_pending_rules": sum(p.pending for p in game._monitor.progress) if game.rules else None,
                  "seconds": perf_counter() - started, "search_statistics": statistics}
        if both_constrained:
            record["rule_losers"] = game.rule_losers
            record["opponent_rm_rules_satisfied"] = game.opponent._monitor.satisfied
        elif reason in {"challenge_violation", "no_compliant_moves"}:
            record["rule_losers"] = ("candidate",)
        records.append(record)
        if verbose:
            print(f"vs {opponent} {episode + 1}/{games} {record['color']} {challenge.name}: "
                  f"{outcome} ({len(moves)} plies, {record['seconds']:.1f}s)", flush=True)
    return {"opponent": opponent, "summary": summarize_games(records), "episodes": records,
            "planned_games": games, "evaluation_complete": len(records) == games and
                not any(row["reason"] == "run_stop_requested" for row in records),
            "by_challenge": {challenge.name: summarize_games([row for row in records if row["challenge"] == challenge.name])
                             for challenge in challenges}}


def strength_gate(tactics: dict, matches: dict[str, dict]) -> dict:
    reasons = []
    if tactics["positions"] < 20:
        reasons.append("Need at least 20 held-out tactical positions.")
    if tactics["accuracy"] is None or tactics["accuracy"] < .9:
        reasons.append("Held-out mate-in-one accuracy must reach 90%.")
    for opponent in ("random", "material"):
        if opponent not in matches:
            reasons.append(f"Missing {opponent} match results.")
            continue
        summary = matches[opponent]["summary"]
        if summary["games"] < 40:
            reasons.append(f"Need at least 40 standard games against {opponent}, balanced by color.")
        if summary["agent_errors"]:
            reasons.append(f"Agent returned invalid moves against {opponent}.")
        if summary["completion_rate"] < .8:
            reasons.append(f"At least 80% of games against {opponent} must finish.")
        if summary["score_lower_bound_95"] <= .5:
            reasons.append(f"Conservative score bound against {opponent} must exceed 50%.")
    return {"passed": not reasons, "ready_to_scale": not reasons, "reasons": reasons,
            "scope": "readiness against weak baselines; not a rating or strong-human/engine claim",
            "automatic_large_training_started": False}
