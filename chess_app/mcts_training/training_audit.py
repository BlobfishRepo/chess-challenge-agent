"""Read-only trajectory audit and game-disjoint samples for bounded experiments.

Reconstruct labels from the authoritative controller, including curriculum prefixes.
Existing experience files and checkpoints are never modified.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path

import chess
import numpy as np

from chess_app.core import ChessGame
from chess_app.mcts_training.knowledge import knowledge_inputs
from chess_app.mcts_training.state import encode_game_observation, terminal_value
from chess_app.mcts_training.train import Sample
from chess_app.rl.encoding import encode_move


def rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def reconstruct(record, *, positions=32):
    """Check every trace; sample evenly within each actual played suffix."""
    game = ChessGame(record["grammar"], record["challenged_color"], record["initial_fen"])
    moves, traces = record["moves"], record["trace"]
    start = record.get("training_start_ply", len(moves)-len(traces))
    if start < 0 or start + len(traces) != len(moves):
        raise ValueError("Trace length disagrees with curriculum prefix")
    selected = {i*(len(traces)-1)//max(1, min(positions, len(traces))-1)
                for i in range(min(positions, len(traces)))}
    pending = []
    for ply, uci in enumerate(moves):
        if game.is_over:
            raise ValueError("Moves after authoritative termination")
        if ply >= start:
            index = ply-start
            trace = traces[index]
            if trace["turn"] != game.board.turn or trace["history"] != moves[:ply]:
                raise ValueError("Trace history or actor perspective disagrees with replay")
            probabilities = trace["policy"]
            allowed = {m.uci() for m in game.compliant_moves()}
            if set(probabilities) != allowed or not np.isclose(sum(probabilities.values()), 1.):
                raise ValueError("Search policy does not cover allowed moves with unit mass")
            if any(not np.isfinite(p) or p < 0 for p in probabilities.values()):
                raise ValueError("Invalid policy probability")
            if index in selected:
                ucis = tuple(probabilities)
                base, value, features = knowledge_inputs(game, ucis)
                sample = Sample(encode_game_observation(game),
                    [encode_move(chess.Move.from_uci(m)) for m in ucis],
                    list(probabilities.values()), None, base, value, features,
                    "search_policy_only")
                pending.append((sample, game.board.turn, {"ply": ply,
                    "remaining": len(moves)-ply, "pieces": len(game.board.piece_map()),
                    "full_start": start == 0, "start_ply": start}))
        outcome = game.submit_move(uci)
        if not outcome.committed:
            raise ValueError("Illegal recorded move")
    completed = record["outcome"] == "completed"
    if completed != game.is_over:
        raise ValueError("Recorded completion disagrees with authoritative controller")
    if completed and record["winner"] != game.result.winner:
        raise ValueError("Recorded winner disagrees with authoritative controller")
    # Check ALL saved labels, rather than just the sampled subset.
    for trace in traces:
        if completed:
            expected = terminal_value(game, trace["turn"])
            if trace.get("value_target") != expected:
                raise ValueError("Saved value label has wrong outcome/perspective")
        elif trace.get("value_target") is not None:
            raise ValueError("A cutoff has an invented value label")
    for sample, color, metadata in pending:
        if completed:
            sample.value = terminal_value(game, color)
            sample.target_kind = "terminal_outcome"
        metadata.update(outcome=record["outcome"], winner=record["winner"],
                        seed=record["seed"], challenge=record["challenge"])
    return [(sample, metadata) for sample, _, metadata in pending]


def load_games(path, *, positions=32):
    games, seen = [], set()
    for record in rows(path):
        identity = json.dumps([record["grammar"], record["challenged_color"],
            record["initial_fen"], record["moves"]], separators=(",", ":"))
        digest = hashlib.sha256(identity.encode()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        games.append({"id": digest, "record": record,
                      "samples": reconstruct(record, positions=positions)})
    return games


def describe(games):
    samples = [pair for game in games for pair in game["samples"]]
    return {"games": len(games), "completed": sum(g["record"]["outcome"] == "completed" for g in games),
        "full_start_games": sum(not g["record"].get("training_start_ply", 0) for g in games),
        "game_results": dict(Counter("cutoff" if g["record"]["outcome"] != "completed" else
            "draw" if g["record"]["winner"] is None else "decisive" for g in games)),
        "sampled_positions": len(samples),
        "sample_targets": dict(Counter(str(s.value) for s, _ in samples)),
        "mean_start_ply": sum(g["record"].get("training_start_ply", 0) for g in games)/max(1,len(games)),
        "mean_pieces": sum(m["pieces"] for _, m in samples)/max(1,len(samples)),
        "position_bands": dict(Counter("opening" if m["ply"] < 40 else
            "middle" if m["ply"] < 100 else "late" for _, m in samples))}


def split_games(games, *, stratified=False):
    """Stable whole-trajectory split; shared opening boards may still overlap."""
    train, validation = [], []
    if stratified:
        from collections import defaultdict
        groups=defaultdict(list)
        for game in games:
            record=game["record"]
            groups[(record["challenge"],record["winner"] is None,
                record.get("training_start_ply",0)==0)].append(game)
        for group in groups.values():
            ordered=sorted(group,key=lambda g:g["id"])
            for i,game in enumerate(ordered):
                (validation if len(ordered)>=5 and i%5==0 else train).append(game)
        return train,validation
    for game in games:
        (validation if int(game["id"][:8],16)%5 == 0 else train).append(game)
    return train, validation
