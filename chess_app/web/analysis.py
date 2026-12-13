"""Isolated continuations reconstructed from committed match history."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from uuid import uuid4

import chess

from chess_app.agents import agent_registry
from chess_app.core import ChessGame
from chess_app.mcts_training.mirrored_game import MirroredChallengeGame
from chess_app.orchestration.runner import _cleanup, _serialize_progress, inspect_agent, search_perspective


def continuation(record, ply, moves):
    if not 0 <= ply <= len(record["moves"]):
        raise ValueError("Replay ply is outside the recorded game")
    color = record["challenged_color"]
    mirrored = color == "both"
    if mirrored:
        game = MirroredChallengeGame(record["challenge"], chess.WHITE, record["initial_fen"])
    else:
        game = ChessGame(record["challenge"] if color else "CHALLENGE()",
                         {"white": chess.WHITE, "black": chess.BLACK}.get(color), record["initial_fen"])
    for index, uci in enumerate([item["uci"] for item in record["moves"][:ply]] + moves):
        if game.is_over or chess.Move.from_uci(uci) not in game.compliant_moves():
            raise ValueError(f"Illegal or challenge-excluded continuation move {uci} at ply {index + 1}")
        if not game.submit_move(uci).committed:
            raise ValueError(f"Continuation move {uci} was rejected")
    return game, mirrored


def position(game, mirrored, ply):
    board = game.board
    legal = [move.uci() for move in board.legal_moves]
    compliant = [] if game.is_over else [move.uci() for move in game.compliant_moves()]
    return {
        "fen": board.fen(),
        "turn": "white" if board.turn else "black",
        "legal": legal,
        "compliant": compliant,
        "excluded": [] if game.is_over else sorted(set(legal) - set(compliant)),
        "terminal": game.is_over,
        "progress": _serialize_progress(game.snapshot(), ply),
        "black_progress": _serialize_progress(game.opponent.snapshot(), ply) if mirrored else None,
    }


class AnalysisJobs:
    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chess-analysis")
        self.lock = Lock()
        self.jobs = {}

    def create(self, game, mirrored, config):
        if game.is_over:
            raise ValueError("This position is terminal")
        job_id, stop = uuid4().hex, Event()
        with self.lock:
            for key, (record, _) in list(self.jobs.items()):
                if len(self.jobs) < 64:
                    break
                if record["status"] in {"complete", "error", "cancelled"}:
                    self.jobs.pop(key)
            if len(self.jobs) >= 64:
                raise ValueError("Analysis queue is full")
            self.jobs[job_id] = ({"id": job_id, "status": "queued"}, stop)
        self.pool.submit(self._run, job_id, stop, game, mirrored, config)
        return self.get(job_id)

    def _update(self, job_id, **fields):
        with self.lock:
            item = self.jobs.get(job_id)
            if item:
                record, stop = item
                if not stop.is_set() or fields.get("status") == "cancelled":
                    record.update(fields)

    def _run(self, job_id, stop, game, mirrored, config):
        try:
            if stop.is_set():
                return
            self._update(job_id, status="running")
            agent = agent_registry.create(config)
            try:
                report = inspect_agent(agent, search_perspective(game, mirrored), stop.is_set, static=True)
            finally:
                _cleanup(agent)
            if not stop.is_set():
                self._update(job_id, status="complete", result=report)
        except Exception as error:
            if not stop.is_set():
                self._update(job_id, status="error", error=str(error))
        finally:
            if stop.is_set():
                self._update(job_id, status="cancelled")

    def get(self, job_id):
        with self.lock:
            return dict(self.jobs[job_id][0])

    def cancel(self, job_id):
        with self.lock:
            record, stop = self.jobs[job_id]
            if record["status"] == "queued":
                stop.set()
                record["status"] = "cancelled"
            elif record["status"] == "running":
                stop.set()
                record["status"] = "cancelling"
            return dict(record)
