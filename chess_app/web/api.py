"""FastAPI adapter for the framework-independent chess application."""

from __future__ import annotations

import threading
from contextlib import AsyncExitStack, asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import chess
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from chess_app.agents import agent_registry
from chess_app.core import ChessGame
from chess_app.grammar import ParseError, ValidationError
from chess_app.orchestration.runner import run_match
from chess_app.web.persistence import BatchStore


class AgentConfig(BaseModel):
    type: str
    parameters: dict[str, Any] = Field(default_factory=dict)


class BatchRequest(BaseModel):
    challenge: str
    challenged_color: Literal["white", "black"]
    white_agent: AgentConfig
    black_agent: AgentConfig
    game_count: int = Field(default=8, ge=1, le=100)
    seed: int | None = None
    max_plies: int = Field(default=500, ge=1, le=5000)


class AnalysisMoveRequest(BaseModel):
    fen: str
    move: str


class EvaluationRequest(BaseModel):
    fen: str
    challenge: str = ""
    challenged_color: Literal["white", "black"] | None = None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _color(value: str) -> chess.Color:
    return chess.WHITE if value == "white" else chess.BLACK


class BatchManager:
    def __init__(self, store: BatchStore) -> None:
        self.store = store
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chess-batches")
        self.lock = threading.RLock()
        self.cancelled: set[str] = set()

    def create(self, request: BatchRequest) -> dict[str, Any]:
        config = request.model_dump()
        challenged_key = f"{request.challenged_color}_agent"
        for key in ("white_agent", "black_agent"):
            if config[key]["type"] == "ppo" and key != challenged_key:
                raise ValueError("Reward-machine PPO can only be assigned to the challenged color")
        ChessGame(request.challenge, _color(request.challenged_color))
        for key in ("white_agent", "black_agent"):
            agent_registry.create(config[key], seed=request.seed)
        batch = {
            "id": str(uuid4()), "created_at": _now(), "updated_at": _now(),
            "status": "queued", "completed_games": 0, "games": [],
            **config,
        }
        self.store.save(batch)
        self.executor.submit(self._run, batch["id"])
        return batch

    def _run(self, batch_id: str) -> None:
        with self.lock:
            batch = self.store.load(batch_id)
            batch["status"] = "running"
            batch["updated_at"] = _now()
            self.store.save(batch)
        for index in range(batch["game_count"]):
            with self.lock:
                if batch_id in self.cancelled:
                    batch["status"] = "cancelled"
                    batch["updated_at"] = _now()
                    self.store.save(batch)
                    return
            game_seed = None if batch["seed"] is None else batch["seed"] + index * 2
            game = run_match(
                challenge=batch["challenge"], challenged_color=_color(batch["challenged_color"]),
                white_config=batch["white_agent"], black_config=batch["black_agent"],
                seed=game_seed, max_plies=batch["max_plies"], batch_id=batch_id,
            )
            with self.lock:
                batch["games"].append(game)
                batch["completed_games"] = len(batch["games"])
                batch["aggregate_results"] = self._aggregate(batch["games"])
                batch["updated_at"] = _now()
                self.store.save(batch)
        with self.lock:
            batch["status"] = "complete"
            batch["updated_at"] = _now()
            self.store.save(batch)

    @staticmethod
    def _aggregate(games: list[dict[str, Any]]) -> dict[str, int]:
        result = {"white_wins": 0, "black_wins": 0, "draws": 0, "violations": 0, "incomplete_or_errors": 0}
        for game in games:
            if game["winner"] == "white": result["white_wins"] += 1
            elif game["winner"] == "black": result["black_wins"] += 1
            elif game["result"] == "1/2-1/2": result["draws"] += 1
            if game["termination_reason"] == "challenge_violation": result["violations"] += 1
            if game["status"] in {"incomplete", "error"}: result["incomplete_or_errors"] += 1
        return result

    def cancel(self, batch_id: str) -> dict[str, Any]:
        batch = self.store.load(batch_id)
        if batch["status"] in {"queued", "running"}:
            self.cancelled.add(batch_id)
            batch["status"] = "cancelling"
            batch["updated_at"] = _now()
            self.store.save(batch)
        return batch


def create_app(*, storage_path: Path | None = None) -> FastAPI:
    store = BatchStore(storage_path or Path("generated_games") / "batches")
    manager = BatchManager(store)
    dataset_app = None
    try:
        from dataset_viewer.backend.api import create_app as create_dataset_app
        dataset_app = create_dataset_app()
    except ImportError:
        pass

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        async with AsyncExitStack() as stack:
            if dataset_app is not None:
                await stack.enter_async_context(dataset_app.router.lifespan_context(dataset_app))
            yield

    app = FastAPI(title="Chess Challenges API", version="1.1.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"], allow_methods=["*"], allow_headers=["*"])

    @app.get("/api/agents")
    def agents() -> list[dict[str, Any]]:
        return [{"type": item.type, "label": item.label, "description": item.description,
                 "parameters": [{"name": p.name, "type": p.type, "required": p.required, "description": p.description} for p in item.parameters]}
                for item in agent_registry.definitions()]

    @app.get("/api/chess-checkpoints")
    def chess_checkpoints() -> list[dict[str, Any]]:
        from chess_app.agents.mcts_agent import default_nnue_path

        checkpoint = Path("artifacts/mcts/final-agent/final-agent.pt").resolve()
        nnue = default_nnue_path()
        if not checkpoint.is_file():
            return []
        return [{"id": "final-core-20261207", "name": "Final Core agent",
                 "path": str(checkpoint), "nnue": str(nnue), "available": nnue.is_file(),
                 "blocker": None if nnue.is_file() else
                    "Frozen Stockfish 18 NNUE helper with frozen_eval is not installed."}]

    @app.post("/api/challenges/validate")
    def validate_challenge(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            game = ChessGame(str(payload.get("challenge", "")), chess.WHITE)
            return {"valid": True, "rule_count": len(game.rules)}
        except (ParseError, ValidationError, ValueError) as exc:
            return {"valid": False, "error": str(exc)}

    @app.post("/api/batches", status_code=202)
    def create_batch(request: BatchRequest) -> dict[str, Any]:
        try:
            return manager.create(request)
        except (ParseError, ValidationError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/batches")
    def list_batches() -> list[dict[str, Any]]:
        return store.list()

    @app.get("/api/batches/{batch_id}")
    def get_batch(batch_id: str) -> dict[str, Any]:
        try:
            return store.load(batch_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(404, "batch not found") from exc

    @app.get("/api/games/{game_id}")
    def get_game(game_id: str) -> dict[str, Any]:
        for batch in store.list():
            for game in batch.get("games", []):
                if game.get("id") == game_id:
                    return game
        raise HTTPException(404, "game not found")

    @app.post("/api/batches/{batch_id}/cancel")
    def cancel_batch(batch_id: str) -> dict[str, Any]:
        try:
            return manager.cancel(batch_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(404, "batch not found") from exc

    @app.post("/api/analysis/move")
    def analysis_move(request: AnalysisMoveRequest) -> dict[str, Any]:
        try:
            board = chess.Board(request.fen)
            move = chess.Move.from_uci(request.move)
            if move not in board.legal_moves:
                raise ValueError("illegal move")
            san = board.san(move)
            board.push(move)
            return {"fen": board.fen(), "san": san, "uci": request.move, "in_check": board.is_check(),
                    "legal_moves": [item.uci() for item in board.legal_moves]}
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/evaluations")
    def evaluate(_: EvaluationRequest) -> dict[str, Any]:
        return {"available": False, "provider": None, "score": None, "message": "No evaluator is configured."}

    if dataset_app is not None:
        # Retain the dataset viewer unchanged behind a collision-free prefix.
        app.mount("/dataset-api", dataset_app)

    return app


app = create_app()
