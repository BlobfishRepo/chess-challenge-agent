"""FastAPI adapter for the framework-independent chess application."""

from __future__ import annotations

import json
import logging
import threading
from contextlib import AsyncExitStack, asynccontextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import chess
import chess.engine
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from chess_app.agents import agent_registry
from chess_app.core import ChessGame
from chess_app.grammar import ParseError, ValidationError, parse_challenge, expression_text
from chess_app.orchestration.runner import run_match
from chess_app.web.persistence import BatchStore
from chess_app.web.analysis import AnalysisJobs, ReplayMoveValues, continuation, position
from chess_app.web.batch_worker import run_isolated_match


class AgentConfig(BaseModel):
    type: str
    parameters: dict[str, Any] = Field(default_factory=dict)


class BatchRequest(BaseModel):
    challenge: str
    challenged_color: Literal["white", "black", "both", "neither"]
    white_agent: AgentConfig
    black_agent: AgentConfig
    game_count: int = Field(default=8, ge=1, le=100)
    parallel_games: int = Field(default=1, ge=1, le=4)
    seed: int | None = None
    max_plies: int = Field(default=500, ge=1, le=5000)
    alternate_colors: bool = False
    natural_language: str | None = Field(default=None, max_length=10000)
    challenge_id: str | None = Field(default=None, pattern=r"^CH\d{6}(?:-\d{4})?$")
    original_prediction: str | None = Field(default=None, max_length=10000)
    parser_checkpoint: str | None = Field(default=None, max_length=200)


class AnalysisMoveRequest(BaseModel):
    fen: str
    move: str


class EvaluationRequest(BaseModel):
    fen: str
    challenge: str = ""
    challenged_color: Literal["white", "black"] | None = None


class ContinuationRequest(BaseModel):
    game_id: str
    ply: int = Field(ge=0)
    moves: list[str] = Field(default_factory=list, max_length=256)
    agent: AgentConfig | None = None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _color(value: str) -> chess.Color:
    return chess.WHITE if value == "white" else chess.BLACK


class BatchManager:
    def __init__(self, store: BatchStore, replay_values: ReplayMoveValues) -> None:
        self.store = store
        self.replay_values = replay_values
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chess-batches")
        self.lock = threading.RLock()
        self.cancelled: set[str] = set()
        self.active: set[str] = set()
        self.live: dict[str, dict[int, dict[str, Any]]] = {}

    def visible(self, batch: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if live := self.live.get(batch["id"]):
                live_games = [live[index] for index in sorted(live)]
                batch = {**batch, "live_game": live_games[0], "live_games": live_games}
            if batch["status"] in {"queued", "running", "cancelling"} and batch["id"] not in self.active:
                return {**batch, "status": "interrupted"}
        return batch

    def create(self, request: BatchRequest) -> dict[str, Any]:
        config = request.model_dump()
        challenged_key = f"{request.challenged_color}_agent"
        for key in ("white_agent", "black_agent"):
            if config[key]["type"] == "ppo" and key != challenged_key and request.challenged_color != "both":
                raise ValueError("Reward-machine PPO can only be assigned to the challenged color")
        ChessGame(request.challenge, chess.WHITE)
        for key in ("white_agent", "black_agent"):
            agent = agent_registry.create(config[key], seed=request.seed)
            close = getattr(agent, "close", None)
            if callable(close):
                close()
        batch = {
            "id": str(uuid4()), "created_at": _now(), "updated_at": _now(),
            "status": "queued", "completed_games": 0, "games": [],
            **config,
        }
        with self.lock:
            self.store.save(batch)
            self.active.add(batch["id"])
        future = self.executor.submit(self._run, batch["id"])
        def forget(completed):
            with self.lock:
                self.active.discard(batch["id"])
                self.cancelled.discard(batch["id"])
                self.live.pop(batch["id"], None)
                if error := completed.exception():
                    logging.getLogger(__name__).error("Batch worker failed", exc_info=error)
                    failed = self.store.load(batch["id"])
                    failed.update(status="error", error=str(error), updated_at=_now())
                    self.store.save(failed)
        future.add_done_callback(forget)
        return batch

    def _run(self, batch_id: str) -> None:
        with self.lock:
            batch = self.store.load(batch_id)
            if batch_id in self.cancelled:
                batch["status"] = "cancelled"
                batch["updated_at"] = _now()
                self.store.save(batch)
                return
            batch["status"] = "running"
            batch["updated_at"] = _now()
            self.store.save(batch)
        workers = min(batch.get("parallel_games", 1), batch["game_count"])

        def stopped():
            with self.lock:
                return batch_id in self.cancelled

        def play(index):
            if stopped():
                return index, None
            game_seed = None if batch["seed"] is None else batch["seed"] + index * 2
            assignment = batch["challenged_color"]
            swapped = batch.get("alternate_colors", False) and index % 2 == 1
            if swapped:
                assignment = {"white": "black", "black": "white"}.get(assignment, assignment)
            white, black = batch["white_agent"], batch["black_agent"]
            if swapped:
                white, black = black, white

            def publish(record):
                # Match records append immutable entries, so copy the changing lists only.
                snapshot = {**record, "colors_swapped": swapped, "game_number": index + 1}
                for field in ("moves", "challenge_progress_by_ply", "black_challenge_progress_by_ply"):
                    if snapshot[field] is not None:
                        snapshot[field] = list(snapshot[field])
                with self.lock:
                    self.live.setdefault(batch_id, {})[index] = snapshot

            options = dict(
                challenge=batch["challenge"],
                challenged_color=None if assignment == "neither" else _color(assignment),
                both_constrained=assignment == "both",
                white_config=white, black_config=black,
                seed=game_seed, max_plies=batch["max_plies"], batch_id=batch_id,
            )
            game = (run_match(**options, on_progress=publish, should_stop=stopped) if workers == 1
                    else run_isolated_match(options, publish, stopped))
            game.update(colors_swapped=swapped, game_number=index + 1)
            return index, game

        finished = {}

        def save_result(index, game):
            if game is None:
                return
            with self.lock:
                self.live.get(batch_id, {}).pop(index, None)
                finished[index] = game
                batch["games"] = [finished[number] for number in sorted(finished)]
                batch["completed_games"] = sum(item["status"] != "cancelled" for item in batch["games"])
                batch["aggregate_results"] = self._aggregate(batch["games"])
                if batch_id in self.cancelled:
                    batch["status"] = "cancelling"
                batch["updated_at"] = _now()
                self.store.save(batch)
            self.replay_values.prefetch(game)
        if workers == 1:
            for index in range(batch["game_count"]):
                if stopped():
                    break
                save_result(*play(index))
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(play, index) for index in range(batch["game_count"])]
                error = None
                for future in as_completed(futures):
                    try:
                        save_result(*future.result())
                    except Exception as exc:
                        error = exc
                        with self.lock:
                            self.cancelled.add(batch_id)
                if error is not None:
                    raise error
        with self.lock:
            batch["status"] = "cancelled" if batch_id in self.cancelled else "complete"
            batch["updated_at"] = _now()
            self.store.save(batch)

    @staticmethod
    def _aggregate(games: list[dict[str, Any]]) -> dict[str, int]:
        result = {"white_wins": 0, "black_wins": 0, "draws": 0, "violations": 0, "incomplete_or_errors": 0}
        for game in games:
            if game["winner"] == "white": result["white_wins"] += 1
            elif game["winner"] == "black": result["black_wins"] += 1
            elif game["result"] == "1/2-1/2": result["draws"] += 1
            if game["termination_reason"] in {"challenge_violation", "no_compliant_moves"}: result["violations"] += 1
            if game["status"] in {"incomplete", "error"}: result["incomplete_or_errors"] += 1
        return result

    def cancel(self, batch_id: str) -> dict[str, Any]:
        with self.lock:
            batch = self.store.load(batch_id)
            if batch_id not in self.active:
                return self.visible(batch)
            if batch["status"] in {"queued", "running"}:
                self.cancelled.add(batch_id)
                batch["status"] = "cancelling"
                batch["updated_at"] = _now()
                self.store.save(batch)
            return self.visible(batch)


def create_app(*, storage_path: Path | None = None) -> FastAPI:
    store = BatchStore(storage_path or Path("generated_games") / "batches")
    replay_values = ReplayMoveValues()
    manager = BatchManager(store, replay_values)
    analysis_jobs = AnalysisJobs()
    dataset_app = None
    try:
        from dataset_viewer.backend.api import create_app as create_dataset_app
        dataset_app = create_dataset_app()
    except ImportError:
        pass

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        async with AsyncExitStack() as stack:
            stack.callback(replay_values.close)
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

        root = Path(__file__).resolve().parents[2]
        catalog = json.loads((root / "checkpoints/chess/catalog.json").read_text(encoding="utf-8"))
        checkpoint = (root / catalog["checkpoint"]).resolve()
        nnue = default_nnue_path()
        if not checkpoint.is_file():
            return []
        return [{"id": catalog["id"], "name": catalog["name"],
                 "path": str(checkpoint), "nnue": str(nnue), "available": nnue.is_file(),
                 "blocker": None if nnue.is_file() else
                    "Frozen Stockfish 18 NNUE helper with frozen_eval is not installed."}]

    @app.post("/api/challenges/validate")
    def validate_challenge(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            text = str(payload.get("challenge", ""))
            game = ChessGame(text, chess.WHITE)
            def node(item):
                if hasattr(item, "args"):
                    return {"text": getattr(item, "kind", None) or item.name,
                            "children": [node(child) for child in item.args]}
                return {"text": expression_text(item)}
            return {"valid": True, "rule_count": len(game.rules),
                    "rules": [node(rule) for rule in parse_challenge(text).rules]}
        except (ParseError, ValidationError, ValueError) as exc:
            return {"valid": False, "error": str(exc)}

    @app.post("/api/batches", status_code=202)
    def create_batch(request: BatchRequest) -> dict[str, Any]:
        try:
            return manager.create(request)
        except (ParseError, ValidationError, ValueError, OSError, chess.engine.EngineError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/batches")
    def list_batches() -> list[dict[str, Any]]:
        with manager.lock:
            return [manager.visible(batch) for batch in store.list()]

    @app.get("/api/batches/{batch_id}")
    def get_batch(batch_id: str) -> dict[str, Any]:
        try:
            with manager.lock:
                return manager.visible(store.load(batch_id))
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(404, "batch not found") from exc

    @app.get("/api/games/{game_id}")
    def get_game(game_id: str) -> dict[str, Any]:
        with manager.lock:
            for batch in store.list():
                for live in manager.live.get(batch["id"], {}).values():
                    if live["id"] == game_id:
                        return live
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

    @app.post("/api/analysis/position")
    def analyze_position(request: ContinuationRequest):
        try:
            game, mirrored = continuation(get_game(request.game_id), request.ply, request.moves)
            return position(game, mirrored, request.ply + len(request.moves))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/analysis/jobs", status_code=202)
    def start_analysis(request: ContinuationRequest):
        try:
            if request.agent is None:
                raise ValueError("Select an analysis agent")
            game, mirrored = continuation(get_game(request.game_id), request.ply, request.moves)
            return analysis_jobs.create(game, mirrored, request.agent.model_dump())
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/analysis/move-values")
    def move_values(request: ContinuationRequest):
        try:
            return replay_values.get(get_game(request.game_id), request.ply, request.moves)
        except (ValueError, OSError, RuntimeError, ImportError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/analysis/jobs/{job_id}")
    def analysis_status(job_id: str):
        try:
            return analysis_jobs.get(job_id)
        except KeyError as exc:
            raise HTTPException(404, "Analysis job not found") from exc

    @app.post("/api/analysis/jobs/{job_id}/cancel")
    def cancel_analysis(job_id: str):
        try:
            return analysis_jobs.cancel(job_id)
        except KeyError as exc:
            raise HTTPException(404, "Analysis job not found") from exc

    @app.post("/api/evaluations")
    def evaluate(_: EvaluationRequest) -> dict[str, Any]:
        return {"available": False, "provider": None, "score": None, "message": "No evaluator is configured."}

    if dataset_app is not None:
        # Retain the dataset viewer unchanged behind a collision-free prefix.
        app.mount("/dataset-api", dataset_app)

    return app


app = create_app()
