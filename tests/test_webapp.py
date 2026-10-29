import json
import random
import time

import chess
from fastapi.testclient import TestClient

from chess_app.agents import AgentDefinition, AgentRegistry, RandomAgent, agent_registry
from chess_app.orchestration.runner import run_match
from chess_app.web.api import create_app
from chess_app.web.persistence import BatchStore


def config():
    return {"type": "random", "parameters": {}}


def test_agent_registry_metadata_validation_and_seed():
    assert [item.type for item in agent_registry.definitions()] == ["random"]
    first = agent_registry.create(config(), seed=4)
    second = agent_registry.create(config(), seed=4)
    state_moves = tuple(move.uci() for move in chess.Board().legal_moves)
    from chess_app.core.player import GameSnapshot
    state = GameSnapshot(chess.STARTING_FEN, chess.WHITE, state_moves, state_moves, None)
    assert first.choose_move(state) == second.choose_move(state)


def test_match_maximum_plies_and_replay_positions():
    record = run_match(challenge="CHALLENGE()", challenged_color=chess.WHITE, white_config=config(), black_config=config(), seed=9, max_plies=4)
    assert record["status"] == "incomplete"
    assert record["termination_reason"] == "maximum_plies"
    assert record["result"] is None and len(record["moves"]) == 4
    board = chess.Board(record["initial_fen"])
    for item in record["moves"]:
        assert item["fen_before"] == board.fen()
        board.push_uci(item["uci"])
        assert item["fen_after"] == board.fen()


def test_violation_can_be_caused_by_either_player():
    always = "CHALLENGE(FORBID(EQ(ACTOR(T), OPP)))"
    record = run_match(challenge=always, challenged_color=chess.WHITE, white_config=config(), black_config=config(), seed=1, max_plies=10)
    assert record["termination_reason"] == "challenge_violation"
    assert record["winner"] == "black"
    assert record["rejected_attempt"]["color"] == "black"
    assert record["ply_count"] == 1


def test_agent_error_is_distinct(tmp_path):
    class Broken:
        def choose_move(self, state):
            raise RuntimeError("broken")
    registry = AgentRegistry()
    registry.register(AgentDefinition("broken", "Broken", "", (), lambda parameters, seed: Broken()))
    record = run_match(challenge="CHALLENGE()", challenged_color=chess.WHITE, white_config={"type":"broken","parameters":{}}, black_config={"type":"broken","parameters":{}}, registry=registry)
    assert record["status"] == "error" and record["termination_reason"] == "agent_error"
    assert "broken" in record["error"]


def test_atomic_persistence_round_trip(tmp_path):
    store = BatchStore(tmp_path)
    batch = {"id": "batch-1", "created_at": "now", "games": []}
    store.save(batch)
    assert store.load("batch-1") == batch
    assert store.list() == [batch]
    assert not list(tmp_path.glob("*.tmp"))


def test_api_validation_agents_analysis_and_batch(tmp_path):
    with TestClient(create_app(storage_path=tmp_path)) as client:
        assert client.get("/api/agents").json()[0]["type"] == "random"
        assert client.post("/api/challenges/validate", json={"challenge":"CHALLENGE(FORBID(CAPTURE(T)))"}).json()["valid"]
        assert not client.post("/api/challenges/validate", json={"challenge":"words"}).json()["valid"]
        start = chess.Board().fen()
        analysis = client.post("/api/analysis/move", json={"fen":start,"move":"e2e4"})
        assert analysis.status_code == 200 and analysis.json()["san"] == "e4"
        assert start == chess.Board().fen()
        response = client.post("/api/batches", json={"challenge":"CHALLENGE()", "challenged_color":"white", "white_agent":config(), "black_agent":config(), "game_count":2, "seed":3, "max_plies":2})
        assert response.status_code == 202
        batch_id = response.json()["id"]
        for _ in range(100):
            batch = client.get(f"/api/batches/{batch_id}").json()
            if batch["status"] == "complete":
                break
            time.sleep(.02)
        assert batch["status"] == "complete" and len(batch["games"]) == 2
        assert all(game["termination_reason"] == "maximum_plies" for game in batch["games"])
