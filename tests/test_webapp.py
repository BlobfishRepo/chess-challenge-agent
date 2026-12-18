import json
import random
import time

import chess
import pytest
from fastapi.testclient import TestClient

from chess_app.agents import AgentDefinition, AgentParameter, AgentRegistry, RandomAgent, agent_registry
from chess_app.orchestration.runner import run_match
from chess_app.web.api import create_app
from chess_app.web.persistence import BatchStore


def config():
    return {"type": "random", "parameters": {}}


class ScriptedAgent:
    def __init__(self, moves):
        self.moves = iter(moves)

    def choose_move(self, _state):
        return next(self.moves)


def scripted_registry():
    registry = AgentRegistry()
    registry.register(AgentDefinition(
        "scripted", "Scripted", "", (AgentParameter("moves", "array", True),),
        lambda parameters, seed: ScriptedAgent(parameters["moves"]),
    ))
    return registry


def scripted(*moves):
    return {"type": "scripted", "parameters": {"moves": list(moves)}}


def test_agent_registry_metadata_validation_and_seed():
    assert {"random", "ppo", "mcts-checkpoint", "rollout-mcts"} <= {item.type for item in agent_registry.definitions()}
    first = agent_registry.create(config(), seed=4)
    second = agent_registry.create(config(), seed=4)
    state_moves = tuple(move.uci() for move in chess.Board().legal_moves)
    from chess_app.core.player import GameSnapshot
    state = GameSnapshot(chess.STARTING_FEN, chess.WHITE, state_moves, state_moves, None)
    assert first.choose_move(state) == second.choose_move(state)


def test_mcts_rejects_wrong_helper_before_constructing_evaluator(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from chess_app.agents.mcts_agent import CheckpointMCTSAgent
    from chess_app.mcts_training import core_stockfish_eval, network

    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    helper = tmp_path / "stockfish"
    helper.write_bytes(b"wrong build")
    monkeypatch.setattr(network, "load_checkpoint", lambda *args, **kwargs: (
        None, {"metadata": {"frozen_nnue_sha256": "0" * 64}},
    ))
    monkeypatch.setattr(core_stockfish_eval, "candidate_evaluator",
                        lambda *args: pytest.fail("Unverified helper reached evaluator"))
    with pytest.raises(ValueError, match="Frozen NNUE helper checksum mismatch"):
        CheckpointMCTSAgent(checkpoint, helper)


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


def test_black_challenge_is_enforced_when_both_players_are_assigned():
    challenge = "CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),EQ(TO(T),e5))))"
    record = run_match(challenge=challenge, challenged_color=chess.WHITE, both_constrained=True,
                       white_config=scripted("e2e4"), black_config=scripted("e7e5"),
                       registry=scripted_registry(), max_plies=2)
    assert record["challenged_color"] == "both"
    assert record["winner"] == "white"
    assert record["rejected_attempt"]["uci"] == "e7e5"


def test_old_active_runs_are_reported_as_interrupted_without_rewriting(tmp_path):
    store = BatchStore(tmp_path)
    store.save({"id": "old", "status": "running"})
    with TestClient(create_app(storage_path=tmp_path)) as client:
        assert client.get("/api/batches/old").json()["status"] == "interrupted"
    assert store.load("old")["status"] == "running"


def test_parallel_alternating_batch_swaps_agents_and_their_challenge(tmp_path):
    with TestClient(create_app(storage_path=tmp_path)) as client:
        response = client.post("/api/batches", json={
            "challenge": "CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T))))",
            "challenged_color": "white", "alternate_colors": True,
            "white_agent": {"type": "rollout-mcts", "parameters": {"simulations": 2, "plies": 1}},
            "black_agent": config(), "game_count": 2, "parallel_games": 2, "max_plies": 2, "seed": 19,
            "natural_language": "White may not capture.", "challenge_id": "CH000042",
        })
        assert response.status_code == 202, response.text
        endpoint = f'/api/batches/{response.json()["id"]}'
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            result = client.get(endpoint).json()
            if result["status"] == "complete":
                break
            time.sleep(.02)
        assert result["completed_games"] == 2
        assert result["challenge_id"] == "CH000042"
        first, second = result["games"]
        assert [first["game_number"], second["game_number"]] == [1, 2]
        assert first["challenged_color"] == "white" and second["challenged_color"] == "black"
        assert first["white_agent"] == second["black_agent"]
        assert first["seed"] == 19 and second["seed"] == 21
        search = second["moves"][1]["search"]
        assert search["simulations"] == 2
        assert sum(row["visits"] for row in search["candidates"]) == 2


def test_live_updates_and_cancellation_preserve_committed_moves(tmp_path, monkeypatch):
    from threading import Event

    release = Event()

    class WaitingBlack:
        def choose_move(self, state):
            release.wait(5)
            return "e7e5"

    registry = scripted_registry()
    registry.register(AgentDefinition("wait", "Wait", "", (), lambda *_: WaitingBlack()))
    monkeypatch.setattr(agent_registry, "create", registry.create)
    with TestClient(create_app(storage_path=tmp_path)) as client:
        response = client.post("/api/batches", json={
            "challenge": "CHALLENGE()", "challenged_color": "neither",
            "white_agent": scripted("e2e4"), "black_agent": {"type": "wait"},
            "game_count": 1, "max_plies": 2,
        })
        assert response.status_code == 202, response.text
        endpoint = f'/api/batches/{response.json()["id"]}'
        try:
            for _ in range(100):
                result = client.get(endpoint).json()
                if (result.get("live_game") or {}).get("ply_count") == 1:
                    break
                time.sleep(.02)
            assert result["live_game"]["moves"][0]["uci"] == "e2e4"
            assert client.post(f"{endpoint}/cancel").json()["status"] == "cancelling"
        finally:
            release.set()
        for _ in range(100):
            result = client.get(endpoint).json()
            if result["status"] == "cancelled":
                break
            time.sleep(.02)
        assert result["status"] == "cancelled" and result["completed_games"] == 0
        assert result["games"][0]["ply_count"] == 1 and "live_game" not in result


def test_analysis_replays_obligations_and_keeps_original_history(tmp_path):
    record = run_match(
        challenge="CHALLENGE(WHEN(EQ(TO(T),e4),EQ(TO(T),f3)))",
        challenged_color=chess.WHITE, white_config=scripted("e2e4"), black_config=scripted("e7e5"),
        registry=scripted_registry(), max_plies=2,
    )
    BatchStore(tmp_path).save({"id": "test", "status": "complete", "games": [record]})
    with TestClient(create_app(storage_path=tmp_path)) as client:
        request = {"game_id": record["id"], "ply": 2}
        result = client.post("/api/analysis/position", json=request).json()
        assert set(result["compliant"]) == {"g1f3", "d1f3", "f2f3"}
        assert "d2d4" in result["legal"] and "d2d4" in result["excluded"]
        assert result["progress"]["rules"][0]["progress"]["obligation_count"] == 1
        response = client.post("/api/analysis/position", json={**request, "moves": ["d2d4"]})
        assert response.status_code == 422
        branch = client.post("/api/analysis/position", json={**request, "moves": ["g1f3"]}).json()
        assert branch["progress"]["rules"][0]["progress"]["obligation_count"] == 0
        assert client.get(f'/api/games/{record["id"]}').json()["ply_count"] == 2


def test_match_records_versioned_rm_history_aligned_with_every_ply(tmp_path):
    challenge = "CHALLENGE(ACHIEVE(EQ(TO(T),e4)),SEQUENCE(EQ(TO(T),e4),EQ(TO(T),e5)))"
    record = run_match(challenge=challenge, challenged_color=chess.WHITE,
                       white_config=scripted("e2e4"), black_config=scripted("e7e5"),
                       registry=scripted_registry(), max_plies=2)
    assert record["record_schema_version"] == 2 and record["grammar_version"] == "1.1.0"
    assert record["challenge"] == challenge
    assert len(record["challenge_progress_by_ply"]) == record["ply_count"] + 1 == 3
    assert [item["ply"] for item in record["challenge_progress_by_ply"]] == [0, 1, 2]
    assert record["challenge_progress_by_ply"][0]["fen"] == record["initial_fen"]
    assert [item["fen"] for item in record["challenge_progress_by_ply"][1:]] == [
        move["fen_after"] for move in record["moves"]
    ]
    assert [item["rule_id"] for item in record["challenge_rules"]] == ["rule-1", "rule-2"]
    assert record["challenge_progress_by_ply"][0]["rules"][0]["status"] == "pending"
    assert record["challenge_progress_by_ply"][1]["rules"][0]["status"] == "satisfied"
    assert record["challenge_progress_by_ply"][2]["rules"][1]["progress"]["stage"] == 2
    json.dumps(record)  # No Python AST or tuple objects leak into persistence.
    store = BatchStore(tmp_path)
    batch = {"id": "rm-history", "created_at": "now", "games": [record]}
    store.save(batch)
    assert store.load("rm-history")["games"][0]["challenge_progress_by_ply"] == record["challenge_progress_by_ply"]


def test_repeated_obligations_and_rejected_moves_serialize_without_fake_plies():
    repeated = run_match(
        challenge="CHALLENGE(WHEN(OR(EQ(TO(T),e4),EQ(TO(T),e5)),EQ(TO(T),f3)))",
        challenged_color=chess.WHITE, white_config=scripted("e2e4"), black_config=scripted("e7e5"),
        registry=scripted_registry(), max_plies=2,
    )
    progress = repeated["challenge_progress_by_ply"][-1]["rules"][0]["progress"]
    assert progress["obligation_count"] == 2 and progress["trigger_plies"] == [1, 2]
    assert progress["next_self_turns"] == [2, 2]

    rejected = run_match(
        challenge="CHALLENGE(FORBID(EQ(TO(T),f3)))", challenged_color=chess.WHITE,
        white_config=scripted("g1f3"), black_config=scripted(), registry=scripted_registry(), max_plies=2,
    )
    assert rejected["ply_count"] == 0 and rejected["rejected_attempt"]["uci"] == "g1f3"
    assert len(rejected["challenge_progress_by_ply"]) == 1


def test_terminal_finalization_is_in_final_committed_ply_snapshot():
    record = run_match(
        challenge="CHALLENGE(AT_END(CHECKMATE(T)))", challenged_color=chess.WHITE,
        initial_fen="7k/5K2/6Q1/8/8/8/8/8 w - - 0 1",
        white_config=scripted("g6g7"), black_config=scripted(), registry=scripted_registry(), max_plies=2,
    )
    assert record["ply_count"] == 1 and len(record["challenge_progress_by_ply"]) == 2
    final = record["challenge_progress_by_ply"][1]
    assert final["challenge_satisfied"] and final["rules"][0]["status"] == "satisfied"

    initial_terminal = run_match(
        challenge="CHALLENGE()", challenged_color=chess.WHITE,
        initial_fen="7k/6Q1/6K1/8/8/8/8/8 b - - 0 1",
        white_config=scripted(), black_config=scripted(), registry=scripted_registry(), max_plies=2,
    )
    assert initial_terminal["ply_count"] == 0
    assert len(initial_terminal["challenge_progress_by_ply"]) == 1


def test_violation_can_be_caused_by_either_player():
    always = "CHALLENGE(FORBID(EQ(ACTOR(T), OPP)))"
    record = run_match(challenge=always, challenged_color=chess.WHITE, white_config=config(), black_config=config(), seed=1, max_plies=10)
    assert record["termination_reason"] == "challenge_violation"
    assert record["winner"] == "black"
    assert record["rejected_attempt"] is None
    assert record["ply_count"] == 2
    assert record["moves"][-1]["color"] == "black"
    assert record["violated_rules"]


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
        assert all(len(game["challenge_progress_by_ply"]) == game["ply_count"] + 1 for game in batch["games"])


def test_api_rejects_ppo_on_unchallenged_side_before_loading_checkpoint(tmp_path):
    with TestClient(create_app(storage_path=tmp_path)) as client:
        response = client.post("/api/batches", json={
            "challenge": "CHALLENGE()", "challenged_color": "white",
            "white_agent": config(), "black_agent": {"type": "ppo", "parameters": {}},
            "game_count": 1, "max_plies": 2,
        })
        assert response.status_code == 422
        assert "challenged color" in response.json()["detail"]
