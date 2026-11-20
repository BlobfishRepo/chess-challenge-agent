"""Opening pairing, cutoff accounting, safe setup and a real engine smoke test."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

import chess
import pytest

from chess_app.core import ChessGame
from chess_app.mcts import ladder
from chess_app.mcts.validation import evaluate_matches
from chess_app.rl.challenges import ChallengeSpec
from chess_app.rl.opponents import make_opponent


def test_openings_are_legal_and_shared_by_color_pairs():
    for _, sequence in ladder.OPENINGS:
        board = chess.Board()
        for move in sequence.split():
            board.push_uci(move)
        assert not board.is_game_over()
    opening = ladder.OPENINGS[0][1].split()
    result = evaluate_matches(lambda seed: make_opponent("random", seed),
        (ChallengeSpec("standard", "CHALLENGE()"),), opponent="random", games=2,
        max_plies=1, opening_sequences=(opening,), verbose=False)
    a, b = result["episodes"]
    assert a["opening"] == b["opening"] == opening
    assert a["moves"][:6] == b["moves"][:6] == opening
    assert (a["color"], b["color"]) == ("white", "black")
    assert a["initial_fen"] == b["initial_fen"] == chess.STARTING_FEN
    with pytest.raises(ValueError, match="Illegal move"):
        evaluate_matches(lambda seed: None, (ChallengeSpec("standard", "CHALLENGE()"),),
                         games=2, opening_sequences=(["e2e5"],))


def test_cutoffs_produce_score_bounds_not_draws():
    rows = [{"outcome": outcome, "seconds": 1.} for outcome in ["win", "draw", "loss", "truncated"]]
    result = ladder.summarize(rows)
    assert result["draws"] == result["cutoffs"] == 1
    assert result["score_lower"] == .375
    assert result["score_upper"] == .625
    assert result["score_completed"] == .5
    assert ladder.summarize([])["score_lower"] is None


def test_stockfish_receives_history_and_distinct_game_tokens():
    from types import SimpleNamespace
    calls = []
    class Engine:
        def play(self, board, limit, game):
            calls.append((list(board.move_stack), limit.nodes, game))
            return SimpleNamespace(move=next(iter(board.legal_moves)))
    game = ChessGame("CHALLENGE()", chess.WHITE)
    game.submit_move("e2e4")
    engine = Engine()
    one, two = ladder.StockfishPlayer(engine, 5000), ladder.StockfishPlayer(engine, 5000)
    assert one.choose_move(game.snapshot()) in game.snapshot().legal_moves
    one.choose_move(game.snapshot())
    two.choose_move(game.snapshot())
    assert calls[0][0] == [chess.Move.from_uci("e2e4")]
    assert calls[0][1] == 5000
    assert calls[0][2] is calls[1][2] and calls[0][2] is not calls[2][2]


@pytest.mark.parametrize("valid", [True, False])
def test_setup_verifies_entire_archive_and_ignores_unexpected_paths(tmp_path, monkeypatch, valid):
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as tar:
        for name, payload in [("stockfish/stockfish-ubuntu-x86-64", b"test executable"),
                              ("../../outside", b"must not extract")]:
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            tar.addfile(member, io.BytesIO(payload))
    payload = archive.getvalue()
    monkeypatch.setattr(ladder.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(payload))
    monkeypatch.setattr(ladder, "STOCKFISH_SHA256", hashlib.sha256(payload).hexdigest() if valid else "0"*64)
    target = tmp_path / "engine"
    if valid:
        executable = ladder.setup_stockfish(target)
        assert executable.read_bytes() == b"test executable"
        assert ladder.setup_stockfish(target) == executable
        executable.write_bytes(b"tampered")
        with pytest.raises(ValueError, match="verification"):
            ladder.setup_stockfish(target)
    else:
        with pytest.raises(ValueError, match="checksum mismatch"):
            ladder.setup_stockfish(target)
        assert not (target / "download.json").exists()
    assert not (tmp_path.parent / "outside").exists()


def test_real_ladder_all_rungs_exports_and_preserves_models(tmp_path):
    torch = pytest.importorskip("torch")
    engine = Path("artifacts/mcts/engine-knowledge-20261114-v1/teacher-engine/stockfish/stockfish-windows-x86-64-avx2.exe")
    if not engine.is_file():
        pytest.skip("Local read-only Stockfish executable not present")
    from chess_app.mcts.network import load_checkpoint, enable_learned_value, with_value_blend, save_checkpoint
    torch.set_num_threads(2)
    parent, _ = load_checkpoint(Path("artifacts/mcts/remote-bootstrap-v1/final.pt"))
    parent = enable_learned_value(parent)
    run = tmp_path / "training"
    run.mkdir()
    for filename, weight in [("initial.pt", 0.), ("iteration-0727.pt", .1), ("final.pt", 0.)]:
        save_checkpoint(run / filename, with_value_blend(parent, weight))
    hashes = {p.name: ladder.file_hash(p) for p in run.glob("*.pt")}
    output = tmp_path / "ladder"
    command = ["run", "--run", str(run), "--output", str(output), "--stockfish", str(engine),
               "--device", "cpu", "--games", "2", "--simulations", "1", "--max-plies", "2",
               "--stockfish-nodes", "100", "--seconds", "120"]
    ladder.main(command)
    report = json.loads((output / "results.json").read_text())
    assert report["evaluation_complete"]
    assert report["planned_games"] == report["played_games"] == 22
    assert report["configuration"]["stockfish"]["options"]["Skill Level"] == 0
    assert report["configuration"]["checkpoints"]["checkpoint-727"]["neural_search_weight"] == .1
    assert {p.name: ladder.file_hash(p) for p in run.glob("*.pt")} == hashes
    records = [json.loads(line) for line in (output / "games.jsonl").read_text().splitlines()]
    assert len(records) == 22
    assert all(r["challenge"] == "standard" and not r["agent_error"] for r in records)
    assert len({tuple(r["opening"]) for r in records}) == 1
    for name in ("ladder_scores", "ladder_outcomes"):
        for extension in ("pdf", "png", "svg"):
            assert (output / "plots" / f"{name}.{extension}").stat().st_size > 1000
    with pytest.raises(FileExistsError, match="already exists"):
        ladder.main(command)
