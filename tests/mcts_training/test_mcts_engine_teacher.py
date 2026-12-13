"""Strong offline labels must preserve chess perspective and RM semantics."""
import json

import chess
import chess.engine
import numpy as np
import pytest

pytest.importorskip("torch")
from chess_app.core import ChessGame
from chess_app.mcts_training.engine_teacher import board_group, engine_targets, retained_rm_samples
from chess_app.mcts_training.network import (EngineKnowledgePolicyValueNet, NeuralEvaluator,
                                    load_checkpoint, save_checkpoint)
from chess_app.mcts_training.search import HeuristicEvaluator, MCTSAgent, SearchConfig


class FakeEngine:
    def analyse(self, board, limit, *, multipv, root_moves, game):
        assert multipv == len(root_moves) and limit.nodes == 1234
        return [{"pv": [move], "score": chess.engine.PovScore(chess.engine.Cp(200 if i == 0 else -200), board.turn),
                 "wdl": chess.engine.PovWdl(chess.engine.Wdl(800, 100, 100), board.turn), "depth": 10, "nodes": 1234}
                for i, move in enumerate(root_moves)]


@pytest.mark.parametrize("fen", [chess.STARTING_FEN,
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"])
def test_teacher_perspective_all_moves_and_no_mutation(fen):
    game = ChessGame("CHALLENGE()", chess.WHITE, fen)
    before = game.snapshot()
    sample, metadata = engine_targets(game, FakeEngine(), nodes=1234)
    assert np.isclose(sum(sample.probabilities), 1)
    assert np.isclose(sample.value, .7)
    assert sample.probabilities[0] > sample.probabilities[1]
    assert len(sample.actions) == game.board.legal_moves.count()
    assert metadata["depth_min"] == 10
    assert game.snapshot() == before


def test_engine_refuses_temporal_rules_even_before_any_current_move_restriction():
    game = ChessGame("CHALLENGE(WITHIN(20,AND(EQ(ACTOR(T),SELF),CAPTURE(T))))", chess.WHITE)
    assert len(game.compliant_moves()) == game.board.legal_moves.count()
    with pytest.raises(ValueError, match="reward-machine"):
        engine_targets(game, FakeEngine())


def test_teacher_rejects_missing_moves():
    class Incomplete(FakeEngine):
        def analyse(self, *args, **kwargs):
            return super().analyse(*args, **kwargs)[:-1]
    with pytest.raises(RuntimeError, match="every legal"):
        engine_targets(ChessGame(), Incomplete(), nodes=1234)


def test_top_k_teacher_labels_do_not_invent_scores_for_unsearched_moves():
    class TopEngine:
        def analyse(self,board,limit,*,multipv,root_moves,game):
            assert multipv==3 and len(root_moves)==20
            return [{"pv":[move],"score":chess.engine.PovScore(chess.engine.Cp(100-i*50),board.turn),
                "wdl":chess.engine.PovWdl(chess.engine.Wdl(700,200,100),board.turn),"depth":15,"nodes":1234}
                for i,move in enumerate(root_moves[:multipv])]
    sample,report=engine_targets(ChessGame(),TopEngine(),nodes=1234,top_k=3)
    assert len(sample.actions)==20 and sum(p>0 for p in sample.probabilities)==3
    assert sum(sample.probabilities)==pytest.approx(1.)
    assert len(report["scores_cp"])==3 and report["requested_pv"]==3
    assert "unscored" in report["policy_target"]


def test_board_groups_ignore_clocks_but_keep_turn_and_rights():
    first = chess.Board()
    second = chess.Board()
    second.fullmove_number = 19
    second.halfmove_clock = 34
    assert board_group(first) == board_group(second)
    second.turn = chess.BLACK
    assert board_group(first) != board_group(second)


def test_engine_checkpoint_roundtrip_and_exact_foundation(tmp_path):
    import torch
    torch.set_num_threads(1)
    game = ChessGame()
    model = EngineKnowledgePolicyValueNet(policy_scale=.5, value_scale=.75)
    moves = tuple(move.uci() for move in game.compliant_moves())
    assert NeuralEvaluator(model).evaluate(game, moves) == HeuristicEvaluator().evaluate(game, moves)
    expected = MCTSAgent(SearchConfig(simulations=4), seed=10).search(game)
    actual = MCTSAgent(SearchConfig(simulations=4), NeuralEvaluator(model), seed=10).search(game)
    assert actual.visits == expected.visits
    path = tmp_path / "engine.pt"
    save_checkpoint(path, model)
    restored, document = load_checkpoint(path)
    assert type(restored) is EngineKnowledgePolicyValueNet
    assert restored.policy_limit == 4 and restored.value_limit == 1
    assert restored.policy_scale == .5 and restored.value_scale == .75
    assert document["schema"]["format"].endswith("v4")


def test_rm_replay_board_overlap_never_crosses_split(tmp_path):
    from chess_app.mcts_training.pretrain import save_corpus
    from chess_app.mcts_training.knowledge import knowledge_inputs
    from chess_app.mcts_training.state import encode_game_observation
    from chess_app.mcts_training.train import Sample
    from chess_app.rl.encoding import encode_move
    samples, rows = [], []
    for split, color, history in [("train", True, []), ("validation", False, []),
                                  ("train", True, ["e2e4"])]:
        game = ChessGame("CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CASTLE(T))))", color)
        for move in history:
            game.submit_move(move)
        moves = tuple(move.uci() for move in game.compliant_moves())
        base, value, features = knowledge_inputs(game, moves)
        samples.append(Sample(encode_game_observation(game), [encode_move(chess.Move.from_uci(move)) for move in moves],
                              base, value, base, value, features))
        rows.append({"split": split, "grammar": "CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CASTLE(T))))",
                     "challenged_color": color, "initial_fen": chess.STARTING_FEN, "history": history,
                     "kind": "game_position"})
    corpus = tmp_path / "teacher.npz"
    manifest = tmp_path / "manifest.json"
    save_corpus(corpus, samples, [row["split"] for row in rows], {"format": "knowledge-teacher-corpus-v1"})
    manifest.write_text(json.dumps({"positions_index": rows}))
    kept, splits, index, assignments, _ = retained_rm_samples(corpus, manifest)
    assert len(kept) == 2 and splits == ["validation", "train"]
    assert len(assignments) == 2
    kept, splits, index, assignments, _ = retained_rm_samples(corpus, manifest, ordinary_only=True)
    assert kept == [] and splits == [] and index == []


def test_match_runner_accepts_search_opponent_without_new_product_agent():
    from chess_app.mcts_training.validation import evaluate_matches
    from chess_app.rl.challenges import load_challenges
    calls = []
    def factory(seed):
        calls.append(seed)
        return MCTSAgent(SearchConfig(simulations=1), seed=seed)
    report = evaluate_matches(factory, load_challenges(["standard"]), opponent="heuristic_mcts",
                              opponent_factory=factory, games=2, max_plies=2, opening_plies=0,
                              max_seconds=10, verbose=False)
    assert len(calls) == 4
    assert report["summary"]["agent_errors"] == 0
    assert report["opponent"] == "heuristic_mcts"


def test_early_stopping_retains_best_weights_and_reports_actual_work(tmp_path, monkeypatch):
    import torch
    from chess_app.mcts_training import pretrain
    from chess_app.mcts_training.io import suite_fingerprint
    from chess_app.rl.mate_positions import generate_suite, write_suite
    suite = generate_suite(20, 134)
    suite_path = tmp_path / "suite.json"
    write_suite(suite_path, suite)
    sample, _ = engine_targets(ChessGame(), FakeEngine(), nodes=1234)
    monkeypatch.setattr(pretrain, "load_corpus", lambda path: ([sample], [sample],
                        {"suite_sha256": suite_fingerprint(suite)}))
    scores = iter([1., 1., .8, .9, 1., .8])  # initial, foundation, 3 epochs, selected final
    monkeypatch.setattr(pretrain, "measure", lambda *a, **k: {"objective": next(scores),
                        "policy_kl": 0., "value_mse": 0., "teacher_top_move_agreement": 0.})
    def update(model, *args, **kwargs):
        with torch.no_grad():
            model.value[-1].bias.add_(1.)
        return {"updates": 1, "policy_loss": 0., "value_loss": 0.}
    monkeypatch.setattr(pretrain, "optimize", update)
    output = tmp_path / "pilot"
    assert pretrain.main(["--output", str(output), "--suite", str(suite_path),
                          "--corpus", str(tmp_path / "source.npz"), "--engine-residual",
                          "--epochs", "10", "--patience", "2", "--threads", "1"]) == 0
    final, _ = load_checkpoint(output / "final.pt")
    last, _ = load_checkpoint(output / "last.pt")
    report = json.loads((output / "summary.json").read_text())
    assert report["epochs_run"] == 3 and report["epochs_requested"] == 10
    assert report["selected_epoch"] == 1 and report["optimizer_updates"] == 3
    assert float(final.value[-1].bias.item()) == 1.
    assert float(last.value[-1].bias.item()) == 3.


def test_generator_updates_existing_foundation_progress_and_finishes_corpus(tmp_path, monkeypatch):
    """Exercise real legal trajectories through both the 128/256 progress updates."""
    import random
    from types import SimpleNamespace
    from chess_app.mcts_training import engine_teacher
    from chess_app.mcts_training.extensive_state import atomic_json
    from chess_app.mcts_training.io import suite_fingerprint
    from chess_app.mcts_training.pretrain import load_corpus, save_corpus
    from chess_app.rl.mate_positions import generate_suite, write_suite

    suite = generate_suite(20, 17)
    suite_path = tmp_path / "positions.json"
    write_suite(suite_path, suite)
    samples, rows = [], []
    for split, position in (("train", suite.train[0]), ("validation", suite.test[0])):
        game = ChessGame("CHALLENGE()", True, position.fen)
        sample, _ = engine_targets(game, FakeEngine(), nodes=1234)
        samples.append(sample)
        rows.append({"split": split, "grammar": "CHALLENGE()", "challenged_color": True,
            "initial_fen": position.fen, "history": [], "kind": "tactic"})
    corpus, manifest = tmp_path / "old-teacher.npz", tmp_path / "old-manifest.json"
    save_corpus(corpus, samples, ["train", "validation"],
        {"format": "knowledge-teacher-corpus-v1", "suite_sha256": suite_fingerprint(suite)})
    manifest.write_text(json.dumps({"positions_index": rows}))
    engine_path = tmp_path / "engine-fixture"
    engine_path.write_bytes(b"UCI test fixture; never executed")

    class Process(FakeEngine):
        id = {"name": "test-engine"}
        def __init__(self):
            self.rng = random.Random(9)
        def __enter__(self):
            return self
        def __exit__(self, *_):
            pass
        def configure(self, options):
            assert options["UCI_ShowWDL"] and options["Threads"] == 1
        def play(self, board, limit, *, game):
            return chess.engine.PlayResult(self.rng.choice(list(board.legal_moves)), None)
    monkeypatch.setattr(engine_teacher.chess.engine.SimpleEngine, "popen_uci", lambda *_: Process())
    progress = tmp_path / "progress.json"
    atomic_json(progress, {"phase": "generating_teacher_corpus", "positions_requested": 256})
    args = SimpleNamespace(output=tmp_path / "new-teacher", suite=suite_path, rm_corpus=corpus,
        rm_manifest=manifest, engine=engine_path, positions=256, minimum_positions=256, nodes=1234,
        temperature_cp=120., threads=1, seed=17, ordinary_only=True, progress_path=progress)
    engine_teacher.generate(args)
    final_progress = json.loads(progress.read_text())
    assert final_progress["positions"] == final_progress["positions_requested"] == 256
    train, validation, metadata = load_corpus(args.output / "teacher.npz")
    assert metadata["engine_positions"] == 256 and train and validation
    assert len(train)+len(validation) == 258
    assert (args.output / "teacher-manifest.json").is_file()
    assert (args.output / "positions.json").is_file()
    # A repeat cannot overwrite the completed corpus or its source inputs.
    before = (args.output / "teacher.npz").read_bytes()
    with pytest.raises(FileExistsError):
        engine_teacher.generate(args)
    assert (args.output / "teacher.npz").read_bytes() == before
