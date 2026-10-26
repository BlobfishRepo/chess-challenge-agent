"""Checks for the one-decision learning diagnostic and its evaluation controls."""

import json
from collections import Counter

import chess
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("gymnasium")

from chess_app.rl.encoding import encode_move, moves_to_mask
from chess_app.rl.mate_env import MateInOneEnv
from chess_app.rl.mate_positions import generate_suite, load_suite, position_from_fen, symmetry_group, write_suite

MATE_FEN = "7k/5K2/6Q1/8/8/8/8/8 w - - 0 1"


def test_generated_suite_is_reproducible_balanced_valid_and_disjoint():
    suite = generate_suite()
    assert suite == generate_suite()
    assert suite != generate_suite(seed=1)
    assert len(suite.train) == 80 and len(suite.test) == 20
    assert not {p.group for p in suite.train} & {p.group for p in suite.test}
    assert len({p.group for p in suite.train + suite.test}) == 100
    for split, per_bucket in ((suite.train, 20), (suite.test, 5)):
        buckets = Counter()
        for position in split:
            board = chess.Board(position.fen)
            assert board.is_valid() and not board.is_game_over()
            piece = chess.QUEEN if board.pieces(chess.QUEEN, board.turn) else chess.ROOK
            buckets[(board.turn, piece)] += 1
            mates = []
            legal = list(board.legal_moves)
            for move in legal:
                board.push(move)
                if board.is_checkmate():
                    mates.append(move.uci())
                board.pop()
            assert tuple(sorted(mates)) == position.mating_moves
            assert 0 < len(mates) < len(legal)
        assert len(buckets) == 4 and set(buckets.values()) == {per_bucket}


def test_color_and_geometric_counterparts_share_a_group():
    board = chess.Board(MATE_FEN)
    group = symmetry_group(board)
    for candidate in (board.mirror(), board.transform(chess.flip_horizontal), board.transform(chess.flip_diagonal)):
        assert symmetry_group(candidate) == group


def test_large_suite_with_extra_defender_is_balanced_valid_and_disjoint():
    suite = generate_suite(count=1000, extra_defender=True)
    assert len(suite.train) == 800 and len(suite.test) == 200
    assert len({p.group for p in suite.train + suite.test}) == 1000
    for split, per_bucket in ((suite.train, 200), (suite.test, 50)):
        buckets = Counter()
        for position in split:
            board = chess.Board(position.fen)
            assert board.is_valid() and not board.is_game_over()
            assert len(board.piece_map()) == 4
            assert len(board.pieces(chess.KNIGHT, not board.turn) | board.pieces(chess.BISHOP, not board.turn)) == 1
            piece = chess.QUEEN if board.pieces(chess.QUEEN, board.turn) else chess.ROOK
            buckets[(board.turn, piece)] += 1
            mates = []
            for move in list(board.legal_moves):
                board.push(move)
                if board.is_checkmate():
                    mates.append(move.uci())
                board.pop()
            assert tuple(sorted(mates)) == position.mating_moves
            assert 0 < len(mates) < board.legal_moves.count()
        assert len(buckets) == 4 and set(buckets.values()) == {per_bucket}
    assert generate_suite(count=20, extra_defender=True) == generate_suite(count=20, extra_defender=True)


def test_impossible_bare_suite_fails_before_creating_run(tmp_path, capsys):
    with pytest.raises(ValueError, match="at most 360.*--extra-defender"):
        generate_suite(count=1000)
    pytest.importorskip("sb3_contrib")
    from chess_app.rl.mate_in_one import main

    run = tmp_path / "impossible-run"
    with pytest.raises(SystemExit):
        main(["train", "--positions", "1000", "--output", str(run)])
    assert not run.exists()
    assert "--extra-defender" in capsys.readouterr().err


def test_suite_loader_checks_labels_and_prevents_split_leakage(tmp_path):
    suite = generate_suite(count=20, seed=3)
    path = tmp_path / "positions.json"
    write_suite(path, suite)
    assert load_suite(path) == suite
    with pytest.raises(FileExistsError):
        write_suite(path, suite)
    document = json.loads(path.read_text())
    document["test"][0] = {**document["train"][0], "name": "other-name"}
    bad_split = tmp_path / "leak.json"
    bad_split.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="symmetry"):
        load_suite(bad_split)
    document = json.loads(path.read_text())
    document["train"][0]["mating_moves"] = []
    bad_labels = tmp_path / "labels.json"
    bad_labels.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="labels"):
        load_suite(bad_labels)
    with pytest.raises(ValueError):
        position_from_fen("not-a-puzzle", chess.STARTING_FEN)


@pytest.mark.parametrize("black", [False, True])
def test_mate_is_terminal_success_for_both_colors(black):
    board = chess.Board(MATE_FEN)
    move = chess.Move.from_uci("g6g7")
    if black:
        board = board.mirror()
        move = chess.Move(chess.square_mirror(move.from_square), chess.square_mirror(move.to_square))
    position = position_from_fen("mate", board.fen())
    env = MateInOneEnv([position])
    obs, info = env.reset(seed=4)
    assert env.observation_space.contains(obs)
    assert set(info) == {"position"}
    assert not obs["grammar"].any()
    np.testing.assert_array_equal(env.action_masks(), moves_to_mask(board.legal_moves))
    assert env.action_masks().sum() > len(position.mating_moves)
    _, reward, terminated, truncated, info = env.step(encode_move(move))
    assert (reward, terminated, truncated) == (1.0, True, False)
    assert info["reason"] == "checkmate" and info["is_success"]
    assert len(env.game.history) == 1 and not env.action_masks().any()


def test_nonmating_move_ends_task_without_bootstrapping_or_opponent_reply():
    env = MateInOneEnv([position_from_fen("mate", MATE_FEN)])
    env.reset()
    _, reward, terminated, truncated, info = env.step(encode_move(chess.Move.from_uci("g6g5")))
    assert (reward, terminated, truncated) == (0.0, True, False)
    assert info["reason"] == "not_mate"
    assert len(env.game.history) == 1 and not env.game.is_over
    with pytest.raises(RuntimeError, match="reset"):
        env.step(0)


def test_mate_environment_passes_gym_checker_and_invalid_actions_do_not_change_board():
    pytest.importorskip("stable_baselines3")
    from stable_baselines3.common.env_checker import check_env

    env = MateInOneEnv(generate_suite(count=20).train)
    check_env(env, warn=False)
    env.reset(seed=9)
    before = env.game.board.fen()
    invalid = int(np.flatnonzero(~env.action_masks())[0])
    _, reward, terminated, truncated, info = env.step(invalid)
    assert (reward, terminated, truncated) == (0.0, True, False)
    assert info["reason"] == "invalid_action" and env.game.board.fen() == before


def test_evaluation_measures_uniform_policy_exactly_without_consuming_rng():
    torch = pytest.importorskip("torch")
    pytest.importorskip("sb3_contrib")
    from argparse import Namespace
    from chess_app.rl.mate_in_one import evaluate_suite, make_model

    torch.set_num_threads(1)
    suite = generate_suite(count=20)
    env = MateInOneEnv(suite.train)
    args = Namespace(device="cpu", learning_rate=3e-4, ent_coef=0.01, n_steps=8, batch_size=4, n_epochs=1)
    try:
        model = make_model(env, args, 0)
        with torch.no_grad():
            for parameter in model.policy.parameters():
                parameter.zero_()
        model.policy.set_training_mode(True)
        rng = torch.get_rng_state().clone()
        report = evaluate_suite(model, suite)
        assert model.policy.training
        assert torch.equal(rng, torch.get_rng_state())
        for split in ("train", "test"):
            metrics = report[split]
            assert metrics["sampled_success_probability"] == pytest.approx(metrics["random_success_probability"], abs=1e-6)
            for row in metrics["by_position"]:
                assert row["legal_moves"] > len(row["mating_moves"])
                assert chess.Move.from_uci(row["best_move"]) in chess.Board(row["fen"]).legal_moves
    finally:
        env.close()


def test_diagnostic_cli_trains_saves_initial_model_and_reproduces_evaluation(tmp_path, capsys):
    pytest.importorskip("sb3_contrib")
    from sb3_contrib import MaskablePPO
    from chess_app.rl.mate_in_one import main

    run = tmp_path / "mate-run"
    arguments = ["train", "--output", str(run), "--positions", "20", "--extra-defender", "--seeds", "0", "--timesteps", "32",
                 "--n-steps", "16", "--batch-size", "8", "--n-epochs", "1", "--eval-every", "16"]
    assert main(arguments) == 0
    folder = run / "seed-0"
    initial = MaskablePPO.load(folder / "untrained_model.zip")
    trained = MaskablePPO.load(folder / "final_model.zip")
    assert initial.num_timesteps == 0 and trained.num_timesteps == 32 and trained._n_updates > 0
    curve = json.loads((folder / "learning_curve.json").read_text())
    assert curve[0]["phase"] == "initial" and curve[-1]["phase"] == "final"
    assert [row["timesteps"] for row in curve if row["phase"] == "periodic"] == [16, 32]
    output = capsys.readouterr().out
    assert "decisions" in output and "held out" in output and "Random baseline" in output
    report_path = tmp_path / "recheck.json"
    assert main(["evaluate", "--model", str(folder / "final_model.zip"), "--suite", str(run / "positions.json"),
                 "--output", str(report_path)]) == 0
    recheck = json.loads(report_path.read_text())
    original = json.loads((folder / "evaluation.json").read_text())
    assert recheck["trained"] == original["trained"] and recheck["initial"] == original["initial"]
    assert json.loads((run / "summary.json").read_text())["status"] == "complete"
    with pytest.raises(SystemExit):
        main(arguments)
    with pytest.raises(SystemExit):
        main(["evaluate", "--model", str(folder / "final_model.zip"), "--suite", str(run / "positions.json"),
              "--output", str(report_path)])
