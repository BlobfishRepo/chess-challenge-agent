"""Behavioral checks for the optional RL environment and real PPO integration."""

import json
import random

import chess
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("gymnasium")

from chess_app.core import ChessGame, GameSnapshot
from chess_app.rl.challenges import ChallengeSpec, PRESETS, load_challenges
from chess_app.rl.encoding import ACTION_COUNT, decode_action, encode_move, moves_to_mask
from chess_app.rl.env import ChallengeChessEnv
from chess_app.rl.evaluate import evaluate_agent
from chess_app.rl.observations import (MAX_GRAMMAR_BYTES, MAX_REWARD_MACHINE_RULES,
                                       encode_observation, observation_space)
from chess_app.rl.opponents import make_opponent


class ScriptedOpponent:
    def __init__(self, *moves):
        self.moves = iter(moves)

    def choose_move(self, state):
        return next(self.moves)


def test_all_legal_actions_roundtrip_including_special_moves():
    positions = [
        chess.STARTING_FEN,
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
        "1r2k3/P7/8/8/8/8/7p/4K1R1 w - - 0 1",
        "4k3/P7/8/8/8/8/7p/4K1R1 b - - 0 1",
    ]
    rng = random.Random(7)
    board = chess.Board()
    for _ in range(100):
        positions.append(board.fen())
        if board.is_game_over():
            board.reset()
        board.push(rng.choice(list(board.legal_moves)))
    for fen in positions:
        board = chess.Board(fen)
        legal = list(board.legal_moves)
        actions = [encode_move(move) for move in legal]
        assert len(actions) == len(set(actions))
        assert all(0 <= action < ACTION_COUNT for action in actions)
        assert [decode_action(action, board) for action in actions] == legal
        assert moves_to_mask(legal).sum() == len(legal)
    with pytest.raises(ValueError):
        encode_move(chess.Move.null())
    with pytest.raises(ValueError):
        decode_action(ACTION_COUNT, chess.Board())


def test_snapshot_retains_rules_and_repetition_history_without_breaking_old_callers():
    game = ChessGame(PRESETS["no_queen"], chess.WHITE)
    cycle = ("g1f3", "g8f6", "f3g1", "f6g8")
    for move in cycle * 2:
        game.submit_move(move)
    state = game.snapshot()
    assert state.rules == game.rules
    assert state.board().fen() == state.fen
    assert state.board().is_repetition(3)
    observation = encode_observation(state)
    assert observation_space().contains(observation)
    assert observation["metadata"][-2] == 1
    state.board().push_uci("e2e4")
    assert game.board.fen() == state.fen
    legacy = GameSnapshot(chess.STARTING_FEN, chess.WHITE, (), (), None)
    assert legacy.board().fen() == chess.STARTING_FEN


def test_same_current_mask_can_have_different_challenge_observations():
    queen = ChessGame(PRESETS["no_queen"], chess.WHITE).snapshot()
    rook = ChessGame("CHALLENGE(FORBID(AND(EQ(ACTOR(T), SELF), EQ(TYPE(MAN(T)), ROOK))))", chess.WHITE).snapshot()
    assert queen.compliant_moves == rook.compliant_moves
    assert not np.array_equal(encode_observation(queen)["grammar"], encode_observation(rook)["grammar"])
    spaced = ChessGame("CHALLENGE(FORBID( AND( EQ(ACTOR(T), SELF), EQ(TYPE(MAN(T)), QUEEN) )))", chess.WHITE).snapshot()
    np.testing.assert_array_equal(encode_observation(queen)["grammar"], encode_observation(spaced)["grammar"])
    with pytest.raises(ValueError, match="byte"):
        ChallengeSpec("oversized", f"CHALLENGE(FORBID(OR({','.join(['CAPTURE(T)'] * 100)})))")


def test_reward_machine_progress_is_observed_and_rule_capacity_is_explicit():
    game = ChessGame("CHALLENGE(SEQUENCE(EQ(TO(T),e4),EQ(TO(T),e5)))", chess.WHITE)
    before = encode_observation(game.snapshot())
    game.submit_move("e2e4")
    after = encode_observation(game.snapshot())
    assert not np.array_equal(before["reward_machine"], after["reward_machine"])
    assert before["rm_global"][3] == 1 and after["rm_global"][3] == 1
    assert after["reward_machine"][0, 13] == pytest.approx(.5)
    rules = ",".join("FORBID(CAPTURE(T))" for _ in range(MAX_REWARD_MACHINE_RULES + 1))
    with pytest.raises(ValueError, match="at most"):
        ChallengeSpec("too_many", f"CHALLENGE({rules})")


def test_achievement_progress_shaping_is_separate_from_terminal_reward():
    challenge = ChallengeSpec("capture", "CHALLENGE(ACHIEVE(AND(EQ(ACTOR(T),SELF),CAPTURE(T))))")
    env = ChallengeChessEnv([challenge], learner_color="white", opponent=ScriptedOpponent("h8g8"),
                            fen="7k/8/8/8/8/8/1r6/KR6 w - - 0 1",
                            progress_reward_scale=.1, progress_discount=1.0)
    env.reset(seed=1)
    _, reward, terminated, truncated, info = env.step(encode_move(chess.Move.from_uci("b1b2")))
    assert not terminated and not truncated
    assert reward == pytest.approx(.1) and info["rm_progress_reward"] == pytest.approx(.1)


def test_mask_filters_only_self_and_opponent_can_trigger_failure():
    challenge = ChallengeSpec("opponent_e5", "CHALLENGE(FORBID(AND(EQ(ACTOR(T), OPP), EQ(TO(T), e5))))")
    env = ChallengeChessEnv([challenge], learner_color="white", opponent=ScriptedOpponent("e7e5"))
    env.reset(seed=4)
    _, reward, terminated, truncated, info = env.step(encode_move(chess.Move.from_uci("e2e4")))
    assert (reward, terminated, truncated) == (-1.0, True, False)
    assert info["reason"] == "challenge_violation"
    assert info["violation_actor"] == "opponent"
    assert info["outcome"] == "loss"
    assert len(env.game.history) == 2  # Opponent events commit, then fail the challenge.
    assert not env.action_masks().any()


def test_no_compliant_moves_after_opponent_reply_is_a_loss():
    challenge = ChallengeSpec("must_capture", "CHALLENGE(FORBID(AND(EQ(ACTOR(T), SELF), NOT(CAPTURE(T)))))")
    env = ChallengeChessEnv([challenge], learner_color="white", opponent=ScriptedOpponent("h8g8"),
                            fen="7k/p7/8/8/8/8/8/R6K w - - 0 1")
    env.reset(seed=1)
    _, reward, terminated, truncated, info = env.step(encode_move(chess.Move.from_uci("a1a7")))
    assert (reward, terminated, truncated) == (-1.0, True, False)
    assert info["reason"] == "no_compliant_moves"


def test_black_reset_applies_white_opening_and_reseeding_reproduces_it():
    env = ChallengeChessEnv(learner_color="black", max_steps=1)
    obs, info = env.reset(seed=42)
    assert env.game.board.turn == chess.BLACK
    assert len(env.game.history) == 1
    initial_fen = env.game.board.fen()
    again, _ = env.reset(seed=42)
    assert env.game.board.fen() == initial_fen
    for key in obs:
        np.testing.assert_array_equal(obs[key], again[key])
    action = int(np.flatnonzero(env.action_masks())[0])
    _, reward, terminated, truncated, info = env.step(action)
    assert (reward, terminated, truncated) == (0.0, False, True)
    assert info["reason"] == "time_limit" and info["plies"] == 3
    with pytest.raises(RuntimeError, match="reset"):
        env.step(action)


@pytest.mark.parametrize(("fen", "move", "reward", "reason"), [
    ("7k/5K2/6Q1/8/8/8/8/8 w - - 0 1", "g6g7", 1.0, "checkmate"),
    ("7k/8/8/8/8/8/1r6/K7 w - - 0 1", "a1b2", 0.0, "insufficient_material"),
])
def test_real_terminal_outcome_takes_precedence_over_time_limit(fen, move, reward, reason):
    env = ChallengeChessEnv(load_challenges(["standard"]), learner_color="white", max_steps=1, fen=fen)
    env.reset(seed=1)
    _, actual, terminated, truncated, info = env.step(encode_move(chess.Move.from_uci(move)))
    assert (actual, terminated, truncated) == (reward, True, False)
    assert info["reason"] == reason


def test_masked_action_is_not_substituted_and_terminal_starts_are_rejected():
    challenge = ChallengeSpec("no_e4", "CHALLENGE(FORBID(EQ(TO(T), e4)))")
    env = ChallengeChessEnv([challenge], learner_color="white")
    env.reset(seed=0)
    before = env.game.board.fen()
    _, reward, terminated, _, info = env.step(encode_move(chess.Move.from_uci("e2e4")))
    assert reward == -1.0 and terminated and info["reason"] == "invalid_action"
    assert env.game.board.fen() == before
    impossible = ChallengeChessEnv([ChallengeSpec("none", "CHALLENGE(FORBID(EQ(ACTOR(T), SELF)))")], learner_color="white")
    with pytest.raises(ValueError, match="first decision"):
        impossible.reset()
    opening_loss = ChallengeChessEnv([ChallengeSpec("none", "CHALLENGE(FORBID(EQ(ACTOR(T), OPP)))")], learner_color="black")
    with pytest.raises(ValueError, match="first decision"):
        opening_loss.reset()


def test_gymnasium_checker_and_masked_random_episodes():
    pytest.importorskip("stable_baselines3")
    from stable_baselines3.common.env_checker import check_env

    env = ChallengeChessEnv(load_challenges(["no_queen", "no_captures"]), max_steps=8)
    check_env(env, warn=False)
    for seed in range(4):
        obs, _ = env.reset(seed=seed)
        for _ in range(8):
            assert env.observation_space.contains(obs)
            actions = np.flatnonzero(env.action_masks())
            assert len(actions)
            obs, _, terminated, truncated, info = env.step(int(env.np_random.choice(actions)))
            assert info["reason"] != "invalid_action"
            if terminated or truncated:
                break


def test_evaluation_reproducible_and_truncations_are_not_draws():
    kwargs = dict(challenges=load_challenges(["no_queen", "no_castling"]), episodes=4, seed=9, max_steps=2)
    first = evaluate_agent(make_opponent("random", 9), **kwargs)
    second = evaluate_agent(make_opponent("random", 9), **kwargs)
    assert first == second
    assert first["summary"]["truncated"] == 4
    assert first["summary"]["draws"] == 0
    assert first["summary"]["score_completed_games"] is None
    assert [r["learner_color"] for r in first["episodes"]] == ["white", "black", "white", "black"]
    assert [r["challenge"] for r in first["episodes"]] == ["no_queen", "no_queen", "no_castling", "no_castling"]


def test_console_playback_shows_both_sides_and_stops_without_claiming_a_draw():
    from chess_app.rl.play import watch_game

    game = ChessGame(PRESETS["no_queen"], chess.BLACK)
    lines, prompts = [], []
    watch_game(game, ScriptedOpponent("e7e5"), ScriptedOpponent("e2e4"), max_plies=2,
               step=True, report=lines.append, pause=prompts.append)
    assert len(game.history) == 2 and game.result is None
    assert len(prompts) == 1
    assert any("White played e4 (e2e4)" in line for line in lines)
    assert any("Black played e5 (e7e5)" in line for line in lines)
    assert "unfinished" in lines[-1]


def test_console_playback_explains_opponent_triggered_violation():
    from chess_app.rl.play import watch_game

    game = ChessGame("CHALLENGE(FORBID(AND(EQ(ACTOR(T), OPP), EQ(TO(T), e5))))", chess.WHITE)
    lines = []
    watch_game(game, ScriptedOpponent("e2e4"), ScriptedOpponent("e7e5"), delay=0, report=lines.append)
    assert len(game.history) == 2 and game.result.winner == chess.BLACK
    assert any("Black played e5" in line for line in lines)
    assert "challenge_violation" in lines[-1]


def test_console_playback_finishes_on_checkmate_without_asking_for_another_move():
    from chess_app.rl.play import watch_game

    game = ChessGame(challenged_color=chess.WHITE, fen="7k/5K2/6Q1/8/8/8/8/8 w - - 0 1")
    lines, prompts = [], []
    watch_game(game, ScriptedOpponent("g6g7"), ScriptedOpponent(), step=True,
               report=lines.append, pause=prompts.append)
    assert game.result.winner == chess.WHITE
    assert not prompts
    assert "Result: 1-0; reason: checkmate" in lines[-1]


def test_real_ppo_training_checkpoints_evaluation_inference_and_resume(tmp_path, capsys):
    pytest.importorskip("sb3_contrib")
    from sb3_contrib import MaskablePPO
    from chess_app.agents.ppo_agent import PPOAgent
    from chess_app.rl.train import main

    common = ["--timesteps", "8", "--n-steps", "8", "--batch-size", "4", "--n-epochs", "1",
              "--max-steps", "2", "--eval-episodes", "2", "--eval-every", "8", "--checkpoint-every", "8"]
    run = tmp_path / "first"
    assert main([*common, "--output", str(run)]) == 0
    checkpoint = run / "final_model.zip"
    model = MaskablePPO.load(checkpoint)
    assert model.num_timesteps == 8 and model._n_updates > 0
    assert (run / "checkpoints" / "ppo_8_steps.zip").is_file()
    assert (run / "best" / "best_model.zip").is_file()
    report = json.loads((run / "evaluation.json").read_text())
    assert report["ppo"]["summary"]["games"] == 2
    assert report["random_baseline"]["summary"]["games"] == 2
    game = ChessGame(PRESETS["no_queen"], chess.WHITE)
    assert PPOAgent.load(checkpoint).choose_move(game.snapshot()) in game.snapshot().compliant_moves
    from chess_app.rl.play import main as play

    assert play(["--model", str(checkpoint), "--color", "black", "--max-plies", "2", "--delay", "0"]) == 0
    playback = capsys.readouterr().out
    assert "PPO: black" in playback and "White played" in playback and "Black played" in playback
    assert "unfinished" in playback
    with pytest.raises(SystemExit):
        main([*common, "--output", str(run)])  # Never overwrite an existing run.
    resumed = tmp_path / "continued"
    assert main([*common, "--output", str(resumed), "--resume", str(checkpoint)]) == 0
    assert MaskablePPO.load(resumed / "final_model.zip").num_timesteps == 16
    model.chess_schema = {"observation": -1}
    with pytest.raises(ValueError, match="schema"):
        PPOAgent(model)
