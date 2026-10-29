"""Watch a saved PPO agent play a baseline opponent in the terminal."""

from __future__ import annotations

import argparse
import math
import random
import time
from collections.abc import Callable
from pathlib import Path

import chess

from chess_app.core import ChessGame, MoveSelector
from chess_app.rl.challenges import PRESETS, load_challenges
from chess_app.rl.opponents import make_opponent


def _color_name(color: chess.Color) -> str:
    return "White" if color == chess.WHITE else "Black"


def _show_board(board: chess.Board, report: Callable[[str], None]) -> None:
    for rank, row in zip(range(8, 0, -1), str(board).splitlines()):
        report(f"{rank}  {row}")
    report("   a b c d e f g h\n")


def watch_game(
    game: ChessGame,
    agent: MoveSelector,
    opponent: MoveSelector,
    *,
    max_plies: int = 400,
    delay: float = 0.5,
    step: bool = False,
    report: Callable[[str], None] = print,
    pause: Callable[[str], str] = input,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Display each turn, including opponent-triggered challenge failures.

    A viewer cutoff leaves the game unfinished; it is not adjudicated a draw.
    No model training or file writes take place during playback.
    """
    if max_plies < 1 or not math.isfinite(delay) or delay < 0:
        raise ValueError("max_plies must be positive and delay must be finite and nonnegative")
    report("Uppercase pieces = White; lowercase pieces = Black.")
    report("Initial position:")
    _show_board(game.board, report)
    turns = 0
    while not game.is_over and turns < max_plies:
        state = game.snapshot()
        is_self = state.turn == game.challenged_color
        if is_self:
            report(f"PPO choosing from {len(state.compliant_moves)} compliant / {len(state.legal_moves)} legal moves.")
        uci = (agent if is_self else opponent).choose_move(state)
        move = chess.Move.from_uci(uci)
        board = game.board
        san = board.san(move)
        number = f"{board.fullmove_number}." if state.turn == chess.WHITE else f"{board.fullmove_number}..."
        player = _color_name(state.turn)
        outcome = game.submit_move(move)
        turns += 1
        if outcome.committed:
            report(f"{number} {player} played {san} ({uci})")
            _show_board(game.board, report)
        else:
            report(f"{number} {player} attempted {san} ({uci}); this triggers SELF's challenge failure.")
            board.push(move)
            report("Hypothetical board after the violating turn:")
            _show_board(board, report)
            report("The controller rejected that turn; the official board remains:")
            _show_board(game.board, report)
        if not game.is_over and turns < max_plies:
            if step:
                pause("Press Enter for the next move...")
            elif delay:
                sleep(delay)
    if game.result is None:
        report(f"Stopped at the --max-plies limit ({max_plies}); the game is unfinished.")
    else:
        report(f"Result: {game.result.result_code}; reason: {game.result.reason.value}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Saved PPO .zip checkpoint.")
    challenge = parser.add_mutually_exclusive_group()
    challenge.add_argument("--challenge", choices=sorted(PRESETS), help="Default: no_queen.")
    challenge.add_argument("--rules-file", type=Path, help="File containing one canonical CHALLENGE(...).")
    parser.add_argument("--opponent", choices=("random", "material"), default="random")
    parser.add_argument("--color", choices=("white", "black", "random"), default="white", help="PPO's color.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--step", action="store_true", help="Press Enter between individual turns.")
    parser.add_argument("--delay", type=float, default=0.5, help="Seconds between turns; ignored with --step.")
    parser.add_argument("--max-plies", type=int, default=400, help="Maximum individual turns to display.")
    parser.add_argument("--sample", action="store_true", help="Sample policy moves instead of selecting its favorite.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--fen", help="Optional starting FEN.")
    args = parser.parse_args(argv)
    if args.max_plies < 1 or args.torch_threads < 1 or not math.isfinite(args.delay) or args.delay < 0:
        parser.error("max-plies and torch-threads must be positive; delay must be finite and nonnegative")
    try:
        specs = load_challenges([args.challenge] if args.challenge else None,
                                [args.rules_file] if args.rules_file else None)
        if args.fen is not None and not chess.Board(args.fen).is_valid():
            raise ValueError("starting FEN must describe a valid standard-chess position")
        import torch
        from chess_app.agents.ppo_agent import PPOAgent

        torch.set_num_threads(args.torch_threads)
        agent = PPOAgent.load(args.model, device=args.device, deterministic=not args.sample)
        torch.manual_seed(args.seed)
        color = args.color
        if color == "random":
            color = random.Random(args.seed).choice(("white", "black"))
        game = ChessGame(specs[0].challenge, challenged_color=color == "white", fen=args.fen)
        opponent = make_opponent(args.opponent, args.seed)
        print(f"PPO: {color}; opponent: {args.opponent}; challenge: {specs[0].name}", flush=True)
        print(specs[0].text or "No challenge restrictions.", flush=True)
        watch_game(game, agent, opponent, max_plies=args.max_plies, delay=args.delay, step=args.step,
                   report=lambda text: print(text, flush=True))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    except (KeyboardInterrupt, EOFError):
        print("\nPlayback stopped.")
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
