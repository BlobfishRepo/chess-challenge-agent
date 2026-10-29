"""Move-by-move console demo for a custom chess challenge."""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

import chess

# Permit both `python -m chess_app.test` and `python chess_app/test.py`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chess_app.agents import RandomAgent
from chess_app.core import ChessGame


CHALLENGE = "CHALLENGE(FORBID(EQ(TYPE(MAN(T)), PAWN)))"

RESET = "\033[0m"
WHITE_PIECE = "\033[96m"  # Bright cyan.
BLACK_PIECE = "\033[95m"  # Bright magenta.
COORDINATE = "\033[90m"   # Dark gray.


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", action="store_true", help="Wait for Enter after each move.")
    parser.add_argument(
        "--delay", type=float, default=0.5,
        help="Seconds between moves when --step is not used (default: 0.5).",
    )
    parser.add_argument(
        "--seed", type=int,
        help="Optional random seed for a reproducible game (default: random each run).",
    )
    parser.add_argument(
        "--no-color", action="store_true",
        help="Disable ANSI colors (also honored when NO_COLOR is set).",
    )
    parser.add_argument(
        "--max-plies", type=int, default=500,
        help="Maximum number of half-moves (default: 500).",
    )
    return parser.parse_args()


def color_name(color: chess.Color) -> str:
    return "White" if color == chess.WHITE else "Black"


def render_board(board: chess.Board, *, use_color: bool) -> str:
    """Render a board with ranks/files and distinct colors for each side."""
    rows: list[str] = []
    for rank in range(7, -1, -1):
        cells: list[str] = []
        for file_index in range(8):
            piece = board.piece_at(chess.square(file_index, rank))
            if piece is None:
                cells.append("." if (file_index + rank) % 2 else " ")
                continue
            symbol = piece.symbol().upper() if use_color else piece.symbol()
            if use_color:
                piece_color = WHITE_PIECE if piece.color == chess.WHITE else BLACK_PIECE
                symbol = f"{piece_color}{symbol}{RESET}"
            cells.append(symbol)
        rank_label = f"{COORDINATE}{rank + 1}{RESET}" if use_color else str(rank + 1)
        rows.append(f"{rank_label}  " + " ".join(cells))
    file_labels = "   a b c d e f g h"
    if use_color:
        file_labels = f"{COORDINATE}{file_labels}{RESET}"
    rows.append(file_labels)
    return "\n".join(rows)


def main() -> None:
    args = parse_args()
    if args.delay < 0:
        raise SystemExit("--delay cannot be negative")
    if args.max_plies < 1:
        raise SystemExit("--max-plies must be positive")
    use_color = not args.no_color and "NO_COLOR" not in os.environ

    game = ChessGame(CHALLENGE, challenged_color=chess.WHITE)
    white_rng = random.Random(args.seed) if args.seed is not None else random.Random()
    black_rng = random.Random(args.seed + 1) if args.seed is not None else random.Random()
    agents = {
        chess.WHITE: RandomAgent(white_rng),
        chess.BLACK: RandomAgent(black_rng),
    }

    print(f"White's challenge: {CHALLENGE}")
    print("White pieces are bright cyan; Black pieces are bright magenta.")
    print("Initial position:")
    print(render_board(game.board, use_color=use_color))
    print()

    plies = 0
    while not game.is_over and plies < args.max_plies:
        state = game.snapshot()
        actor = state.turn
        uci = agents[actor].choose_move(state)
        move = chess.Move.from_uci(uci)
        san = game.board.san(move)
        move_number = game.board.fullmove_number
        outcome = game.submit_move(move)
        label = f"{move_number}." if actor == chess.WHITE else f"{move_number}..."

        if outcome.committed:
            print(f"{label} {color_name(actor)} played {san} ({uci})")
            print(render_board(game.board, use_color=use_color))
            print()
            plies += 1
            if not game.is_over:
                if args.step:
                    input("Press Enter for the next move...")
                elif args.delay:
                    time.sleep(args.delay)
        else:
            violating_board = game.board
            violating_board.push(move)
            print(f"{label} {color_name(actor)} attempted {san} ({uci})")
            print("Hypothetical board after the violating move:")
            print(render_board(violating_board, use_color=use_color))
            print()
            print("Challenge violation: that board state was rejected.")
            print("Official board remains:")
            print(render_board(game.board, use_color=use_color))
            print()

    if game.result is None:
        print(f"Stopped at the --max-plies limit ({args.max_plies}).")
    else:
        print("Result:", game.result.result_code)
        print("Reason:", game.result.reason.value)
        if game.result.violated_rules:
            print("Violated rules:", len(game.result.violated_rules))


if __name__ == "__main__":
    main()
