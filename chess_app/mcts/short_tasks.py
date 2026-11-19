"""Verified short endings derived only from the existing training split."""

from dataclasses import dataclass

import chess

from chess_app.core import ChessGame
from chess_app.rl.mate_positions import PositionSuite, mating_moves, symmetry_group

MATE_DEADLINE = "CHALLENGE(WITHIN(4,AND(EQ(ACTOR(T),SELF),CHECKMATE(T))))"


@dataclass(frozen=True)
class ShortTask:
    name: str
    fen: str
    attacker: chess.Color
    grammar: str
    kind: str
    source_group: str
    winning_move: str | None = None

    def game(self) -> ChessGame:
        return ChessGame(self.grammar, self.attacker, self.fen)


def generate_short_tasks(suite: PositionSuite, *, extra_defender: bool = False) -> tuple[ShortTask, ...]:
    """Two-ply forced losses and three-ply mate plans with a four-ply deadline.

    Reverse legal king/major-piece moves from training mate positions. Verify
    every defending reply leads to a real mate in one. The three-ply task has
    no immediate mate but has a proven winning move. Its reward-machine deadline
    makes unsuccessful plans end as actual challenge losses, not fake cutoffs.
    No external tablebase, fabricated result, or held-out solution is consumed.
    """
    forbidden = {position.group for position in suite.test}
    used = set()
    tasks = []
    for position in suite.train:
        base = chess.Board(position.fen)
        attacker, defender = base.turn, not base.turn
        majors = [square for square, piece in base.piece_map().items()
                  if piece.color == attacker and piece.piece_type in (chess.QUEEN, chess.ROOK)]
        if len(base.piece_map()) not in ((3, 4) if extra_defender else (3,)) or len(majors) != 1:
            continue
        destination = base.king(defender)
        for origin in chess.scan_forward(chess.BB_KING_ATTACKS[destination]):
            if base.piece_at(origin):
                continue
            defense = base.copy(stack=False)
            defense.remove_piece_at(destination)
            defense.set_piece_at(origin, chess.Piece(chess.KING, defender))
            defense.turn = defender
            if (not defense.is_valid() or defense.is_game_over()
                    or not defense.is_legal(chess.Move(origin, destination))):
                continue
            groups = {symmetry_group(defense)}
            forced = True
            for move in list(defense.legal_moves):
                defense.push(move)
                if defense.is_game_over() or not mating_moves(defense.fen()):
                    forced = False
                else:
                    groups.add(symmetry_group(defense))
                defense.pop()
                if not forced:
                    break
            if not forced or groups & forbidden:
                continue
            major = majors[0]
            attack = None
            winning_move = None
            for previous in sorted(defense.attacks(major)):
                if defense.piece_at(previous):
                    continue
                candidate = defense.copy(stack=False)
                piece = candidate.remove_piece_at(major)
                candidate.set_piece_at(previous, piece)
                candidate.turn = attacker
                move = chess.Move(previous, major)
                if (not candidate.is_valid() or candidate.is_game_over() or not candidate.is_legal(move)
                        or mating_moves(candidate.fen()) or symmetry_group(candidate) in forbidden):
                    continue
                attack, winning_move = candidate, move.uci()
                break
            if attack is None:
                continue
            for board, kind, grammar, solution in (
                (defense, "defend_two_ply", "CHALLENGE()", None),
                (attack, "mate_within_four", MATE_DEADLINE, winning_move),
            ):
                key = (symmetry_group(board), kind)
                if key in used:
                    continue
                used.add(key)
                tasks.append(ShortTask(f"{position.name}-{kind}", board.fen(), attacker,
                                       grammar, kind, position.group, solution))
            break
    if not tasks or {task.kind for task in tasks} != {"defend_two_ply", "mate_within_four"}:
        raise ValueError("could not derive both short-task families; use a larger mate suite or another dataset seed")
    return tuple(tasks)
