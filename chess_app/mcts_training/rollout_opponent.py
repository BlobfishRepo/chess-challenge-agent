"""MCTS comparison with uniform priors and terminal-only heuristic playouts."""

from random import Random

from chess_app.mcts_training.search import MCTSAgent, SearchConfig
from chess_app.mcts_training.state import clone_game, terminal_value


class RolloutEvaluator:
    def __init__(self, depth, seed):
        self.depth = depth
        self.rng = Random(seed)

    def evaluate(self, game, moves):
        color = game.board.turn
        branch = clone_game(game)
        for _ in range(self.depth):
            if branch.is_over:
                break
            board = branch.board
            legal = sorted(branch.compliant_moves(), key=lambda move: move.uci())
            weights = [1 + 4 * bool(move.promotion) + 3 * board.is_capture(move) + 2 * board.gives_check(move)
                       for move in legal]
            branch.submit_move(self.rng.choices(legal, weights=weights)[0])
        value = terminal_value(branch, color) if branch.is_over else 0.
        return dict.fromkeys(moves, 1 / len(moves)), value


def rollout_opponent(settings, seed):
    config = SearchConfig(simulations=settings["simulations"], reuse_tree=True, solve_tree=True)
    return MCTSAgent(config, RolloutEvaluator(settings["plies"], seed), seed=seed)
