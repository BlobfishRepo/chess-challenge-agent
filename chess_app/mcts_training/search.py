"""PUCT search with values consistently expressed for each node's player."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from time import perf_counter
from typing import Protocol

import chess

from chess_app.core import ChessGame, GameSnapshot
from chess_app.mcts_training.mirrored_game import MirroredChallengeGame
from chess_app.mcts_training.state import clone_game, from_snapshot, terminal_value

PIECE_VALUES = {chess.PAWN: 1.0, chess.KNIGHT: 3.2, chess.BISHOP: 3.3,
                chess.ROOK: 5.0, chess.QUEEN: 9.0, chess.KING: 0.0}


class Evaluator(Protocol):
    def evaluate(self, game: ChessGame, moves: tuple[str, ...]) -> tuple[dict[str, float], float]:
        """Return move probabilities and a value for the side to move."""
        ...


def board_score(board: chess.Board, color: chess.Color) -> float:
    score = 0.0
    for square, piece in board.piece_map().items():
        sign = 1 if piece.color == color else -1
        center = 3.5 - (abs(chess.square_file(square) - 3.5) + abs(chess.square_rank(square) - 3.5)) / 2
        advance = chess.square_rank(square) if piece.color else 7 - chess.square_rank(square)
        positional = .035 * center if piece.piece_type != chess.KING else 0.0
        if piece.piece_type == chess.PAWN:
            positional += .025 * advance
        score += sign * (PIECE_VALUES[piece.piece_type] + positional)
    return score


class HeuristicEvaluator:
    """A transparent material/position baseline, not a trained chess engine."""

    def evaluate(self, game: ChessGame, moves: tuple[str, ...]) -> tuple[dict[str, float], float]:
        board = game.board
        color = board.turn
        scores = []
        for uci in moves:
            move = chess.Move.from_uci(uci)
            board.push(move)
            score = board_score(board, color)
            if board.is_checkmate():
                score += 20.0
            elif board.is_stalemate() or board.is_insufficient_material():
                score = 0.0
            # Penalize hanging the moved piece; search still checks all replies.
            piece = board.piece_at(move.to_square)
            if piece and board.is_attacked_by(not color, move.to_square):
                score -= .6 * PIECE_VALUES[piece.piece_type]
            if board.is_check():
                score += .1
            scores.append(score)
            board.pop()
        peak = max(scores)
        weights = [math.exp(max(-40.0, (score - peak) / 1.5)) for score in scores]
        total = sum(weights)
        return dict(zip(moves, (weight / total for weight in weights))), math.tanh(board_score(board, color) / 8.0)


@dataclass(frozen=True)
class SearchConfig:
    simulations: int = 64
    c_puct: float = 1.5
    max_depth: int = 64
    dirichlet_alpha: float = .3
    noise_fraction: float = .25
    rollout_policies: tuple[str, ...] = ()
    rollout_depth: int = 6
    rollout_candidates: int = 3
    rollout_weight: float = 1.0
    rm_progress_weight: float = 0.0
    ab_depth: int = 0
    ab_mode: str = 'full'
    ab_nodes: int = 128
    ab_every: int = 8
    ab_seconds: float = .02
    ab_weight: float = .5
    move_seconds: float = 0.
    reuse_tree: bool = False
    extend_checks: bool = False
    solve_tree: bool = False
    minimax_weight: float = 0.
    fpu_parent: bool = False
    fpu_reduction: float = .2

    def __post_init__(self):
        if (self.ab_mode not in ('full','quiescence','full-quiescence') or self.ab_depth < 0 or self.ab_nodes < 1 or self.ab_every < 1
                or not math.isfinite(self.ab_seconds) or self.ab_seconds <= 0
                or not math.isfinite(self.ab_weight) or not 0 <= self.ab_weight <= 1
                or not math.isfinite(self.move_seconds) or self.move_seconds < 0):
            raise ValueError("Invalid alpha-beta or move-time budget")
        if self.simulations < 1 or self.max_depth < 1:
            raise ValueError("simulations and max_depth must be positive")
        if not math.isfinite(self.c_puct) or self.c_puct <= 0:
            raise ValueError("c_puct must be finite and positive")
        if not math.isfinite(self.minimax_weight) or not 0 <= self.minimax_weight <= 1:
            raise ValueError("minimax_weight must be in [0,1]")
        if not math.isfinite(self.fpu_reduction) or not 0 <= self.fpu_reduction <= 2:
            raise ValueError("fpu_reduction must be in [0,2]")
        if not math.isfinite(self.dirichlet_alpha) or self.dirichlet_alpha <= 0:
            raise ValueError("dirichlet_alpha must be finite and positive")
        if not 0 <= self.noise_fraction <= 1:
            raise ValueError("noise_fraction must be in [0, 1]")
        if (self.rollout_depth < 0 or self.rollout_candidates < 1
                or len(set(self.rollout_policies)) != len(self.rollout_policies)
                or any(p not in {"policy", "heuristic", "challenge"} for p in self.rollout_policies)):
            raise ValueError("rollouts need unique supported policies, nonnegative depth and positive candidate count")
        if (not math.isfinite(self.rollout_weight) or not 0 <= self.rollout_weight <= 8
                or not math.isfinite(self.rm_progress_weight) or not 0 <= self.rm_progress_weight <= 1):
            raise ValueError("rollout_weight must be in [0,8]; rm_progress_weight in [0,1]")


def config_from_args(args):
    return SearchConfig(simulations=args.simulations, max_depth=getattr(args, "search_depth", 64),
                        rollout_policies=tuple(getattr(args, "rollout_policy", None) or ()),
                        rollout_depth=getattr(args, "rollout_depth", 6),
                        rollout_candidates=getattr(args, "rollout_candidates", 3),
                        rollout_weight=getattr(args, "rollout_weight", 1.),
                        rm_progress_weight=getattr(args, "rm_progress_weight", 0.))


@dataclass
class Edge:
    prior: float
    visits: int = 0
    value_sum: float = 0.0
    child: Node | None = None

    @property
    def q(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0


@dataclass
class Node:
    game: ChessGame
    edges: dict[str, Edge] = field(default_factory=dict)
    visits: int = 0
    value: float = 0.0
    expanded: bool = False
    minimax: float | None = None
    proven: float | None = None


@dataclass(frozen=True)
class SearchResult:
    move: str
    policy: dict[str, float]
    visits: dict[str, int]
    value: float
    simulations: int
    seconds: float
    diagnostics: dict = field(default_factory=dict)
    action_values: dict[str, float | None] = field(default_factory=dict)
    priors: dict[str, float] = field(default_factory=dict)


class MCTSAgent:
    def __init__(self, config: SearchConfig | None = None, evaluator: Evaluator | None = None,
                 *, seed: int = 0, novelty=None, novelty_weight: float = 0.):
        self.config = config or SearchConfig()
        self.evaluator = evaluator or HeuristicEvaluator()
        self.rng = random.Random(seed)
        self.last_result: SearchResult | None = None
        if not math.isfinite(novelty_weight) or not 0 <= novelty_weight <= .25:
            raise ValueError("novelty_weight must be in [0,.25]")
        self.novelty, self.novelty_weight = novelty, novelty_weight
        self._retained_root = None

    def _root_node(self, game):
        """Opt-in reuse requires the exact controller history and snapshot.

        Never merge equal piece placements with different repetition or RM state.
        Model/evaluator changes require a new agent (or explicit tree reset).
        """
        previous = self._retained_root if self.config.reuse_tree else None
        node = previous
        if node is not None:
            history = tuple(node.game._history)
            target = tuple(game._history)
            if target[:len(history)] != history:
                node = None
            else:
                for move in target[len(history):]:
                    edge = node.edges.get(move if isinstance(move, str) else move.uci())
                    node = edge.child if edge is not None else None
                    if node is None:
                        break
            if node is not None and node.game.snapshot() != game.snapshot():
                node = None
        if node is None:
            node = Node(clone_game(game))
        elif node.expanded and node.edges:
            # Refresh root-depth policy and remove any previous root noise.
            priors, _ = self.evaluator.evaluate(game, tuple(node.edges))
            total = sum(priors.values())
            if set(priors) != set(node.edges) or total <= 0 or any(not math.isfinite(p) or p < 0 for p in priors.values()):
                raise ValueError("Invalid refreshed root priors")
            for move, edge in node.edges.items():
                edge.prior = priors[move] / total
        self._retained_root = node if self.config.reuse_tree else None
        return node

    def choose_move(self, state: GameSnapshot) -> str:
        return self.search(from_snapshot(state)).move

    def _update_node(self, node):
        """Keep estimated minimax separate from proofs and Monte Carlo averages."""
        if not node.edges:
            return
        children = [edge.child for edge in node.edges.values()]
        if self.config.solve_tree:
            if any(child is not None and child.proven == -1. for child in children):
                node.proven = 1.
            elif all(child is not None and child.proven is not None for child in children):
                node.proven = max(-child.proven for child in children)
        estimates = [-child.minimax for child in children if child is not None and child.minimax is not None]
        if estimates:
            node.minimax = max(estimates)

    def _edge_value(self, edge):
        if self.config.solve_tree and edge.child is not None and edge.child.proven is not None:
            # Exact wins/losses outrank any bounded heuristic estimate.
            return -2. * edge.child.proven
        weight = self.config.minimax_weight
        estimate = -edge.child.minimax if edge.child is not None and edge.child.minimax is not None else edge.q
        return (1 - weight) * edge.q + weight * estimate

    def _selectable_edges(self, node):
        if not self.config.solve_tree:
            return node.edges
        viable = {move: edge for move, edge in node.edges.items()
                  if edge.child is None or edge.child.proven != 1.}
        return viable or node.edges

    def _selection_value(self, node, edge):
        if (self.config.fpu_parent and not edge.visits
                and (edge.child is None or edge.child.proven is None)):
            return max(-1., node.value - self.config.fpu_reduction)
        return self._edge_value(edge)

    def _expand(self, node: Node) -> float:
        game = node.game
        node.expanded = True
        if game.is_over:
            node.value = terminal_value(game, game.board.turn)
            node.minimax = node.value
            if self.config.solve_tree:
                node.proven = node.value
            return node.value
        moves = tuple(move.uci() for move in game.compliant_moves())
        if not moves:
            raise RuntimeError("nonterminal game has no available moves")
        priors, value = self.evaluator.evaluate(game, moves)
        if not math.isfinite(value) or not -1 <= value <= 1:
            raise ValueError("evaluator value must be finite and in [-1, 1]")
        if self.config.extend_checks and game.board.is_check():
            value=0.
            self._neutralized_checked_values+=1
        if set(priors) != set(moves) or any(not math.isfinite(p) or p < 0 for p in priors.values()):
            raise ValueError("evaluator must provide finite nonnegative priors for every allowed move")
        total = sum(priors.values())
        if total <= 0:
            raise ValueError("evaluator prior mass must be positive")
        # Shuffle once for reproducible tie breaking without a move-order bias.
        shuffled = list(moves)
        self.rng.shuffle(shuffled)
        node.edges = {move: Edge(priors[move] / total) for move in shuffled}
        if self.config.ab_depth:
            self._expansions += 1
            if (self._expansions - 1) % self.config.ab_every == 0:
                from chess_app.mcts_training.tactical import refine_value
                estimate, stats = refine_value(game, self.evaluator, value,
                    depth=self.config.ab_depth, nodes=self.config.ab_nodes,
                    seconds=self.config.ab_seconds, deadline=self._move_deadline,mode=self.config.ab_mode)
                self._ab_stats["ab_leaf_calls"] += 1
                self._ab_stats["ab_nodes"] += stats["ab_nodes"]
                self._ab_stats["ab_completed_iterations"] += bool(stats["ab_completed_depth"])
                if self.config.ab_mode=='quiescence':
                    self._ab_stats['ab_quiescence_calls']+=1
                    self._ab_stats['ab_quiescence_completed']+=bool(stats['ab_completed_depth'])
                    self._ab_stats['ab_quiescence_fully_quiet']+=stats['q_fully_quiet']
                else:
                    self._ab_stats["ab_completed_depth_1"] += stats["ab_completed_depth"] == 1
                    self._ab_stats["ab_completed_depth_2plus"] += stats["ab_completed_depth"] >= 2
                    if self.config.ab_mode=='full-quiescence':
                        self._ab_stats['ab_quiescence_calls']+=stats['q_calls']
                        self._ab_stats['ab_quiescence_completed']+=stats['q_completed']
                        self._ab_stats['ab_quiescence_fully_quiet']+=stats['q_fully_quiet']
                if stats["ab_completed_depth"]:
                    value = (1 - self.config.ab_weight) * value + self.config.ab_weight * estimate
        node.value = value
        node.minimax = value
        return value

    def search(self, game: ChessGame, *, temperature: float = 0.0, add_noise: bool = False,
               should_stop=lambda: False) -> SearchResult:
        if game.is_over:
            raise ValueError("cannot search a terminal game")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        started = perf_counter()
        self._move_deadline = started + self.config.move_seconds if self.config.move_seconds else None
        self._expansions = 0
        self._check_extension_expansions=self._neutralized_checked_values=0
        self._ab_stats = {"ab_leaf_calls": 0, "ab_nodes": 0, "ab_completed_iterations": 0,
                           "ab_completed_depth_1": 0, "ab_completed_depth_2plus": 0,
                           'ab_quiescence_calls':0,'ab_quiescence_completed':0,'ab_quiescence_fully_quiet':0}
        root = self._root_node(game)
        if not root.expanded:
            self._expand(root)
        initial_visits = {move: edge.visits for move, edge in root.edges.items()}
        initial_value_sum = sum(edge.value_sum for edge in root.edges.values())
        color = root.game.board.turn
        # Exact one-ply terminal scan is shared by heuristic and neural search.
        # Its cost is included in timing. Network-only evaluation omits this scan.
        wins = []
        diagnostics = {"rollouts": 0, "rollout_plies": 0, "rollout_terminals": 0, "rollout_rm_failures": 0}
        probe_rules = bool(root.game.rules) and (root.game.challenged_color != color
                                               or isinstance(root.game, MirroredChallengeGame))
        probe_board = root.game.board
        for move, edge in root.edges.items():
            if should_stop():
                raise InterruptedError("Search cancelled")
            if not probe_rules:
                # SELF can win immediately only through ordinary checkmate.
                # Avoid running the rule controller on nonmating probe moves.
                probe_board.push_uci(move)
                possible_win = probe_board.is_checkmate()
                probe_board.pop()
                if not possible_win:
                    continue
            if edge.child is None:
                child = clone_game(root.game)
                child.submit_move(move)
                edge.child = Node(child)
            else:
                child = edge.child.game
            if child.is_over:
                edge.child.value = terminal_value(child, child.board.turn)
                edge.child.minimax = edge.child.value
                if self.config.solve_tree:
                    edge.child.proven = edge.child.value
                if terminal_value(child, color) == 1.0:
                    wins.append(move)
        if self.config.solve_tree or self.config.minimax_weight:
            self._update_node(root)
        if not wins and self.config.rollout_weight and (
                self.config.rollout_policies or self.config.rm_progress_weight
                or (self.novelty is not None and self.novelty_weight)):
            from chess_app.mcts_training.exploration import guide_root

            diagnostics = guide_root(self, root)
        if add_noise and not wins:
            noise = [self.rng.gammavariate(self.config.dirichlet_alpha, 1.0) for _ in root.edges]
            total = sum(noise)
            for edge, sample in zip(root.edges.values(), noise):
                edge.prior = (1 - self.config.noise_fraction) * edge.prior + self.config.noise_fraction * sample / total
        completed_simulations = 0
        for _ in range(self.config.simulations):
            if should_stop():
                raise InterruptedError("Search cancelled")
            # At least one visit supplies an honest policy target. Time limits
            # are soft and checked between complete simulations.
            if completed_simulations and self._move_deadline is not None and perf_counter() >= self._move_deadline:
                break
            completed_simulations += 1
            if root.proven is not None:
                choices = [edge for edge in root.edges.values() if edge.child is not None
                           and edge.child.proven is not None and -edge.child.proven == root.proven]
                edge = min(choices, key=lambda item: item.visits)
                edge.visits += 1
                edge.value_sum += root.proven
                root.visits += 1
                continue
            if wins:
                edge = min((root.edges[move] for move in wins), key=lambda item: item.visits)
                edge.visits += 1
                edge.value_sum += 1.0
                root.visits += 1
                continue
            node = root
            path: list[tuple[Node, Edge]] = []
            depth = 0
            while node.expanded and node.edges and depth < self.config.max_depth and node.proven is None:
                exploration = self.config.c_puct * math.sqrt(node.visits + 1)
                move, edge = max(self._selectable_edges(node).items(), key=lambda item: self._selection_value(node, item[1]) +
                                 exploration * item[1].prior / (1 + item[1].visits))
                path.append((node, edge))
                if edge.child is None:
                    child = clone_game(node.game)
                    child.submit_move(move)
                    edge.child = Node(child)
                node = edge.child
                depth += 1
                if (self.config.extend_checks and not node.expanded and not node.game.is_over
                        and node.game.board.is_check() and depth<self.config.max_depth
                        and (self._move_deadline is None or perf_counter()<self._move_deadline)):
                    self._expand(node)
                    self._check_extension_expansions+=1
            value = self._expand(node) if not node.expanded else node.value
            if node.proven is not None:
                value = node.proven
            node.visits += 1
            # Every committed move alternates players. Terminal losses can occur
            # on the opponent's turn too; terminal_value uses the actual winner.
            for parent, edge in reversed(path):
                value = -value
                edge.visits += 1
                edge.value_sum += value
                parent.visits += 1
                if self.config.solve_tree or self.config.minimax_weight:
                    self._update_node(parent)
        # Policy targets count this search's actual new simulations, even when
        # selection benefits from previously collected visits.
        visits = {move: edge.visits - initial_visits[move] for move, edge in root.edges.items()}
        policy = {move: count / completed_simulations for move, count in visits.items()}
        proved_wins = [move for move, edge in root.edges.items()
                       if self.config.solve_tree and edge.child is not None and edge.child.proven == -1.]
        if temperature == 0:
            move = max(proved_wins or self._selectable_edges(root), key=lambda item: (root.edges[item].visits, self._edge_value(root.edges[item]), root.edges[item].prior))
        else:
            # Log-space weights remain safe even for very small temperatures.
            selectable = {move: visits[move] for move in (proved_wins or self._selectable_edges(root))}
            maximum = max(selectable.values())
            weights = ([math.exp(math.log(count / maximum) / temperature) if count else 0.0
                       for count in selectable.values()] if maximum else
                       [root.edges[move].prior for move in selectable])
            move = self.rng.choices(list(selectable), weights=weights)[0]
        value = (sum(edge.value_sum for edge in root.edges.values()) - initial_value_sum) / completed_simulations
        diagnostics.update(self._ab_stats, completed_simulations=completed_simulations,
                           check_extension_expansions=self._check_extension_expansions,
                           neutralized_checked_initial_values=self._neutralized_checked_values,
                           reused_root_visits=sum(initial_visits.values()),
                           solver_root_proof=int(root.proven is not None),
                           move_seconds=self.config.move_seconds,
                           search_budget_overrun=max(0., perf_counter() - self._move_deadline) if self._move_deadline else 0.)
        shaping_by_move = diagnostics.pop("_shaping_by_move", {})
        diagnostics["selected_shaping"] = shaping_by_move.get(move, 0.)
        diagnostics["selected_q"] = root.edges[move].q
        action_values = {action: edge.q if edge.visits else None
                         for action, edge in root.edges.items()}
        result = SearchResult(move, policy, visits, value, completed_simulations,
                              perf_counter() - started, diagnostics, action_values,
                              {action: edge.prior for action, edge in root.edges.items()})
        self.last_result = result
        return result
