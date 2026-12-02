"""Optional root rollouts and training-only novelty; never redefine game outcomes."""
from __future__ import annotations

from collections import OrderedDict
import math

from chess_app.grammar.ast import FunctionCall, Literal, Rule, Symbol
from chess_app.mcts_training.state import clone_game, terminal_value


def rule_progress(game):
    """Structural progress, from the challenged player's perspective, in [0, 1].

    Safety rules do not earn a reward merely for still being active. Triggered
    obligations cannot be repeatedly collected as completed subgoals.
    """
    values = []
    for item in game._monitor.progress:
        progress = dict(item.progress)
        if item.failed:
            values.append(0.)
        elif item.rule.kind == "SEQUENCE":
            values.append(progress.get("stage", 0) / max(1, progress.get("total", 1)))
        elif item.rule.kind == "BEFORE":
            values.append(float(progress.get("prerequisite_satisfied", False)))
        elif item.rule.kind in {"ACHIEVE", "WITHIN", "AT_END"}:
            values.append(float(item.satisfied))
    return sum(values) / len(values) if values else 0.


def subgoal_status(game):
    """Count achieved structural subgoals; pure safety rules have no denominator.

    Sequence stages count individually; prerequisites and one-time objectives
    count once. These are accomplishments, not evidence of surviving all rules.
    """
    completed, total = 0, 0
    for item in game._monitor.progress:
        progress = dict(item.progress)
        if item.rule.kind == "SEQUENCE":
            total += progress.get("total", 0)
            completed += progress.get("stage", 0)
        elif item.rule.kind == "BEFORE":
            total += 1
            completed += int(progress.get("prerequisite_satisfied", False))
        elif item.rule.kind in {"ACHIEVE", "WITHIN", "AT_END"}:
            total += 1
            completed += int(item.satisfied)
    return {"subgoals_completed": completed, "subgoals_total": total,
            "subgoal_completion": completed / total if total else None}


def _concept(node):
    # Share counts across deadline variants, preserving predicates, actors and
    # sequence order. Numeric literals are deliberately abstracted, not strings
    # such as squares or piece types. This is a heuristic similarity, not a proof
    # that two challenges are equivalent.
    if isinstance(node, Literal):
        return ("number",) if isinstance(node.value, (int, float)) else ("literal", node.value)
    if isinstance(node, Symbol):
        return ("symbol", node.name)
    if isinstance(node, (Rule, FunctionCall)):
        return (node.kind if isinstance(node, Rule) else node.name, tuple(_concept(x) for x in node.args))
    raise TypeError(type(node))


def novelty_key(game):
    """Ignore clocks; retain placement, turn, castling, EP and abstract RM state."""
    progress = tuple((item.failed, item.pending, item.satisfied,
                      tuple((key, value) for key, value in item.progress
                            if key in {"stage", "total", "prerequisite_satisfied", "current_satisfied",
                                       "obligation_count", "completed"}),
                      bool(dict(item.progress).get("deadlines")))
                     for item in game._monitor.progress)
    return (" ".join(game.board.fen(en_passant="fen").split()[:4]),
            game.challenged_color, tuple(_concept(rule) for rule in game.challenge.rules), progress)


class NoveltyMemory:
    """Bounded, deterministic real-training visit counts. Search only reads them."""
    def __init__(self, capacity=50000):
        if capacity < 1:
            raise ValueError("novelty capacity must be positive")
        self.capacity, self.counts = capacity, OrderedDict()

    def peek(self, game):
        if game.is_over or any(item.failed for item in game._monitor.progress):
            return 0.
        return 1. / math.sqrt(1 + self.counts.get(novelty_key(game), 0))

    def observe(self, game):
        bonus = self.peek(game)
        if bonus:
            key = novelty_key(game)
            self.counts[key] = self.counts.get(key, 0) + 1
            self.counts.move_to_end(key)
            if len(self.counts) > self.capacity:
                self.counts.popitem(last=False)
        return bonus


def guide_root(agent, root):
    """Budgeted multi-policy continuations adjust priors, never invent visits.

    Exact terminal returns override bonuses. Nonterminal continuations bootstrap
    with the configured evaluator. Progress is a bounded potential DIFFERENCE
    used as search advice, not a claim of policy-invariant reward shaping.
    """
    from chess_app.mcts_training.search import HeuristicEvaluator

    config, game = agent.config, root.game
    policies = config.rollout_policies or ("heuristic",)
    depth = config.rollout_depth if config.rollout_policies else 0
    color = game.board.turn
    sign = 1 if color == game.challenged_color else -1
    initial_progress = rule_progress(game)
    statistics = {"rollouts": 0, "rollout_plies": 0, "rollout_terminals": 0, "rollout_rm_failures": 0}
    candidates = sorted(root.edges, key=lambda move: root.edges[move].prior, reverse=True)[:config.rollout_candidates]
    scores = {}
    shaping_by_move = {}
    for first in candidates:
        values = []
        shaping_values = []
        for policy in policies:
            branch = clone_game(game)
            branch.submit_move(first)
            novelty = (agent.novelty.peek(branch) * agent.novelty_weight
                       if agent.novelty is not None and color == game.challenged_color else 0.)
            if config.rollout_policies:
                statistics["rollouts"] += 1
            for _ in range(depth):
                if branch.is_over:
                    break
                moves = tuple(move.uci() for move in branch.compliant_moves())
                evaluator = agent.evaluator if policy == "policy" else HeuristicEvaluator()
                priors, _ = evaluator.evaluate(branch, moves)
                if policy == "challenge":
                    adjusted = []
                    wins = []
                    for move in moves:
                        child = clone_game(branch)
                        child.submit_move(move)
                        actor = branch.board.turn
                        if child.is_over:
                            advice = 4 * terminal_value(child, actor)
                            if terminal_value(child, actor) == 1:
                                wins.append(move)
                        else:
                            actor_sign = 1 if actor == child.challenged_color else -1
                            advice = actor_sign * rule_progress(child)
                        adjusted.append(priors[move] * math.exp(advice))
                    move = agent.rng.choice(wins) if wins else agent.rng.choices(moves, weights=adjusted)[0]
                else:
                    move = agent.rng.choices(moves, weights=[priors[m] for m in moves])[0]
                branch.submit_move(move)
                statistics["rollout_plies"] += 1
            if branch.is_over:
                statistics["rollout_terminals"] += 1
                statistics["rollout_rm_failures"] += int(branch.result.reason.value in {
                    "challenge_violation", "no_compliant_moves"})
                value = terminal_value(branch, color)
                shaping = 0.
            else:
                _, value = agent.evaluator.evaluate(branch, tuple(m.uci() for m in branch.compliant_moves()))
                if branch.board.turn != color:
                    value = -value
                guidance = config.rm_progress_weight * sign * (rule_progress(branch) - initial_progress)
                unshaped = max(-1., min(1., value + novelty))
                value = max(-1., min(1., value + novelty + guidance))
                shaping = value - unshaped
            values.append(value)
            shaping_values.append(shaping)
        scores[first] = sum(values) / len(values)
        shaping_by_move[first] = sum(shaping_values) / len(shaping_values)
    # Keep all compliant moves available; the real MCTS visits remain the target.
    weights = {move: edge.prior * math.exp(config.rollout_weight * scores.get(move, 0.))
               for move, edge in root.edges.items()}
    total = sum(weights.values())
    for move, edge in root.edges.items():
        edge.prior = weights[move] / total
    statistics["_shaping_by_move"] = shaping_by_move
    return statistics
