"""Reused search must preserve exact game context and honest new visit targets."""
from dataclasses import replace

import pytest

from chess_app.core import ChessGame
from chess_app.mcts_training.search import MCTSAgent,SearchConfig


def test_reused_tree_counts_only_new_visits_and_preserves_live_state():
    game=ChessGame('CHALLENGE()',True)
    before=game.snapshot()
    agent=MCTSAgent(SearchConfig(simulations=40,reuse_tree=True),seed=2)
    first=agent.search(game,add_noise=True)
    assert first.diagnostics['reused_root_visits']==0
    second=agent.search(game)
    assert second.diagnostics['reused_root_visits']==40
    assert sum(second.visits.values())==40
    assert sum(second.policy.values())==pytest.approx(1.)
    assert -1<=second.value<=1 and game.snapshot()==before
    retained=agent._retained_root.edges[second.move].child
    game.submit_move(second.move)
    third=agent.search(game)
    assert agent._retained_root is retained
    assert sum(third.visits.values())==40 and sum(third.policy.values())==pytest.approx(1.)


def test_same_board_with_different_owner_or_rule_cannot_reuse_tree():
    agent=MCTSAgent(SearchConfig(simulations=8,reuse_tree=True),seed=2)
    agent.search(ChessGame('CHALLENGE()',True))
    row=agent.search(ChessGame('CHALLENGE()',False))
    assert row.diagnostics['reused_root_visits']==0
    row=agent.search(ChessGame('CHALLENGE(ACHIEVE(CAPTURE(T)))',False))
    assert row.diagnostics['reused_root_visits']==0


def test_stateless_default_does_not_retain_nodes():
    agent=MCTSAgent(SearchConfig(simulations=8),seed=2)
    game=ChessGame()
    agent.search(game)
    assert agent._retained_root is None
    assert agent.search(game).diagnostics['reused_root_visits']==0


def test_opponent_rule_terminal_scan_preserves_reused_children():
    game=ChessGame('CHALLENGE(ACHIEVE(CAPTURE(T)))',False)
    agent=MCTSAgent(SearchConfig(simulations=12,reuse_tree=True,solve_tree=True),seed=2)
    first=agent.search(game)
    child=agent._retained_root.edges[first.move].child
    agent.search(game)
    assert agent._retained_root.edges[first.move].child is child
