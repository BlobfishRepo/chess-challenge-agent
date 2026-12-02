"""Hybrid leaves should spend their budget on values rather than policy heads."""
from chess_app.core import ChessGame
from chess_app.mcts_training.tactical import refine_value
import math
import pytest


def test_tactical_value_only_callback_completes_two_plies_and_preserves_controller():
    class ValueOnly:
        calls=0
        def evaluate_value(self,game):
            self.calls+=1
            return .01 if game.board.turn else -.01
        def evaluate(self,game,moves):raise AssertionError('Unused policy evaluation at alpha-beta leaf')
    game=ChessGame();before=game.snapshot();evaluator=ValueOnly()
    value,stats=refine_value(game,evaluator,0.,depth=2,nodes=256,seconds=2.)
    assert stats['ab_completed_depth']==2 and evaluator.calls>0 and value==.01
    assert game.snapshot()==before


def test_64_node_iterative_budget_cannot_complete_opening_depth_two():
    class Constant:
        def evaluate_value(self,game):return 0.
    _,stats=refine_value(ChessGame(),Constant(),0.,depth=2,nodes=64,seconds=2.)
    assert stats['ab_completed_depth']==1 and stats['ab_nodes']==64


def test_quiescence_resolves_a_poisoned_queen_capture_and_keeps_history():
    from chess_app.mcts_training.search import board_score
    class Material:
        def evaluate_value(self,game):return math.tanh(board_score(game.board,game.board.turn)/8)
    game=ChessGame('CHALLENGE()',True,'3r2k1/8/8/3p4/8/8/8/3Q2K1 w - - 0 1')
    game.submit_move('d1d5')
    before=game.snapshot();evaluator=Material();fallback=evaluator.evaluate_value(game)
    value,stats=refine_value(game,evaluator,fallback,depth=6,nodes=256,seconds=2.,mode='quiescence')
    assert fallback<0<value and stats['ab_completed_depth']>0
    assert stats['q_fully_quiet'] and game.snapshot()==before


def test_quiescence_has_no_stand_pat_in_check_and_no_partial_budget_override():
    class Optimistic:
        def evaluate_value(self,game):
            assert not game.board.is_check()
            return .9
    game=ChessGame('CHALLENGE()',True,'4k3/8/8/8/8/8/4r3/4K3 w - - 0 1')
    value,stats=refine_value(game,Optimistic(),.9,depth=6,nodes=128,seconds=2.,mode='quiescence')
    # Capturing the checking rook actually draws; no evasion is worth +0.9.
    assert value==0. and stats['q_fully_quiet']
    value,stats=refine_value(game,Optimistic(),.9,depth=6,nodes=1,seconds=2.,mode='quiescence')
    assert value==.9 and stats['ab_completed_depth']==0


def test_quiescence_mode_is_logged_separately_from_full_width_depths():
    from chess_app.mcts_training.search import MCTSAgent,SearchConfig
    class Constant:
        def evaluate(self,game,moves):return {m:1/len(moves) for m in moves},0.
        def evaluate_value(self,game):return 0.
    agent=MCTSAgent(SearchConfig(simulations=2,ab_depth=6,ab_mode='quiescence',ab_every=1,ab_nodes=128,ab_seconds=1.),Constant())
    result=agent.search(ChessGame())
    assert result.diagnostics['ab_quiescence_calls']>0 and result.diagnostics['ab_quiescence_fully_quiet']>0
    assert result.diagnostics['ab_completed_depth_1']==result.diagnostics['ab_completed_depth_2plus']==0
    from chess_app.mcts_training.validation import evaluate_matches
    from chess_app.rl.challenges import ChallengeSpec
    config=agent.config
    match=evaluate_matches(lambda seed:MCTSAgent(config,Constant()),
        (ChallengeSpec('standard','CHALLENGE()'),),
        opponent_factory=lambda seed:MCTSAgent(config,Constant()),games=2,
        max_plies=1,opening_plies=0,max_seconds=10,verbose=False)
    counters=match['summary']['search_statistics']['candidate']['diagnostics']
    assert counters['ab_quiescence_calls']>0
    assert counters['ab_quiescence_calls']==sum(row['search_statistics']['candidate'].get('diagnostics',{}).get('ab_quiescence_calls',0) for row in match['episodes'])


def test_checked_frontier_can_finish_a_deeper_iteration_and_rm_capture_terminal_is_authoritative():
    class Constant:
        def evaluate_value(self,game):
            assert not game.is_over
            return 0.
    game=ChessGame('CHALLENGE()',True,'4k3/4p3/8/8/8/8/8/4R1K1 w - - 0 1')
    value,stats=refine_value(game,Constant(),0.,depth=6,nodes=128,seconds=2.,mode='quiescence')
    assert stats['ab_completed_depth']>=2 and stats['q_fully_quiet']
    game=ChessGame('CHALLENGE(FORBID(CAPTURE(T)))',True,'3r2k1/8/8/3P4/8/8/8/6K1 b - - 0 1')
    before=game.snapshot()
    value,stats=refine_value(game,Constant(),0.,depth=6,nodes=128,seconds=2.,mode='quiescence')
    assert value==1. and stats['ab_completed_depth'] and game.snapshot()==before


def test_full_width_quiescence_repairs_capture_horizon_and_shares_total_budget():
    from chess_app.mcts_training.search import board_score
    class Material:
        def evaluate_value(self,game):return math.tanh(board_score(game.board,game.board.turn)/8)
    game=ChessGame('CHALLENGE()',True,'3r2k1/8/8/3p4/8/8/8/3Q2K1 w - - 0 1')
    before=game.snapshot()
    plain,_=refine_value(game,Material(),.123,depth=1,nodes=2048,seconds=5.)
    settled,stats=refine_value(game,Material(),.123,depth=1,nodes=2048,seconds=5.,mode='full-quiescence')
    assert settled<plain and stats['ab_completed_depth']==1
    assert stats['q_completed']>0 and stats['q_calls']>=stats['q_completed']
    assert stats['ab_nodes']<=2048 and game.snapshot()==before
    cutoff,limited=refine_value(game,Material(),.123,depth=3,nodes=10,seconds=5.,mode='full-quiescence')
    assert cutoff==.123 and limited['ab_completed_depth']==0 and limited['ab_nodes']<=10


def test_full_width_quiescence_reports_forcing_work_without_inventing_proofs():
    from chess_app.mcts_training.search import MCTSAgent,SearchConfig
    class Constant:
        def evaluate(self,game,moves):return {m:1/len(moves) for m in moves},0.
        def evaluate_value(self,game):return 0.
    agent=MCTSAgent(SearchConfig(simulations=2,ab_depth=1,ab_mode='full-quiescence',
        ab_every=1,ab_nodes=256,ab_seconds=2.,solve_tree=True),Constant())
    result=agent.search(ChessGame())
    assert result.diagnostics['ab_quiescence_calls']>0
    assert result.diagnostics['ab_quiescence_completed']>0
    assert result.diagnostics['ab_completed_depth_1']>0
    assert result.diagnostics['solver_root_proof']==0
