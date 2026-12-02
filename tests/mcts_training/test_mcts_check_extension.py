"""Pure MCTS can continue checked leaves before backing up a static estimate."""
import math
import pytest
from chess_app.core import ChessGame
from chess_app.mcts_training.search import MCTSAgent,SearchConfig,board_score


class PoisonedCheck:
    def evaluate(self,game,moves):
        favored='d1d5' if 'd1d5' in moves else 'd8d5' if 'd8d5' in moves else None
        priors={m:(.99 if m==favored else .01/max(1,len(moves)-1)) if favored else 1/len(moves) for m in moves}
        return priors,-.95 if game.board.is_check() else math.tanh(board_score(game.board,game.board.turn)/8)


def test_check_extension_avoids_poisoned_check_with_same_three_simulations():
    results=[]
    for enabled in (False,True):
        game=ChessGame('CHALLENGE()',True,'3r2k1/8/8/3p4/8/8/8/3Q2K1 w - - 0 1')
        before=game.snapshot()
        agent=MCTSAgent(SearchConfig(simulations=3,c_puct=.1,extend_checks=enabled),PoisonedCheck(),seed=3)
        results.append(agent.search(game))
        assert game.snapshot()==before and sum(results[-1].visits.values())==3
        assert sum(results[-1].policy.values())==pytest.approx(1.)
    assert results[0].move=='d1d5' and results[1].move!='d1d5'
    assert results[1].diagnostics['check_extension_expansions']>0
    assert results[1].diagnostics['ab_leaf_calls']==0


def test_checked_root_keeps_rm_history_and_neutral_value_is_not_a_proof():
    game=ChessGame('CHALLENGE(FORBID(CASTLE(T)))',True,'3r2k1/8/8/3p4/8/8/8/3Q2K1 w - - 0 1')
    game.submit_move('d1d5');before=game.snapshot()
    agent=MCTSAgent(SearchConfig(simulations=3,c_puct=.1,extend_checks=True,reuse_tree=True,solve_tree=True),PoisonedCheck(),seed=3)
    result=agent.search(game)
    assert result.move=='d8d5' and result.diagnostics['neutralized_checked_initial_values']>0
    assert result.diagnostics['solver_root_proof']==0 and game.snapshot()==before
