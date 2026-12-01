"""Hybrid leaves should spend their budget on values rather than policy heads."""
from chess_app.core import ChessGame
from chess_app.mcts.tactical import refine_value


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
