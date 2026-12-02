"""Proofs require terminal minimax coverage; static estimates are never proofs."""
import pytest

from chess_app.core import ChessGame
from chess_app.mcts_training.search import MCTSAgent,SearchConfig,Node,Edge
from chess_app.mcts_training.state import terminal_value


class Uniform:
    def evaluate(self,game,moves):return {move:1/len(moves) for move in moves},.99


def verify_witness(node):
    assert node.proven in (-1.,0.,1.)
    if node.game.is_over:
        assert node.proven==terminal_value(node.game,node.game.board.turn)
        return
    assert set(node.edges)=={m.uci() for m in node.game.compliant_moves()}
    if node.proven==1.:
        witness=next(edge.child for edge in node.edges.values() if edge.child is not None and edge.child.proven==-1.)
        verify_witness(witness)
    else:
        for edge in node.edges.values():
            assert edge.child is not None and edge.child.proven is not None
            verify_witness(edge.child)
        assert node.proven==max(-edge.child.proven for edge in node.edges.values())


def test_terminal_tree_proof_of_forced_mate_is_complete_and_new_visits_are_normalized():
    game=ChessGame('CHALLENGE()',True,'7k/8/4QK2/8/8/8/8/8 w - - 0 1')
    before=game.snapshot()
    agent=MCTSAgent(SearchConfig(simulations=3000,solve_tree=True,reuse_tree=True,minimax_weight=.25),Uniform(),seed=2)
    result=agent.search(game)
    assert result.diagnostics['solver_root_proof']==1
    assert agent._retained_root.proven==1.
    verify_witness(agent._retained_root)
    assert sum(result.visits.values())==3000 and sum(result.policy.values())==pytest.approx(1.)
    second=agent.search(game)
    assert second.diagnostics['reused_root_visits']==3000
    assert sum(second.visits.values())==3000 and sum(second.policy.values())==pytest.approx(1.)
    assert second.value==pytest.approx(1.) and game.snapshot()==before
    # Follow the actual game into a shorter mate, including a reused root with
    # immediate mate. The terminal scan must retain its cached proof children.
    for _ in range(8):
        if game.board.turn:
            move=agent.search(game).move
        else:
            move=next(iter(game.compliant_moves())).uci()
        game.submit_move(move)
        if game.is_over:break
    assert game.is_over and game.result.winner is True


def test_large_static_value_is_not_a_proof():
    agent=MCTSAgent(SearchConfig(simulations=4,solve_tree=True,reuse_tree=True),Uniform())
    result=agent.search(ChessGame())
    assert agent._retained_root.proven is None and result.diagnostics['solver_root_proof']==0


def test_known_losing_branch_is_excluded_while_an_unsolved_alternative_exists():
    game=ChessGame()
    node=Node(game,edges={'known_loss':Edge(.99,visits=100,child=Node(game,proven=1.)),
        'unknown':Edge(.01,child=None)})
    agent=MCTSAgent(SearchConfig(solve_tree=True))
    assert set(agent._selectable_edges(node))=={'unknown'}
    # If every option is an exact loss, the search still has legal choices.
    node.edges['unknown'].child=Node(game,proven=1.)
    assert len(agent._selectable_edges(node))==2


def test_unvisited_fpu_uses_parent_actor_value_and_cannot_override_terminal_proof():
    game=ChessGame()
    node=Node(game,value=-.7)
    edge=Edge(.1)
    agent=MCTSAgent(SearchConfig(solve_tree=True,fpu_parent=True,fpu_reduction=.2))
    assert agent._selection_value(node,edge)==pytest.approx(-.9)
    node.value=-.95
    assert agent._selection_value(node,edge)==-1.
    edge.child=Node(game,proven=-1.)
    assert agent._selection_value(node,edge)==2.
    edge.visits=2;edge.value_sum=-.4;edge.child=None
    assert agent._selection_value(node,edge)==pytest.approx(-.2)


@pytest.mark.parametrize('weight',[-.1,1.1,float('nan')])
def test_invalid_minimax_mix_rejected(weight):
    with pytest.raises(ValueError):SearchConfig(minimax_weight=weight)
