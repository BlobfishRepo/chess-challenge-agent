import math
import random
from types import SimpleNamespace

import pytest
torch=pytest.importorskip('torch')

from chess_app.core import ChessGame
from chess_app.mcts_training.outcome_actor import choose_behavior, terminal_actor_loss
from chess_app.mcts_training.train import Sample, collect_game
from chess_app.mcts_training.search import MCTSAgent, SearchConfig
from chess_app.rl.encoding import encode_move
import chess


class Uniform:
    def evaluate(self,game,moves):return {m:1/len(moves) for m in moves},0.


def actor_sample(outcome,expert=1.):
    return Sample({},[10,11],[.5,.5],outcome,actor_info={
        'selected_action':10,'neural_mix':.2,'expert_probability':expert,
        'behavior_probability':.8*expert+.2*.5,'baseline':0.})


@pytest.mark.parametrize('outcome',[1.,-1.])
def test_terminal_returns_drive_opposite_policy_gradients_with_exact_initial_ratio(outcome):
    logits=torch.zeros(1,2,requires_grad=True)
    loss,stats=terminal_actor_loss(logits.log_softmax(1),[actor_sample(outcome)])
    loss.backward()
    assert stats['ratio_mean']==pytest.approx(1.) and stats['clipped_fraction']==0.
    assert logits.grad[0,0].item()*outcome<0
    assert logits.grad[0,1].item()*outcome>0


def test_clipped_actor_surrogate_stops_excessive_positive_update_and_rejects_cutoffs():
    sample=actor_sample(1.,expert=0.)
    logits=torch.tensor([[3.,0.]],requires_grad=True)
    loss,stats=terminal_actor_loss(logits.log_softmax(1),[sample])
    loss.backward()
    assert stats['clipped_fraction']==1. and torch.equal(logits.grad,torch.zeros_like(logits))
    sample.value=None;sample.target_kind='search_policy_only'
    with pytest.raises(ValueError,match='completed-game'):terminal_actor_loss(logits.log_softmax(1),[sample])


def test_sampled_behavior_probability_matches_neural_search_mixture_and_keeps_solver_proof():
    game=ChessGame();moves=tuple(m.uci() for m in game.compliant_moves())
    result=SimpleNamespace(policy={m:1/len(moves) for m in moves},move=moves[0],value=.3,diagnostics={})
    rng=random.Random(3);different=False
    for _ in range(100):
        played,info=choose_behavior(game,result,Uniform(),rng,.2)
        assert info['selected_action']==encode_move(chess.Move.from_uci(played))
        assert info['behavior_probability']==pytest.approx(.8*(played==result.move)+.2/len(moves))
        different|=played!=result.move
    assert different
    result.diagnostics={'solver_root_proof':1}
    assert choose_behavior(game,result,Uniform(),rng,.2)==(result.move,None)


def test_full_game_collection_retains_actor_metadata_and_cutoffs_get_no_outcome():
    game=ChessGame()
    agent=MCTSAgent(SearchConfig(simulations=2),Uniform(),seed=3)
    def behavior(state,result):return choose_behavior(state,result,Uniform(),random.Random(4),.2)
    samples,record=collect_game(game,agent,max_plies=1,max_seconds=10.,seed=3,
        keep_cutoff_policy=True,behavior_policy=behavior)
    assert record['outcome']=='truncated' and len(samples)==1
    assert samples[0].actor_info==record['trace'][0]['actor_behavior']
    assert samples[0].value is None and samples[0].target_kind=='search_policy_only'
    assert record['moves'][-1]==samples[0].actor_info['played_move']
    assert 'value_target' not in record['trace'][0]
