from copy import deepcopy
import random

import pytest
import torch

from chess_app.core import ChessGame
from chess_app.mcts_training.network import tensor_batch
from chess_app.mcts_training.rm_residual import RMResidualNet,RMResidualEvaluator,combine,restore,snapshot,transitions,shaped_target,update
from chess_app.mcts_training.state import encode_game_observation


class Base:
    root_ply=None
    def evaluate_value(self,game):return -.8
    def evaluate(self,game,moves):return {m:1/len(moves) for m in moves},self.evaluate_value(game)


def test_zero_start_matches_nnue_and_retains_live_gradients_and_ordinary_bypass():
    model=RMResidualNet()
    game=ChessGame('CHALLENGE(FORBID(CASTLE(T)))',True)
    observations=tensor_batch([encode_game_observation(game)],'cpu')
    base=torch.tensor([-.8])
    assert torch.equal(model.prediction(observations,base),base)
    (model.prediction(observations,base)-1.).square().mean().backward()
    assert model.output[-1].bias.grad.abs().sum()>0
    wrapper=RMResidualEvaluator(Base(),restore(snapshot(model)))
    assert wrapper.evaluate_value(game)==-.8
    with torch.no_grad():model.output[-1].bias.fill_(2.)
    ordinary=tensor_batch([encode_game_observation(ChessGame('CHALLENGE()',False))],'cpu')
    assert torch.equal(model.prediction(ordinary,base),base)
    delta=torch.tensor([.2,-.2])
    assert torch.allclose(combine(torch.tensor([.3,-.3]),delta),(torch.atanh(torch.tensor([.3,-.3]))+delta).tanh())


def record(grammar='CHALLENGE()',owner=True,outcome='truncated',winner=None):
    return {'grammar':grammar,'challenged_color':owner,'initial_fen':'r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1',
        'moves':['e8g8'],'challenge':'fixture','outcome':outcome,'winner':winner,'seed':42}


def test_counterfactual_rm_terminal_is_recomputed_and_illegal_prefix_is_excluded():
    factual=record()
    rows,stats=transitions(factual,Base(),grammar='CHALLENGE(FORBID(CASTLE(T)))',name='other')
    assert len(rows)==1 and rows[0]['counterfactual'] and rows[0]['done']
    assert rows[0]['reward']==1. and rows[0]['mc_target'] is None and rows[0]['next_potential']==0.
    assert stats['terminal_transitions']==1 and factual['outcome']=='truncated'
    # With Black constrained, that same action is unavailable, not a fake played loss.
    rows,stats=transitions(record(owner=False),Base(),grammar='CHALLENGE(FORBID(CASTLE(T)))')
    assert not rows and stats['rejected_prefixes']==1


def test_terminal_mc_updates_only_the_independent_residual_and_survives_serialization():
    rows,_=transitions(record('CHALLENGE(FORBID(CASTLE(T)))',outcome='completed',winner=False),Base())
    assert rows[0]['mc_target']==1.
    model=RMResidualNet();target=deepcopy(model).eval()
    obs=tensor_batch([rows[0]['observation']],'cpu');base=torch.tensor([-.8])
    before=float(model.prediction(obs,base).detach()[0])
    optimizer=torch.optim.AdamW(model.parameters(),lr=.01)
    result=update(model,target,optimizer,[rows],rng=random.Random(1),steps=2,batch_size=2,device='cpu')
    assert result['rm_mc_samples']==4 and result['rm_updates']==2
    assert float(model.prediction(obs,base).detach()[0])>before
    loaded=restore(snapshot(model)).eval()
    assert torch.equal(model.prediction(obs,base),loaded.prediction(obs,base))


def test_shaping_coordinates_keep_terminal_rewards_and_undiscounted_objective():
    rows=[{'reward':0.,'potential':.1,'next_potential':-.2,'done':False},
          {'reward':1.,'potential':.3,'next_potential':0.,'done':True}]
    assert shaped_target(rows,torch.tensor([.5,99.])).tolist()==pytest.approx([-.6,.7])
    potentials=[.1,-.2,.3,0.]
    total=sum((-1)**t*(-potentials[t+1]-potentials[t]) for t in range(3))
    assert total==pytest.approx(-potentials[0])
    from chess_app.mcts_training.rm_residual import potential
    game=ChessGame('CHALLENGE(SEQUENCE(EQ(TO(T),e4),EQ(TO(T),e5)))',True)
    assert potential(game,.1)==0.
    game.submit_move('e2e4')
    assert potential(game,.1)==pytest.approx(-.05)


def test_actual_mcts_rm_terminals_override_an_adversarial_nnue_estimate():
    from chess_app.mcts_training.research_matches import RootGuidedMCTSAgent
    from chess_app.mcts_training.search import SearchConfig
    game=ChessGame('CHALLENGE(FORBID(CASTLE(T)))',True,'r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1')
    before=game.snapshot()
    agent=RootGuidedMCTSAgent(SearchConfig(simulations=4,reuse_tree=True,solve_tree=True),RMResidualEvaluator(Base(),RMResidualNet()))
    result=agent.search(game)
    assert result.move in ('e8g8','e8c8') and game.snapshot()==before
    game.submit_move(result.move)
    assert game.is_over and game.result.winner is False


def test_frozen_matches_load_matched_initial_final_sidecars_and_reject_wrong_pair(tmp_path,monkeypatch):
    import hashlib,json
    from time import perf_counter
    from chess_app.mcts_training.network import EngineKnowledgePolicyValueNet,save_checkpoint
    from chess_app.mcts_training.research_matches import main,play
    import chess_app.mcts_training.frozen_nnue as nnue
    class Helper:
        def centipawns(self,board):return 0
    monkeypatch.setattr(nnue,'service',lambda path:Helper())
    run=tmp_path/'run';run.mkdir()
    initial=snapshot(RMResidualNet());final_model=RMResidualNet()
    with torch.no_grad():final_model.output[-1].bias.fill_(.5)
    final=snapshot(final_model)
    (run/'rm-initial.pt').write_bytes(initial);(run/'rm-final.pt').write_bytes(final)
    policy=EngineKnowledgePolicyValueNet()
    save_checkpoint(run/'initial.pt',policy)
    save_checkpoint(run/'final.pt',policy,metadata={'rm_residual_sha256':hashlib.sha256(final).hexdigest()})
    helper=tmp_path/'helper';helper.write_bytes(b'fixture')
    output=tmp_path/'screen'
    assert main(['--run',str(run),'--experiment',str(tmp_path),'--output',str(output),
        '--candidates','foundation~root','stopped~root','--opponents','parent','--pairs','1',
        '--workers','1','--simulations','1','--max-plies','1','--move-seconds','0','--seconds','60',
        '--nnue',str(helper),'--parent-nnue',str(helper),'--rm-residual-directory',str(run)])==0
    config=json.loads((output/'configuration.json').read_text())
    assert config['checkpoint_hashes'][str(run/'rm-initial.pt')]==hashlib.sha256(initial).hexdigest()
    assert config['checkpoint_hashes'][str(run/'rm-final.pt')]==hashlib.sha256(final).hexdigest()
    task={'policy':str(run/'final.pt'),'parent':str(run/'initial.pt'),'value':None,'weight':0.,
        'opponent':'parent','nnue':str(helper),'parent_nnue':str(helper),'rm_residual':str(run/'rm-initial.pt')}
    with pytest.raises(ValueError,match='checkpoint mismatch'):play(task,perf_counter()+10)


def test_constraint_satisfaction_is_reported_separately_from_chess_wins():
    from chess_app.mcts_training.research_matches import summarize
    rows=[{'candidate':'c','challenge':'core','opponent':'parent','agent_error':None,
        'pair':0,'outcome':outcome,'rm_rules_satisfied':True,'rm_failed':False} for outcome in ('win','loss')]
    cell=summarize(rows,1)[0]
    assert cell['rm_rule_satisfaction_rate']==1.
    assert cell['challenge_win_rate_lower']==cell['challenge_win_rate_upper']==.5
