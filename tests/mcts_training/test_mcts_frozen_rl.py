"""Search/outcome targets, canonical actor context and anchored online updates."""
from copy import deepcopy
import random
import math
import numpy as np
import torch
import pytest

from chess_app.core import ChessGame
from chess_app.mcts_training.frozen_rl import canonical_samples,update,training_request,configure_trainable,outcome_predictions
from chess_app.mcts_training.knowledge import knowledge_inputs
from chess_app.mcts_training.network import EngineKnowledgePolicyValueNet,enable_learned_value,with_value_blend
from chess_app.mcts_training.train import Sample
from chess_app.rl.encoding import encode_move
from chess_app.rl.observations import encode_observation


def sample(value=1.):
    game=ChessGame('CHALLENGE()',False)
    moves=tuple(m.uci() for m in game.compliant_moves())
    base,baseline,features=knowledge_inputs(game,moves)
    import chess
    return Sample(encode_observation(game.snapshot()),[encode_move(chess.Move.from_uci(m)) for m in moves],
        [float(i==0) for i in range(len(moves))],value,base,baseline,features,
        'terminal_outcome' if value is not None else 'search_policy_only')


def test_canonical_actor_context_copies_metadata_and_preserves_other_features():
    s=sample()
    original=s.observation['metadata'].copy()
    normalized=canonical_samples([s])[0]
    assert normalized.observation['metadata'][1]==normalized.observation['metadata'][0]
    assert np.array_equal(s.observation['metadata'],original)
    assert normalized.observation['board'] is s.observation['board']


def test_online_gradient_updates_policy_with_terminal_labels_and_frozen_anchor():
    torch.set_num_threads(1)
    model=with_value_blend(enable_learned_value(EngineKnowledgePolicyValueNet()),0.)
    reference=deepcopy(model).eval()
    for parameter in reference.parameters():parameter.requires_grad_(False)
    old={key:value.clone() for key,value in reference.state_dict().items()}
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
    samples=canonical_samples([sample(),sample(-1.),sample(None)])
    report=update(model,reference,optimizer,[samples],samples[:2],rng=random.Random(2),steps=2,batch_size=2,device='cpu')
    assert report['terminal_value_observations']==4 and report['updates']==2
    assert all(torch.equal(old[key],value) for key,value in reference.state_dict().items())
    assert any(not torch.equal(old[key],value) for key,value in model.state_dict().items())
    assert model.value_neural_weight==0. # Auxiliary student never silently enters search.
    report=update(model,reference,optimizer,[[samples[2]]],samples[:2],rng=random.Random(2),steps=1,batch_size=2,device='cpu')
    assert report['terminal_value_observations']==0 and report['outcome_mse']==0


def test_context_training_preserves_board_and_shared_features_while_learning_outputs():
    model=with_value_blend(enable_learned_value(EngineKnowledgePolicyValueNet()),0.)
    reference=deepcopy(model).eval();before={key:value.clone() for key,value in model.state_dict().items()}
    configure_trainable(model,'context')
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-3)
    samples=canonical_samples([sample(1.),sample(-1.)])
    report=update(model,reference,optimizer,[samples],samples,rng=random.Random(2),steps=2,
        batch_size=2,device='cpu',value_head_only_grad=True)
    assert report['terminal_value_observations']==4
    for key,value in model.state_dict().items():
        if key.startswith(('board.','move_board.','shared.','squares.')):assert torch.equal(before[key],value)
    assert any(not torch.equal(before[key],value) for key,value in model.state_dict().items() if key.startswith('move_head.'))


def test_policy_only_self_play_updates_policy_without_optimizing_a_value_network():
    model=with_value_blend(enable_learned_value(EngineKnowledgePolicyValueNet()),0.)
    reference=deepcopy(model).eval()
    before={key:value.clone() for key,value in model.state_dict().items()}
    configure_trainable(model,'policy')
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-3)
    samples=canonical_samples([sample(1.),sample(-1.)])
    report=update(model,reference,optimizer,[samples],samples,rng=random.Random(2),steps=2,
        batch_size=2,device='cpu',outcome_weight=0.,policy_outcome_weight=0.)
    assert report['terminal_value_observations']==report['terminal_policy_observations']==0
    assert report['terminal_search_policy_observations']==4
    assert all(torch.equal(before[key],value) for key,value in model.state_dict().items() if key.startswith('value.'))
    assert all(not p.requires_grad and p.grad is None for p in model.value.parameters())
    assert any(not torch.equal(before[key],value) for key,value in model.state_dict().items() if key.startswith('move_head.'))


def test_auxiliary_outcome_gradient_can_be_isolated_from_policy_encoders():
    model=with_value_blend(enable_learned_value(EngineKnowledgePolicyValueNet()),0.)
    with torch.no_grad():model.value[-1].weight.normal_(std=.1)
    values=outcome_predictions(model,canonical_samples([sample()]),'cpu',head_only=True)
    (values-1).square().mean().backward()
    assert all(p.grad is None for name,p in model.named_parameters() if not name.startswith('value.'))
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.value.parameters())
    assert not model.value._forward_pre_hooks


def test_terminal_actor_uses_only_fresh_completed_behavior_not_replayed_or_cutoff_labels():
    from chess_app.mcts_training.research_cycle import policy_loss
    model=with_value_blend(enable_learned_value(EngineKnowledgePolicyValueNet()),0.)
    reference=deepcopy(model).eval()
    samples=canonical_samples([sample(1.),sample(None)])
    for s in samples:
        with torch.no_grad():prob=float(policy_loss(model,[s],'cpu')[3][0,0].exp())
        s.actor_info={'selected_action':s.actions[0],'neural_mix':.2,'expert_probability':1.,
            'behavior_probability':.8+.2*prob,'baseline':0.}
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
    kwargs=dict(rng=random.Random(4),steps=1,batch_size=2,device='cpu',policy_outcome_weight=.5)
    # Old completed replay is eligible for CE/value replay, not fresh actor PPO.
    replay_only=update(model,reference,optimizer,[[samples[0]]],[samples[0]],actor_games=[[samples[1]]],**kwargs)
    assert replay_only['terminal_policy_observations']==0
    fresh=update(model,reference,optimizer,[[samples[0]]],[samples[0]],actor_games=[[samples[0],samples[1]]],**kwargs)
    assert fresh['terminal_policy_observations']==2 and fresh['active_terminal_policy_observations']>0
    assert math.isfinite(fresh['terminal_policy_loss'])


@pytest.mark.parametrize('observed', [False, True])
def test_required_outcome_rl_gates_success_on_active_actor_observations(monkeypatch, tmp_path, observed):
    from chess_app.mcts_training import frozen_rl

    def fit(args):
        assert args.policy_outcome_weight == .5 and args.neural_exploration == .1
        args.output.mkdir()
        (args.output / 'summary.json').write_text('{}')
        return {'policy_outcome_rl_verified': observed}

    monkeypatch.setattr(frozen_rl, 'fit', fit)
    output = tmp_path / 'trial'
    argv = ['--policy', 'initial.pt', '--corpus', 'teacher.npz', '--nnue', 'stockfish', '--output', str(output),
            '--trainable', 'policy', '--outcome-weight', '0', '--neural-exploration', '.1',
            '--policy-outcome-weight', '.5', '--require-policy-outcome-rl']
    if observed:
        assert frozen_rl.main(argv) == 0
    else:
        with pytest.raises(SystemExit) as error:
            frozen_rl.main(argv)
        assert error.value.code == 2
    assert (output / 'summary.json').is_file()


def test_requests_use_registered_grammar_and_balance_both_colors_for_all_conditions():
    from chess_app.rl.challenges import ChallengeSpec
    from chess_app.mcts_training.parallel_games import GameRequest,request_game
    specs=tuple(ChallengeSpec(f'rule-{i}','CHALLENGE(ACHIEVE(CAPTURE(T)))') for i in range(50))
    specs+=(ChallengeSpec('standard','CHALLENGE()'),)
    rows=[training_request(i,specs,42) for i in range(150)]
    assert sum(r['name']=='standard' for r in rows)==50
    assert {(r['name'],r['color']) for r in rows if r['name']!='standard'}=={
        (spec.name,color) for spec in specs[:-1] for color in (True,False)}
    game=request_game(GameRequest(**rows[0]))
    assert not game.is_over and len(game.board.piece_map())==32


@pytest.mark.parametrize('terminal_start,policy_only,frozen_teacher', [
    (False,False,False),(True,False,False),(False,True,False),(True,True,False),(True,False,True),
])
def test_complete_online_run_verifies_actual_terminal_rl_and_keeps_cutoffs_unlabelled(tmp_path,monkeypatch,terminal_start,policy_only,frozen_teacher):
    import json
    from chess_app.mcts_training.frozen_rl import main
    from chess_app.mcts_training.network import save_checkpoint
    from chess_app.mcts_training.pretrain import save_corpus
    import chess_app.mcts_training.frozen_nnue as nnue
    import chess_app.mcts_training.frozen_rl as module
    class Static:
        def centipawns(self,board):return 0
    monkeypatch.setattr(nnue,'service',lambda path:Static())
    if terminal_start:
        original=module.training_request
        def mate_request(*args,**kwargs):
            row=original(*args,**kwargs)
            row['initial_fen']='7k/8/5KQ1/8/8/8/8/8 w - - 0 1'
            return row
        monkeypatch.setattr(module,'training_request',mate_request)
    if policy_only:
        original_request=module.training_request
        def constrained_request(*args,**kwargs):
            row=original_request(*args,**kwargs)
            row['grammar']='CHALLENGE(FORBID(CASTLE(T)))'
            if terminal_start:
                row.update(grammar='CHALLENGE(FORBID(NOT(EQ(ACTOR(T),SELF))))',color=False,initial_fen=None)
            return row
        monkeypatch.setattr(module,'training_request',constrained_request)
    policy=tmp_path/'parent.pt';corpus=tmp_path/'teacher.npz';binary=tmp_path/'native-fixture'
    binary.write_bytes(b'fixture')
    model=with_value_blend(enable_learned_value(EngineKnowledgePolicyValueNet()),0.)
    save_checkpoint(policy,model)
    save_corpus(corpus,[sample(),sample()],['train','validation'],{'format':'knowledge-teacher-corpus-v1'})
    output=tmp_path/'online'
    extra=(['--trainable','policy','--outcome-weight','0','--no-teacher-stop','--rm-residual'] if policy_only else [])
    if frozen_teacher:
        extra=['--trainable','policy','--outcome-weight','0','--no-teacher-stop','--frozen-search-policy']
    # A deliberately failing retention threshold must not stop the full recipe.
    import chess_app.mcts_training.pretrain as pretrain
    original_measure=pretrain.measure
    checks=[]
    def measure(*args,**kwargs):
        result=original_measure(*args,**kwargs)
        result['policy_kl']=float(len(checks));checks.append(result)
        return result
    monkeypatch.setattr(pretrain,'measure',measure)
    rounds=2 if policy_only or frozen_teacher else 1
    assert main(['--policy',str(policy),'--corpus',str(corpus),'--nnue',str(binary),'--output',str(output),
        '--workers','1','--threads','1','--rounds','1','--games-per-round','1','--simulations','1',
        '--max-plies','1','--updates-per-round','1','--batch-size','1','--seconds','30','--game-seconds','10',
        '--rounds',str(rounds),'--checkpoint-every','25','--save-latest','--patience','1',*extra])==0
    summary=json.loads((output/'summary.json').read_text())
    assert summary['optimizer_updates']==rounds and summary['attempts']==rounds and summary['completed']==rounds*int(terminal_start)
    assert summary['terminal_value_observations']==rounds*int(terminal_start and not policy_only and not frozen_teacher)
    assert summary['rl_verified'] is ((terminal_start or policy_only) and not frozen_teacher)
    assert summary['search_policy_rl_verified'] is (terminal_start and not frozen_teacher)
    assert summary['terminal_label_positions']==rounds*int(terminal_start) and summary['search_policy_positions']==rounds
    assert summary['playing_strength_validated'] is False
    records=[json.loads(line) for line in (output/'experience.jsonl').read_text().splitlines()]
    record=records[0]
    if frozen_teacher:
        from chess_app.mcts_training.network import load_checkpoint
        assert len({row['policy_snapshot'] for row in records}) == 1
        initial,_=load_checkpoint(output/'initial.pt')
        final,_=load_checkpoint(output/'final.pt')
        assert any(not torch.equal(initial.state_dict()[key], tensor) for key,tensor in final.state_dict().items())
    if terminal_start:
        assert record['outcome']=='completed' and record['trace'][0]['value_target']==1.
    else:
        assert record['outcome']=='truncated' and 'value_target' not in record['trace'][0]
    assert (output/'final.pt').exists() and (output/'history.csv').exists()
    assert (output/'latest.pt').exists() and not list(output.glob('iteration-*.pt'))
    assert len((output/'history.csv').read_text().splitlines())==rounds+1
    coverage=json.loads((output/'coverage.json').read_text())
    assert sum(cell['attempts'] for cell in coverage['conditions'].values())==rounds
    assert sum(cell['completed'] for cell in coverage['conditions'].values())==rounds*int(terminal_start)
    if policy_only:assert summary['stop_reason']=='round_budget'
    if policy_only:
        assert summary['rm_optimizer_updates']==rounds and summary['rm_transition_rl_verified']
        from chess_app.mcts_training.rm_residual import restore
        assert restore((output/'rm-final.pt').read_bytes()).width==64
        assert (output/'rm-latest.pt').exists() and (output/'rm-initial.pt').exists()
