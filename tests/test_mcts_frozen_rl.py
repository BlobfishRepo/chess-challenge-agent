"""Search/outcome targets, canonical actor context and anchored online updates."""
from copy import deepcopy
import random
import numpy as np
import torch

from chess_app.core import ChessGame
from chess_app.mcts.frozen_rl import canonical_samples,update
from chess_app.mcts.knowledge import knowledge_inputs
from chess_app.mcts.network import EngineKnowledgePolicyValueNet,enable_learned_value,with_value_blend
from chess_app.mcts.train import Sample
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
