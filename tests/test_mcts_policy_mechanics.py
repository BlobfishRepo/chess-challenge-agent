"""Large common residuals can saturate while leaving every prior unchanged."""
import torch
import pytest
from chess_app.core import ChessGame
from chess_app.mcts.network import EngineKnowledgePolicyValueNet
from chess_app.mcts.policy_mechanics import measure
from chess_app.mcts.search import MCTSAgent,SearchConfig
from chess_app.mcts.train import collect_game


def test_common_mode_tanh_saturation_is_detected_without_changing_weights():
    torch.set_num_threads(1)
    model=EngineKnowledgePolicyValueNet()
    with torch.no_grad():model.move_head[-1].bias.fill_(10.)
    before={name:value.clone() for name,value in model.state_dict().items()}
    samples,_=collect_game(ChessGame(),MCTSAgent(SearchConfig(simulations=1)),
        max_plies=1,knowledge=True,keep_cutoff_policy=True,seed=1)
    report=measure(model,samples)['equal_position_means']
    assert report['saturated_fraction']==1. and report['mean_tanh_slope']<1e-6
    assert report['relative_correction_range']==pytest.approx(0.) and report['neural_matches_heuristic']==1.
    assert all(torch.equal(value,before[name]) for name,value in model.state_dict().items())
