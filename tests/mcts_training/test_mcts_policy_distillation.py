"""A one-move mate advantage must not be diluted by centipawn temperature."""
import math
from dataclasses import replace

import chess
import pytest

from chess_app.mcts_training.policy_distillation import retarget
from chess_app.mcts_training.train import Sample
from chess_app.rl.encoding import encode_move


def test_mate_distances_have_a_separate_temperature_and_original_is_unchanged():
    moves=['e2e4','d2d4','g1f3']
    sample=Sample({},[encode_move(chess.Move.from_uci(m)) for m in moves],[1/3]*3,0.)
    result,mating=retarget(sample,dict(zip(moves,[31999,31995,200])),mate_temperature=1.)
    assert mating and result.probabilities[0]/result.probabilities[1]==pytest.approx(math.exp(4))
    assert result.probabilities[0]>.98 and sample.probabilities==[1/3]*3
    delayed,mating=retarget(sample,dict(zip(moves,[-31999,-31995,-31990])))
    assert mating and delayed.probabilities[2]>.99


def test_centipawn_scores_and_unscored_moves_remain_explicit():
    moves=['e2e4','d2d4','g1f3']
    sample=Sample({},[encode_move(chess.Move.from_uci(m)) for m in moves],[1/3]*3,0.)
    result,mating=retarget(sample,{'e2e4':100,'d2d4':20},cp_temperature=80.)
    assert not mating and result.probabilities[2]==0.
    assert sum(result.probabilities)==pytest.approx(1.)
    assert result.probabilities[0]/result.probabilities[1]==pytest.approx(math.e)
    with pytest.raises(ValueError):retarget(sample,{'a2a3':0})
