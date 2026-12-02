import pytest

from chess_app.mcts_training.core_value_audit import metrics,position_rows,report


class Static:
    def evaluate_value(self,game):return -.8


def test_rm_terminal_label_overrides_ordinary_board_and_uses_actor_perspective():
    record={'moves':['e8g8'],'grammar':'CHALLENGE(FORBID(CASTLE(T)))',
        'challenged_color':True,'initial_fen':'r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1',
        'challenge':'fixture','outcome':'completed','reason':'challenge_violation','winner':False}
    rows=position_rows(record,source='fixture',game_id=0,evaluator=Static())
    assert len(rows)==1 and rows[0]['target']==1. and not rows[0]['actor_is_challenged']
    assert rows[0]['nnue_squared_error']==pytest.approx(3.24)
    assert report(rows)['by_terminal_reason']['challenge_violation']['zero_mse']==1.
    record['winner']=True
    with pytest.raises(ValueError,match='terminal label'):position_rows(record,source='fixture',game_id=0,evaluator=Static())


def test_cutoff_predictions_are_kept_without_inventing_an_outcome():
    import chess
    record={'moves':['e2e4'],'grammar':'CHALLENGE()','challenged_color':True,
        'initial_fen':chess.STARTING_FEN,'challenge':'standard','outcome':'truncated','reason':None,'winner':None}
    rows=position_rows(record,source='fixture',game_id=0,evaluator=Static())
    assert rows[0]['target'] is None and rows[0]['nnue_squared_error'] is None
    result=metrics(rows)
    assert result['cutoff_games']==1 and result['completed_games']==0 and result['nnue_mse'] is None


def test_metrics_weight_games_equally_instead_of_overweighting_long_games():
    rows=[dict(source='s',game=0,target=1.,nnue_squared_error=0.,heuristic_squared_error=0.,zero_squared_error=1.)]*100
    rows+=[dict(source='s',game=1,target=-1.,nnue_squared_error=4.,heuristic_squared_error=1.,zero_squared_error=1.)]
    assert metrics(rows)['nnue_mse']==2.
