"""External teacher diagnostics retain history and weight each game equally."""
import json
import pytest
from chess_app.mcts.quiescence_audit import positions,summarize


def test_audit_restores_real_histories_and_deduplicates_shared_ordinary_states(tmp_path):
    moves=('e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 d2d3 f8c5 c2c3 d7d6 '
        'e1g1 e8g8 b1d2 a7a6 c4b3 c5a7 f1e1 h7h6 d2f1 c8e6').split()
    record={'grammar':'CHALLENGE()','challenged_color':True,'moves':moves}
    path=tmp_path/'games.jsonl'
    path.write_text(json.dumps(record)+'\n'+json.dumps(record)+'\n')
    before=path.read_bytes();rows=positions([path],4)
    assert len(rows)==4 and path.read_bytes()==before
    for game_id,ply,band,game in rows:
        assert [move.uci() for move in game._history]==moves[:ply] and len(game.board.move_stack)==ply and not game.is_over
        assert band in ('checked','quiet','noisy')


def test_proxy_errors_are_equal_game_means_instead_of_pooled_position_means():
    rows=[{'game':name,'band':'noisy','static_squared_error':raw,'quiescence_squared_error':q,
        'q_completed_depth':1} for name,raw,q in [('long',1.,0.),('long',1.,0.),('short',0.,.5)]]
    metrics=summarize(rows)['all']
    assert metrics['games']==2 and metrics['positions']==3
    assert metrics['static_squared_error']==pytest.approx(.5)
    assert metrics['quiescence_squared_error']==pytest.approx(.25)


def test_complete_teacher_audit_serializes_histories_without_training_or_input_changes(tmp_path,monkeypatch):
    import chess.engine
    import chess_app.mcts.frozen_nnue as nnue
    from chess_app.mcts.quiescence_audit import main
    class Static:
        def centipawns(self,board):return 0
    class Teacher:
        id={'name':'fixture'}
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def configure(self,settings):assert settings['UCI_LimitStrength'] is False
        def analyse(self,board,limit,game):
            assert len(board.move_stack)>=12 and limit.nodes==20000
            return {'score':chess.engine.PovScore(chess.engine.Cp(100),board.turn),'nodes':20000,'depth':6}
    monkeypatch.setattr(nnue,'service',lambda path:Static())
    monkeypatch.setattr(chess.engine.SimpleEngine,'popen_uci',lambda *args,**kwargs:Teacher())
    moves=('e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 d2d3 f8c5 c2c3 d7d6 '
        'e1g1 e8g8 b1d2 a7a6 c4b3 c5a7 f1e1 h7h6 d2f1 c8e6').split()
    path=tmp_path/'games.jsonl';path.write_text(json.dumps({'grammar':'CHALLENGE()','moves':moves})+'\n')
    binary=tmp_path/'fixture';binary.write_bytes(b'fixture')
    before=path.read_bytes();output=tmp_path/'audit'
    assert main(['--games',str(path),'--engine',str(binary),'--nnue',str(binary),'--output',str(output),
        '--positions','4','--positions-per-game','4','--q-depth','2','--q-nodes','64','--q-seconds','1'])==0
    rows=[json.loads(line) for line in (output/'positions.jsonl').read_text().splitlines()]
    assert len(rows)==4 and all(row['history']==moves[:row['ply']] for row in rows)
    summary=json.loads((output/'summary.json').read_text())
    assert summary['rl_verified'] is False and summary['playing_strength_validated'] is False
    assert (output/'metrics.csv').exists() and path.read_bytes()==before
