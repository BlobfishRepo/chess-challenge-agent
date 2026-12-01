"""External value protocol, sign conventions and pure static adapter behavior."""
import math
import sys

import chess
import pytest

from chess_app.mcts.frozen_nnue import StaticNNUE,bounded_value,FrozenNNUEEvaluator


def test_bounded_cp_proxy_preserves_sign_order_and_terminal_margin():
    assert bounded_value(0)==0
    assert 0<bounded_value(100)<bounded_value(1000)<bounded_value(10000)<1
    assert bounded_value(-350)==-bounded_value(350)
    for scale in (0,-1,math.inf,math.nan):
        with pytest.raises(ValueError):bounded_value(1,scale)


def test_static_protocol_cache_in_check_and_shutdown(tmp_path,monkeypatch):
    fixture=tmp_path/'fixture.py'
    fixture.write_text('''import sys
fen=''
for line in sys.stdin:
    line=line.strip()
    if line=='isready':print('readyok',flush=True)
    elif line.startswith('position fen '):fen=line[13:]
    elif line=='frozen_eval':print('frozen_value cp '+('123' if ' w ' in fen else '-123'),flush=True)
    elif line=='quit':break
    else:raise RuntimeError('Unexpected search command: '+line)
''')
    import subprocess
    real=subprocess.Popen
    monkeypatch.setattr(subprocess,'Popen',lambda args,**kw:real([sys.executable,'-B',str(fixture)],**kw))
    helper=StaticNNUE('fixture',timeout=3,cache_size=1)
    try:
        board=chess.Board('4k3/8/8/8/8/8/4r3/4K3 w - - 0 1')
        assert board.is_check() and helper.centipawns(board)==123
        assert helper.centipawns(board)==123 and len(helper.cache)==1
        assert helper.centipawns(board.mirror())==-123 and len(helper.cache)==1
        with pytest.raises(ValueError):helper.centipawns(chess.Board.empty())
    finally:helper.close()
    assert helper.process.poll()==0


def test_policy_priors_and_static_side_to_move_value_remain_separate(monkeypatch):
    class Policy:
        root_ply=None
        def evaluate(self,game,moves):return {'a2a3':1.},-.9
    class Helper:
        def centipawns(self,board):return 250
    import chess_app.mcts.frozen_nnue as module
    monkeypatch.setattr(module,'service',lambda path:Helper())
    from chess_app.core import ChessGame
    value=FrozenNNUEEvaluator(Policy(),'fixture')
    value.root_ply=7
    assert value.policy.root_ply==7
    priors,score=value.evaluate(ChessGame('CHALLENGE()',True),('a2a3',))
    assert priors=={'a2a3':1.} and score==bounded_value(250)
    def forbidden(*args):raise AssertionError('Policy requested during static-only query')
    value.policy.evaluate=forbidden
    assert value.evaluate_value(ChessGame())==bounded_value(250)
