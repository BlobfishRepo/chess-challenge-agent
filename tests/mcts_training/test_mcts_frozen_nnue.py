"""External value protocol, sign conventions and pure static adapter behavior."""
import math
import sys

import chess
import pytest

from chess_app.mcts_training.frozen_nnue import StaticNNUE,bounded_value,FrozenNNUEEvaluator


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
    import chess_app.mcts_training.frozen_nnue as module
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


def test_optional_root_prior_uses_child_actor_values_and_preserves_live_state(monkeypatch):
    from chess_app.core import ChessGame
    import chess_app.mcts_training.frozen_nnue as module
    class Policy:
        root_ply=0
        def evaluate(self,game,moves):return {m:1/len(moves) for m in moves},0.
    class Helper:
        def centipawns(self,board):
            return (-400 if board.peek().uci()=='e2e4' else 400) if board.move_stack else 0
    monkeypatch.setattr(module,'service',lambda path:Helper())
    game=ChessGame('CHALLENGE()',False)
    before=game.board.fen(),tuple(game._history),repr(game._monitor.progress)
    wrapper=FrozenNNUEEvaluator(Policy(),'fixture',prior_weight=.5)
    moves=tuple(m.uci() for m in game.compliant_moves())
    priors,_=wrapper.evaluate(game,moves)
    assert max(priors,key=priors.get)=='e2e4' and priors['e2e4']>.8
    assert sum(priors.values())==pytest.approx(1.) and set(priors)==set(moves)
    assert (game.board.fen(),tuple(game._history),repr(game._monitor.progress))==before
    assert wrapper.nnue_prior_evaluations==len(moves)
    game.submit_move('e2e4')
    deeper=tuple(m.uci() for m in game.compliant_moves())
    assert wrapper.evaluate(game,deeper)[0]=={m:1/len(deeper) for m in deeper}
    assert wrapper.nnue_prior_evaluations==len(moves)


def test_root_prior_uses_actual_opponent_turn_rm_terminal_without_static_teacher_label(monkeypatch):
    from chess_app.core import ChessGame
    import chess_app.mcts_training.frozen_nnue as module
    class Policy:
        root_ply=0
        def evaluate(self,game,moves):return {m:1/len(moves) for m in moves},0.
    class Helper:
        def centipawns(self,board):
            if board.move_stack:assert board.peek().uci() not in ('e8g8','e8c8')
            return 0
    monkeypatch.setattr(module,'service',lambda path:Helper())
    game=ChessGame('CHALLENGE(FORBID(CASTLE(T)))',True,'r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1')
    moves=tuple(m.uci() for m in game.compliant_moves())
    wrapper=FrozenNNUEEvaluator(Policy(),'fixture',prior_weight=.5)
    priors,_=wrapper.evaluate(game,moves)
    assert max(priors,key=priors.get) in ('e8g8','e8c8')
    assert sum(priors.values())==pytest.approx(1.) and not game.is_over and not game._history
    for weight,temperature in [(math.nan,.1),(-1,.1),(2,.1),(.5,0),(.5,math.inf)]:
        with pytest.raises(ValueError):FrozenNNUEEvaluator(Policy(),'fixture',prior_weight=weight,prior_temperature=temperature)
