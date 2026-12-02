"""External endgame advice is explicit and never a reward-machine proof."""
import hashlib
import io
import json

import chess
import pytest

from chess_app.core import ChessGame
from chess_app.mcts_training.syzygy_support import advice,EndgameEvaluator,download,position_value


class WinningWhite:
    def probe_wdl(self,board):return 2 if board.turn else -2
    def probe_dtz(self,board):return 10 if board.turn else -10


def test_mating_move_and_actor_perspective_and_board_isolation():
    board=chess.Board('7k/8/5KQ1/8/8/8/8/8 w - - 0 1')
    before=board.fen()
    value,best=advice(WinningWhite(),board,tuple(m.uci() for m in board.legal_moves))
    assert 0<value<1 and best
    for move in best:
        board.push_uci(move);assert board.is_checkmate();board.pop()
    assert board.fen()==before and not board.move_stack


def test_placement_win_skips_advice_when_clock_and_rounded_dtz_are_near_rule_boundary():
    board=chess.Board('7k/8/5KQ1/8/8/8/8/8 w - - 89 1')
    assert position_value(WinningWhite(),board) is None
    assert advice(WinningWhite(),board,tuple(m.uci() for m in board.legal_moves)) is None
    board.halfmove_clock=0
    assert position_value(WinningWhite(),board)>0


def test_actual_fivefold_repetition_draw_overrides_placement_only_tablebase_loss():
    board=chess.Board('4k3/8/8/8/8/8/8/1Q2K3 w - - 0 1')
    cycle=['b1a1','e8f8','a1b1','f8e8']
    for move in cycle*3+cycle[:3]:board.push_uci(move)
    before=board.fen(),tuple(board.move_stack)
    value,best=advice(WinningWhite(),board,tuple(m.uci() for m in board.legal_moves))
    assert value<0 and best=={'f8e8'}
    assert (board.fen(),tuple(board.move_stack))==before


def test_real_rules_skip_orthodox_advice_and_optimal_ties_keep_neural_priors(monkeypatch):
    class Policy:
        root_ply=None
        def evaluate(self,game,moves):return {m:1/len(moves) for m in moves},.3
    import chess_app.mcts_training.syzygy_support as module
    def forbidden(path):raise AssertionError('Constrained position reached orthodox tablebase')
    monkeypatch.setattr(module,'tables',forbidden)
    wrapper=EndgameEvaluator(Policy(),'fixture')
    game=ChessGame('CHALLENGE(ACHIEVE(CAPTURE(T)))',True,'7k/8/5KQ1/8/8/8/8/8 w - - 0 1')
    moves=tuple(m.uci() for m in game.compliant_moves())
    assert wrapper.evaluate(game,moves)[1]==.3
    monkeypatch.setattr(module,'tables',lambda path:WinningWhite())
    game=ChessGame('CHALLENGE()',True,'7k/8/5KQ1/8/8/8/8/8 w - - 0 1')
    moves=tuple(m.uci() for m in game.compliant_moves())
    priors,value=wrapper.evaluate(game,moves)
    assert sum(priors.values())==pytest.approx(1.) and wrapper.tablebase_hits==1
    assert {m for m,p in priors.items() if p}>set()
    assert set(priors)==set(moves) and 0<value<1


def test_downloader_pins_commit_and_verifies_git_blob_hash_before_writing(tmp_path,monkeypatch):
    commit='f'*40;data=b'test tablebase payload'
    digest=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
    row={'name':'KQvK.rtbw','size':len(data),'sha':digest}
    def open_url(url,timeout):
        content=(json.dumps({'default_branch':'main'}).encode() if url==module.REPOSITORY else
            json.dumps({'sha':commit}).encode() if '/commits/main' in url else
            json.dumps([row]).encode() if '/contents/' in url else data)
        return io.BytesIO(content)
    import chess_app.mcts_training.syzygy_support as module
    monkeypatch.setattr(module.urllib.request,'urlopen',open_url)
    document=download(tmp_path/'ok')
    assert document['commit']==commit and commit in document['files'][0]['url']
    assert (tmp_path/'ok/KQvK.rtbw').read_bytes()==data
    row['sha']='0'*40
    with pytest.raises(ValueError):download(tmp_path/'bad')
    assert not (tmp_path/'bad/KQvK.rtbw').exists()
