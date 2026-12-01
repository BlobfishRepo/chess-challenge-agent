import json
from types import SimpleNamespace

import chess
import chess.engine
import numpy as np
import pytest
torch = pytest.importorskip('torch')

from chess_app.core import ChessGame
from chess_app.mcts.engine_teacher import engine_targets
from chess_app.mcts.network import EngineKnowledgePolicyValueNet, load_checkpoint, save_checkpoint
from chess_app.mcts.pretrain import save_corpus
from chess_app.mcts.teacher_rollout import fit, generate, mirror_group, retain_episode, rollout


class Engine:
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def configure(self, config): pass
    def play(self, board, *args, **kwargs):
        return SimpleNamespace(move=next(iter(board.legal_moves)))
    def analyse(self, board, limit, *, multipv, root_moves, game):
        return [{'pv': [move], 'score': chess.engine.PovScore(chess.engine.Cp(200-i*150), board.turn),
                 'wdl': chess.engine.PovWdl(chess.engine.Wdl(700,200,100),board.turn),
                 'depth': 12, 'nodes': limit.nodes} for i,move in enumerate(root_moves[:multipv])]


def test_mirror_and_clock_independent_holdout_prevents_duplicate_exposure():
    board=chess.Board();board.push_uci('e2e4')
    same=board.copy();same.halfmove_clock=80;same.fullmove_number=100
    assert mirror_group(board)==mirror_group(board.mirror())==mirror_group(same)
    seen=set()
    row={'board_group':mirror_group(board)}
    assert retain_episode([(None,row)],4,seen)[0][1]['split']=='validation'
    assert retain_episode([(None,{'board_group':mirror_group(board.mirror())})],5,seen)==[]


def test_rollout_keeps_authoritative_history_and_supervised_targets(monkeypatch):
    monkeypatch.setattr(chess.engine.SimpleEngine,'popen_uci',lambda path:Engine())
    from time import perf_counter
    rows=rollout(dict(seed=3,episode=0,engine='fixture',max_plies=12,opening_plies=4,
        stride=2,nodes=1234,top_k=4,temperature_cp=50.,position_seconds=1.,play_nodes=100),perf_counter()+30)
    assert rows
    for sample,row in rows:
        board=chess.Board(row['initial_fen'])
        for uci in row['history']:board.push_uci(uci)
        assert mirror_group(board)==row['board_group']
        assert len(row['history'])==row['ply']
        assert sample.target_kind=='teacher_search_estimate'
        assert np.isclose(sum(sample.probabilities),1.)
        assert sum(p>0 for p in sample.probabilities)<=4


def test_policy_only_fit_preserves_value_weights_and_records_unproven_strength(tmp_path):
    train=engine_targets(ChessGame(),Engine(),nodes=1234,top_k=4)[0]
    validation_game=ChessGame();validation_game.submit_move('e2e4')
    val=engine_targets(validation_game,Engine(),nodes=1234,top_k=4)[0]
    corpus=tmp_path/'teacher.npz';policy=tmp_path/'initial.pt'
    save_corpus(corpus,[train,val],['train','validation'],{'format':'knowledge-teacher-corpus-v1'})
    original=EngineKnowledgePolicyValueNet();save_checkpoint(policy,original)
    args=SimpleNamespace(output=tmp_path/'fit',threads=1,seed=3,corpus=corpus,retention_corpus=None,
        policy=policy,device='cpu',learning_rate=1e-3,seconds=30.,epochs=2,batch_size=1,
        patience=2,max_retention_regression=.1)
    report=fit(args)
    last,_=load_checkpoint(args.output/'last.pt')
    assert report['optimizer_updates']==2
    assert all(torch.equal(p,last.state_dict()[name]) for name,p in original.state_dict().items() if name.startswith('value.'))
    assert any(not torch.equal(p,last.state_dict()[name]) for name,p in original.state_dict().items() if name.startswith('move_head.'))
    assert report['rl_verified'] is False and report['playing_strength_validated'] is False
    assert (args.output/'policy.pt').exists()
    assert json.loads((args.output/'configuration.json').read_text())['objective'].startswith('Policy cross entropy only')
    with pytest.raises(FileExistsError):fit(args)


def test_generation_round_trip_is_episode_disjoint_and_preserves_prior_boards(tmp_path,monkeypatch):
    monkeypatch.setattr(chess.engine.SimpleEngine,'popen_uci',lambda path:Engine())
    engine=tmp_path/'engine';engine.write_bytes(b'fixture')
    manifest=tmp_path/'prior.json'
    prior=ChessGame();prior.submit_move('e2e4')
    manifest.write_text(json.dumps({'positions_index':[{'split':'train',
        'initial_fen':chess.STARTING_FEN,'history':['e2e4']}]}))
    args=SimpleNamespace(output=tmp_path/'generated',engine=engine,workers=1,positions=12,
        minimum_positions=6,reserve_manifest=manifest,seconds=30.,seed=3,nodes=1234,
        play_nodes=100,top_k=4,stride=2,opening_plies=4,max_plies=10,temperature_cp=50.,position_seconds=1.)
    report=generate(args)
    from chess_app.mcts.pretrain import load_corpus
    train,val,_=load_corpus(args.output/'teacher.npz')
    assert train and val and len(train)+len(val)==report['positions']
    rows=json.loads((args.output/'teacher-manifest.json').read_text())['positions_index']
    train_ids={r['episode'] for r in rows if r['split']=='train'}
    val_ids={r['episode'] for r in rows if r['split']=='validation'}
    assert not train_ids & val_ids
    assert len({r['board_group'] for r in rows})==len(rows)
    assert mirror_group(prior.board) not in {r['board_group'] for r in rows}
    assert report['blocked_prior_corpus_boards']==1 and report['rl_verified'] is False
