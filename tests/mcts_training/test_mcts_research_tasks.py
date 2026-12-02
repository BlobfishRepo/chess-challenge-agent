"""Completed screens stream promptly; training replay keeps deterministic order."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event

from chess_app.mcts_training.parallel_games import GameCollector
from chess_app.mcts_training.run_budget import RunBudget


def test_screen_can_emit_finished_pair_while_first_pair_is_still_running():
    gate=Event()
    def task(index):
        if index==0:assert gate.wait(3.)
        return index*10
    collector=GameCollector(2);collector.stop=Event()
    with ThreadPoolExecutor(2) as pool:
        collector.executor=pool
        results=collector.run_tasks(task,[(0,),(1,)],budget=RunBudget(5.),ordered=False)
        try:
            assert next(results)==(1,10)
        finally:gate.set()
        assert list(results)==[(0,0)]


def test_default_emission_keeps_replay_in_request_order():
    gate=Event()
    def task(index):
        if index==0:assert gate.wait(3.)
        else:gate.set()
        return index*10
    collector=GameCollector(2);collector.stop=Event()
    with ThreadPoolExecutor(2) as pool:
        collector.executor=pool
        assert list(collector.run_tasks(task,[(0,),(1,)],budget=RunBudget(5.)))==[(0,0),(1,10)]


def test_stockfish_screen_keeps_fixed_engine_budget_history_and_closes_process(tmp_path,monkeypatch):
    from time import perf_counter
    from types import SimpleNamespace
    import chess.engine
    from chess_app.mcts_training.network import EngineKnowledgePolicyValueNet,save_checkpoint
    from chess_app.mcts_training.research_matches import play
    path=tmp_path/'policy.pt';save_checkpoint(path,EngineKnowledgePolicyValueNet())
    calls=[]
    class Engine:
        id={'name':'fixture engine'}
        def __enter__(self):return self
        def __exit__(self,*args):calls.append('closed')
        def configure(self,settings):calls.append(settings)
        def play(self,board,limit,game):
            calls.append((len(board.move_stack),limit.nodes,game))
            return SimpleNamespace(move=next(iter(board.legal_moves)))
    monkeypatch.setattr(chess.engine.SimpleEngine,'popen_uci',lambda *args,**kwargs:Engine())
    task={'policy':str(path),'value':None,'weight':0.,'policy_mode':'root','opponent':'stockfish',
        'stockfish':'fixture','stockfish_nodes':1000,'grammar':'CHALLENGE()','challenge':'standard',
        'variant':'mcts','simulations':1,'move_seconds':0.,'seed':42,'pair':0,'max_plies':3,'game_seconds':10.}
    report=play(task,perf_counter()+30)
    assert len(report['episodes'])==2 and all(row['outcome']=='truncated' for row in report['episodes'])
    engine_calls=[call for call in calls if isinstance(call,tuple)]
    assert all(call[0]>=6 and call[1]==1000 for call in engine_calls)
    assert len({call[2] for call in engine_calls})==2 and calls[-1]=='closed'
    assert calls[0]=={'Threads':1,'Hash':16,'Skill Level':20,'UCI_LimitStrength':False}
    assert report['episodes'][0]['stockfish_protocol']['nodes_per_move']==1000


def test_cutoff_pair_does_not_hide_its_known_loss_from_attempt_score_bounds():
    from chess_app.mcts_training.research_matches import summarize
    records=[{'candidate':'student','challenge':'standard','opponent':'parent','agent_error':None,
        'pair':i//2,'outcome':outcome} for i,outcome in enumerate(['win','win','loss','truncated'])]
    cell=summarize(records,2)[0]
    assert cell['pair_interval']['mean']==1. and not cell['adequate']
    assert cell['planned_games']==4 and cell['attempt_score_lower']==.5 and cell['attempt_score_upper']==.75
    assert summarize(records[:2],2)[0]['attempt_score_lower']==.5


def test_root_prior_grid_keeps_policy_fixed_and_distinguishes_paired_cells(tmp_path,monkeypatch):
    import json
    from chess_app.mcts_training.network import EngineKnowledgePolicyValueNet,save_checkpoint
    from chess_app.mcts_training.research_matches import main
    import chess_app.mcts_training.frozen_nnue as module
    class Helper:
        def centipawns(self,board):return 0
    monkeypatch.setattr(module,'service',lambda path:Helper())
    run=tmp_path/'run';run.mkdir();save_checkpoint(run/'initial.pt',EngineKnowledgePolicyValueNet())
    binary=tmp_path/'fixture';binary.write_bytes(b'static fixture')
    output=tmp_path/'grid'
    assert main(['--run',str(run),'--experiment',str(tmp_path),'--output',str(output),
        '--candidates','foundation~root','--opponents','parent','--pairs','1','--workers','1',
        '--nnue',str(binary),'--parent-nnue',str(binary),'--nnue-prior-weights','0','.5',
        '--variant','hybrid','--ab-modes','full','quiescence',
        '--simulations','1','--move-seconds','0','--max-plies','1','--seconds','30'])==0
    cells=json.loads((output/'summary.json').read_text())['cells']
    assert {row['candidate'] for row in cells}=={f'foundation~root [NNUE prior {weight}] [AB mode {mode}]'
        for weight in ('0','0.5') for mode in ('full','quiescence')}
    assert all(row['games']==2 and row['outcomes']=={'truncated':2} for row in cells)
