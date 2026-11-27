import json
from pathlib import Path
import signal

import pytest

from chess_app.mcts.five_challenge import game_for, prove_line, validate_task_splits
from chess_app.mcts.five_challenge_expand import extend
from chess_app.mcts.run_budget import RunBudget
from chess_app.mcts.short_tasks import ShortTask


def test_time_budget_caps_game_time_and_preserves_signal_handlers():
    now = [100.]
    original = signal.getsignal(signal.SIGTERM)
    with RunBudget(10., clock=lambda: now[0]) as budget:
        assert budget.remaining(60) == 10
        now[0] = 109
        assert not budget.training_done and budget.remaining(60) == 1
        now[0] = 110
        assert budget.training_done and budget.reason == 'training_time_budget'
        assert budget.remaining(60) == 0
        budget._request_stop(signal.SIGTERM, None)
        assert budget.reason == f'signal_{signal.SIGTERM}'
    assert signal.getsignal(signal.SIGTERM) == original


def task_fixture():
    document = json.loads(Path('artifacts/mcts/five-challenges-20261118-v1/data-v4/tasks.json').read_text())
    removed = [next(t for t in document['tasks'] if t['split']=='train' and t['challenge']==c['name'])
               for c in document['challenges']]
    base = {**document, 'tasks': [t for t in document['tasks'] if t not in removed]}
    return document, base, removed


def candidate(task):
    return ShortTask(task['name'],task['fen'],task['attacker'],'CHALLENGE()',
                     'mate_within_four',task['source_group'],task['winning_move'])


def test_expansion_reproves_new_roots_and_keeps_reserved_benchmarks_identical():
    document, base, removed = task_fixture()
    result = extend(base, map(candidate, removed), per_challenge=24, seed=7)
    assert all(count == 24 for count in result['counts']['train'].values())
    assert [t for t in result['tasks'] if t['split']!='train'] == [t for t in document['tasks'] if t['split']!='train']
    validate_task_splits(result['tasks'])
    new = [t for t in result['tasks'] if t not in base['tasks']]
    assert len(new) == 5
    for task in new:
        assert prove_line(game_for(task,result['challenges']),task['winning_move']) == task['proof']


def test_expansion_cannot_reuse_a_reserved_source_family():
    document, base, _ = task_fixture()
    reserved = [candidate(t) for t in document['tasks'] if t['split']!='train']
    with pytest.raises(ValueError, match='Not enough independent'):
        extend(base, reserved, per_challenge=24, seed=7)


def test_unbounded_rounds_require_an_actual_time_budget(monkeypatch):
    from chess_app.mcts.five_challenge import main
    monkeypatch.setattr('sys.argv',['five_challenge','train','--tasks','x','--parent','x',
                                  '--output','x','--epochs','0','--selfplay-iterations','-1'])
    with pytest.raises(SystemExit):
        main()


def test_stop_during_evaluation_does_not_invent_unattempted_games():
    pytest.importorskip('torch')
    from types import SimpleNamespace
    from chess_app.mcts.five_challenge import evaluate_games
    from chess_app.mcts.network import load_checkpoint
    document, _, _ = task_fixture()
    model, _ = load_checkpoint(Path('artifacts/mcts/remote-bootstrap-v1/final.pt'))
    stop = RunBudget(10)
    stop._request_stop(signal.SIGTERM,None)
    result = evaluate_games(model,document['tasks'][:2],document['challenges'],
                            SimpleNamespace(device='cpu'),stop=stop)
    assert result['planned_games'] == 2 and result['games'] == 0
    assert not result['evaluation_complete']
    assert not result['episodes'] and result['cutoffs'] == 0


def test_cooperative_stop_saves_checkpoints_and_exports_without_claiming_final_evaluation(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    pytest.importorskip('matplotlib')
    from chess_app.mcts.five_challenge import main
    from chess_app.mcts import train as training
    original_enter = RunBudget.__enter__
    original_collect = training.collect_game
    captured = {}

    def enter(budget):
        captured['budget'] = budget
        return original_enter(budget)

    def collect(*args, **kwargs):
        result = original_collect(*args, **kwargs)
        captured['budget']._request_stop(signal.SIGTERM, None)
        return result

    monkeypatch.setattr(RunBudget,'__enter__',enter)
    monkeypatch.setattr(training,'collect_game',collect)
    run = tmp_path/'stopped'
    monkeypatch.setattr('sys.argv',['five_challenge','train',
        '--tasks','artifacts/mcts/five-challenges-20261118-v1/data-v4/tasks.json',
        '--parent','artifacts/mcts/remote-bootstrap-v1/final.pt','--output',str(run),
        '--epochs','0','--selfplay-iterations','-1','--train-seconds','600',
        '--games-per-iteration','5','--simulations','1','--max-plies','2','--game-seconds','0.1',
        '--threads','1','--checkpoint-every','25','--export-plots'])
    main()
    assert (run/'last.pt').is_file() and (run/'final.pt').is_file()
    status = json.loads((run/'training_status.json').read_text())
    assert status['steps']==1 and status['stop_reason'].startswith('signal_')
    assert not (run/'summary.json').exists()
    assert (run/'plots/final/phase_time.pdf').is_file()
    assert (run/'plots/final/dashboard.html').is_file()
