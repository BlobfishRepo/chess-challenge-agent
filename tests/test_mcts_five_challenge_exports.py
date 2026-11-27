import csv
import json

import pytest

from chess_app.mcts.five_challenge_report import export


def test_every_live_measurement_exports_with_csv_and_preserves_inputs(tmp_path):
    pytest.importorskip('matplotlib')
    run = tmp_path / 'run'
    run.mkdir()

    def write(name, data):
        (run / name).write_text(json.dumps(data), encoding='utf-8')

    challenges = [dict(name=f'CH{i}', text=f'Rule {i}', annotation_id=f'AN{i}') for i in range(5)]
    probe = {'witness_nll': 2., 'witness_agreement': .2,
             'cases': [dict(challenge=c['name'],witness_probability=.2,witness_agreement=True) for c in challenges]}
    q = [dict(challenge=c['name'],task=c['name'],selected_q=None if i==0 else .5,
              witness_q=None,search_value=.5) for i,c in enumerate(challenges)]
    write('protocol.json', {'arguments': {'epochs':1,'selfplay_iterations':1,'seed':42,'device':'cpu'},
          'challenges':challenges,'tasks_sha256':'fixture-tasks','parent_sha256':'fixture-parent'})
    write('initial_validation.json',probe)
    write('q-initial.json',q)
    for step in (1,2):
        write(f'step-{step:04d}.json', {'step':step,'stage':'terminal_selfplay' if step==2 else 'proof_distillation',
              'losses':{'updates':2,'policy_loss':1.},'training_policy':probe,'validation_policy':probe,
              'q_probes':q,'timing_seconds':{'selfplay':4.,'optimization':2.,'probes':3.},
              'episodes':[] if step==1 else [dict(outcome='completed',reward_diagnostics={'terminal_return':r}) for r in (1,-1,0)]
              +[dict(outcome='truncated',reward_diagnostics={'terminal_return':None})]})
    games={'games':4,'wins':1,'losses':1,'draws':1,'cutoffs':1}
    write('summary.json', {'selected_step':2,'optimizer_updates':4,'final_validation':probe,
          'parent_test':probe,'final_test':probe,'learning_evidence':{},
          **{key:games for key in ('parent_test_games','final_test_games','parent_mcts_test_games','final_mcts_test_games')}})
    before = {p:p.read_bytes() for p in run.iterdir()}
    output=tmp_path/'plots'
    export(run,output)
    names={'training_loss','fixed_policy_error','proven_move_agreement','policy_learning','challenge_learning',
           'search_q','selfplay_completion','phase_time','selfplay_returns','episode_learning',
           'parent_vs_trained','mcts_parent_vs_trained'}
    for name in names:
        assert (output/f'{name}.pdf').read_bytes().startswith(b'%PDF')
        assert b'<svg' in (output/f'{name}.svg').read_bytes()
        assert (output/f'{name}.png').read_bytes().startswith(b'\x89PNG')
    with (output/'round_metrics.csv').open(newline='') as stream:
        rows=list(csv.DictReader(stream))
    assert rows[1]['cutoffs']=='1' and rows[1]['terminal_return']=='0'
    assert rows[1]['optimization_seconds']=='2.0'
    assert 'Five-challenge live training' in (output/'dashboard.html').read_text(encoding='utf-8')
    assert set(json.loads((output/'manifest.json').read_text())['figures']) == names
    assert all(p.read_bytes()==raw for p,raw in before.items())
    with pytest.raises(FileExistsError):
        export(run,output)
