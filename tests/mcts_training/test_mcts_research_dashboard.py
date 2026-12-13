import json

from chess_app.mcts_training.research_reporting import read_progress, read_stockfish_progress


def test_live_teacher_progress_and_policy_history_aggregate_without_losing_phase(tmp_path):
    root=tmp_path/'mcts-research-fixture'
    (root/'teacher').mkdir(parents=True)
    (root/'distilled').mkdir()
    (root/'teacher/progress.json').write_text(json.dumps({'phase':'generating_teacher_corpus','positions':128}))
    (root/'distilled/progress.json').write_text(json.dumps({'phase':'teacher_policy_fit','optimizer_updates':30,
        'validation':{'policy_kl':.4}}))
    history=[{'epoch':1,'validation':{'policy_kl':.4},'retention':{'policy_kl':.7}}]
    (root/'distilled/history.json').write_text(json.dumps(history))
    data=read_progress(tmp_path)
    assert len(data['active_fits'])==2
    assert data['active_fits'][0]['phase']=='generating_teacher_corpus'
    assert data['active_fits'][0]['step']==128
    assert data['active_fits'][1]['teacher_policy_kl']==.4
    assert data['policy_histories']==[{'variant':'mcts-research-fixture/distilled','history':history}]


def test_partial_or_missing_history_is_safe_for_live_readers(tmp_path):
    (tmp_path/'distilled').mkdir()
    (tmp_path/'distilled/history.json').write_text('[incomplete')
    assert read_progress(tmp_path)['policy_histories']==[]


def test_full_policy_run_has_live_loss_history_and_nested_post_training_matches(tmp_path):
    root=tmp_path/'mcts-research-full'
    run=root/'online-core-policy'
    (run/'screen-standard').mkdir(parents=True)
    row={'iteration':1,'elapsed_seconds':50.,'policy_kl':.4,'reserved_teacher_policy_kl':.7}
    (run/'iteration-0001.json').write_text(json.dumps(row))
    (run/'progress.json').write_text('{"phase":"collecting_training_games","optimizer_updates":32}')
    (run/'screen-standard/progress.json').write_text('{"completed_tasks":1,"planned_tasks":8,"cells":[]}')
    before=(run/'iteration-0001.json').read_bytes()
    data=read_progress(tmp_path)
    assert data['active_fits'][0]['step']==32
    assert data['online_histories'][0]['variant']=='mcts-research-full/online-core-policy'
    assert data['online_histories'][0]['history'][0]['policy_kl']==.4
    assert data['screens']['mcts-research-full/online-core-policy/screen-standard']['completed_tasks']==1
    assert (run/'iteration-0001.json').read_bytes()==before


def test_final_dashboard_keeps_unstarted_shards_in_the_denominator(tmp_path):
    from chess_app.mcts_training.final_core_dashboard import latest_figures

    benchmark = {"design": "crossed", "shards_per_mode": 2, "plan": {
        "conditions": [{"split": "validation"}, {"split": "test"}],
        "pairs": 2, "rungs": [{"label": "1320"}], "candidates": [{"label": "Trained"}],
        "options": {}, "seed": 8,
    }}
    (tmp_path / 'benchmark.json').write_text(json.dumps(benchmark))
    shard = tmp_path / 'shards/candidate-only/00'
    shard.mkdir(parents=True)
    (shard / 'progress.json').write_text(json.dumps({"status": "running", "cells": [
        {"split": "validation", "opponent": "1320", "candidate": "Trained", "planned": 2,
         "win": 1, "loss": 1, "candidate_rule_losses": 1},
        {"split": "test", "opponent": "1320", "candidate": "Trained", "planned": 2, "truncated": 1},
    ]}))
    report = tmp_path / 'training-report-first'
    report.mkdir()
    value = report / 'value-calibration.pdf'
    value.write_bytes(b'%PDF-fixture')
    assert latest_figures(tmp_path)['/final/value-calibration.pdf'] == value
    one, both, ordinary = read_stockfish_progress(tmp_path)
    assert (one['recorded'], one['planned'], one['truncated'], one['status']) == (3, 8, 1, 'running')
    validation, test = one['cells']
    assert (validation['planned'], validation['pending'], validation['score']) == (4, 2, .5)
    assert (test['planned'], test['pending'], test['score']) == (4, 3, None)
    assert both['status'] == 'waiting' and ordinary['planned'] == 4
