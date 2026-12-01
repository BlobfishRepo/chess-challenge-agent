import json

from chess_app.mcts.research_reporting import read_progress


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
