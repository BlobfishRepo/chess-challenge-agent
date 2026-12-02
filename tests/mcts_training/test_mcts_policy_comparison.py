import json

import pytest

from chess_app.mcts_training.policy_comparison import compare


def screens(tmp_path):
    roots = [tmp_path / 'initial', tmp_path / 'trained']
    for root, candidate, outcomes in zip(roots, ('foundation~root', 'stopped~root'),
            [('loss', 'loss', 'win', 'loss'), ('win', 'truncated', 'draw', 'loss')]):
        root.mkdir()
        config = {'arguments': {'candidates': [candidate], 'output': str(root), 'pairs': 1,
                               'opponents': ['heuristic'], 'seed': 123, 'scope': 'core'},
                  'conditions': [{'name': 'C1'}, {'name': 'standard'}],
                  'source_sha256': {'search.py': 'same'}, 'checkpoint_hashes': {'helper': 'same'}}
        (root / 'configuration.json').write_text(json.dumps(config))
        rows = [{'candidate': candidate, 'challenge': name, 'opponent': 'heuristic', 'pair': 0,
                 'color': color, 'outcome': outcome, 'seed': 123, 'candidate_seed': 123,
                 'opponent_seed': 123, 'initial_fen': 'same', 'opening': [],
                 'grammar': 'same', 'challenged_color': color == 'white'}
                for (name, color), outcome in zip([('C1', 'white'), ('C1', 'black'),
                                                   ('standard', 'white'), ('standard', 'black')], outcomes)]
        (root / 'games.jsonl').write_text('\n'.join(json.dumps(row) for row in rows))
    return roots


def test_ordinary_and_core_separate_with_cutoff_bounds(tmp_path):
    ordinary, core = compare(*screens(tmp_path))['groups']
    assert ordinary['trained']['score_lower'] == .25
    assert ordinary['change_lower'] == ordinary['change_upper'] == -.25
    assert core['trained']['score_lower'] == .5
    assert core['trained']['score_upper'] == 1.
    assert (core['change_lower'], core['change_upper']) == (.5, 1.)
    assert core['joint_completed_games'] == 1


def test_missing_results_remain_in_denominator(tmp_path):
    initial, trained = screens(tmp_path)
    path = trained / 'games.jsonl'
    path.write_text('\n'.join(path.read_text().splitlines()[1:]))
    core = compare(initial, trained)['groups'][1]
    assert core['trained']['score_lower'] == 0.
    assert core['trained']['score_upper'] == 1.
    assert core['planned_games_each'] == 2


def test_reject_mismatched_search_or_role(tmp_path):
    initial, trained = screens(tmp_path)
    path = trained / 'configuration.json'
    config = json.loads(path.read_text()); config['arguments']['seed'] = 456
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='roles'):
        compare(initial, trained)


def test_reject_different_opening(tmp_path):
    initial, trained = screens(tmp_path)
    path = trained / 'games.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]['opening'] = ['e2e4']
    path.write_text('\n'.join(json.dumps(row) for row in rows))
    with pytest.raises(ValueError, match='opening'):
        compare(initial, trained)
