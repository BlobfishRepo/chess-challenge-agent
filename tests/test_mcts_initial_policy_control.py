import hashlib
import json
from pathlib import Path

import pytest

from chess_app.mcts import research_matches
from chess_app.mcts.initial_policy_control import control_plan


def configuration(tmp_path):
    source = Path(research_matches.__file__)
    document = {
        'arguments': {'candidates': ['stopped~root'], 'scope': 'core',
                      'symmetric_seeds': True, 'seed': 123, 'workers': 4,
                      'opponents': ['parent', 'heuristic'], 'seconds': 2400.,
                      'run': '/saved/run', 'output': '/saved/screen',
                      'nnue': '/saved/helper', 'tablebase': None,
                      'parent_nnue': '/saved/helper', 'reuse_tree': True},
        'source_sha256': {source.name: hashlib.sha256(source.read_bytes()).hexdigest()}}
    (tmp_path / 'configuration.json').write_text(json.dumps(document))
    return document


def test_control_preserves_role_opponents_seed_and_every_search_argument(tmp_path):
    document = configuration(tmp_path)
    before = (tmp_path / 'configuration.json').read_bytes()
    output = tmp_path / 'new-screen'
    plan = control_plan(tmp_path, output)
    original = document['arguments']
    assert {key for key in original if original[key] != plan['arguments'][key]} == {'candidates', 'output'}
    assert plan['arguments']['candidates'] == ['foundation~root']
    assert '--symmetric-seeds' in plan['argv']
    assert '--tablebase' not in plan['argv']
    assert (tmp_path / 'configuration.json').read_bytes() == before
    assert not output.exists()


def test_control_rejects_changed_search_source(tmp_path):
    document = configuration(tmp_path)
    document['source_sha256']['research_matches.py'] = '0' * 64
    (tmp_path / 'configuration.json').write_text(json.dumps(document))
    with pytest.raises(ValueError, match='source differs'):
        control_plan(tmp_path, tmp_path / 'new-screen')


def test_control_rejects_different_candidate_or_seed_protocol(tmp_path):
    document = configuration(tmp_path)
    document['arguments']['symmetric_seeds'] = False
    (tmp_path / 'configuration.json').write_text(json.dumps(document))
    with pytest.raises(ValueError, match='symmetric'):
        control_plan(tmp_path, tmp_path / 'new-screen')


def test_control_rejects_replaced_frozen_resource(tmp_path):
    document = configuration(tmp_path)
    resource = tmp_path / 'helper'
    resource.write_bytes(b'original frozen resource')
    document['checkpoint_hashes'] = {str(resource): hashlib.sha256(resource.read_bytes()).hexdigest()}
    (tmp_path / 'configuration.json').write_text(json.dumps(document))
    resource.write_bytes(b'replacement resource')
    with pytest.raises(ValueError, match='resource differs'):
        control_plan(tmp_path, tmp_path / 'new-screen')
