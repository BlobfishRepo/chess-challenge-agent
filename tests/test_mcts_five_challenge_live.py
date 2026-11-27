"""The live viewer reads current five-challenge reports without touching training."""
import json
import shutil
import subprocess
import threading
from urllib.request import urlopen

import pytest

from chess_app.mcts.reporting import dashboard_html, dashboard_server, load_run


def write(path, data):
    path.write_text(json.dumps(data), encoding='utf-8')


def fixture_run(tmp_path):
    run = tmp_path / 'seed-42'
    run.mkdir()
    challenges = [{'name': f'CH{i}', 'text': f'Rule {i}'} for i in range(5)]
    write(run / 'protocol.json', {'arguments': {'seed': 42, 'epochs': 1, 'selfplay_iterations': 1, 'device': 'cuda'},
          'devices': {'optimization': 'cuda', 'inference': 'cuda'}, 'challenges': challenges})

    def probe(probability):
        return {'witness_nll': 2., 'witness_agreement': .2,
                'cases': [{'challenge': c['name'], 'witness_probability': probability} for c in challenges]}

    write(run / 'initial_validation.json', probe(.1))
    write(run / 'q-initial.json', [{'challenge': 'CH0', 'selected_q': None}])
    record = {'step': 1, 'stage': 'proof_distillation', 'losses': {'updates': 3, 'policy_loss': 1.5},
              'training_policy': probe(.3), 'validation_policy': probe(.2), 'episodes': [],
              'timing_seconds': {'optimization': 2, 'probes': 3},
              'q_probes': [{'challenge': 'CH0', 'selected_q': .5}]}
    write(run / 'step-0001.json', record)
    record = {**record, 'step': 2, 'stage': 'terminal_selfplay', 'episodes': [
        {'outcome': 'completed', 'reward_diagnostics': {'terminal_return': -1}},
        {'outcome': 'truncated', 'reward_diagnostics': {'terminal_return': 1}}]}
    write(run / 'step-0002.json', record)
    return run


def test_five_challenge_adapter_preserves_meanings_missing_q_and_read_only_files(tmp_path):
    run = fixture_run(tmp_path)
    before = {path: path.read_bytes() for path in run.iterdir()}
    data = load_run(run)
    assert data['run_type'] == 'five_challenge'
    assert data['iterations'][0]['terminal_return'] is None
    assert data['iterations'][1]['terminal_return'] == -1  # cutoff is excluded
    assert data['iterations'][1]['cutoffs'] == 1
    assert data['iterations'][1]['cumulative_updates'] == 6
    assert data['challenge_series'][0]['CH0'] == .1
    assert data['challenge_series'][1]['CH0'] == .2
    assert data['q_series'][0]['CH0'] is None
    assert not data['finished'] and not data['comparisons']
    data['run'] = '</script><script>alert(1)</script>'
    html = dashboard_html(data)
    assert data['run'] not in html and '\\u003c/script>' in html
    assert 'Five-challenge live training' in html
    assert all(path.read_bytes() == raw for path, raw in before.items())


def test_live_five_challenge_server_skips_partial_then_reads_new_complete_round(tmp_path):
    run = fixture_run(tmp_path)
    newest = run / 'step-0002.json'
    complete = newest.read_bytes()
    newest.write_text('{"step":', encoding='utf-8')
    with dashboard_server(run, 0) as server:
        assert server.server_address[0] == '127.0.0.1'
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f'http://127.0.0.1:{server.server_port}'
            with urlopen(url + '/data.json', timeout=5) as response:
                data = json.load(response)
                assert len(data['iterations']) == 1 and data['warnings']
                assert response.headers['Cache-Control'] == 'no-store'
            newest.write_bytes(complete)
            with urlopen(url + '/data.json', timeout=5) as response:
                assert len(json.load(response)['iterations']) == 2
            with urlopen(url, timeout=5) as response:
                assert b'Five-challenge live training' in response.read()
            write(run / 'summary.json', {'final_test_games': {'games': 2, 'wins': 1, 'losses': 0, 'draws': 0, 'cutoffs': 1}})
            with urlopen(url + '/data.json', timeout=5) as response:
                data = json.load(response)
                assert data['finished'] and data['comparisons'][0]['cutoffs'] == 1
        finally:
            server.shutdown()
            thread.join(timeout=5)
    (run / 'step-0001.json').write_text('{', encoding='utf-8')
    with pytest.raises(ValueError, match='Invalid completed'):
        load_run(run)


@pytest.mark.parametrize('timed', [False, True])
def test_dashboard_javascript_renders_five_challenge_data(tmp_path, timed):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node required to validate dashboard rendering')
    data = load_run(fixture_run(tmp_path))
    if timed:
        data['arguments'].update(epochs=0,selfplay_iterations=-1,train_seconds=79200)
    html = dashboard_html(data)
    result = subprocess.run([node, '-e', r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync(0,'utf8'),elements={};
const payload=html.match(/<script id="run-data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const document={getElementById(id){return elements[id]??=(id==='run-data'?{textContent:payload}:{});}};
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{document,location:{protocol:'file:'}});
for(const id of ['loss','nll','challenge','agreement','q','completion','returns','runtime'])assert(elements[id].innerHTML.includes('<svg'));
assert(elements.subtitle.textContent.includes(process.argv[1]));
''', 'Self-play' if timed else 'Final evaluation'],
        input=html, text=True, encoding='utf-8', capture_output=True)
    assert result.returncode == 0, result.stderr


def test_collection_viewer_follows_newly_started_seed(tmp_path):
    import os
    first = fixture_run(tmp_path)
    assert load_run(tmp_path)['run'] == first.name
    second = tmp_path / 'seed-43'
    second.mkdir()
    protocol = second / 'protocol.json'
    protocol.write_bytes((first / 'protocol.json').read_bytes())
    newer = (first / 'protocol.json').stat().st_mtime_ns + 1_000_000_000
    os.utime(protocol, ns=(newer, newer))
    current = load_run(tmp_path)
    assert current['run'] == 'seed-43' and not current['iterations']


def test_long_runs_keep_numeric_round_order_after_four_digits(tmp_path):
    run = fixture_run(tmp_path)
    row = json.loads((run/'step-0002.json').read_text())
    for step in (9999,10000,10001):
        write(run/f'step-{step:04d}.json',{**row,'step':step})
    data = load_run(run)
    assert [r['iteration'] for r in data['iterations']] == [1,2,9999,10000,10001]
