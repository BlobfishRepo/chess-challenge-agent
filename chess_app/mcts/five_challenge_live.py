"""Small, read-only live summaries for five-challenge runs; no Torch required."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics


def step_reports(run):
    paths = [path for path in Path(run).glob('step-*.json') if path.stem[5:].isdigit()]
    return sorted(paths, key=lambda path: int(path.stem[5:]))


def load_live_run(run):
    run = Path(run)
    sources, warnings = {}, []

    def read(path):
        raw = path.read_bytes()
        result = json.loads(raw.decode('utf-8-sig'))
        sources[str(path)] = hashlib.sha256(raw).hexdigest()
        return result

    def optional(name):
        path = run / name
        if not path.is_file():
            return None
        try:
            return read(path)
        except json.JSONDecodeError:
            warnings.append(f'Waiting for complete {name}')
            return None

    protocol = read(run / 'protocol.json')
    initial = optional('initial_validation.json')
    rows, challenge_points, q_points = [], [], []
    updates, attempts = 0, 0

    def probabilities(probe, step, count):
        groups = defaultdict(list)
        for case in probe.get('cases', []):
            groups[case['challenge']].append(case['witness_probability'])
        challenge_points.append({'iteration': step, 'updates': count,
                                 **{key: statistics.mean(values) for key, values in groups.items()}})

    def q_values(probes, step):
        q_points.append({'iteration': step,
                         **{probe['challenge']: probe.get('selected_q') for probe in probes}})

    if initial:
        probabilities(initial, 0, 0)
    initial_q = optional('q-initial.json')
    if initial_q:
        q_values(initial_q, 0)
    files = step_reports(run)
    last_step = 0
    for path in files:
        try:
            record = read(path)
        except json.JSONDecodeError:
            if path != files[-1]:
                raise ValueError(f'Invalid completed training report: {path}')
            warnings.append(f'Skipped incomplete newest report: {path.name}')
            continue
        step = record['step']
        if step <= last_step:
            raise ValueError('Training reports need increasing positive steps')
        last_step = step
        losses, games = record['losses'], record.get('episodes', [])
        updates += losses['updates']
        attempts += len(games)
        completed = [game for game in games if game.get('outcome') == 'completed']
        returns = [(game.get('reward_diagnostics') or {}).get('terminal_return') for game in completed]
        returns = [value for value in returns if value is not None]
        timing = record.get('timing_seconds') or {}
        training, development = record['training_policy'], record['validation_policy']
        rows.append({'iteration': step, 'stage': record['stage'], 'cumulative_updates': updates,
                     'cumulative_attempts': attempts, 'policy_loss': losses.get('policy_loss'),
                     'train_nll': training.get('witness_nll'), 'dev_nll': development.get('witness_nll'),
                     'train_agreement': training.get('witness_agreement'),
                     'dev_agreement': development.get('witness_agreement'),
                     'completed': len(completed), 'cutoffs': len(games) - len(completed),
                     'terminal_return': statistics.mean(returns) if returns else None,
                     'selfplay_seconds': timing.get('selfplay'),
                     'optimization_seconds': timing.get('optimization'), 'probe_seconds': timing.get('probes')})
        probabilities(development, step, updates)
        if 'q_probes' in record:
            q_values(record['q_probes'], step)
    summary = optional('summary.json')
    status = optional('training_status.json')
    comparisons = []
    if summary:
        for label, key in [('Parent policy', 'parent_test_games'), ('Trained policy', 'final_test_games'),
                           ('Parent MCTS', 'parent_mcts_test_games'), ('Trained MCTS', 'final_mcts_test_games')]:
            if key in summary:
                comparisons.append({'policy': label, **{name: summary[key].get(name)
                                    for name in ('games', 'wins', 'losses', 'draws', 'cutoffs')}})
    return {'run_type': 'five_challenge', 'run': run.name, 'iterations': rows,
            'initial_validation': initial, 'challenge_series': challenge_points, 'q_series': q_points,
            'challenges': protocol['challenges'], 'devices': protocol.get('devices', {}),
            'arguments': protocol['arguments'], 'comparisons': comparisons,
            'finished': summary is not None, 'evaluation_complete': summary.get('evaluation_complete', True) if summary else False,
            'training_status': status, 'stopped': bool(status and status.get('stop_reason', '').startswith('signal_')),
            'warnings': warnings, 'source_sha256': sources,
            'notes': ['Graphs update after completed optimization rounds, not during individual plies or batches.',
                      'Development probabilities and agreement concern proven witnesses, not all winning moves or game win rates.',
                      'The value evaluator is fixed heuristic. Search Q is W/N, resets per search, and is not TD learning.',
                      'Terminal returns exclude cutoffs. Completion does not establish challenge success.',
                      'Final parent comparisons appear after evaluation finishes. These are small synthetic endgames.',
                      protocol.get('benchmark_status', 'Original pilot benchmark.')]}
