"""Compare frozen initial/trained policies in identical candidate roles."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


POINTS = {'win': 1., 'draw': .5, 'loss': 0.}


def compare(initial, trained):
    roots = [Path(initial), Path(trained)]
    configs = [json.loads((root / 'configuration.json').read_text()) for root in roots]
    arguments = [{k: v for k, v in c['arguments'].items() if k not in ('candidates', 'output')} for c in configs]
    if arguments[0] != arguments[1]:
        raise ValueError('Candidate roles, opponents, seeds and all search arguments must match')
    if configs[0]['conditions'] != configs[1]['conditions'] or configs[0]['source_sha256'] != configs[1]['source_sha256']:
        raise ValueError('Conditions and search source must match')
    for name in configs[0]['checkpoint_hashes'].keys() & configs[1]['checkpoint_hashes'].keys():
        if configs[0]['checkpoint_hashes'][name] != configs[1]['checkpoint_hashes'][name]:
            raise ValueError('Shared frozen resource differs: ' + name)
    if [c['arguments']['candidates'] for c in configs] != [['foundation~root'], ['stopped~root']]:
        raise ValueError('Expected one initial and one trained candidate')
    args = arguments[0]
    conditions = [c['name'] for c in configs[0]['conditions']]
    if len(set(conditions)) != len(conditions):
        raise ValueError('Duplicate condition names')
    planned = {(name, opponent, pair, color) for name in conditions
               for opponent in args['opponents'] for pair in range(args['pairs'])
               for color in ('white', 'black')}
    records = []
    for root, config in zip(roots, configs):
        rows = {}
        for line in (root / 'games.jsonl').read_text().splitlines():
            row = json.loads(line)
            key = (row['challenge'], row['opponent'], row['pair'], row['color'])
            if key not in planned or key in rows or row['candidate'] != config['arguments']['candidates'][0]:
                raise ValueError('Unexpected or duplicate match record')
            if row['outcome'] not in (*POINTS, 'truncated') or row.get('agent_error'):
                raise ValueError('Invalid outcome or agent error')
            rows[key] = row
        records.append(rows)
    for key in records[0].keys() & records[1].keys():
        for field in ('seed', 'candidate_seed', 'opponent_seed', 'initial_fen', 'opening', 'grammar', 'challenged_color'):
            if field not in records[0][key] or field not in records[1][key] or records[0][key][field] != records[1][key][field]:
                raise ValueError('Matched setup differs: ' + field)
    groups = []
    for scope in ('ordinary', 'core'):
        for opponent in args['opponents']:
            keys = sorted(k for k in planned if (k[0] == 'standard') == (scope == 'ordinary') and k[1] == opponent)
            if not keys:
                continue
            result = {'scope': scope, 'opponent': opponent, 'planned_games_each': len(keys),
                      'conditions': len({k[0] for k in keys}), 'condition_names': sorted({k[0] for k in keys})}
            for label, rows in zip(('initial', 'trained'), records):
                counts = Counter(rows[k]['outcome'] if k in rows else 'missing' for k in keys)
                known = sum(POINTS.get(rows[k]['outcome'], 0.) for k in keys if k in rows)
                unresolved = counts['truncated'] + counts['missing']
                result[label] = {'outcomes': dict(counts), 'score_lower': known / len(keys),
                                 'score_upper': (known + unresolved) / len(keys)}
            result['change_lower'] = result['trained']['score_lower'] - result['initial']['score_upper']
            result['change_upper'] = result['trained']['score_upper'] - result['initial']['score_lower']
            complete = [k for k in keys if all(k in rows and rows[k]['outcome'] in POINTS for rows in records)]
            result['joint_completed_games'] = len(complete)
            result['joint_completed_change'] = (sum(POINTS[records[1][k]['outcome']] - POINTS[records[0][k]['outcome']]
                                                      for k in complete) / len(complete) if complete else None)
            groups.append(result)
    paths = [root / name for root in roots for name in ('configuration.json', 'games.jsonl')]
    return {'groups': groups, 'input_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            'analysis_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'joint_completed_change_scope': 'Only cases completed by both policies; potentially completion-biased; use all-attempt bounds as primary',
            'scope': 'Matched candidate roles and conditions; all planned games retained; bounds cover unresolved outcomes, not statistical uncertainty; development pilot, not Elo or final Core test'}


def export(report, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=False)
    (output / 'comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    with (output / 'comparison.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['scope', 'opponent', 'planned_games_each', 'policy', 'score_lower', 'score_upper', 'outcomes'])
        for group in report['groups']:
            for label in ('initial', 'trained'):
                cell = group[label]
                writer.writerow([group['scope'], group['opponent'], group['planned_games_each'], label,
                                 cell['score_lower'], cell['score_upper'], json.dumps(cell['outcomes'])])
    figure, axis = plt.subplots(figsize=(10, max(3.5, len(report['groups']) * 1.15)))
    for index, group in enumerate(report['groups']):
        for label, offset, color in [('initial', -.13, '#777777'), ('trained', .13, '#1466c5')]:
            cell = group[label]; lower, upper = cell['score_lower'], cell['score_upper']
            axis.plot([lower, upper], [index + offset] * 2, color=color, linewidth=3,
                      marker='|' if lower != upper else 'o', markersize=9,
                      label=label if index == 0 else None)
    axis.set_yticks(range(len(report['groups'])),
                   [f"{g['scope']} vs {g['opponent']} ({g['planned_games_each']} games each)" for g in report['groups']])
    axis.set_xlim(-.03, 1.03); axis.invert_yaxis(); axis.grid(axis='x', alpha=.2)
    axis.set_xlabel('Points per planned game; intervals retain unresolved games (not confidence intervals)')
    axis.set_title('Initial and trained policy in the same candidate role')
    axis.legend(); figure.tight_layout()
    for suffix in ('png', 'svg', 'pdf'):
        figure.savefig(output / ('matched_policy.' + suffix), dpi=160)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initial', type=Path, required=True)
    parser.add_argument('--trained', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    export(compare(args.initial, args.trained), args.output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
