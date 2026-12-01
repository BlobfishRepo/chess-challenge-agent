"""Repeat a frozen screen with its initial policy in the same challenged role.

Core constrains the candidate alone. Initial-versus-trained comparisons must
therefore retain candidate role, opponent, seeds, conditions and search settings.
This helper changes only the candidate checkpoint and destination directory.
"""
import argparse
import hashlib
import json
from pathlib import Path


def control_plan(screen, output):
    from chess_app.mcts import research_matches

    path = Path(screen) / 'configuration.json'
    data = path.read_bytes()
    original = json.loads(data)
    arguments = dict(original['arguments'])
    if arguments['candidates'] != ['stopped~root']:
        raise ValueError('Expected one stopped~root candidate from the frozen Core pilot')
    if arguments['scope'] not in ('core', 'core-small'):
        raise ValueError('This control expects a challenge screen')
    if not arguments.get('symmetric_seeds'):
        raise ValueError('Matched controls require recorded symmetric search seeds')
    # Changing search code between the two screens would confound the comparison.
    directory = Path(research_matches.__file__).parent
    for name, expected in original['source_sha256'].items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Screen source differs: {name}')
    for name, expected in original.get('checkpoint_hashes', {}).items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Screen resource differs: {name}')
    arguments.update(candidates=['foundation~root'], output=str(Path(output).resolve()))
    argv = []
    for name, value in arguments.items():
        if value is None or value is False:
            continue
        argv.append('--' + name.replace('_', '-'))
        if value is not True:
            argv.extend(str(item) for item in (value if isinstance(value, list) else [value]))
    return {'original_configuration': str(path.resolve()),
            'original_configuration_sha256': hashlib.sha256(data).hexdigest(),
            'changed_arguments': ['candidates', 'output'], 'arguments': arguments,
            'argv': argv,
            'scope': 'Initial policy has the same challenge, opponents and budgets as the trained candidate; not a strength claim'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--screen', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args(argv)
    plan = control_plan(args.screen, args.output)
    if args.plan_only:
        print(json.dumps(plan, indent=2))
        return 0
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plan_path = args.output.with_name(args.output.name + '-control-plan.json')
    with plan_path.open('x', encoding='utf-8') as stream:
        json.dump(plan, stream, indent=2)
    from chess_app.mcts.research_matches import main as screen_main
    return screen_main(plan['argv'])


if __name__ == '__main__':
    raise SystemExit(main())
