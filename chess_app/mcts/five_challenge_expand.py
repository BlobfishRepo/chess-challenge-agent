"""Expand training roots while preserving the pilot development/test benchmark."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
from types import SimpleNamespace

import chess

from chess_app.mcts.five_challenge import (digest, game_for, immediate_wins, prove_line,
                                         task_groups, validate_task_splits)
from chess_app.mcts.io import write_json
from chess_app.mcts.short_tasks import generate_short_tasks
from chess_app.mcts.state import clone_game
from chess_app.rl.mate_positions import generate_suite, symmetry_group


def extend(document, candidates, *, per_challenge, seed):
    """Every new proof tree must avoid all reserved families and board groups."""
    tasks = list(document['tasks'])
    challenges = document['challenges']
    reserved = [t for t in tasks if t['split'] != 'train']
    forbidden = set().union(*(task_groups(t) for t in reserved))
    families = {t['source_group'] for t in reserved}
    seen = {(t['challenge'], symmetry_group(chess.Board(t['fen']))) for t in tasks}
    counts = Counter(t['challenge'] for t in tasks if t['split'] == 'train')
    candidates = list(candidates)
    random.Random(seed).shuffle(candidates)
    for candidate in candidates:
        if all(counts[c['name']] >= per_challenge for c in challenges):
            break
        if candidate.kind != 'mate_within_four' or not chess.Board(candidate.fen).queens or candidate.source_group in families:
            continue
        for challenge in challenges:
            name = challenge['name']
            root_group = symmetry_group(chess.Board(candidate.fen))
            if counts[name] >= per_challenge or (name, root_group) in seen or root_group in forbidden:
                continue
            task = dict(name=f"{name}-expanded-{seed}-{candidate.name}", challenge=name, fen=candidate.fen,
                        attacker=candidate.attacker, source_group=candidate.source_group,
                        split='train', winning_move=candidate.winning_move)
            game = game_for(task, challenges)
            if game.is_over or len(tuple(game.compliant_moves())) < 2 or immediate_wins(game):
                continue
            proof = prove_line(game, task['winning_move'])
            if proof is None:
                continue
            child = clone_game(game)
            child.submit_move(task['winning_move'])
            groups = {root_group, candidate.source_group, symmetry_group(child.board)}
            for reply in proof:
                leaf = clone_game(child)
                leaf.submit_move(reply['reply'])
                groups.add(symmetry_group(leaf.board))
            if groups & forbidden:
                continue
            task.update(proof=proof, groups=sorted(groups))
            tasks.append(task)
            seen.add((name, root_group))
            counts[name] += 1
            if sum(counts.values()) % 100 == 0:
                print('Verified training roots:', dict(counts), flush=True)
    if any(counts[c['name']] < per_challenge for c in challenges):
        raise ValueError(f'Not enough independent verified roots: {dict(counts)}. Increase --positions; existing files are untouched.')
    return {**document, 'tasks': tasks, 'split_board_groups': validate_task_splits(tasks),
            'counts': {split: dict(Counter(t['challenge'] for t in tasks if t['split'] == split))
                       for split in ('train', 'validation', 'test')},
            'expansion_seed': seed,
            'benchmark_status': 'Pilot development and test sets are reused benchmarks, not a new blind test.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--positions', type=int, default=4000)
    parser.add_argument('--per-challenge', type=int, default=120)
    parser.add_argument('--seed', type=int, default=2026111901)
    args = parser.parse_args()
    if args.positions < 20 or args.positions % 20 or args.per_challenge < 24:
        parser.error('positions must be a multiple of 20; per-challenge must be >=24')
    if args.output.exists():
        parser.error('Output must be new')
    document = json.loads(args.base.read_text(encoding='utf-8'))
    validate_task_splits(document['tasks'])
    print('Generating source families:', args.positions, flush=True)
    suite = generate_suite(args.positions, args.seed, extra_defender=True)
    candidates = generate_short_tasks(SimpleNamespace(train=suite.train + suite.test, test=()), extra_defender=True)
    print('Candidate plans:', len(candidates), flush=True)
    result = extend(document, candidates, per_challenge=args.per_challenge, seed=args.seed)
    result['provenance'] = {**document['provenance'], 'base_tasks_sha256': digest(args.base),
                            'expansion_seed': args.seed, 'expansion_positions': args.positions}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print('Expanded splits:', result['counts'], 'SHA256:', digest(args.output), flush=True)


if __name__ == '__main__':
    main()
