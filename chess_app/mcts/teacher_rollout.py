"""Create-only strong-teacher rollouts and policy-only distillation.

Stockfish supplies ordinary-chess supervision only. Episode and mirrored-board
splits isolate validation; search estimates never become terminal RL rewards.
"""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter

import chess
import chess.engine
import numpy as np
import torch

from chess_app.core import ChessGame
from chess_app.mcts.engine_teacher import board_group, engine_targets
from chess_app.mcts.extensive_state import atomic_json
from chess_app.mcts.frozen_rl import canonical_samples
from chess_app.mcts.network import load_checkpoint, save_checkpoint
from chess_app.mcts.parallel_games import GameCollector
from chess_app.mcts.pretrain import load_corpus, measure, save_corpus
from chess_app.mcts.research_cycle import policy_loss
from chess_app.mcts.run_budget import RunBudget


def mirror_group(board):
    return min(board_group(board), board_group(board.mirror()))


def rollout(task, deadline):
    from chess_app.mcts import parallel_games
    rng = random.Random(task['seed'] + task['episode'])
    game = ChessGame('CHALLENGE()', chess.WHITE)
    rows = []
    def stopped():
        stop = parallel_games._worker_stop
        return perf_counter() >= deadline or (stop is not None and stop.is_set())
    with chess.engine.SimpleEngine.popen_uci(task['engine']) as engine:
        engine.configure({'Threads': 1, 'Hash': 32, 'UCI_ShowWDL': True,
                          'Skill Level': 20, 'UCI_LimitStrength': False})
        token = object()
        for ply in range(task['max_plies']):
            if game.is_over or stopped():
                break
            target = None
            if ply >= task['opening_plies'] and ply % task['stride'] == task['episode'] % task['stride']:
                sample, target = engine_targets(game, engine, nodes=task['nodes'], top_k=task['top_k'],
                    temperature_cp=task['temperature_cp'], episode=token,
                    seconds=min(task['position_seconds'], max(.001, deadline - perf_counter())))
                history = list(game.snapshot().history)
                rows.append((sample, {'episode': task['episode'], 'ply': ply,
                    'board_group': mirror_group(game.board), 'initial_fen': chess.STARTING_FEN,
                    'history': history, 'grammar': 'CHALLENGE()', 'challenged_color': True,
                    'source': 'stockfish_selfplay', **target}))
            moves = tuple(game.compliant_moves())
            if ply < task['opening_plies']:
                move = rng.choice(moves).uci()
            elif target is not None:
                # Early top-PV sampling adds diversity without random late blunders.
                choices = list(target['scores_cp'])
                if ply < 32:
                    scores = np.asarray([target['scores_cp'][uci] for uci in choices])
                    weights = np.exp(np.maximum((scores - scores.max()) / 30., -40)).tolist()
                    move = rng.choices(choices, weights=weights)[0]
                else:
                    move = target['best_move']
            else:
                move = engine.play(game.board, chess.engine.Limit(nodes=task['play_nodes'],
                    time=min(task['position_seconds'], max(.001, deadline - perf_counter()))), game=token).move.uci()
            if not game.submit_move(move).committed:
                raise RuntimeError('Teacher proposed an illegal ordinary-chess move')
    return rows


def retain_episode(rows, episode, seen):
    split = 'validation' if episode % 5 == 4 else 'train'
    kept = []
    for sample, row in rows:
        key = row['board_group']
        if key not in seen:
            seen.add(key)
            kept.append((sample, {**row, 'split': split}))
    return kept


def generate(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    samples, splits, index, seen = [], [], [], set()
    blocked = 0
    # Neither old training nor old validation boards may enter a fresh holdout
    # for a checkpoint previously exposed to the old corpus.
    if args.reserve_manifest:
        for row in json.loads(args.reserve_manifest.read_text())['positions_index']:
            board = chess.Board(row['initial_fen'])
            for move in row['history']:
                board.push_uci(move)
            seen.add(mirror_group(board))
        blocked = len(seen)
    with RunBudget(args.seconds) as budget, GameCollector(args.workers) as collector:
        episode = 0
        while (len(samples) < args.positions or set(splits) != {'train', 'validation'}) and not budget.training_done:
            tasks = [({**vars(args), 'engine': str(args.engine.resolve()), 'episode': episode + i},
                      budget.deadline) for i in range(args.workers)]
            for i, rows in collector.run_tasks(rollout, tasks, budget=budget, label='Teacher episodes'):
                for sample, row in retain_episode(rows, episode + i, seen):
                    samples.append(sample); splits.append(row['split']); index.append(row)
                progress = {'phase': 'generating_teacher_corpus', 'positions': len(samples),
                    'positions_requested': args.positions, 'episodes': episode + i + 1,
                    'elapsed_seconds': perf_counter() - started, 'rl_verified': False,
                    'playing_strength_validated': False}
                atomic_json(args.output / 'progress.json', progress)
                print('TEACHER', json.dumps(progress), flush=True)
            episode += args.workers
        reason = budget.reason
    if len(samples) < args.minimum_positions or set(splits) != {'train', 'validation'}:
        raise RuntimeError('Insufficient teacher coverage; preserve partial run and inspect progress')
    report = {'format': 'knowledge-teacher-corpus-v1', 'positions': len(samples),
        'split_counts': dict(Counter(splits)), 'episodes': len({r['episode'] for r in index}),
        'blocked_prior_corpus_boards': blocked, 'engine_sha256': hashlib.sha256(args.engine.read_bytes()).hexdigest(),
        'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'split': 'Whole episodes; global board/mirror deduplication; all earlier corpus boards excluded',
        'value_target': 'Supervised Stockfish WDL estimate; not terminal RL outcome',
        'rl_verified': False, 'playing_strength_validated': False, 'stop_reason': reason,
        'source_sha256': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                          for name in ('teacher_rollout.py','engine_teacher.py','knowledge.py','state.py')},
        'seconds': perf_counter() - started}
    save_corpus(args.output / 'teacher.npz', samples, splits, report)
    atomic_json(args.output / 'teacher-manifest.json', {**report, 'positions_index': index})
    atomic_json(args.output / 'summary.json', report)
    atomic_json(args.output / 'progress.json', {'phase': 'stopped', **report})
    return report


def fit(args):
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads); torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    train, validation, _ = load_corpus(args.corpus)
    train, validation = canonical_samples(train), canonical_samples(validation)
    retention = canonical_samples(load_corpus(args.retention_corpus)[1]) if args.retention_corpus else []
    model, _ = load_checkpoint(args.policy, device=args.device)
    model.value_neural_weight = 0.
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(not name.startswith('value.'))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=args.learning_rate, weight_decay=1e-4)
    baseline = measure(model, validation, device=args.device)
    retention_baseline = measure(model, retention, device=args.device) if retention else None
    best, best_kl, best_epoch = deepcopy(model.state_dict()), baseline['policy_kl'], 0
    save_checkpoint(args.output / 'initial.pt', model)
    atomic_json(args.output / 'configuration.json', {
        'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'input_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in [args.corpus, args.policy, *([args.retention_corpus] if args.retention_corpus else [])]},
        'source_sha256': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                          for name in ('teacher_rollout.py','network.py','train.py','research_cycle.py')},
        'baseline_validation': baseline, 'retention_baseline': retention_baseline,
        'objective': 'Policy cross entropy only; value head frozen; no outcome regression',
        'selection': 'Lowest reserved policy KL, subject to earlier teacher retention bound'})
    history, updates = [], 0
    patience_stop = False
    started = perf_counter()
    with RunBudget(args.seconds) as budget:
        for epoch in range(1, args.epochs + 1):
            indices = list(range(len(train))); rng.shuffle(indices)
            for offset in range(0, len(indices), args.batch_size):
                if budget.training_done:
                    break
                batch = [train[i] for i in indices[offset:offset + args.batch_size]]
                model.train()
                ce = policy_loss(model, batch, args.device)[0]
                if not torch.isfinite(ce):
                    raise RuntimeError('Nonfinite teacher policy loss')
                optimizer.zero_grad(set_to_none=True); ce.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
                optimizer.step(); updates += 1
            current = measure(model, validation, device=args.device)
            old = measure(model, retention, device=args.device) if retention else None
            eligible = old is None or old['policy_kl'] <= retention_baseline['policy_kl'] + args.max_retention_regression
            if current['policy_kl'] < best_kl and eligible:
                best, best_kl, best_epoch = deepcopy(model.state_dict()), current['policy_kl'], epoch
            row = {'epoch': epoch, 'optimizer_updates': updates, 'elapsed_seconds': perf_counter()-started,
                'validation': current, 'retention': old, 'eligible': eligible, 'best_epoch': best_epoch}
            history.append(row)
            atomic_json(args.output / 'history.json', history)
            atomic_json(args.output / 'progress.json', {'phase': 'teacher_policy_fit', **row})
            print('POLICY', json.dumps(row), flush=True)
            patience_stop = epoch - best_epoch >= args.patience
            if budget.training_done or patience_stop:
                break
        reason = budget.reason if budget.training_done else 'validation_patience' if patience_stop else 'round_budget'
    save_checkpoint(args.output / 'last.pt', model)
    model.load_state_dict(best)
    save_checkpoint(args.output / 'policy.pt', model, metadata={'phase': 'teacher_policy_distillation',
        'rl_verified': False, 'playing_strength_validated': False, 'best_epoch': best_epoch})
    report = {'best_epoch': best_epoch, 'optimizer_updates': updates, 'train_positions': len(train),
        'validation_positions': len(validation), 'baseline_validation': baseline,
        'final_validation': measure(model, validation, device=args.device),
        'final_retention': measure(model, retention, device=args.device) if retention else None,
        'stop_reason': reason, 'seconds': perf_counter()-started, 'rl_verified': False,
        'playing_strength_validated': False, 'scope': 'Teacher imitation only; frozen matches required'}
    atomic_json(args.output / 'summary.json', report)
    atomic_json(args.output / 'progress.json', {'phase': 'stopped', **report})
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    g = sub.add_parser('generate')
    g.add_argument('--engine', type=Path, required=True)
    g.add_argument('--reserve-manifest', type=Path)
    for key, default in [('workers',8), ('positions',32768), ('minimum-positions',8192),
        ('nodes',50000), ('play-nodes',8000), ('top-k',4), ('stride',4),
        ('opening-plies',6), ('max-plies',256)]:
        g.add_argument('--'+key, type=int, default=default)
    g.add_argument('--temperature-cp', type=float, default=50.)
    g.add_argument('--position-seconds', type=float, default=2.)
    f = sub.add_parser('fit')
    for key in ['policy','corpus']:
        f.add_argument('--'+key, type=Path, required=True)
    f.add_argument('--retention-corpus', type=Path)
    f.add_argument('--device', default='cpu')
    for key, default in [('epochs',30), ('patience',5), ('batch-size',256), ('threads',2)]:
        f.add_argument('--'+key, type=int, default=default)
    f.add_argument('--learning-rate', type=float, default=3e-4)
    f.add_argument('--max-retention-regression', type=float, default=.1)
    for command in [g,f]:
        command.add_argument('--output', type=Path, required=True)
        command.add_argument('--seconds', type=float, default=5400.)
        command.add_argument('--seed', type=int, default=2319000000)
    args = p.parse_args(argv)
    numeric = {k:v for k,v in vars(args).items() if isinstance(v,(int,float)) and k!='seed'}
    if any(not np.isfinite(v) or v<=0 for v in numeric.values()):
        p.error('Counts and budgets must be finite and positive')
    if args.command == 'generate' and args.minimum_positions > args.positions:
        p.error('Minimum positions exceeds request')
    print(json.dumps((generate if args.command=='generate' else fit)(args)), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
