"""Five approved challenges: exact short-plan distillation and terminal self-play.

This is a bounded constrained-endgame experiment, not full-game strength evidence.
The original policy checkpoint keeps its fixed heuristic value evaluator.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import itertools
import math
from pathlib import Path
import random
import subprocess
from time import perf_counter
from types import SimpleNamespace

import chess

from chess_app.core import ChessGame
from chess_app.mcts_training.io import write_json
from chess_app.mcts_training.state import clone_game, terminal_value
from chess_app.rl.mate_positions import generate_suite, symmetry_group

# Different movement constraints, all with explicit human approval in the new registry.
ANNOTATIONS = ("AN000503", "AN000553", "AN000515", "AN000514", "AN000605")
SPLITS = ("train", "validation", "test")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def approved_challenges(root, annotation_ids=ANNOTATIONS):
    annotations = {row["annotation_id"]: row for row in jsonl(root / "annotations.jsonl")}
    identities = {row["challenge_id"]: row for row in jsonl(root / "challenges.jsonl")}
    variants = {row["text_variant_id"]: row for row in jsonl(root / "text_variants.jsonl")}
    reviews = jsonl(root / "annotation_reviews.jsonl")
    selected = []
    for annotation_id in annotation_ids:
        annotation = annotations[annotation_id]
        grammar = annotation["grammar"]
        grammar_hash = hashlib.sha256(grammar.encode()).hexdigest()
        matching = [row for row in reviews if row["annotation_id"] == annotation_id
                    and row["decision"] == "approved" and row["grammar_sha256"] == grammar_hash]
        if not matching or annotation["status"] != "translated":
            raise ValueError(f"No current grammar approval for {annotation_id}")
        # Approval is tied to a text hash as well as a grammar hash.
        variant = variants[annotation["text_variant_id"]]
        text = variant.get("text", variant.get("challenge_text"))
        if text is None or hashlib.sha256(text.encode()).hexdigest() not in {r["text_sha256"] for r in matching}:
            raise ValueError(f"Approval text hash mismatch for {annotation_id}")
        identity = identities[annotation["challenge_id"]]
        selected.append({"name": annotation["challenge_id"], "annotation_id": annotation_id,
                         "text": text, "grammar": grammar,
                         "review_id": matching[-1]["review_id"],
                         "source_reference": identity.get("source_reference")})
    if len({row["name"] for row in selected}) != len(annotation_ids):
        raise ValueError("Distinct challenge identities required")
    return selected


def game_for(task, challenges):
    challenge = next(row for row in challenges if row["name"] == task["challenge"])
    return ChessGame(challenge["grammar"], task["attacker"], task["fen"])


def immediate_wins(game):
    color = game.challenged_color
    result = []
    for move in game.compliant_moves():
        child = clone_game(game)
        outcome = child.submit_move(move.uci())
        if outcome.committed and child.is_over and terminal_value(child, color) == 1:
            result.append(move.uci())
    return result


def prove_line(game, move):
    """Prove this move wins within three plies against EVERY compliant reply.

    Return the complete two-ply witness tree, or None. The actual controller,
    including history-dependent reward machines, adjudicates every branch.
    """
    if move not in {m.uci() for m in game.compliant_moves()}:
        return None
    child = clone_game(game)
    child.submit_move(move)
    if child.is_over:
        return [] if terminal_value(child, game.challenged_color) == 1 else None
    replies = []
    for reply in child.compliant_moves():
        leaf = clone_game(child)
        leaf.submit_move(reply.uci())
        if leaf.is_over:
            if terminal_value(leaf, game.challenged_color) != 1:
                return None
            wins = []
        else:
            wins = immediate_wins(leaf)
            if not wins:
                return None
        replies.append({"reply": reply.uci(), "wins": wins})
    return replies if replies else None


def task_groups(task):
    return set(task["groups"])


def validate_task_splits(tasks):
    groups = {split: set() for split in SPLITS}
    families = {split: set() for split in SPLITS}
    for task in tasks:
        groups[task["split"]].update(task_groups(task))
        families[task["split"]].add(task["source_group"])
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1:]:
            if groups[left] & groups[right] or families[left] & families[right]:
                raise ValueError(f"Board symmetry/source-family overlap: {left}/{right}")
    for challenge in {t["challenge"] for t in tasks}:
        if any(not any(t["challenge"] == challenge and t["split"] == split for t in tasks) for split in SPLITS):
            raise ValueError(f"Missing split for {challenge}")
    return {split: len(groups[split]) for split in SPLITS}


def prepare(args):
    from chess_app.mcts_training.short_tasks import generate_short_tasks
    selected = approved_challenges(args.registry)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "challenges.json", selected)
    source = generate_suite(args.positions, args.seed, extra_defender=True)
    # Split ALL derived positions together by original source family afterwards.
    all_source = SimpleNamespace(train=source.train + source.test, test=())
    print(f"Generating multi-turn tasks from {args.positions} four-piece source positions", flush=True)
    candidates = generate_short_tasks(all_source, extra_defender=True)
    candidates = [t for t in candidates if t.kind == "mate_within_four"
                  and chess.Board(t.fen).queens]
    print(f'Verifying {len(candidates)} candidate multi-turn families under five grammars', flush=True)
    random.Random(args.seed).shuffle(candidates)
    occupied = {split: set() for split in SPLITS}
    counts = Counter()
    tasks = []
    for candidate in candidates:
        group = candidate.source_group
        bucket = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 10
        split = "train" if bucket < 6 else "validation" if bucket < 8 else "test"
        for challenge in selected:
            if counts[split, challenge["name"]] >= args.per_challenge * (3 if split == "train" else 1):
                continue
            task = {"name": f"{challenge['name']}-{candidate.name}", "challenge": challenge["name"],
                    "fen": candidate.fen, "attacker": candidate.attacker,
                    "source_group": group, "split": split, "winning_move": candidate.winning_move}
            game = game_for(task, selected)
            if game.is_over or len(tuple(game.compliant_moves())) < 2 or immediate_wins(game):
                continue
            proof = prove_line(game, candidate.winning_move)
            if proof is None:
                continue
            board_groups = {symmetry_group(game.board), group}
            child = clone_game(game)
            child.submit_move(candidate.winning_move)
            board_groups.add(symmetry_group(child.board))
            for reply in proof:
                leaf = clone_game(child)
                leaf.submit_move(reply["reply"])
                board_groups.add(symmetry_group(leaf.board))
            if any(board_groups & used for other, used in occupied.items() if other != split):
                continue
            task.update(proof=proof, groups=sorted(board_groups))
            occupied[split].update(board_groups)
            tasks.append(task)
            counts[split, challenge["name"]] += 1
    print("Task counts:", dict(counts), flush=True)
    for challenge in selected:
        if any(counts[split, challenge["name"]] < args.minimum for split in SPLITS):
            raise ValueError(f"Insufficient independent tasks for {challenge['name']}; increase --positions or change --seed")
    audit = validate_task_splits(tasks)
    write_json(args.output / "tasks.json", {"challenges": selected, "tasks": tasks,
        "split_board_groups": audit, "seed": args.seed,
        "counts": {split: dict(Counter(t['challenge'] for t in tasks if t['split'] == split)) for split in SPLITS},
        "scope": "Synthetic four-piece constrained mate-in-two tasks. Five approved grammars; not source-video game positions.",
        "labels": "One proven winning first move per task, checked against every defender reply. Other winning moves may exist.",
        "provenance": {"data_commit": subprocess.check_output(['git', 'rev-parse', 'origin/main'], text=True).strip(),
                       "registry_hashes": {p.name: digest(p) for p in args.registry.glob('*.jsonl')}}})


def make_samples(tasks, challenges):
    from chess_app.mcts_training.knowledge import knowledge_inputs
    from chess_app.mcts_training.train import Sample
    from chess_app.mcts_training.state import encode_game_observation
    from chess_app.rl.encoding import encode_move
    samples = []
    for task in tasks:
        game = game_for(task, challenges)
        decisions = [(game, [task['winning_move']])]
        child = clone_game(game)
        child.submit_move(task['winning_move'])
        for reply in task['proof']:
            leaf = clone_game(child)
            leaf.submit_move(reply['reply'])
            if not leaf.is_over:
                decisions.append((leaf, reply['wins']))
        for state, wins in decisions:
            moves = tuple(m.uci() for m in state.compliant_moves())
            base, value, features = knowledge_inputs(state, moves)
            samples.append(Sample(encode_game_observation(state),
                [encode_move(chess.Move.from_uci(m)) for m in moves],
                [1 / len(wins) if m in wins else 0 for m in moves], 1., base, value, features,
                target_kind="exact_three_ply_win_proof"))
    return samples


def inference_evaluator(model, device=None):
    """Reuse weights on their device; copy only for an explicit split-device run.

    Training, probes and search are sequential, so sharing the model is safe.
    optimize() restores train mode before each optimization round.
    """
    from chess_app.mcts_training.network import NeuralEvaluator
    import torch
    source = next(model.parameters()).device
    target = torch.device(device) if device is not None else source
    # 'cuda' denotes the current CUDA device, just as Tensor.to('cuda') does.
    if target.type == 'cuda' and target.index is None:
        target = torch.device('cuda', torch.cuda.current_device())
    inference_model = model if source == target else deepcopy(model).to(target)
    return NeuralEvaluator(inference_model, device=str(target))


def runtime_devices(device, inference_device=None):
    import torch
    inference_device = inference_device or device
    for selected in (device, inference_device):
        parsed = torch.device(selected)
        if parsed.type == 'cuda':
            if not torch.cuda.is_available():
                raise ValueError('CUDA requested but unavailable. Run inside a GPU allocation with CUDA-enabled PyTorch.')
            # Also validate an explicit CUDA index before creating output files.
            torch.cuda.get_device_properties(parsed)
    return {"optimization": device, "inference": inference_device,
            "tree_and_rules": "cpu", "torch": str(torch.__version__),
            "torch_cuda": torch.version.cuda,
            "gpu_names": {selected: torch.cuda.get_device_name(torch.device(selected))
                          for selected in {device, inference_device}
                          if torch.device(selected).type == 'cuda'}}


def synchronize_device(device):
    import torch
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def policy_probe(model, tasks, challenges, *, device=None):
    evaluator = inference_evaluator(model, device)
    rows = []
    for task in tasks:
        game = game_for(task, challenges)
        moves = tuple(m.uci() for m in game.compliant_moves())
        priors, value = evaluator.evaluate(game, moves)
        chosen = max(priors, key=priors.get)
        rows.append({"task": task['name'], "challenge": task['challenge'], "move": chosen,
                     "witness_agreement": chosen == task['winning_move'],
                     "witness_probability": priors[task['winning_move']], "value": value})
    import math
    return {"positions": len(rows), "witness_agreement": sum(r['witness_agreement'] for r in rows) / len(rows),
            "witness_nll": -sum(math.log(max(r['witness_probability'], 1e-30)) for r in rows) / len(rows),
            "cases": rows, "scope": "Network only, no search/terminal scan; agreement with one proven winning line, not all possible winners."}


def q_probe(model, tasks, challenges, simulations, *, device=None):
    from chess_app.mcts_training.search import MCTSAgent, SearchConfig
    rows = []
    evaluator = inference_evaluator(model, device)
    for i, task in enumerate(tasks):
        result = MCTSAgent(SearchConfig(simulations=simulations, max_depth=12), evaluator, seed=7100+i).search(game_for(task, challenges))
        rows.append({"task": task['name'], "challenge": task['challenge'], "move": result.move,
                     "selected_q": result.action_values[result.move], "search_value": result.value,
                     "witness_q": result.action_values.get(task['winning_move']),
                     "visits": result.visits, "action_values": result.action_values})
    return rows


def train(args):
    from chess_app.mcts_training.run_budget import RunBudget
    with RunBudget(getattr(args, 'train_seconds', None)) as budget:
        return _train(args, budget)


def _train(args, budget):
    import torch
    from chess_app.mcts_training.network import load_checkpoint, save_checkpoint, value_evaluator_name
    from chess_app.mcts_training.search import MCTSAgent, SearchConfig
    from chess_app.mcts_training.train import optimize, collect_game
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    document = json.loads(args.tasks.read_text(encoding='utf-8'))
    challenges, tasks = document['challenges'], document['tasks']
    validate_task_splits(tasks)
    pools = {split: [t for t in tasks if t['split'] == split] for split in SPLITS}
    train_probes = pools['train']
    if args.training_probe_per_challenge:
        probe_rng = random.Random(args.seed ^ 19371)
        train_probes = [task for challenge in challenges for task in probe_rng.sample(
            [t for t in pools['train'] if t['challenge'] == challenge['name']],
            min(args.training_probe_per_challenge, sum(t['challenge'] == challenge['name'] for t in pools['train'])))]
    devices = runtime_devices(args.device, getattr(args, 'inference_device', None))
    inference_device = devices['inference']
    print('Runtime devices:', json.dumps(devices), flush=True)
    model, parent_document = load_checkpoint(args.parent, device=args.device)
    if value_evaluator_name(model) != 'heuristic':
        raise ValueError('This controlled continuation requires the original fixed-value policy parent')
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / 'protocol.json', {"arguments": {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
        "tasks_sha256": digest(args.tasks), "parent_sha256": digest(args.parent), "devices": devices,
        "data_provenance": document['provenance'], "challenges": challenges,
        "benchmark_status": document.get('benchmark_status', 'Original pilot benchmark'),
        "training_probe_tasks": [t['name'] for t in train_probes],
        "training": "Exact short-plan distillation, then terminal-outcome self-play with training-proof replay, only these five grammars.",
        "value_evaluator": "fixed heuristic; neural value head disabled", "td_learning": False,
        "q_definition": "Search edge Q=W/N, side-to-move at root; reset on every search. Not a trained Q network.",
        "validation": "Fixed development families choose checkpoint by proven-line NLL. Final test is evaluated only after selection.",
        "limitations": "Synthetic four-piece endgames; compliance is enforced by action masks; this cannot establish learned rule enforcement or full-game strength."})
    samples = make_samples(pools['train'], challenges)
    held_out = set().union(*(task_groups(t) for t in tasks if t['split'] != 'train'))
    # One fixed development probe per challenge: comparable Q values at every checkpoint.
    q_tasks = [next(t for t in pools['validation'] if t['challenge'] == c['name']) for c in challenges]
    rng = random.Random(args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    history = []
    baseline = policy_probe(model, pools['validation'], challenges, device=inference_device)
    initial = deepcopy(model.state_dict())
    best, best_nll, best_step = deepcopy(initial), baseline['witness_nll'], 0
    metadata = {"experiment": "five-challenge-endgames-v1", "tasks_sha256": digest(args.tasks),
                "parent_sha256": digest(args.parent), "suite_sha256": digest(args.tasks),
                "suite_type": "five-challenge-tasks-v1",
                "parent_suite_sha256": parent_document.get('metadata',{}).get('suite_sha256'),
                "value_evaluator": "heuristic", "teacher_replay": None}
    save_checkpoint(args.output / 'initial.pt', model, metadata=metadata)
    write_json(args.output / 'initial_validation.json', baseline)
    first_q = q_probe(model, q_tasks, challenges, args.simulations, device=inference_device)
    write_json(args.output / 'q-initial.json', first_q)
    replay = []
    started = perf_counter()
    last_snapshot = started
    rounds = itertools.count(1) if args.selfplay_iterations == -1 else range(1, args.epochs + args.selfplay_iterations + 1)
    with (args.output / 'experience.jsonl').open('x', encoding='utf-8') as stream:
        for step in rounds:
            if budget.training_done:
                break
            step_started = perf_counter()
            episodes = []
            stage = 'proof_distillation' if step <= args.epochs else 'terminal_selfplay'
            if stage == 'terminal_selfplay':
                evaluator = inference_evaluator(model, inference_device)
                for index in range(args.games_per_iteration):
                    if budget.training_done:
                        break
                    # Equal number of attempts per challenge, shuffled within its training pool.
                    name = challenges[index % 5]['name']
                    task = rng.choice([t for t in pools['train'] if t['challenge'] == name])
                    seed = args.seed + step * 10000 + index
                    agent = MCTSAgent(SearchConfig(simulations=args.simulations, max_depth=args.search_depth), evaluator, seed=seed)
                    new, record = collect_game(game_for(task, challenges), agent, max_plies=args.max_plies,
                        seed=seed, max_seconds=budget.remaining(args.game_seconds), forbidden_groups=held_out, knowledge=True)
                    record.update(challenge=name, task=task['name'], iteration=step, source='neural_mcts')
                    stream.write(json.dumps(record, allow_nan=False) + '\n'); stream.flush()
                    episodes.append({k:v for k,v in record.items() if k != 'trace'})
                    replay.extend(new)
                    replay = replay[-args.replay_size:]
                    print(f'step {step}: game {index+1}/{args.games_per_iteration} {name} {record["outcome"]} ({record["reason"] or record["cutoff"]})', flush=True)
                if not episodes:
                    break
            selfplay_seconds = perf_counter() - step_started
            synchronize_device(args.device)
            optimization_started = perf_counter()
            losses = optimize(model, optimizer, samples + replay, epochs=1, batch_size=args.batch_size,
                              device=args.device, rng=rng)
            synchronize_device(args.device)
            optimization_seconds = perf_counter() - optimization_started
            probes_started = perf_counter()
            train_probe = policy_probe(model, train_probes, challenges, device=inference_device)
            validation = policy_probe(model, pools['validation'], challenges, device=inference_device)
            if validation['witness_nll'] < best_nll:
                best, best_nll, best_step = deepcopy(model.state_dict()), validation['witness_nll'], step
            row = {"step": step, "stage": stage, "losses": losses,
                   "training_policy": train_probe, "validation_policy": validation,
                   "episodes": episodes, "elapsed_seconds": perf_counter()-started}
            if step == 1 or step % args.q_every == 0 or step == args.epochs + args.selfplay_iterations or budget.training_done:
                row['q_probes'] = q_probe(model, q_tasks, challenges, args.simulations, device=inference_device)
            row['timing_seconds'] = {"selfplay": selfplay_seconds, "optimization": optimization_seconds,
                                     "probes": perf_counter() - probes_started}
            history.append(row)
            write_json(args.output / f'step-{step:04d}.json', row)
            if step % args.checkpoint_every == 0 and perf_counter()-last_snapshot >= args.checkpoint_seconds:
                save_checkpoint(args.output / f'step-{step:04d}.pt', model, optimizer=optimizer, metadata=metadata)
                last_snapshot = perf_counter()
            print(f'{step}: {stage}; policy loss={losses["policy_loss"]:.4f}; development witness NLL={validation["witness_nll"]:.4f}; agreement={validation["witness_agreement"]:.1%}', flush=True)
            print('Phase seconds:', json.dumps(row['timing_seconds']), flush=True)
            if args.train_seconds is not None:
                print(f'Training budget remaining: {budget.remaining(args.train_seconds)/3600:.2f} hours', flush=True)
    save_checkpoint(args.output / 'last.pt', model, optimizer=optimizer, metadata=metadata)
    model.load_state_dict(best)
    save_checkpoint(args.output / 'final.pt', model, metadata={**metadata, 'selected_step': best_step})
    stop_reason = budget.reason
    write_json(args.output / 'training_status.json', {'stop_reason': stop_reason, 'steps': len(history),
        'selected_step': best_step, 'seconds_since_start': budget.clock() - budget.started,
        'training_budget_seconds': args.train_seconds})
    if budget.signal is not None:
        print('Stop requested; saved last and development-selected final checkpoints. Final game evaluation skipped.', flush=True)
        if args.export_plots:
            from chess_app.mcts_training.five_challenge_report import export
            export(args.output, args.output / 'plots' / 'final')
        return
    final_validation = policy_probe(model, pools['validation'], challenges, device=inference_device)
    # Selection has ended: now evaluate the final test once, and its frozen parent.
    final_test = policy_probe(model, pools['test'], challenges, device=inference_device)
    evaluation_args = SimpleNamespace(**vars(args))
    evaluation_args.simulations = args.evaluation_simulations or args.simulations
    evaluation_args.max_plies = args.evaluation_max_plies or args.max_plies
    evaluation_args.game_seconds = args.evaluation_game_seconds or args.game_seconds
    print('Final evaluation: development-selected policy, no candidate search', flush=True)
    final_games = evaluate_games(model, pools['test'], challenges, evaluation_args, stop=budget)
    print('Final evaluation: development-selected policy with MCTS', flush=True)
    final_mcts_games = evaluate_games(model, pools['test'], challenges, evaluation_args, use_search=True, stop=budget)
    model.load_state_dict(initial)
    parent_test = policy_probe(model, pools['test'], challenges, device=inference_device)
    print('Final evaluation: frozen starting parent, no candidate search', flush=True)
    parent_games = evaluate_games(model, pools['test'], challenges, evaluation_args, stop=budget)
    print('Final evaluation: frozen starting parent with MCTS', flush=True)
    parent_mcts_games = evaluate_games(model, pools['test'], challenges, evaluation_args, use_search=True, stop=budget)
    model.load_state_dict(best)
    evaluation_complete = all(group['evaluation_complete'] for group in (final_games, final_mcts_games, parent_games, parent_mcts_games))
    write_json(args.output / 'summary.json', {"selected_step": best_step, "steps": len(history),
        "evaluation_complete": evaluation_complete, "stop_reason": stop_reason,
        "benchmark_status": document.get('benchmark_status', 'Original pilot benchmark'),
        "optimizer_updates": sum(r['losses']['updates'] for r in history), "devices": devices,
        "initial_validation": baseline, "final_validation": final_validation,
        "parent_test": parent_test, "final_test": final_test,
        "parent_test_games": parent_games, "final_test_games": final_games,
        "parent_mcts_test_games": parent_mcts_games, "final_mcts_test_games": final_mcts_games,
        "seconds": perf_counter()-started,
        "seconds_including_setup": budget.clock()-budget.started,
        "learning_evidence": {"validation_nll_improved": best_nll < baseline['witness_nll'],
                              "test_witness_nll_improved": final_test['witness_nll'] < parent_test['witness_nll'],
                              "test_game_wins_improved": final_games['wins'] > parent_games['wins'] if evaluation_complete else None,
                              "mcts_test_game_wins_improved": final_mcts_games['wins'] > parent_mcts_games['wins'] if evaluation_complete else None},
        "claim_limit": "Small synthetic constrained-endgame pilot, no Elo/general chess strength claim. Witness accuracy may undercount other winning plans."})
    print('Finished. Selected step:', best_step, 'Results:', args.output / 'summary.json', flush=True)
    if args.export_plots:
        from chess_app.mcts_training.five_challenge_report import export
        export(args.output, args.output / 'plots' / 'final')


def evaluate_games(model, tasks, challenges, args, *, use_search=False, stop=None):
    """Same frozen heuristic opponent, seeds and tasks for parent and candidate."""
    from chess_app.mcts_training.search import MCTSAgent, SearchConfig
    outcomes = []
    evaluator = inference_evaluator(model, getattr(args, 'inference_device', None) or args.device)
    for i, task in enumerate(tasks):
        if stop is not None and stop.signal is not None:
            break
        game = game_for(task, challenges)
        candidate = (MCTSAgent(SearchConfig(simulations=args.simulations, max_depth=16), evaluator,
                               seed=970000+i) if use_search else evaluator)
        opponent = MCTSAgent(SearchConfig(simulations=args.simulations, max_depth=16), seed=980000+i)
        started = perf_counter()
        moves = []
        for _ in range(args.max_plies):
            if game.is_over or perf_counter()-started >= args.game_seconds or (stop is not None and stop.signal is not None):
                break
            if game.board.turn == task['attacker']:
                move = candidate.search(game).move if use_search else candidate.choose_move(game.snapshot())
            else:
                move = opponent.search(game).move
            if not game.submit_move(move).committed:
                raise RuntimeError('Illegal evaluation move')
            moves.append(move)
        result = terminal_value(game, task['attacker']) if game.is_over else None
        outcomes.append({"task": task['name'], "challenge": task['challenge'], "return": result,
                         "attacker": task['attacker'], "initial_fen": task['fen'],
                         "seconds": perf_counter()-started,
                         "reason": game.result.reason.value if game.is_over else 'cutoff', "moves": moves})
        print(f"{'MCTS' if use_search else 'Policy'} test {i+1}/{len(tasks)}: {task['challenge']} return={result}", flush=True)
    return {"games": len(outcomes), "planned_games": len(tasks),
            "evaluation_complete": len(outcomes) == len(tasks) and not (stop is not None and stop.signal is not None),
            "wins": sum(r['return']==1 for r in outcomes),
            "losses": sum(r['return']==-1 for r in outcomes), "draws": sum(r['return']==0 for r in outcomes),
            "cutoffs": sum(r['return'] is None for r in outcomes), "episodes": outcomes,
            "scope": ("Neural MCTS, equal-simulation frozen heuristic-MCTS defender." if use_search else
                      "Policy only, frozen heuristic-MCTS defender; no candidate search.") + " Same endgame tasks/colors/seeds; no novelty."}


def evaluate(args):
    import torch
    from chess_app.mcts_training.network import load_checkpoint
    torch.set_num_threads(args.threads)
    devices = runtime_devices(args.device, getattr(args, 'inference_device', None))
    print('Runtime devices:', json.dumps(devices), flush=True)
    document=json.loads(args.tasks.read_text(encoding='utf-8'))
    validate_task_splits(document['tasks'])
    tasks=[t for t in document['tasks'] if t['split']=='test']
    candidate,_=load_checkpoint(args.model, device=devices['inference'])
    parent,_=load_checkpoint(args.parent, device=devices['inference'])
    write_json(args.output, {'tasks_sha256':digest(args.tasks), 'model_sha256':digest(args.model), 'devices':devices,
        'parent_sha256':digest(args.parent),
        'final_mcts_test_games':evaluate_games(candidate,tasks,document['challenges'],args,use_search=True),
        'parent_mcts_test_games':evaluate_games(parent,tasks,document['challenges'],args,use_search=True)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('prepare')
    p.add_argument('--registry', type=Path, default=Path('data/registry'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--positions', type=int, default=1600)
    p.add_argument('--seed', type=int, default=20261118)
    p.add_argument('--per-challenge', type=int, default=8)
    p.add_argument('--minimum', type=int, default=3)
    p = commands.add_parser('train')
    p.add_argument('--tasks', type=Path, required=True)
    p.add_argument('--parent', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=2026111801)
    p.add_argument('--epochs', type=int, default=24)
    p.add_argument('--selfplay-iterations', type=int, default=16)
    p.add_argument('--games-per-iteration', type=int, default=10)
    p.add_argument('--simulations', type=int, default=32)
    p.add_argument('--max-plies', type=int, default=20)
    p.add_argument('--game-seconds', type=float, default=30)
    p.add_argument('--learning-rate', type=float, default=.0003)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--replay-size', type=int, default=5000)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--q-every', type=int, default=4)
    p.add_argument('--search-depth', type=int, default=16)
    p.add_argument('--train-seconds', type=float, default=None, help='Soft training wall-clock budget including setup/probes; final evaluation is separate.')
    p.add_argument('--checkpoint-every', type=int, default=1, help='Save numbered weight snapshots every N rounds; JSON metrics are always saved.')
    p.add_argument('--checkpoint-seconds', type=float, default=0, help='Minimum wall seconds between numbered weight snapshots; latest/selected weights still save at the end.')
    p.add_argument('--training-probe-per-challenge', type=int, default=0, help='Fixed sampled training probe size per challenge; zero uses all training roots.')
    p.add_argument('--evaluation-simulations', type=int, default=None)
    p.add_argument('--evaluation-max-plies', type=int, default=None)
    p.add_argument('--evaluation-game-seconds', type=float, default=None)
    p.add_argument('--export-plots', action='store_true', help='Export all figures after normal completion or a cooperative scheduler stop.')
    p.add_argument('--device', default='cpu', help='Device for optimization AND neural inference during search/probes (e.g. cuda).')
    p.add_argument('--inference-device', default=None, help='Optional separate inference device; defaults to --device.')
    p = commands.add_parser('evaluate')
    p.add_argument('--tasks',type=Path,required=True)
    p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--simulations',type=int,default=32)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--max-plies',type=int,default=20)
    p.add_argument('--game-seconds',type=float,default=30)
    p.add_argument('--device', default='cpu', help='Neural inference device for evaluation (e.g. cuda).')
    p.add_argument('--inference-device', default=None, help='Optional inference device override.')
    args = parser.parse_args()
    if args.command == 'prepare':
        if args.positions < 20 or args.positions % 4 or min(args.per_challenge,args.minimum) < 1:
            parser.error('positions must be a multiple of four >=20; positive task counts required')
        prepare(args)
    elif args.command=='evaluate':
        if min(args.simulations,args.threads,args.max_plies) < 1 or args.game_seconds<=0:
            parser.error('Positive evaluation budgets required')
        evaluate(args)
    else:
        if min(args.threads,args.games_per_iteration,args.simulations,args.max_plies,args.q_every,args.batch_size,args.replay_size,args.search_depth,args.checkpoint_every) < 1 or args.games_per_iteration % 5 or args.epochs < 0 or args.selfplay_iterations < -1 or args.game_seconds <= 0 or not 0 < args.learning_rate < 1 or args.training_probe_per_challenge < 0:
            parser.error('positive counts/rate required, games-per-iteration divisible by five')
        if args.train_seconds is not None and (not math.isfinite(args.train_seconds) or args.train_seconds <= 0):
            parser.error('train-seconds must be finite and positive')
        if not math.isfinite(args.checkpoint_seconds) or args.checkpoint_seconds < 0:
            parser.error('checkpoint-seconds must be finite and nonnegative')
        if args.selfplay_iterations == -1 and args.train_seconds is None:
            parser.error('selfplay-iterations=-1 requires --train-seconds')
        if not math.isfinite(args.game_seconds) or any(value is not None and (not math.isfinite(value) or value <= 0) for value in (args.evaluation_simulations,args.evaluation_max_plies,args.evaluation_game_seconds)):
            parser.error('evaluation budgets must be positive')
        train(args)


if __name__ == '__main__':
    main()
