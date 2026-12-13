"""Full starting-board, reviewed-challenge policy training and frozen evaluation.

MCTS visits supervise the policy even on unfinished trajectories. Optional value
learning uses completed-game outcomes and a held-out development search gate.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
from time import perf_counter

import chess
import chess.pgn

from chess_app.core import ChessGame
from chess_app.mcts_training.datasets import DEFAULT_REGISTRY, SPLITS, load_datasets, split_specs
from chess_app.mcts_training.five_challenge import ANNOTATIONS, approved_challenges
from chess_app.mcts_training.io import write_json
from chess_app.mcts_training.run_budget import RunBudget
from chess_app.rl.challenges import ChallengeSpec


ANNOTATION_IDS = (*ANNOTATIONS, "AN000358")
VALUE_ANNOTATION_IDS = tuple(a for a in ANNOTATION_IDS if a != "AN000514")
DEFAULT_MANIFEST = Path("artifacts/mcts/full-games-20261119-v1/challenges.json")
DEFAULT_VALUE_MANIFEST = Path("artifacts/mcts/full-games-value-20261119-v1/challenges.json")
VALUE_EVALUATION_SEED = 2029112901
DEFAULT_AUXILIARY = Path("artifacts/mcts/five-challenges-day-20261119-v1/data/tasks.json")
DEFAULT_AUXILIARY_SHA256 = "63f72203778ace24f66ab4243b6116b61325ab464547cd07a502c8037334b4bb"
ROLLOUT_POLICIES = ("policy", "heuristic", "challenge")
NOVELTY_CAPACITY = 50000


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(registry, output, *, exclude_uncontrollable=False):
    rows = approved_challenges(registry, VALUE_ANNOTATION_IDS if exclude_uncontrollable else ANNOTATION_IDS)
    for row in rows:
        row["source"] = "human-reviewed registry annotation"
    document = {"schema": "reviewed-full-game-challenges-v1", "challenges": rows,
                "initial_fen": chess.STARTING_FEN,
                "include_standard_chess": True,
                "custom_challenges": [],
                "excluded_challenges": ([{"name": "CH000060", "annotation_id": "AN000514",
                    "reason": "Opponent can deliberately repeat its own move vector to make SELF lose; unsuitable for adversarial full-game learning"}]
                    if exclude_uncontrollable else []),
                "registry_sha256": {name: sha256(registry / name) for name in
                    ("annotations.jsonl", "annotation_reviews.jsonl", "text_variants.jsonl", "challenges.jsonl")}}
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, document)


def load_manifest(path):
    document = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if document.get("schema") != "reviewed-full-game-challenges-v1":
        raise ValueError("Expected a reviewed full-game manifest, not endgame tasks")
    if document.get("initial_fen") != chess.STARTING_FEN or document.get("custom_challenges"):
        raise ValueError("This profile requires the standard 32-piece start and dataset challenges only")
    rows = document["challenges"]
    if tuple(row["annotation_id"] for row in rows) not in (ANNOTATION_IDS, VALUE_ANNOTATION_IDS):
        raise ValueError("Use the predeclared reviewed baseline or value-training challenges")
    specs = tuple(ChallengeSpec(row["name"], row["grammar"]) for row in rows)
    if len({spec.name for spec in specs}) != len(specs):
        raise ValueError("Challenge names must be unique")
    if document.get("include_standard_chess"):
        specs += (ChallengeSpec("standard", "CHALLENGE()"),)
    for spec in specs:
        for color in (chess.WHITE, chess.BLACK):
            if ChessGame(spec.challenge, color).is_over:
                raise ValueError(f"{spec.name} is terminal before the first move")
    return document, specs


def schedule(index, specs):
    """Every block covers every challenge with both challenged-side colors."""
    return specs[(index // 2) % len(specs)], chess.WHITE if index % 2 == 0 else chess.BLACK


def novelty_weight_at(initial, elapsed, seconds):
    """Linear wall-time decay, sampled before each training game."""
    return initial * max(0., min(1., 1 - elapsed / seconds))


def search_config(args, inherited=None):
    """Evaluation inherits saved rollouts, including disabled legacy runs."""
    from chess_app.mcts_training.search import SearchConfig

    defaults = {"rollout_policies": (), "rollout_depth": 4,
                "rollout_candidates": 2, "rollout_weight": .5}
    defaults.update(inherited or {})
    policies = tuple(args.rollout_policy) if args.rollout_policy is not None else tuple(defaults["rollout_policies"])
    if args.no_rollouts:
        policies = ()
    return SearchConfig(simulations=args.simulations, max_depth=args.search_depth,
        rollout_policies=policies,
        **{key: getattr(args, key, None) if getattr(args, key, None) is not None else defaults.get(key, getattr(SearchConfig(), key)) for key in
           ("ab_depth", "ab_nodes", "ab_every", "ab_seconds", "ab_weight", "move_seconds")},
        **{key: getattr(args, key) if getattr(args, key) is not None else defaults[key]
           for key in ("rollout_depth", "rollout_candidates", "rollout_weight")})


def load_auxiliary(path, specs, *, match_grammar=False):
    """Use only the audited training split, preserving reserved proof families."""
    from chess_app.mcts_training.five_challenge import make_samples, validate_task_splits

    digest = sha256(path)
    if digest != DEFAULT_AUXILIARY_SHA256:
        raise ValueError("Auxiliary dataset differs from the audited expanded endgame split; audit it before changing the pinned hash")
    document = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    validate_task_splits(document["tasks"])
    grammars = {spec.name: spec.text for spec in specs}
    if match_grammar:
        # Proof tasks retain their frozen identifiers. Only exact training
        # grammars qualify, including a historical ID whose grammar is now a variant.
        selected = set(grammars.values())
        grammars = {row["name"]: row["grammar"] for row in document["challenges"]
                    if row["grammar"] in selected}
    if any(grammars.get(row["name"]) != row["grammar"] for row in document["challenges"] if row["name"] in grammars):
        raise ValueError("Auxiliary challenge grammar differs from the full-game manifest")
    tasks = [task for task in document["tasks"] if task["split"] == "train" and task["challenge"] in grammars]
    reserved = {group for task in document["tasks"] if task["split"] != "train" for group in task["groups"]}
    pools = {row["name"]: make_samples([t for t in tasks if t["challenge"] == row["name"]], document["challenges"])
             for row in document["challenges"] if row["name"] in grammars}
    if not pools or any(not pool for pool in pools.values()):
        raise ValueError("Every auxiliary challenge needs nonempty training proof replay")
    metadata = {"path": str(path), "sha256": digest, "train_roots": len(tasks),
                "train_roots_by_challenge": dict(Counter(t["challenge"] for t in tasks)),
                "training_task_names": [t["name"] for t in tasks],
                "proof_positions_by_challenge": {name: len(pool) for name, pool in pools.items()},
                "reserved_board_groups": len(reserved),
                "sampling": "uniform challenge, then uniform proof decision within that challenge",
                "scope": "Training-only synthetic policy proof replay restricted to the run's active rules; no auxiliary value targets"}
    return pools, reserved, metadata


def pgn_text(record, *, event):
    game = chess.pgn.Game()
    board = chess.Board(record["initial_fen"])
    game.setup(board)
    game.headers["Event"] = event
    game.headers["Challenge"] = record["challenge"]
    game.headers["Grammar"] = record["grammar"]
    if "mode" in record:
        game.headers["ConstraintMode"] = record["mode"]
        game.headers["CandidateColor"] = record["color"]
        game.headers["ChallengedColor"] = {"standard": "none", "both-constrained": "both"}.get(
            record["mode"], record["color"])
    else:
        game.headers["ChallengedColor"] = chess.COLOR_NAMES[record["challenged_color"]]
    if record["outcome"] in {"truncated"}:
        result = "*"
    elif record.get("winner") is None:
        result = "1/2-1/2"
    else:
        result = "1-0" if record["winner"] else "0-1"
    game.headers["Result"] = result
    game.headers["TerminationDetail"] = str(record.get("reason") or record.get("cutoff"))
    node = game
    for move in record["moves"]:
        node = node.add_variation(chess.Move.from_uci(move))
    return str(game) + "\n\n"


def optimize_policy(model, optimizer, samples, *, epochs, batch_size, device, rng,
                    auxiliary_pools=None, auxiliary_fraction=0., value_games=None, value_loss_weight=1., max_updates=None):
    """Policy targets on all trajectories; optional value targets from completed games only."""
    import torch
    from chess_app.mcts_training.train import sample_predictions

    if not samples:
        return {"updates": 0, "policy_loss": None, "value_loss": None}
    indices = list(range(len(samples)))
    if not 0 <= auxiliary_fraction < 1:
        raise ValueError("Auxiliary loss fraction must be in [0,1)")
    if auxiliary_fraction and (not auxiliary_pools or any(not pool for pool in auxiliary_pools.values())):
        raise ValueError("Auxiliary loss requires nonempty training-only proof pools")
    totals = [0., 0., 0., 0.]
    count = updates = 0
    auxiliary_count = 0
    value_total = value_count = 0
    prediction_abs_total = gradient_total = 0.
    value_target_counts = Counter()
    pools = tuple((auxiliary_pools or {}).values())

    def statistics(batch):
        logits, _, mask, target = sample_predictions(model, batch, device)
        logp = logits.masked_fill(~mask, -1e9).log_softmax(1)
        return -(target * logp).sum(1).mean(), -(target * target.clamp_min(1e-30).log()).sum(1).mean()

    model.train()
    for _ in range(epochs):
        if max_updates is not None and updates >= max_updates:
            break
        rng.shuffle(indices)
        for offset in range(0, len(indices), batch_size):
            if max_updates is not None and updates >= max_updates:
                break
            batch = [samples[i] for i in indices[offset:offset + batch_size]]
            full_loss, full_entropy = statistics(batch)
            auxiliary_loss = full_loss.new_zeros(())
            auxiliary_entropy = full_loss.new_zeros(())
            if auxiliary_fraction:
                n_aux = max(1, round(len(batch) * auxiliary_fraction / (1 - auxiliary_fraction)))
                auxiliary_batch = [rng.choice(rng.choice(pools)) for _ in range(n_aux)]
                auxiliary_loss, auxiliary_entropy = statistics(auxiliary_batch)
                auxiliary_count += n_aux
            loss = (1 - auxiliary_fraction) * full_loss + auxiliary_fraction * auxiliary_loss
            policy_loss = loss
            value_loss = None
            if value_games:
                # Balance conditions, games, then positions. Auxiliary proofs and
                # unfinished games never supply terminal value labels.
                value_batch = [rng.choice(rng.choice(rng.choice(tuple(value_games.values())))) for _ in batch]
                if any(s.value not in (-1., 0., 1.) or s.target_kind != "terminal_outcome" for s in value_batch):
                    raise ValueError("Value replay requires completed-game outcome targets")
                _, predictions, _, _ = sample_predictions(model, value_batch, device)
                targets = predictions.new_tensor([s.value for s in value_batch])
                value_loss = (predictions - targets).square().mean()
                loss = loss + value_loss_weight * value_loss
                value_total += value_loss.item() * len(value_batch)
                value_count += len(value_batch)
                prediction_abs_total += predictions.detach().abs().sum().item()
                value_target_counts.update(s.value for s in value_batch)
            entropy = (1 - auxiliary_fraction) * full_entropy + auxiliary_fraction * auxiliary_entropy
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite policy loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if value_games:
                gradient_total += math.sqrt(sum(p.grad.detach().square().sum().item()
                    for p in model.value.parameters() if p.grad is not None))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            totals[0] += policy_loss.item() * len(batch)
            totals[1] += entropy.item() * len(batch)
            totals[2] += full_loss.item() * len(batch)
            totals[3] += auxiliary_loss.item() * len(batch)
            count += len(batch)
            updates += 1
    ce, entropy, full_ce, auxiliary_ce = (v / count for v in totals)
    return {"updates": updates, "policy_loss": ce, "target_entropy": entropy,
            "policy_kl": max(0., ce - entropy), "value_loss": value_total / value_count if value_count else None,
            "value_observations": value_count, "value_loss_weight": value_loss_weight if value_games else 0.,
            "value_prediction_mean_abs": prediction_abs_total / value_count if value_count else None,
            "value_gradient_l2": gradient_total / updates if value_count else None,
            "value_target_counts": {str(z): value_target_counts[z] for z in (-1., 0., 1.)},
            "observations": count + auxiliary_count, "full_game_observations": count,
            "auxiliary_observations": auxiliary_count, "full_game_policy_loss": full_ce,
            "auxiliary_policy_loss": auxiliary_ce if auxiliary_fraction else None,
            "auxiliary_loss_fraction": auxiliary_fraction,
            "aggregation": "full-game-position-weighted batch means; explicit full-game/auxiliary loss weights; policy only"}


def runtime(args):
    import torch
    from chess_app.mcts_training.five_challenge import runtime_devices
    torch.set_num_threads(args.threads)
    return runtime_devices(args.device)


def train(args):
    import torch
    from chess_app.mcts_training.network import KnowledgePolicyValueNet, load_checkpoint, save_checkpoint, value_evaluator_name
    from chess_app.mcts_training.exploration import NoveltyMemory
    from chess_app.mcts_training.parallel_games import GameCollector, GameRequest
    from chess_app.mcts_training.reporting import export_report, plotting_available

    registry_run = bool(getattr(args, "dataset", None))
    if registry_run:
        document = load_datasets(args.dataset, args.registry)
        specs = split_specs(document, "train")
        development_specs = split_specs(document, "validation") if args.learn_value else ()
        manifest_hash = hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()
    else:
        document, specs = load_manifest(args.manifest)
        development_specs = specs
        manifest_hash = sha256(args.manifest)
    config = search_config(args)
    novelty_memory = NoveltyMemory(capacity=NOVELTY_CAPACITY) if args.novelty_weight else None
    exploration = {"novelty_weight": args.novelty_weight, "novelty_capacity": NOVELTY_CAPACITY,
                   "novelty_decay": "linear over elapsed training-time budget; weight sampled before each game",
                   "novelty_counts": "shared across real training games only; reset for a new run; rollouts and auxiliary replay never increment counts",
                   "novelty_evaluation": "disabled for all candidate and opponent configurations",
                   "rollout_policies": list(config.rollout_policies)}
    devices = runtime(args)
    if args.export_plots:
        plotting_available()
    model, _ = load_checkpoint(args.parent, device=args.device)
    if not isinstance(model, KnowledgePolicyValueNet) or value_evaluator_name(model) != "heuristic":
        raise ValueError("Use the current knowledge-policy checkpoint with fixed heuristic values")
    if args.learn_value:
        from chess_app.mcts_training.network import enable_learned_value, with_value_blend
        from chess_app.mcts_training.full_game_value import collect_validation, retain_value_game, check_values, trajectory_key
        if not registry_run and any(spec.name == "CH000060" for spec in specs):
            raise ValueError("Value-training manifest must exclude uncontrollable CH000060")
        model = with_value_blend(enable_learned_value(model), 0.)
    auxiliary_pools, reserved_groups, auxiliary_metadata = ({}, set(), None)
    if args.auxiliary_fraction:
        print("Preparing audited training-only endgame proof replay:", args.auxiliary_tasks, flush=True)
        if registry_run:
            auxiliary_pools, reserved_groups, auxiliary_metadata = load_auxiliary(
                args.auxiliary_tasks, specs, match_grammar=True)
        else:
            auxiliary_pools, reserved_groups, auxiliary_metadata = load_auxiliary(args.auxiliary_tasks, specs)
        print(f"Prepared {auxiliary_metadata['train_roots']} training roots; "
              f"{sum(len(pool) for pool in auxiliary_pools.values())} proof decisions; "
              f"{len(reserved_groups)} reserved board groups excluded", flush=True)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    initial_parameters = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                  check=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
    metadata = {"profile": "full-starting-board-policy-value-v2" if args.learn_value else "full-starting-board-policy-v1",
                "parent_sha256": sha256(args.parent),
                "manifest_sha256": manifest_hash, "value_evaluator": value_evaluator_name(model),
                **({"datasets": document["datasets"], "registry_schedule": document} if registry_run else {}),
                "search": asdict(config), "auxiliary_loss_fraction": args.auxiliary_fraction,
                "collection": {"game_workers": args.game_workers, "games_per_update": args.games_per_iteration,
                               "worker_threads": 1 if args.game_workers > 1 else args.threads,
                               "synchronization": "frozen weights per round; all games return before optimization"},
                "exploration": exploration,
                "auxiliary_sha256": auxiliary_metadata["sha256"] if auxiliary_metadata else None}
    write_json(output / "configuration.json", {
        "profile": metadata["profile"], "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "code_revision": revision, "value_evaluator": value_evaluator_name(model), "value_learning_enabled": args.learn_value,
        "devices": devices, "initial_fen": chess.STARTING_FEN,
        "manifest": document, "manifest_sha256": metadata["manifest_sha256"],
        "parent_checkpoint_sha256": metadata["parent_sha256"],
        "challenges": [{"name": spec.name, "grammar": spec.text} for spec in specs],
        "search": asdict(config), "exploration": exploration,
        "collection": metadata["collection"],
        "supervision": "MCTS visit distributions plus weighted training-only policy proof replay; completed-game outcome MSE when value learning is enabled",
        "value_protocol": ({"loss_weight": args.value_loss_weight, "search_weight_initial": 0.,
            "search_weight_cap": args.value_blend_cap, "search_weight_step": .05,
            "validation_games_per_condition": args.value_validation_games,
            "validation_seed": args.value_validation_seed, "check_every_rounds": 1,
            "evaluation_seed": VALUE_EVALUATION_SEED,
            "min_completed_training_games": args.value_min_train_games,
            "min_completed_development_games": args.value_min_dev_games,
            "split": "registered validation" if registry_run else
                     "fixed frozen-parent reference games, never optimized; opening positions can overlap training",
            "gate": "MSE improvement over heuristic and zero, color coverage, decisive games, per-condition regression check; development gate is not proof of chess strength",
            "value_replay": "uniform condition, completed game, position; 128 games per condition, at most 32 positions per game",
            "td_learning": False} if args.learn_value else None),
        "auxiliary_replay": ({**auxiliary_metadata, "loss_fraction": args.auxiliary_fraction} if auxiliary_metadata else None),
        "truncation": "Retain search-policy targets; terminal outcomes remain missing. No fabricated draws or TD targets.",
        "selection": "Fixed final training-time checkpoint; final evaluation is never used for selection",
        "loss_aggregation": "full-game-position-weighted batch means; separate source losses and explicit auxiliary loss fraction",
        "evaluation_path": "evaluation/results.json",
        "validation_role": "No endgame proof or witness metric is used for full-game strength"})
    save_checkpoint(output / "initial.pt", model, metadata=metadata)
    replay = []
    iterations = []
    attempt = 0
    last_checkpoint = perf_counter()
    print(f"Full games: standard 32-piece starting board; {len(specs)} scheduled conditions", flush=True)
    print("Runtime devices:", json.dumps(devices), flush=True)
    print("Game collection:", json.dumps(metadata["collection"]), flush=True)
    print("Rollout settings:", json.dumps({key: value for key, value in asdict(config).items() if key.startswith("rollout_")}), flush=True)
    print(f"Auxiliary proof loss fraction: {args.auxiliary_fraction:.1%}; full-game loss fraction: {1 - args.auxiliary_fraction:.1%}", flush=True)
    print(f"Training novelty: initial weight={args.novelty_weight}; linear time decay; evaluation disabled", flush=True)
    with RunBudget(args.seconds) as budget, GameCollector(args.game_workers) as collector, \
            (output / "experience.jsonl").open("x", encoding="utf-8") as experience, \
            (output / "games.pgn").open("x", encoding="utf-8") as pgn:
        value_games, value_train_games, value_observations = {}, 0, 0
        value_validation = None
        cohort = []
        heldout_trajectories = set()
        if args.learn_value:
            print("Preparing fixed held-out full-game value cohort; this time counts against the run budget", flush=True)
            cohort = collect_validation(model, development_specs, config, args, output, budget, reserved_groups)
            heldout_trajectories = {trajectory_key(g) for g in cohort}
            value_validation = check_values(model, cohort, [s.name for s in development_specs], device=args.device,
                train_games=0, cap=args.value_blend_cap, min_train_games=args.value_min_train_games,
                min_dev_games=args.value_min_dev_games)
            write_json(output / "value-validation" / "initial.json", value_validation)
        iteration = 0
        while not budget.training_done and (args.iterations == -1 or iteration < args.iterations):
            iteration += 1
            episodes = []
            collection_started = perf_counter()
            requests = []
            for offset in range(args.games_per_iteration):
                spec, color = schedule(attempt + offset, specs)
                game_seed = args.seed + attempt + offset
                if args.learn_value and args.value_validation_seed <= game_seed < args.value_validation_seed + len(development_specs)*args.value_validation_games:
                    raise ValueError("Training seed overlaps reserved value-development seeds")
                if args.learn_value and VALUE_EVALUATION_SEED <= game_seed < VALUE_EVALUATION_SEED + (max(map(len, document["splits"].values())) + 1 if registry_run else len(specs))*10000:
                    raise ValueError("Training seed overlaps reserved final-evaluation seeds")
                requests.append(GameRequest(spec.name, spec.text, color, game_seed))
            for request, samples, record in collector.collect(
                    model, config, requests, device=args.device, max_plies=args.max_plies,
                    game_seconds=args.game_seconds, budget=budget, forbidden_groups=reserved_groups,
                    novelty_memory=novelty_memory,
                    novelty_weight=lambda: novelty_weight_at(args.novelty_weight, perf_counter() - budget.started, args.seconds)):
                record.update(iteration=iteration, challenge=request.name, grammar=request.grammar,
                              task_type="full_game", source="neural_mcts")
                if args.learn_value and trajectory_key(record) in heldout_trajectories:
                    record["replay_exclusion"] = "duplicate_development_trajectory"
                    samples = []
                record["retained_training_samples"] = len(samples)
                qs = [row["selected_search_q"] for row in record["trace"] if row.get("selected_search_q") is not None]
                record["search_q_mean"] = sum(qs) / len(qs) if qs else None
                record["search_q_decisions"] = len(qs)
                targets = Counter(sample.value for sample in samples if sample.value is not None)
                record["training_value_targets"] = {"win": targets[1.], "draw": targets[0.], "loss": targets[-1.]}
                if not args.learn_value:
                    record["outcome_targets_optimized"] = False
                record["value_training_eligible"] = args.learn_value and record["outcome"] == "completed" and bool(samples)
                if args.learn_value:
                    value_train_games += retain_value_game(value_games, request.name, samples, record)
                replay.extend(samples)
                replay = replay[-args.replay_size:]
                experience.write(json.dumps(record, allow_nan=False) + "\n")
                experience.flush()
                pgn.write(pgn_text(record, event="Full-game training"))
                pgn.flush()
                episodes.append({k: v for k, v in record.items() if k != "trace"})
                attempt += 1
                print(f"Round {iteration}, game {attempt}: {request.name} {chess.COLOR_NAMES[request.color]} "
                      f"{record['outcome']}, {len(record['moves'])} plies; {len(samples)} policy targets", flush=True)
            collection_seconds = perf_counter() - collection_started
            if not episodes:
                break
            started = perf_counter()
            if args.device.startswith("cuda"):
                torch.cuda.synchronize(args.device)
            losses = optimize_policy(model, optimizer, replay, epochs=args.epochs, batch_size=args.batch_size,
                                     device=args.device, rng=rng, auxiliary_pools=auxiliary_pools,
                                     auxiliary_fraction=args.auxiliary_fraction,
                                     value_games=value_games if args.learn_value else None,
                                     value_loss_weight=args.value_loss_weight)
            if args.device.startswith("cuda"):
                torch.cuda.synchronize(args.device)
            optimization_seconds = perf_counter() - started
            validation_started = perf_counter()
            if args.learn_value:
                value_observations += losses.get("value_observations", 0)
                # Recheck after every round: a formerly good head can regress as
                # shared policy features move. A failed gate immediately resets
                # the search weight to zero for the next collection round.
                value_validation = check_values(model, cohort, [s.name for s in development_specs], device=args.device,
                    train_games=value_train_games, cap=args.value_blend_cap,
                    min_train_games=args.value_min_train_games, min_dev_games=args.value_min_dev_games)
                print(f"Value: train MSE={losses.get('value_loss')}; dev MSE={value_validation['neural_mse']}; "
                      f"search neural weight={model.value_neural_weight:.0%}; "
                      f"gate reasons={value_validation['gate']['reasons']}", flush=True)
            record = {"iteration": iteration, "episodes": episodes, "losses": losses,
                      "value_validation": value_validation,
                      "value_search_weight": model.value_neural_weight if args.learn_value else 0.,
                      "value_training_games": value_train_games,
                      "heldout_duplicate_games": sum(g.get("replay_exclusion") == "duplicate_development_trajectory" for g in episodes),
                      "replay_samples": len(replay), "teacher_replay_samples": 0,
                      "auxiliary_loss_fraction": args.auxiliary_fraction,
                      "novelty_memory_entries": len(novelty_memory.counts) if novelty_memory is not None else 0,
                      "elapsed_seconds": perf_counter() - budget.started,
                      "phase_seconds": {"self_play": collection_seconds,
                                        "self_play_game_seconds": sum(g["seconds"] for g in episodes),
                                        "optimization": optimization_seconds,
                                        "value_validation": perf_counter() - validation_started if args.learn_value else 0.},
                      "policy_only_validation": {"accuracy": None},
                      "parameter_change_l2": math.sqrt(sum((p.detach().cpu() - initial_parameters[name]).square().sum().item()
                                                         for name, p in model.named_parameters()))}
            write_json(output / f"iteration-{iteration:04d}.json", record)
            iterations.append(record)
            if perf_counter() - last_checkpoint >= args.checkpoint_seconds:
                save_checkpoint(output / f"iteration-{iteration:04d}.pt", model, optimizer=optimizer,
                                metadata={**metadata, "iteration": iteration,
                                          "novelty_memory_entries": record["novelty_memory_entries"]})
                last_checkpoint = perf_counter()
            print(f"Round {iteration}: updates={losses['updates']}; policy loss={losses['policy_loss']}; "
                  f"weight change L2={record['parameter_change_l2']:.6f}", flush=True)
        novelty_entries = len(novelty_memory.counts) if novelty_memory is not None else 0
        save_checkpoint(output / "final.pt", model, optimizer=optimizer,
                        metadata={**metadata, "iteration": len(iterations), "novelty_memory_entries": novelty_entries})
        summary = {"profile": metadata["profile"], "stop_reason": budget.reason,
                   "iterations": len(iterations), "attempts": attempt,
                   "optimizer_updates": sum(r["losses"]["updates"] for r in iterations),
                   "completed_games": sum(g["outcome"] == "completed" for r in iterations for g in r["episodes"]),
                   "cutoffs": sum(g["outcome"] == "truncated" for r in iterations for g in r["episodes"]),
                   "seconds": perf_counter() - budget.started, "devices": devices,
                   "collection": metadata["collection"],
                   "value_evaluator": value_evaluator_name(model), "value_learning_enabled": args.learn_value,
                   "value_observations": value_observations, "value_training_games": value_train_games,
                   "value_validation": value_validation,
                   "value_search_weight": model.value_neural_weight if args.learn_value else 0.,
                   "search": asdict(config), "auxiliary_loss_fraction": args.auxiliary_fraction,
                   "exploration": exploration, "novelty_memory_entries": novelty_entries,
                   "auxiliary_observations": sum(r["losses"].get("auxiliary_observations", 0) for r in iterations),
                   "parameter_change_l2": iterations[-1]["parameter_change_l2"] if iterations else 0.,
                   "playing_strength_validated": False,
                   "next_step": "Evaluate frozen parent and final policy on complete starting-board games"}
        write_json(output / "summary.json", summary)
    if args.export_plots and iterations:
        export_report(output, output / "plots" / "final")
    if not summary["optimizer_updates"] or not summary["parameter_change_l2"]:
        raise ValueError("No policy weight update occurred; checkpoint/summary saved, but do not treat this as a trained agent")
    if args.learn_value and not value_observations:
        raise ValueError("No completed-game value update occurred; checkpoints saved, but extend game limits before treating this as value training")
    print("Saved full-game training:", output, flush=True)
    return summary


def evaluate(args):
    from chess_app.mcts_training.network import load_checkpoint
    from chess_app.mcts_training.five_challenge import inference_evaluator
    from chess_app.mcts_training.search import MCTSAgent
    from chess_app.mcts_training.validation import evaluate_matches, summarize_games
    from chess_app.mcts_training.reporting import export_report

    run = args.run
    training = json.loads((run / "configuration.json").read_text(encoding="utf-8"))
    if training.get("profile") not in {"full-starting-board-policy-v1", "full-starting-board-policy-value-v2"}:
        raise ValueError("Expected a full-game training run")
    checkpoint = args.checkpoint or Path("final.pt")
    if not checkpoint.is_absolute():
        checkpoint = run / checkpoint
    checkpoint = checkpoint.resolve()
    alternate = checkpoint != (run / "final.pt").resolve()
    if alternate and (args.output is None or args.seed is None):
        raise ValueError("Alternate-checkpoint evaluation requires --output NEW_DIRECTORY and an explicit --seed for fresh exploratory matches")
    output = args.output or run / "evaluation"
    plot_output = output / "plots" if args.output is not None else run / "plots" / "evaluated"
    if output.exists() or plot_output.exists():
        raise FileExistsError("Evaluation and plot output directories must be new; existing results are never overwritten")
    if args.seed is None:
        args.seed = (training.get("value_protocol") or {}).get("evaluation_seed", 2026112901)
    training_manifest = training["manifest"]
    manifest = load_datasets(args.dataset, args.registry) if getattr(args, "dataset", None) else training_manifest
    registry_eval = manifest.get("schema") == "registry-full-game-v1"
    split = getattr(args, "split", None)
    if registry_eval:
        split = split or "test"
        specs = split_specs(manifest, split)
        if (split != "test" or manifest != training_manifest) and args.output is None:
            raise ValueError("Non-default dataset evaluation requires --output NEW_DIRECTORY")
    else:
        if split is not None:
            raise ValueError("--split requires a registered dataset")
        specs = tuple(ChallengeSpec(r["name"], r["grammar"]) for r in manifest["challenges"])
        if manifest.get("include_standard_chess"):
            specs += (ChallengeSpec("standard", "CHALLENGE()"),)
    if training.get("value_learning_enabled"):
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        dev = training["value_protocol"]
        development_conditions = (
            len(split_specs(training_manifest, "validation"))
            if training_manifest.get("schema") == "registry-full-game-v1"
            else len(training_manifest["challenges"]) + bool(training_manifest.get("include_standard_chess"))
        )
        ranges = [(training["arguments"]["seed"], summary["attempts"]),
                  (dev["validation_seed"], development_conditions * dev["validation_games_per_condition"]
                   * training.get("arguments", {}).get("value_validation_attempts", 1))]
        if any(start <= args.seed + index*10000 + offset < start+count
               for start, count in ranges for index in range(len(specs))
               for offset in range(args.games_per_challenge)):
            raise ValueError("Final evaluation seeds overlap training or value development")
        if training.get("trainer") in {"core-extensive-v1", "core-extensive-v2", "core-extensive-v3", "core-extensive-v4"}:
            probe_seed = training["arguments"]["probe_seed"]
            probe_count = development_conditions * 100
            if any(probe_seed <= args.seed + index*10000 + offset < probe_seed+probe_count
                   for index in range(len(specs)) for offset in range(args.games_per_challenge)):
                raise ValueError("Final evaluation seeds overlap playing development")
            settings = training["arguments"]
            if settings.get("value_gate_source") == "calibration":
                count = (settings["max_games"] // settings["calibration_every_games"] + 1) * max(
                    len(split_specs(training_manifest, "train")), development_conditions
                ) * settings["calibration_games"] * settings["calibration_attempts"]
                if any(settings["calibration_seed"] <= args.seed + index*10000 + offset < settings["calibration_seed"] + count
                       for index in range(len(specs)) for offset in range(args.games_per_challenge)):
                    raise ValueError("Final evaluation seeds overlap value calibration")
    if alternate:
        # The endpoint results have already been inspected. Reject reuse of
        # their seeds rather than silently treating this as a blind final test.
        original_seed = (training.get("value_protocol") or {}).get("evaluation_seed", 2026112901)
        original_count = args.games_per_challenge
        previous = run / "evaluation" / "results.json"
        if previous.is_file():
            previous_args = json.loads(previous.read_text(encoding="utf-8"))["arguments"]
            original_seed = previous_args.get("seed", original_seed)
            original_count = previous_args.get("games_per_challenge", original_count)
        prior = [(original_seed + index*10000, original_count) for index in range(len(specs))]
        if any(start <= args.seed + index*10000 + offset < start+count
               for start, count in prior for index in range(len(specs))
               for offset in range(args.games_per_challenge)):
            raise ValueError("Alternate-checkpoint seeds overlap the original endpoint evaluation; choose fresh seeds")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Candidate checkpoint not found: {checkpoint}")
    devices = runtime(args)
    config = search_config(args, training.get("search", {}))
    parent, _ = load_checkpoint(run / "initial.pt", device=args.device)
    trained, _ = load_checkpoint(checkpoint, device=args.device)
    print(f"Evaluation candidate: {checkpoint}; SHA256={sha256(checkpoint)}", flush=True)
    evaluators = {"parent": inference_evaluator(parent, args.device), "trained": inference_evaluator(trained, args.device)}
    learned_values = training.get("value_learning_enabled", False)
    output.mkdir(parents=True, exist_ok=False)
    matches = {}
    with RunBudget(args.seconds) as budget, (output / "games.pgn").open("x", encoding="utf-8") as pgn:
        # Evaluate both policies under the same opponent/seed/budgets. Match index
        # does not change seeds. All starts are standard; rule histories begin at ply 0.
        for mode in (("policy", "mcts", "mcts-heuristic") if learned_values else ("policy", "mcts")):
            for role, evaluator in evaluators.items():
                if mode == "mcts-heuristic" and role == "parent":
                    continue
                if budget.training_done:
                    break
                name = f"{role}-{mode}"
                if mode == "mcts-heuristic":
                    from chess_app.mcts_training.network import with_value_blend
                    evaluator = inference_evaluator(with_value_blend(trained, 0.), args.device)
                factory = (lambda seed, ev=evaluator: ev) if mode == "policy" else \
                    (lambda seed, ev=evaluator: MCTSAgent(config, ev, seed=seed, novelty=None, novelty_weight=0.))
                rows = []
                for index, spec in enumerate(specs):
                    if budget.training_done:
                        break
                    print(f"Final evaluation: {name}, {spec.name} ({args.games_per_challenge} games)", flush=True)
                    match = evaluate_matches(factory, (spec,), opponent="heuristic_mcts",
                        opponent_factory=lambda seed: MCTSAgent(replace(config, ab_depth=0), seed=seed, novelty=None, novelty_weight=0.),
                        games=args.games_per_challenge, seed=args.seed + index * 10000,
                        opening_plies=0, max_plies=args.max_plies, max_seconds=args.game_seconds,
                        stop_requested=lambda: budget.training_done)
                    for row in match["episodes"]:
                        row["challenged_color"] = row["color"] == "white"
                        row["grammar"] = spec.text
                        row["winner"] = (None if row["outcome"] in {"draw", "truncated"} else
                            row["challenged_color"] if row["outcome"] == "win" else not row["challenged_color"])
                        pgn.write(pgn_text(row, event=f"Frozen evaluation: {name}"))
                    pgn.flush()
                    write_json(output / f"{name}-{spec.name}.json", match)
                    rows.extend(match["episodes"])
                matches[name] = {"opponent": "frozen heuristic MCTS", "summary": summarize_games(rows),
                    "by_challenge": {spec.name: summarize_games([r for r in rows if r["challenge"] == spec.name]) for spec in specs},
                    "episodes": rows}
        planned = len(specs) * args.games_per_challenge
        complete = len(matches) == (5 if learned_values else 4) and all(len(m["episodes"]) == planned and
            not any(r["reason"] == "run_stop_requested" for r in m["episodes"]) for m in matches.values())
        report = {"matches": matches, "evaluation_complete": complete, "planned_games_per_configuration": planned,
                  **({"dataset_schedule": manifest, "dataset_split": split} if registry_eval else {}),
                  "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  "initial_checkpoint_sha256": sha256(run / "initial.pt"), "final_checkpoint_sha256": sha256(run / "final.pt"),
                  "candidate_checkpoint": str(checkpoint), "candidate_checkpoint_sha256": sha256(checkpoint),
                  "evaluation_role": "exploratory saved-checkpoint comparison" if alternate else "predeclared endpoint evaluation",
                  "scope": "Standard starting-board games under the saved reviewed rules plus standard chess; repeated seeded play, not unseen challenge generalization or Elo",
                  "value_search_weights": ({"parent-mcts": parent.value_neural_weight,
                      "trained-mcts": trained.value_neural_weight, "trained-mcts-heuristic": 0.} if learned_values else None),
                  "devices": devices, "search": asdict(config),
                  "exploration": {"novelty_weight": 0., "novelty_memory": None, "scope": "all evaluation players"}}
        write_json(output / "results.json", report)
        lines = ["# Full-game challenge results", "",
                 f"Candidate checkpoint: `{checkpoint.name}` (SHA256 `{sha256(checkpoint)}`).",
                 "Rows labeled trained refer to this candidate; parent rows use initial.pt.",
                 "Exploratory checkpoint comparison on fresh seeds; candidate was selected using development metrics." if alternate else
                 "Predeclared endpoint comparison.", "",
                 f"Evaluation complete: {complete}. Every game starts from the standard 32-piece board.", "",
                 "All configurations face the same frozen heuristic-MCTS opponent with matched seeds and budgets.",
                 "Cutoffs are unresolved attempts. Rule masks enforce compliance; these results measure playing choices within the masks.", "",
                 "| Configuration | Challenge | Attempts | Wins | Draws | Losses | Cutoffs |",
                 "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for name, match in matches.items():
            for challenge, counts in match["by_challenge"].items():
                lines.append(f"| {name} | {challenge} | {counts['games']} | {counts['wins']} | {counts['draws']} | {counts['losses']} | {counts['truncated']} |")
        lines += ["", "This is one training seed on fixed challenges plus standard chess. It is not an Elo estimate or evidence of general challenge understanding.",
                  "Compare policy-only and MCTS performance separately; neither lower training loss nor larger search Q establishes improved chess strength."]
        (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    export_report(run, plot_output, evaluations=(output / "results.json",), include_default_evaluation=False)
    print("Saved full-game evaluation:", output / "results.json", flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    preparation = sub.add_parser("prepare")
    preparation.add_argument("--registry", type=Path, default=Path("data/registry"))
    preparation.add_argument("--output", type=Path, default=DEFAULT_MANIFEST)
    preparation.add_argument("--exclude-uncontrollable", action="store_true")
    training = sub.add_parser("train")
    selection = training.add_mutually_exclusive_group()
    selection.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    selection.add_argument("--dataset", action="append", help="Registered release name or ID; repeat to combine")
    training.add_argument("--parent", type=Path, required=True)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--iterations", type=int, default=-1)
    training.add_argument("--games-per-iteration", type=int, default=2)
    training.add_argument("--game-workers", type=int, default=1,
                          help="Concurrent spawned game processes; frozen weights per round, one CPU thread per worker")
    training.add_argument("--epochs", type=int, default=2)
    training.add_argument("--learning-rate", type=float, default=.0001)
    training.add_argument("--batch-size", type=int, default=128)
    training.add_argument("--replay-size", type=int, default=10000)
    training.add_argument("--checkpoint-seconds", type=float, default=3600)
    training.add_argument("--export-plots", action="store_true")
    training.add_argument("--learn-value", action="store_true", help="Train completed-game values with held-out development gating of the search blend")
    training.add_argument("--value-loss-weight", type=float, default=1.)
    training.add_argument("--value-blend-cap", type=float, default=.25)
    training.add_argument("--value-validation-games", type=int, default=4, help="Frozen development attempts per condition, even; cutoffs receive no labels")
    training.add_argument("--value-validation-seconds", type=float, default=3600)
    training.add_argument("--value-validation-game-seconds", type=float, default=120)
    training.add_argument("--value-validation-seed", type=int, default=2027111902)
    training.add_argument("--value-min-train-games", type=int, default=24)
    training.add_argument("--value-min-dev-games", type=int, default=12)
    training.add_argument("--novelty-weight", type=float, default=0.,
                          help="Initial training-only count-based novelty weight in [0,.25]; linearly decays by wall time; 0 disables")
    training.add_argument("--auxiliary-tasks", type=Path, default=DEFAULT_AUXILIARY)
    training.add_argument("--auxiliary-fraction", type=float, default=.2,
                          help="Fraction of policy loss assigned to audited training-only proof replay; 0 disables")
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("--dataset", action="append", help="Registered release name or ID; defaults to the saved schedule")
    evaluation.add_argument("--split", choices=SPLITS, help="Registered split to evaluate (default: test)")
    evaluation.add_argument("--run", type=Path, required=True)
    evaluation.add_argument("--checkpoint", type=Path, help="Candidate checkpoint, relative to --run or absolute; default final.pt")
    evaluation.add_argument("--output", type=Path, help="New evaluation directory; required for alternate checkpoints; plots saved inside it")
    evaluation.add_argument("--games-per-challenge", type=int, default=6)
    for command in (training, evaluation):
        command.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
        command.add_argument("--device", default="cuda")
        command.add_argument("--threads", type=int, default=2)
        command.add_argument("--seconds", type=float, default=79200)
        command.add_argument("--seed", type=int, default=2026111902 if command is training else None)
        command.add_argument("--simulations", type=int, default=32)
        command.add_argument("--search-depth", type=int, default=64)
        command.add_argument("--max-plies", type=int, default=400)
        command.add_argument("--game-seconds", type=float, default=900 if command is training else 300)
        command.add_argument("--move-seconds", type=float, help="Soft per-move ceiling; evaluation otherwise inherits saved settings")
        rollouts = command.add_mutually_exclusive_group()
        rollouts.add_argument("--rollout-policy", choices=ROLLOUT_POLICIES, action="append")
        rollouts.add_argument("--no-rollouts", action="store_true", help="Disable optional rollouts (training default); evaluation otherwise inherits training settings")
        command.add_argument("--rollout-depth", type=int)
        command.add_argument("--rollout-candidates", type=int)
        command.add_argument("--rollout-weight", type=float)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare(args.registry, args.output, exclude_uncontrollable=args.exclude_uncontrollable)
        return 0
    if args.move_seconds is not None and (not math.isfinite(args.move_seconds) or args.move_seconds < 0):
        parser.error("--move-seconds must be finite and nonnegative")
    for key in ("seconds", "game_seconds", "max_plies", "simulations", "search_depth", "threads"):
        if not math.isfinite(getattr(args, key)) or getattr(args, key) <= 0:
            parser.error(f"--{key.replace('_', '-')} must be positive and finite")
    if args.command == "train":
        if args.learn_value and args.manifest == DEFAULT_MANIFEST:
            args.manifest = DEFAULT_VALUE_MANIFEST
        if not math.isfinite(args.value_blend_cap) or not 0 < args.value_blend_cap <= .25:
            parser.error("--value-blend-cap must be in (0,.25]")
        if args.value_validation_games < 2 or args.value_validation_games % 2:
            parser.error("--value-validation-games must be even and >=2")
        if not math.isfinite(args.novelty_weight) or not 0 <= args.novelty_weight <= .25:
            parser.error("--novelty-weight must be finite and in [0,.25]")
        if args.game_workers < 1:
            parser.error("--game-workers must be positive")
        if args.game_workers > 1 and args.novelty_weight:
            parser.error("Parallel games require --novelty-weight 0; shared novelty counts are sequential")
        if not math.isfinite(args.auxiliary_fraction) or not 0 <= args.auxiliary_fraction < 1:
            parser.error("--auxiliary-fraction must be finite and in [0,1)")
        if args.iterations != -1 and args.iterations < 1:
            parser.error("--iterations must be positive or -1 for the time budget")
        for key in ("games_per_iteration", "epochs", "learning_rate", "batch_size", "replay_size", "checkpoint_seconds",
                    "value_loss_weight", "value_validation_seconds", "value_validation_game_seconds", "value_min_train_games", "value_min_dev_games"):
            if not math.isfinite(getattr(args, key)) or getattr(args, key) <= 0:
                parser.error(f"--{key.replace('_', '-')} must be positive and finite")
        train(args)
    else:
        if args.games_per_challenge < 2 or args.games_per_challenge % 2:
            parser.error("--games-per-challenge must be even and >=2")
        evaluate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
