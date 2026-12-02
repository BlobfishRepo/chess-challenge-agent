"""Bounded search-imitation/self-play training with explicit truncation handling."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from collections import Counter
from copy import deepcopy
import json
import hashlib
from pathlib import Path
import random
import subprocess
from time import perf_counter

import chess
import numpy as np
import torch
from torch.nn import functional as F

from chess_app.core import ChessGame
from chess_app.grammar.serializer import challenge_text
from chess_app.mcts_training.io import suite_fingerprint, write_json
from chess_app.mcts_training.network import (NeuralEvaluator, PolicyValueNet, load_checkpoint,
                                    save_checkpoint, tensor_batch, KnowledgePolicyValueNet, combine_knowledge,
                                    SpatialKnowledgePolicyValueNet, LearnedValuePolicyValueNet, enable_learned_value,
                                    value_evaluator_name, value_neural_weight, with_value_blend)
from chess_app.mcts_training.search import HeuristicEvaluator, MCTSAgent, SearchConfig, config_from_args
from chess_app.mcts_training.exploration import NoveltyMemory, rule_progress, subgoal_status
from chess_app.mcts_training.state import terminal_value
from chess_app.rl.encoding import ACTION_COUNT, encode_move
from chess_app.rl.mate_positions import generate_suite, load_suite, write_suite
from chess_app.rl.observations import encode_observation


@dataclass
class Sample:
    observation: dict[str, np.ndarray]
    actions: list[int]
    probabilities: list[float]
    value: float | None
    base_policy: list[float] | None = None
    base_value: float = 0.0
    move_features: np.ndarray | None = None
    target_kind: str = "terminal_outcome"
    move_squares: np.ndarray | None = None
    actor_info: dict | None = None


def collect_game(game: ChessGame, agent: MCTSAgent, *, max_plies: int, seed: int,
                 exploration_plies: int = 20, max_seconds: float = 60.0,
                 progress: bool = False, forbidden_groups: set[str] | None = None,
                 knowledge: bool = False, keep_cutoff_policy: bool = False,
                 stop_requested=None, behavior_policy=None) -> tuple[list[Sample], dict]:
    if game.is_over:
        raise ValueError("training position is already terminal")
    pending = []
    moves = list(game.snapshot().history)
    trace = []
    reward_trace = []
    reward_color = game.challenged_color if game.challenged_color is not None else game.board.turn
    rollout_totals = Counter()
    if agent.novelty is not None:
        agent.novelty.observe(game)
    started = perf_counter()
    cutoff = "ply_limit"
    for ply in range(max_plies):
        if stop_requested is not None and stop_requested():
            cutoff = "run_stop_requested"
            break
        if perf_counter() - started >= max_seconds:
            cutoff = "wall_time_limit"
            break
        if forbidden_groups:
            from chess_app.rl.mate_positions import symmetry_group

            if symmetry_group(game.board) in forbidden_groups:
                cutoff = "held_out_overlap"
                break
        state = game.snapshot()
        previous_progress = rule_progress(game)
        result = agent.search(game, temperature=1.0 if ply < exploration_plies else 0.0,
                              add_noise=ply < exploration_plies)
        played_move, actor_info = ((result.move, None) if behavior_policy is None else
                                  behavior_policy(game, result))
        actions = [encode_move(chess.Move.from_uci(move)) for move in result.policy]
        sample = Sample(encode_observation(state), actions, list(result.policy.values()), 0.0)
        sample.actor_info = actor_info
        if knowledge:
            from chess_app.mcts_training.knowledge import knowledge_inputs

            sample.base_policy, sample.base_value, sample.move_features = knowledge_inputs(game, tuple(result.policy))
        pending.append((sample, state.turn))
        trace.append({"initial_fen": state.initial_fen, "history": list(state.history),
                      "completed_simulations": result.simulations if hasattr(result, "simulations") else None,
                      "turn": state.turn, "policy": result.policy, "search_seconds": result.seconds,
                      "root_search_value": result.value,
                      "selected_search_q": result.diagnostics.get("selected_q")})
        if actor_info is not None:
            trace[-1]['actor_behavior'] = actor_info
        rollout_totals.update({key: value for key, value in result.diagnostics.items() if key != "selected_shaping"})
        outcome = game.submit_move(played_move)
        moves.append(played_move)
        if not outcome.committed:
            raise RuntimeError("search selected a masked move")
        novelty = (agent.novelty.observe(game) if agent.novelty is not None else 0.)
        novelty = novelty if state.turn == game.challenged_color else 0.
        current_progress = rule_progress(game)
        # Last RM transition rewards are monitor diagnostics, not extra terminal
        # rewards. Log them explicitly instead of silently summing objectives.
        reward_trace.append({"progress": current_progress,
                             "progress_change": current_progress - previous_progress,
                             "rm_transition_reward": sum(item.reward for item in game._monitor.progress),
                             "novelty_bonus": agent.novelty_weight * novelty,
                             "shaping_advice": (result.diagnostics.get("selected_shaping", 0.)
                                                if state.turn == reward_color else 0.)})
        trace[-1]["reward_diagnostics"] = reward_trace[-1]
        if game.is_over:
            break
        if progress and (ply + 1) % 20 == 0:
            print(f"  {ply + 1} plies; {perf_counter() - started:.1f}s; "
                  f"last search {result.seconds:.2f}s", flush=True)
    # A cutoff is not a draw or loss. The optional policy-only path keeps MCTS
    # visit targets, with no outcome target, for the full-game policy trainer.
    # The generic joint policy/value trainer retains its discard default.
    samples = ([replace(sample, value=terminal_value(game, color))
                for sample, color in pending] if game.is_over else [])
    if not game.is_over and keep_cutoff_policy:
        samples = [replace(sample, value=None, target_kind="search_policy_only")
                   for sample, _ in pending]
    for row, sample in zip(trace, samples):
        if sample.value is not None:
            row["value_target"] = sample.value
    reward_diagnostics = {
        "terminal_return": terminal_value(game, reward_color) if game.is_over else None,
        "perspective": "challenged player, or starting player when no challenge owner",
        "rm_transition_reward": sum(row["rm_transition_reward"] for row in reward_trace),
        "progress_final": rule_progress(game),
        "progress_gain": sum(max(0., row["progress_change"]) for row in reward_trace),
        "novelty_bonus": sum(row["novelty_bonus"] for row in reward_trace),
        "novelty_weight": agent.novelty_weight,
        "shaping_return": sum(row["shaping_advice"] for row in reward_trace),
        **subgoal_status(game),
        **dict(rollout_totals),
    }
    return samples, {
        "seed": seed, "initial_fen": game.snapshot().initial_fen,
        "challenged_color": game.challenged_color, "moves": moves,
        "outcome": "completed" if game.is_over else "truncated",
        "cutoff": None if game.is_over else cutoff,
        "winner": None if game.result is None else game.result.winner,
        "reason": None if game.result is None else game.result.reason.value,
        "samples": len(samples), "discarded_samples": len(pending) - len(samples),
        "policy_only_samples": sum(sample.target_kind == "search_policy_only" for sample in samples),
        "seconds": perf_counter() - started, "trace": trace,
        "reward_diagnostics": reward_diagnostics,
    }


def sample_predictions(model, batch, device):
    observations = tensor_batch([sample.observation for sample in batch], device)
    knowledge = isinstance(model, KnowledgePolicyValueNet)
    if knowledge:
        if any(sample.base_policy is None or sample.move_features is None for sample in batch):
            raise ValueError("residual training requires fixed heuristic inputs")
        size = max(len(sample.actions) for sample in batch)
        features = np.zeros((len(batch), size, 16), dtype=np.float32)
        base = np.zeros((len(batch), size), dtype=np.float32)
        for row, sample in enumerate(batch):
            features[row, :len(sample.actions)] = sample.move_features
            base[row, :len(sample.actions)] = sample.base_policy
        inputs = [observations, torch.as_tensor(features, device=device)]
        if isinstance(model, SpatialKnowledgePolicyValueNet):
            from chess_app.rl.encoding import decode_action

            squares = np.zeros((len(batch), size, 2), dtype=np.int64)
            for row, sample in enumerate(batch):
                if sample.move_squares is None:
                    board = chess.Board.empty()
                    board.turn = bool(sample.observation["metadata"][0])
                    sample.move_squares = np.asarray([(move.from_square, move.to_square)
                                                     for move in (decode_action(action, board) for action in sample.actions)], dtype=np.int64)
                squares[row, :len(sample.actions)] = sample.move_squares
            inputs.append(torch.as_tensor(squares, device=device))
        corrections, value_correction = model(*inputs)
        logits, values = combine_knowledge(model, corrections, value_correction,
                                           torch.as_tensor(base, device=device),
                                           torch.tensor([sample.base_value for sample in batch], device=device))
    else:
        logits, values = model(observations)
    mask = torch.zeros_like(logits, dtype=torch.bool)
    target = torch.zeros_like(logits)
    for row, sample in enumerate(batch):
        indices = list(range(len(sample.actions))) if knowledge else sample.actions
        mask[row, indices] = True
        target[row, indices] = torch.tensor(sample.probabilities, device=device)
    return logits, values, mask, target


def optimize(model, optimizer, samples: list[Sample], *, epochs: int, batch_size: int,
             device: str, rng: random.Random) -> dict:
    if not samples:
        return {"updates": 0, "policy_loss": None, "value_loss": None}
    if any(sample.value is None for sample in samples):
        raise ValueError("Joint policy/value optimization requires outcome targets; use the policy-only trainer for cutoffs")
    totals = np.zeros(3, dtype=np.float64)
    updates = 0
    observations = 0
    model.train()
    indices = list(range(len(samples)))
    for _ in range(epochs):
        rng.shuffle(indices)
        for offset in range(0, len(indices), batch_size):
            batch = [samples[index] for index in indices[offset:offset + batch_size]]
            logits, values, mask, target = sample_predictions(model, batch, device)
            log_probabilities = logits.masked_fill(~mask, -1e9).log_softmax(1)
            policy_loss = -(target * log_probabilities).sum(1).mean()
            target_entropy = -(target * target.clamp_min(1e-30).log()).sum(1).mean()
            value_loss = F.mse_loss(values, torch.tensor([sample.value for sample in batch], device=device))
            loss = policy_loss + value_loss
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            totals += np.asarray((policy_loss.item(), value_loss.item(), target_entropy.item())) * len(batch)
            observations += len(batch)
            updates += 1
    means = totals / observations
    return {"updates": updates, "policy_loss": float(means[0]), "value_loss": float(means[1]),
            "target_entropy": float(means[2]), "policy_kl": float(max(0, means[0] - means[2])),
            "observations": observations, "aggregation": "position-weighted across epochs"}


def run_training(args, challenges) -> dict:
    from chess_app.mcts_training.validation import evaluate_mates

    run_started = perf_counter()

    training_plots = getattr(args, "training_plots", False)
    if training_plots:
        from chess_app.mcts_training.reporting import plotting_available

        plotting_available()

    inference_device = getattr(args, "inference_device", None) or args.device
    if any(device.startswith("cuda") for device in (args.device, inference_device)) and not torch.cuda.is_available():
        raise ValueError("CUDA requested, but this PyTorch installation has no available CUDA device")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    suite_path = args.suite
    if args.resume and suite_path is None:
        suite_path = args.resume.parent / "positions.json"
        if not suite_path.is_file():
            raise ValueError("resume requires --suite or positions.json beside the checkpoint")
    suite = load_suite(suite_path) if suite_path else generate_suite(args.mate_positions, args.dataset_seed)
    suite_hash = suite_fingerprint(suite)
    short_tasks = ()
    if args.curriculum == "short":
        from chess_app.mcts_training.short_tasks import generate_short_tasks

        if args.fen or any(challenge.challenge.rules for challenge in challenges):
            raise ValueError("short curriculum supplies its own starts/rules; omit --fen and custom challenges")
        if args.max_plies < 4:
            raise ValueError("short curriculum requires max-plies >=4 to resolve its temporal objectives")
        short_tasks = generate_short_tasks(suite)
    config = config_from_args(args)
    novelty_weight = getattr(args, "novelty_weight", 0.)
    if not np.isfinite(novelty_weight) or not 0 <= novelty_weight <= .25:
        raise ValueError("novelty-weight must be finite and in [0,.25]")
    novelty_memory = NoveltyMemory() if novelty_weight else None
    if args.resume:
        model, checkpoint = load_checkpoint(args.resume, device=args.device)
        if checkpoint.get("metadata", {}).get("suite_sha256") != suite_hash:
            raise ValueError("resume suite differs from checkpoint provenance; preserve its original train/validation split")
    else:
        model_type = SpatialKnowledgePolicyValueNet if getattr(args, "knowledge_residual", False) else PolicyValueNet
        model, checkpoint = model_type().to(args.device), {}
    if getattr(args, "knowledge_residual", False) and not isinstance(model, KnowledgePolicyValueNet):
        raise ValueError("knowledge-residual cannot reinterpret an existing plain neural checkpoint")
    activating_value = False
    if getattr(args, "learn_value", False):
        activating_value = not isinstance(model, LearnedValuePolicyValueNet)
        if activating_value and (not args.value_replay or args.value_warmup_epochs < 1):
            raise ValueError("enabling neural values requires --value-replay experience.jsonl and positive warm-up epochs")
        model = enable_learned_value(model)
    if getattr(args, "value_neural_weight", None) is not None:
        model = with_value_blend(model, args.value_neural_weight)
    fixed_policy = None
    if getattr(args, "policy_validation", None):
        from chess_app.mcts_training.research import FixedPolicyValidation

        if not isinstance(model, KnowledgePolicyValueNet):
            raise ValueError("fixed teacher policy validation requires a knowledge-policy checkpoint")
        if getattr(args, "value_replay", None) and args.value_warmup_epochs:
            raise ValueError("fixed policy validation cannot audit value warm-up; omit warm-up for this research profile")
        fixed_policy = FixedPolicyValidation(args.policy_validation, suite_hash)
    eval_every = getattr(args, "checkpoint_eval_every", 0)
    registry_schedule = getattr(args, "registry_schedule", None)
    benchmark_challenges = challenges
    frozen_parent = None
    if eval_every:
        if args.resume is None:
            raise ValueError("checkpoint benchmarks require --resume for a frozen parent")
        if registry_schedule and args.checkpoint_challenge_games:
            from chess_app.mcts_training.datasets import split_specs
            benchmark_challenges = split_specs(registry_schedule, "validation")
        if args.checkpoint_challenge_games and args.checkpoint_challenge_games < 2 * len(benchmark_challenges):
            raise ValueError("checkpoint-challenge-games needs at least one color pair per selected preset")
        frozen_model, _ = load_checkpoint(args.resume, device=inference_device)
        frozen_parent = NeuralEvaluator(frozen_model, device=inference_device)
    value_examples, value_replay_metadata = [], None
    if getattr(args, "value_replay", None) and args.value_warmup_epochs > 0:
        from chess_app.mcts_training.value_learning import load_value_replay

        value_examples, value_replay_metadata = load_value_replay(
            args.value_replay, forbidden_groups={position.group for position in suite.test},
            max_samples=args.replay_size)
    teacher_path = None if registry_schedule else (
        getattr(args, "teacher_replay", None) or checkpoint.get("metadata", {}).get("teacher_replay"))
    teacher_samples = []
    if teacher_path:
        from chess_app.mcts_training.pretrain import load_corpus

        if not isinstance(model, KnowledgePolicyValueNet):
            raise ValueError("teacher replay requires a residual knowledge checkpoint")
        teacher_samples, _, corpus_metadata = load_corpus(Path(teacher_path))
        if corpus_metadata["suite_sha256"] != suite_hash:
            raise ValueError("teacher corpus differs from checkpoint suite")
        if fixed_policy:
            teacher_samples = fixed_policy.exclude_reserved(teacher_samples)
    value_evaluator = value_evaluator_name(model)
    if getattr(args, "require_heuristic_values", False) and value_evaluator != "heuristic":
        raise ValueError("this run requires fixed heuristic position values; resume the v4 policy-only parent")
    checkpoint_metadata = {"suite_sha256": suite_hash, "value_evaluator": value_evaluator,
                           "value_neural_weight": value_neural_weight(model), "search_advice": asdict(config)}
    if registry_schedule:
        checkpoint_metadata["registry_schedule"] = registry_schedule
    if args.resume:
        checkpoint_metadata["parent_checkpoint"] = str(args.resume.resolve())
    if teacher_path:
        checkpoint_metadata["teacher_replay"] = str(Path(teacher_path).resolve())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    if "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = args.learning_rate

    def neural_evaluator():
        # Keep optimization on its selected device. Sequential tree searches
        # can use a synchronized inference copy without moving optimizer tensors.
        inference_model = model if inference_device == args.device else deepcopy(model).to(inference_device)
        return NeuralEvaluator(inference_model, device=inference_device)
    for challenge in challenges:
        for color in (chess.WHITE, chess.BLACK):
            if ChessGame(challenge.challenge, color, args.fen).is_over:
                raise ValueError(f"{challenge.name} has no initial decision for {chess.COLOR_NAMES[color]}")
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    write_suite(output / "positions.json", suite)
    if short_tasks:
        write_json(output / "short_tasks.json", {
            "schema_version": 1, "training_only": True, "source_suite_sha256": suite_hash,
            "tasks": [asdict(task) for task in short_tasks],
            "held_out_overlap": "Drop any episode reaching a held-out mate-position symmetry group.",
        })
    configuration = {"arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                     "search": asdict(config), "torch": str(torch.__version__),
                     "suite_sha256": suite_hash, "suite_source": str(suite_path) if suite_path else "generated",
                     "short_task_count": len(short_tasks),
                     "short_task_grammars": sorted({task.grammar for task in short_tasks}),
                     "challenges": [{"name": item.name, "text": item.text} for item in challenges],
                     "value_perspective": "side_to_move", "reward": "terminal outcome targets only; optional root search advice",
                     "supervision": "Self-play uses actual terminal results; retained teacher values are separately labelled search estimates.",
                     "truncation": "discard unfinished games; never label as draws",
                     "resume": "weights/optimizer restored; replay and RNG start fresh",
                     "devices": {"optimization": args.device, "inference": inference_device},
                     "teacher_replay_samples": len(teacher_samples),
                     "teacher_replay": str(teacher_path) if teacher_path else None,
                     "value_evaluator": value_evaluator,
                     "value_neural_weight": value_neural_weight(model),
                     "value_loss_prediction": ("unblended neural value" if isinstance(model, LearnedValuePolicyValueNet)
                                               else "model value"),
                     "blend_schedule": "fixed per run; change only after separate playing comparisons",
                     "value_learning_enabled": value_evaluator != "heuristic",
                     "value_replay": value_replay_metadata,
                     "validation_role": "development validation; not an untouched final test"}
    configuration["exploration"] = {
        "novelty_weight": novelty_weight, "novelty_capacity": 50000,
        "novelty_decay": "linear across training iterations; final iteration zero (single iteration keeps initial weight)",
        "novelty_counts": "real training states only; clocks ignored; numeric rule literals abstracted; not restored on resume",
        "evaluation": "novelty disabled; root rollouts/progress flags apply to both frozen opponents and candidate",
        "reward_path": "rollout estimates/progress/novelty adjust root priors, then MCTS visits supervise policy",
        "terminal_targets": "+1/0/-1 unchanged; cutoffs have no terminal target; no learned value head required",
        "rm_rewards": "raw monitor transition rewards are logged, not added to outcomes",
        "progress_advice": "bounded potential difference on nonterminal rollouts; no policy-invariance claim",
        "shaping_return": "sum of selected-move mean clipped-rollout-score shaping contributions on challenged-player turns; separate from task return",
        "subgoal_completion": "achieved sequence stages, prerequisites and one-time objectives / applicable total; safety-only tasks have no denominator",
    }
    configuration["fixed_policy_validation"] = fixed_policy.metadata if fixed_policy else None
    configuration["checkpoint_benchmark"] = ({"every": eval_every, "games": args.checkpoint_eval_games,
        "challenge_games": args.checkpoint_challenge_games, "seed": args.checkpoint_eval_seed,
        "max_game_seconds": args.checkpoint_eval_seconds,
        "opponents": ["frozen starting parent", "heuristic MCTS"],
        "initial_and_final": True} if eval_every else None)
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                  check=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
    configuration["code_revision"] = revision
    configuration["loss_aggregation"] = "position-weighted across epochs; self-play and teacher replay combined"
    if teacher_path:
        with Path(teacher_path).open("rb") as stream:
            configuration["teacher_replay_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    if args.resume:
        with args.resume.open("rb") as stream:
            configuration["parent_checkpoint_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    write_json(output / "configuration.json", configuration)
    print(f"Value evaluator: {value_evaluator}; value learning "
          f"{'enabled' if value_evaluator != 'heuristic' else 'disabled'}", flush=True)
    if value_evaluator == "blended":
        weight = value_neural_weight(model)
        print(f"Search value: {1 - weight:.0%} heuristic + {weight:.0%} neural; "
              "value loss trains the unblended neural prediction", flush=True)
    value_warmup = None
    if value_examples:
        from chess_app.mcts_training.value_learning import warmup_value

        value_warmup = warmup_value(model, value_examples, epochs=args.value_warmup_epochs,
                                   batch_size=args.batch_size, learning_rate=args.learning_rate,
                                   device=args.device, seed=args.seed)
        value_warmup = {**value_warmup, "replay": value_replay_metadata}
        write_json(output / "value-warmup.json", value_warmup)
        checkpoint_metadata["value_warmup"] = value_warmup
    if activating_value or value_warmup:
        # Preserve policy optimizer history, but discard moments for the old or
        # separately calibrated value head before joint policy/value learning.
        for parameter in model.value.parameters():
            optimizer.state.pop(parameter, None)
    del value_examples
    save_checkpoint(output / "initial.pt", model, metadata=checkpoint_metadata)
    baseline = evaluate_mates(neural_evaluator(), suite.test)
    write_json(output / "initial_validation.json", baseline)
    if fixed_policy:
        write_json(output / "policy_validation_initial.json",
                   fixed_policy.measure(model, device=args.device, batch_size=args.batch_size))

    def benchmark_checkpoint(iteration):
        from chess_app.mcts_training.research import checkpoint_benchmark

        return checkpoint_benchmark(neural_evaluator(), frozen_parent, config, benchmark_challenges,
            output=output / "benchmarks" / f"iteration-{iteration:04d}", iteration=iteration,
            games=args.checkpoint_eval_games, challenge_games=args.checkpoint_challenge_games,
            seed=args.checkpoint_eval_seed, max_plies=args.max_plies,
            max_seconds=args.checkpoint_eval_seconds)

    if eval_every:
        print("Running the initial frozen-opponent benchmark before self-play training", flush=True)
        benchmark_checkpoint(0)
    replay: list[Sample] = []
    iterations = []
    full_games = 0
    targets = Counter()
    started = run_started
    try:
        with (output / "experience.jsonl").open("x", encoding="utf-8") as experience:
            for iteration in range(args.iterations):
                teacher = iteration < args.bootstrap_iterations
                evaluator = HeuristicEvaluator() if teacher else neural_evaluator()
                episodes = []
                reserved_exclusions = 0
                for index in range(args.games_per_iteration):
                    game_seed = args.seed + iteration * args.games_per_iteration + index
                    decayed_novelty = novelty_weight * (1 - iteration / max(1, args.iterations - 1))
                    agent = MCTSAgent(config, evaluator, seed=game_seed,
                                      novelty=novelty_memory, novelty_weight=decayed_novelty)
                    use_mate = args.curriculum == "mates" or (args.curriculum == "mixed" and index % 4 != 3)
                    if short_tasks:
                        task = short_tasks[(iteration * args.games_per_iteration + index) % len(short_tasks)]
                        game, name = task.game(), task.name
                        task_type = "short_endgame"
                    elif use_mate:
                        position = rng.choice(suite.train)
                        game = ChessGame("CHALLENGE()", chess.Board(position.fen).turn, position.fen)
                        name = "standard_mate_curriculum"
                        task_type = "mate_in_one"
                    else:
                        challenge = challenges[full_games % len(challenges)]
                        full_games += 1
                        game = ChessGame(challenge.challenge, bool(rng.getrandbits(1)), args.fen)
                        name = challenge.name
                        task_type = "full_game"
                    samples, record = collect_game(game, agent, max_plies=args.max_plies, seed=game_seed,
                                                   max_seconds=args.max_game_seconds, progress=True,
                                                   forbidden_groups={p.group for p in suite.test},
                                                   knowledge=isinstance(model, KnowledgePolicyValueNet))
                    record.update(iteration=iteration + 1, challenge=name,
                                  task_type=task_type,
                                  grammar=challenge_text(game.challenge),
                                  source="heuristic_mcts" if teacher else "neural_mcts")
                    original_sample_count = len(samples)
                    if fixed_policy:
                        retained = fixed_policy.exclude_reserved(samples)
                        reserved_exclusions += len(samples) - len(retained)
                        samples = retained
                    game_targets = Counter(sample.value for sample in samples)
                    record["retained_training_samples"] = len(samples)
                    record["reserved_training_exclusions"] = original_sample_count - len(samples)
                    record["training_value_targets"] = {"win": game_targets[1.], "draw": game_targets[0.], "loss": game_targets[-1.]}
                    experience.write(json.dumps(record, allow_nan=False) + "\n")
                    experience.flush()
                    replay.extend(samples)
                    targets.update(sample.value for sample in samples)
                    replay = replay[-args.replay_size:]
                    episodes.append({key: value for key, value in record.items() if key != "trace"})
                    print(f"iteration {iteration + 1} game {index + 1}/{args.games_per_iteration}: "
                          f"{name} {record['outcome']} ({len(record['moves'])} plies)", flush=True)
                training_samples = replay + (rng.choices(teacher_samples, k=max(len(teacher_samples), len(replay) // 3))
                                             if teacher_samples else [])
                optimization_started = perf_counter()
                losses = optimize(model, optimizer, training_samples, epochs=args.epochs, batch_size=args.batch_size,
                                  device=args.device, rng=rng)
                optimization_seconds = perf_counter() - optimization_started
                policy_validation = (fixed_policy.measure(model, device=args.device, batch_size=args.batch_size)
                                     if fixed_policy else None)
                validation = evaluate_mates(neural_evaluator(), suite.test)
                record = {"iteration": iteration + 1, "source": "heuristic_mcts" if teacher else "neural_mcts",
                          "replay_samples": len(replay), "losses": losses, "episodes": episodes,
                          "teacher_replay_samples": len(training_samples) - len(replay),
                          "policy_validation": policy_validation,
                          "reserved_self_play_exclusions": reserved_exclusions,
                          "phase_seconds": {"self_play": sum(episode["seconds"] for episode in episodes),
                                            "optimization": optimization_seconds,
                                            "mate_validation": validation["seconds"]},
                          "policy_only_validation": validation, "elapsed_seconds": perf_counter() - started}
                iterations.append(record)
                save_checkpoint(output / f"iteration-{iteration + 1:04d}.pt", model, optimizer=optimizer,
                                metadata={**checkpoint_metadata, "iteration": iteration + 1, "seed": args.seed})
                if eval_every and ((iteration + 1) % eval_every == 0 or iteration + 1 == args.iterations):
                    benchmark_checkpoint(iteration + 1)
                record["elapsed_seconds"] = perf_counter() - started
                write_json(output / f"iteration-{iteration + 1:04d}.json", record)
                if policy_validation:
                    print(f"Fixed teacher policy CE: train-reference={policy_validation['training_reference']['cross_entropy']:.6f}; "
                          f"development-validation={policy_validation['validation']['cross_entropy']:.6f}; "
                          f"reserved self-play positions excluded={reserved_exclusions}", flush=True)
                if training_plots:
                    from chess_app.mcts_training.reporting import export_report

                    try:
                        report_path = output / "plots" / f"iteration-{iteration + 1:04d}"
                        export_report(output, report_path, individual=False)
                        print(f"Training figures: {report_path / 'index.html'}", flush=True)
                    except Exception as error:
                        # A visualization failure must not lose a saved training checkpoint.
                        print(f"Figure export failed (checkpoint saved): {error}", flush=True)
                print(f"policy-only held-out mate accuracy: {validation['accuracy']:.1%}; "
                      f"updates {losses['updates']}", flush=True)
                value_label = "fixed heuristic value MSE" if value_evaluator == "heuristic" else "value loss"
                print(f"training policy loss: {losses['policy_loss']}; {value_label}: {losses['value_loss']}; "
                      f"value evaluator: {value_evaluator}", flush=True)
    except KeyboardInterrupt:
        save_checkpoint(output / "interrupted.pt", model, optimizer=optimizer, metadata=checkpoint_metadata)
        if training_plots and iterations:
            from chess_app.mcts_training.reporting import export_report

            try:
                report_path = output / "plots" / "interrupted"
                export_report(output, report_path)
                print(f"Interrupted-run figures (completed reports only): {report_path / 'index.html'}", flush=True)
            except Exception as error:
                print(f"Interrupted figure export failed (checkpoint saved): {error}", flush=True)
        raise
    games = [game for row in iterations for game in row["episodes"]]
    full_completed = sum(game["outcome"] == "completed" and game["task_type"] == "full_game"
                         for game in games)
    short_completed = sum(game["outcome"] == "completed" and game["task_type"] == "short_endgame" for game in games)
    limitations = []
    if not full_completed:
        limitations.append("No full starting-position games finished; full-game chess strength remains unvalidated.")
    if not targets[-1.0]:
        limitations.append("No losing-state value targets were observed; value learning lacks negative examples.")
    summary = {"initial_policy_only": baseline,
               "final_policy_only": evaluate_mates(neural_evaluator(), suite.test),
               "iterations": len(iterations), "optimizer_updates": sum(row["losses"]["updates"] for row in iterations),
               "value_evaluator": value_evaluator, "value_learning_enabled": value_evaluator != "heuristic",
               "value_neural_weight": value_neural_weight(model),
               "value_warmup_updates": value_warmup["updates"] if value_warmup else 0,
               "completed_games": sum(game["outcome"] == "completed" for row in iterations for game in row["episodes"]),
               "truncated_games": sum(game["outcome"] == "truncated" for row in iterations for game in row["episodes"]),
               "training_signal": {"completed_full_games": full_completed,
                                   "completed_short_games": short_completed,
                                   "value_targets": {"win": targets[1.0], "draw": targets[0.0], "loss": targets[-1.0]},
                                   "limitations": limitations},
               "seconds": perf_counter() - started, "playing_strength_validated": False,
               "next_step": "Run validate; a training run does not establish good chess strength."}
    write_json(output / "summary.json", summary)
    if not summary["optimizer_updates"]:
        raise ValueError("No completed games supplied training targets; no final model was trained. "
                         "Inspect summary.json and use shorter terminal tasks or larger game limits.")
    save_checkpoint(output / "final.pt", model, optimizer=optimizer,
                    metadata={**checkpoint_metadata, "iterations": args.iterations, "seed": args.seed})
    if training_plots:
        try:
            export_report(output, output / "plots" / "final")
        except Exception as error:
            print(f"Final figure export failed (final.pt saved): {error}", flush=True)
    return summary
