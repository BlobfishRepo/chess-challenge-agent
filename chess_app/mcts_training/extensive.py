"""Resumable Core self-play RL with development-only stopping and two search arms."""
import argparse
from collections import Counter
from dataclasses import asdict
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from time import perf_counter

import chess
import torch

from chess_app.mcts_training.datasets import load_datasets, split_specs
from chess_app.mcts_training.extensive_monitor import StopMonitor, fixed_loss, playing_probe, collect_value_cohort
from chess_app.mcts_training.extensive_state import atomic_json, digest, load_state, save_state, source_hashes
from chess_app.mcts_training.full_game import optimize_policy, pgn_text
from chess_app.mcts_training.full_game_value import check_values, retain_value_game
from chess_app.mcts_training.network import (EngineKnowledgePolicyValueNet, load_checkpoint, save_checkpoint,
                                    LearnedValuePolicyValueNet, enable_learned_value, with_value_blend)
from chess_app.mcts_training.parallel_games import GameCollector, GameRequest, freeze_model, restore_model
from chess_app.mcts_training.run_budget import RunBudget
from chess_app.mcts_training.search import SearchConfig
from chess_app.mcts_training.learning_protocol import scoped_dataset, trajectory_digest, learning_evidence
from chess_app.mcts_training.value_feedback import calibrate_values
from chess_app.mcts_training.search_diagnostics import benchmark_search
from chess_app.mcts_training.position_curriculum import load_starts, request as curriculum_request

PROFILE = "full-starting-board-policy-value-v2"
RUNTIME = {"output", "resume", "seconds", "rounds", "device", "game_workers", "threads", "export_plots", "registry", "readiness_only"}


def weighted_schedule(index, specs, fraction=1/3):
    """Color-paired rational quotas; remaining challenge pairs cycle evenly."""
    ordinary = next(spec for spec in specs if not spec.rules)
    challenges = tuple(spec for spec in specs if spec.rules)
    quota = Fraction(str(fraction)).limit_denominator(10000)
    pair = index // 2
    before = pair * quota.numerator // quota.denominator
    after = (pair + 1) * quota.numerator // quota.denominator
    spec = ordinary if after > before or not challenges else challenges[(pair - before) % len(challenges)]
    return spec, index % 2 == 0


def changes(model, initial):
    result = {}
    for prefix, name in (("", "all"), ("move_head.", "policy_head"), ("value.", "value_head")):
        result[name] = math.sqrt(sum((value.detach().cpu() - initial[key]).square().sum().item()
                                    for key, value in model.state_dict().items() if key.startswith(prefix)))
    return result


def validate_seed_ranges(args, conditions):
    intervals = [(args.seed, args.seed + args.max_games),
                 (args.value_validation_seed, args.value_validation_seed + conditions * args.value_validation_games * args.value_validation_attempts),
                 (args.probe_seed, args.probe_seed + conditions * 100),
                 (args.test_seed, args.test_seed + conditions * 10000)]
    if args.value_gate_source == "calibration":
        count = (args.max_games // args.calibration_every_games + 1) * conditions * args.calibration_games * args.calibration_attempts
        intervals.append((args.calibration_seed, args.calibration_seed + count))
    for index, (left, right) in enumerate(intervals):
        for other_left, other_right in intervals[index + 1:]:
            if max(left, other_left) < min(right, other_right):
                raise ValueError("Training, value-development, playing-development and test seed ranges must be disjoint")


def train(args, explicit):
    previous = load_state(args.resume) if args.resume else None
    if previous:
        for key, value in previous["settings"].items():
            current = getattr(args, key)
            if key in explicit and str(current) != str(value):
                raise ValueError(f"Resume cannot change {key}; start a separate experiment")
            setattr(args, key, value)
    else:
        args.dataset = args.dataset or "Core"
        args.variant = args.variant or "mcts"
        if not args.warm_start:
            args.parent = args.parent or "artifacts/mcts/remote-bootstrap-v1/final.pt"
    args.curriculum_manifest = Path(args.curriculum_manifest) if args.curriculum_manifest else None
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items() if key not in RUNTIME}
    starts = load_starts(args.curriculum_manifest) if args.curriculum_manifest else []
    curriculum_hash = hashlib.sha256(args.curriculum_manifest.read_bytes()).hexdigest() if args.curriculum_manifest else None
    if previous and previous.get("curriculum_sha256") != curriculum_hash:
        raise ValueError("Curriculum input changed since checkpoint")
    if args.readiness_only and not (args.probe_every_seconds or args.probe_every_games):
        raise ValueError("Readiness requires playing checks enabled, including on resume")
    if args.require_learning_improvement and not (args.probe_every_seconds or args.probe_every_games):
        raise ValueError("Learning qualification requires playing checks enabled")
    original_document = load_datasets([args.dataset], args.registry)
    source_dataset_hash = digest(original_document)
    document, audit_reports = scoped_dataset(original_document, args.training_scope, args.audit_openings)
    train_specs, development_specs = split_specs(document, "train"), split_specs(document, "validation")
    fingerprint, sources = digest(document), source_hashes()
    validate_seed_ranges(args, max(len(train_specs), len(development_specs), len(split_specs(document, "test"))))
    if previous and (previous["dataset_hash"] != fingerprint or previous["source_hashes"] != sources):
        raise ValueError("Dataset schedule or training source changed since checkpoint; resume requires identical inputs/code")
    if previous and previous["monitor"]["stop_reason"]:
        raise ValueError("This state already met an early-stop criterion; inspect its evidence instead of silently resetting patience")
    if args.output.exists():
        raise FileExistsError("Use a new output directory; earlier runs are never overwritten")
    torch.set_num_threads(args.threads)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use a GPU allocation and CUDA-enabled PyTorch")
    if args.export_plots:
        from chess_app.mcts_training.reporting import plotting_available
        plotting_available()
    config = SearchConfig(simulations=args.simulations, max_depth=args.search_depth,
        move_seconds=args.move_seconds, ab_depth=args.ab_depth if args.variant == "hybrid" else 0,
        ab_nodes=args.ab_nodes, ab_every=args.ab_every, ab_seconds=args.ab_seconds, ab_weight=args.ab_weight)
    if previous:
        model = restore_model(previous["model"], args.device)
        initial_bytes = previous["initial_model"]
    else:
        torch.manual_seed(args.seed)
        model, parent_document = load_checkpoint(args.warm_start or Path(args.parent), device=args.device)
        if args.warm_start:
            if not isinstance(model, LearnedValuePolicyValueNet):
                raise ValueError("--warm-start requires a learned-value MCTS model checkpoint")
            parent_metadata = parent_document.get("metadata", {})
            old_hash = parent_metadata.get("source_dataset_hash", parent_metadata.get("dataset_hash"))
            if old_hash is not None and old_hash not in (fingerprint, source_dataset_hash):
                raise ValueError("Warm-start checkpoint used a different dataset")
        elif not isinstance(model, EngineKnowledgePolicyValueNet) or model.value_scale != 0:
            raise ValueError("Fresh arms require a heuristic-value warm start; use --warm-start for trained weights")
        if args.warm_start and getattr(model, "value_parameterization", "direct") != args.value_parameterization:
            raise ValueError("Warm-start value parameterization differs; preserve its prediction formula or start fresh")
        model = with_value_blend(enable_learned_value(model), 0., value_parameterization=args.value_parameterization)
        if not all(torch.isfinite(v).all().item() for v in model.state_dict().values()):
            raise ValueError("Warm-start weights contain nonfinite values")
        initial_bytes = freeze_model(model)
    initial = restore_model(initial_bytes, args.device)
    initial_parameters = {key: value.detach().cpu().clone() for key, value in initial.state_dict().items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    rng = random.Random(args.seed)
    state = previous or {"format": "core-extensive-state-v1", "settings": settings,
        "curriculum_sha256": curriculum_hash,
        "dataset_hash": fingerprint, "source_hashes": sources, "initial_model": initial_bytes,
        "replay": [], "value_games": {}, "cohort": [], "history": [], "probes": [],
        "attempts": 0, "iteration": 0, "completed": 0, "value_train_games": 0,
        "value_observations": 0, "optimizer_updates": 0, "elapsed_seconds": 0.,
        "last_loss_attempt": 0, "last_probe_elapsed": 0., "last_save_elapsed": 0.,
        "no_value_games": 0, "no_policy_games": 0, "no_ab_games": 0,
        "best_model": initial_bytes, "best_iteration": 0, "monitor": None}
    for key, value in {"training_trajectory_hashes": [], "heldout_trajectory_hashes": [],
                       "calibration_index": 0, "last_calibration_attempt": 0,
                       "no_neural_value_games": 0, "neural_value_games": 0, "last_probe_attempt": 0}.items():
        state.setdefault(key, value)
    if previous:
        optimizer.load_state_dict(state["optimizer"])
        rng.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if args.device.startswith("cuda") and state.get("cuda_rng"):
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    monitor = StopMonitor(burn_in=args.burn_in_games, loss_patience=args.loss_patience,
        strength_patience=args.strength_patience, loss_tolerance=args.loss_tolerance,
        score_delta=args.score_delta, max_inadequate_probes=args.max_inadequate_probes, state=state["monitor"])
    args.output.mkdir(parents=True)
    state["monitor"] = monitor.state
    try:
        revision = os.environ.get("CORE_SOURCE_REVISION") or subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True,
            text=True, check=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
    configuration = {"profile": PROFILE, "trainer": "core-extensive-v4", "arguments": settings | {
            "seed": args.seed, "device": args.device, "game_workers": args.game_workers},
        "manifest": document, "manifest_sha256": fingerprint, "search": asdict(config),
        "source_dataset_hash": source_dataset_hash, "training_scope": args.training_scope,
        "opening_audit": audit_reports,
        "value_gate_source": args.value_gate_source,
        "value_evaluator": "convex_heuristic_neural", "value_learning_enabled": True,
        "initial_fen": chess.STARTING_FEN, "source_hashes": sources,
        "evaluation_path": "evaluation/results.json",
        "code_revision": revision,
        "runtime": {"python": sys.version, "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda,
                    "device": args.device, "device_name": torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else "CPU",
                    "game_workers": args.game_workers, "parent_threads": args.threads,
                    "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
                    "stage_seconds": args.seconds, "stage_round_limit": args.rounds},
        "resumed_from": str(args.resume) if args.resume else None,
        "warm_start": ({"path": str(args.warm_start), "sha256": hashlib.sha256(args.warm_start.read_bytes()).hexdigest(),
                        "scope": "weights only; new optimizer, replay, development cohort, counters and time budget"}
                       if args.warm_start and not previous else previous.get("warm_start") if previous else None),
        "collection": {"game_workers": args.game_workers, "games_per_update": args.games_per_update,
                       "ordinary_fraction": args.ordinary_fraction, "worker_threads": 1},
        "curriculum": {"manifest_sha256": curriculum_hash, "starts": len(starts),
            "scope": "Training-only reachable ordinary positions; at least every fourth ordinary slot starts full-board; challenges always full-board"},
        "value_protocol": {"validation_seed": args.value_validation_seed,
                           "parameterization": args.value_parameterization,
                           "replay_sampling": args.value_replay_sampling,
                           "validation_games_per_condition": args.value_validation_games,
                           "evaluation_seed": args.test_seed},
        "supervision": "self-play MCTS visits for policy; actual terminal actor-perspective outcomes for value; no auxiliary teacher replay"}
    atomic_json(args.output / "configuration.json", configuration)
    state["warm_start"] = configuration["warm_start"]
    save_checkpoint(args.output / "initial.pt", initial, metadata={"profile": PROFILE})
    # Copy compact summaries so resumed live graphs retain the complete history.
    for record in state["history"]:
        atomic_json(args.output / f"iteration-{record['iteration']:04d}.json", record)
    before_elapsed, start_iteration = state["elapsed_seconds"], state["iteration"]
    available = min(args.seconds, max(0., args.total_seconds - before_elapsed))
    stop_reason = None
    latest_values, latest_fixed = state.get("latest_values"), state.get("latest_fixed")
    latest_calibration = state.get("latest_calibration")
    metadata = {"profile": PROFILE, "search": asdict(config), "dataset_hash": fingerprint,
                "source_dataset_hash": source_dataset_hash, "training_scope": args.training_scope,
                "variant": args.variant, "trainer": "core-extensive-v4"}

    def progress(phase, elapsed):
        atomic_json(args.output / "progress.json", {"phase": phase, "variant": args.variant,
            "iteration": state["iteration"], "attempts": state["attempts"], "completed": state["completed"],
            "elapsed_seconds": elapsed, "value_observations": state["value_observations"],
            "learning_rate": optimizer.param_groups[0]["lr"], "monitor": monitor.state,
            "fixed_loss": latest_fixed, "probes": state["probes"], "best_iteration": state["best_iteration"],
            "value_search_weight": model.value_neural_weight,
            "value_gate_source": args.value_gate_source,
            "value_gate": ((latest_calibration or {}).get("gate", {"passed": False,
                "reasons": ["waiting for fresh on-policy calibration"], "weight": model.value_neural_weight})
                if args.value_gate_source == "calibration" else latest_values.get("gate") if latest_values else None),
            "calibration": latest_calibration, "neural_value_self_play_games": state["neural_value_games"],
            "learning_evidence": learning_evidence(state, args.score_delta),
            "search_diagnostics": state.get("search_diagnostics"),
            "startup_ready": state.get("startup_ready", False),
            "stop_reason": stop_reason})

    def checkpoint(elapsed, *, best=False):
        if not all(torch.isfinite(value).all().item() for value in model.state_dict().values()):
            raise RuntimeError("Refusing to replace the last valid resume state with nonfinite weights")
        state.update(model=freeze_model(model), optimizer=optimizer.state_dict(),
            latest_values=latest_values, latest_fixed=latest_fixed, latest_calibration=latest_calibration,
            python_rng=rng.getstate(), torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if args.device.startswith("cuda") else [],
            elapsed_seconds=elapsed, last_save_elapsed=elapsed)
        save_state(args.output / "resume.pt", state)
        path = args.output / f"checkpoint-{state['iteration']:06d}.pt"
        if not path.exists():
            save_checkpoint(path, model, metadata=metadata | {"iteration": state["iteration"]})
        if best:
            save_state(args.output / "best-resume.pt", state)

    with RunBudget(available) as budget, GameCollector(args.game_workers) as collector, \
            (args.output / "experience.jsonl").open("x", encoding="utf-8") as experience, \
            (args.output / "games.pgn").open("x", encoding="utf-8") as pgn:
        elapsed = lambda: before_elapsed + perf_counter() - budget.started
        try:
            progress("initializing", elapsed())
            if not previous:
                progress("collecting_frozen_value_development", elapsed())
                reference_config = SearchConfig(**(asdict(config) | {"ab_depth": 0}))
                # The frozen cohort is generated before optimization and persists on resume.
                state["cohort"] = collect_value_cohort(initial, development_specs, reference_config,
                    args, args.output, budget, collector)
                latest_fixed = fixed_loss(model, state["cohort"], device=args.device,
                    conditions=[spec.name for spec in development_specs], minimum_games=args.minimum_dev_games)
                if not latest_fixed["adequate"] or sum(g["return"] != 0 for g in state["cohort"]) < 4:
                    raise RuntimeError("Development readiness failed: require completed games for both colors in every "
                        "condition, minimum completed count and four decisive games. Inspect value-validation/cohort.json")
                monitor.loss_check(latest_fixed, 0)
                if args.probe_every_seconds or args.probe_every_games:
                    progress("initial_playing_development", elapsed())
                    probe = playing_probe(model, initial, development_specs, config, args,
                        args.output, 0, budget, seed=args.probe_seed, collector=collector)
                    probe.update(iteration=0, elapsed_seconds=elapsed(), attempts=0)
                    state["probes"].append(probe)
                    monitor.strength_check(probe, 0)
                    if not probe["adequate"]:
                        raise RuntimeError("Development readiness failed: initial playing coverage is inadequate. "
                                           "Inspect development/probe-0000/report.json; no optimization was performed")
                    state["last_probe_elapsed"] = elapsed()
                state["startup_ready"] = True
                checkpoint(elapsed(), best=True)
            heldout = set(state["heldout_trajectory_hashes"])
            heldout.update(trajectory_digest(game) for game in state["cohort"])
            state["heldout_trajectory_hashes"] = sorted(heldout)
            training_keys = set(state["training_trajectory_hashes"])
            if args.search_diagnostics:
                progress("measuring_search_throughput", elapsed())
                state["search_diagnostics"] = benchmark_search(model, initial, config, device=args.device, budget=budget)
                atomic_json(args.output / f"search-diagnostics-{state['iteration']:04d}.json", state["search_diagnostics"])
            while (not args.readiness_only and not budget.training_done and state["attempts"] < args.max_games
                   and (args.rounds < 0 or state["iteration"] - start_iteration < args.rounds)):
                if shutil.disk_usage(args.output).free < args.minimum_free_gb * 1024**3:
                    stop_reason = "low_disk_space"
                    break
                state["iteration"] += 1
                iteration = state["iteration"]
                started = perf_counter()
                progress("collecting_training_games", elapsed())
                jobs = []
                for offset in range(min(args.games_per_update, args.max_games - state["attempts"])):
                    spec, color = weighted_schedule(state["attempts"] + offset, train_specs, args.ordinary_fraction)
                    index = state["attempts"] + offset
                    jobs.append(curriculum_request(index, spec, color, args.seed + index, starts, max_games=args.max_games))
                episodes = []
                round_value_weight = model.value_neural_weight
                for job, samples, record in collector.collect(model, config, jobs, device=args.device,
                        max_plies=args.max_plies, game_seconds=args.game_seconds, budget=budget, forbidden_groups=set()):
                    record.update(iteration=iteration, challenge=job.name, grammar=job.grammar,
                                  source="self_play_outcome_rl", task_type="full_game")
                    record.update(training_start_ply=len(job.history),
                                  task_type="reachable_position_rl" if job.history else "full_game")
                    key = trajectory_digest(record)
                    if key in heldout:
                        samples = []
                        record["replay_exclusion"] = "duplicate_frozen_development_trajectory"
                    policy_samples = [sample for sample, trace in zip(samples, record["trace"])
                                      if (trace.get("completed_simulations") or 0) >= args.minimum_policy_visits]
                    accepted = retain_value_game(state["value_games"], job.name, samples, record,
                                                 capacity=args.value_games_per_condition,
                                                 sampling=args.value_replay_sampling)
                    state["value_train_games"] += accepted
                    if samples:
                        training_keys.add(key)
                    if record["trace"] and round_value_weight > 0:
                        state["neural_value_games"] += 1
                    state["no_value_games"] = 0 if accepted else state["no_value_games"] + 1
                    state["no_policy_games"] = 0 if policy_samples else state["no_policy_games"] + 1
                    state["no_ab_games"] = (0 if record["reward_diagnostics"].get("ab_completed_iterations", 0)
                                            else state["no_ab_games"] + 1)
                    targets = Counter(sample.value for sample in samples if sample.value is not None)
                    record.update(retained_training_samples=len(policy_samples),
                        training_value_targets={"win": targets[1.], "draw": targets[0.], "loss": targets[-1.]},
                        value_training_eligible=bool(accepted), low_visit_policy_exclusions=len(samples)-len(policy_samples))
                    qs = [row["selected_search_q"] for row in record["trace"] if row.get("selected_search_q") is not None]
                    record.update(search_q_mean=sum(qs)/len(qs) if qs else None, search_q_decisions=len(qs))
                    visits = [row["completed_simulations"] for row in record["trace"]
                              if row.get("completed_simulations") is not None]
                    record["search_statistics"] = {"decisions": len(visits), "simulations": sum(visits),
                        "below_requested": sum(n < config.simulations for n in visits),
                        "seconds": sum(row.get("search_seconds", 0.) for row in record["trace"]),
                        "value_neural_weight": round_value_weight}
                    state["replay"].extend(policy_samples)
                    state["replay"] = state["replay"][-args.replay_size:]
                    state["attempts"] += 1
                    state["completed"] += record["outcome"] == "completed"
                    experience.write(json.dumps(record, allow_nan=False) + "\n")
                    experience.flush()
                    pgn.write(pgn_text(record, event=f"Core {args.variant} self-play RL"))
                    pgn.flush()
                    episodes.append({key: value for key, value in record.items() if key != "trace"})
                    print(f"Round {iteration} game {state['attempts']}: {job.name}, {record['outcome']}, "
                          f"{len(record['moves'])} plies, {len(policy_samples)} policy targets", flush=True)
                    progress("collecting_training_games", elapsed())
                collection_seconds = perf_counter() - started
                if not episodes:
                    state["iteration"] -= 1
                    break
                progress("optimizing_policy_and_value", elapsed())
                state["training_trajectory_hashes"] = sorted(training_keys)
                started = perf_counter()
                losses = optimize_policy(model, optimizer, state["replay"], epochs=args.epochs,
                    batch_size=args.batch_size, device=args.device, rng=rng,
                    value_games=state["value_games"], value_loss_weight=1., max_updates=args.updates_per_round)
                state["optimizer_updates"] += losses["updates"]
                state["value_observations"] += losses.get("value_observations", 0)
                optimization_seconds = perf_counter() - started
                started = perf_counter()
                latest_values = check_values(model, state["cohort"], [spec.name for spec in development_specs],
                    device=args.device, train_games=state["value_train_games"], min_dev_games=args.minimum_dev_games,
                    apply_gate=args.value_gate_source == "validation")
                if (args.value_gate_source == "calibration" and not budget.training_done and
                        state["attempts"] - state["last_calibration_attempt"] >= args.calibration_every_games):
                    progress("calibrating_on_policy_values", elapsed())
                    latest_calibration = calibrate_values(model, train_specs, args, args.output, budget,
                                                         collector, state, config)
                    heldout = set(state["heldout_trajectory_hashes"])
                    gate = latest_calibration["gate"]
                    print(f"Value calibration {latest_calibration['index']}: weight={model.value_neural_weight:.0%}; "
                          f"reasons={gate['reasons']}", flush=True)
                state["no_neural_value_games"] = (0 if model.value_neural_weight > 0 else
                    state["no_neural_value_games"] + len(episodes))
                loss_action = {"action": "not_due"}
                if state["attempts"] - state["last_loss_attempt"] >= args.loss_every_games:
                    latest_fixed = fixed_loss(model, state["cohort"], device=args.device,
                        conditions=[spec.name for spec in development_specs], minimum_games=args.minimum_dev_games)
                    loss_action = monitor.loss_check(latest_fixed, state["attempts"])
                    state["last_loss_attempt"] = state["attempts"]
                    if loss_action["action"] == "halve_learning_rate":
                        for group in optimizer.param_groups:
                            group["lr"] *= .5
                new_best = False
                if ((args.probe_every_seconds and elapsed() - state["last_probe_elapsed"] >= args.probe_every_seconds
                        or args.probe_every_games and state["attempts"]-state["last_probe_attempt"] >= args.probe_every_games)
                        and not budget.training_done and not monitor.state["stop_reason"]):
                    progress("playing_development_matches", elapsed())
                    probe = playing_probe(model, initial, development_specs, config, args,
                        args.output, len(state["probes"]), budget, seed=args.probe_seed, collector=collector)
                    probe.update(iteration=iteration, elapsed_seconds=elapsed(), attempts=state["attempts"])
                    state["probes"].append(probe)
                    decision = monitor.strength_check(probe, state["attempts"])
                    new_best = decision["new_best"]
                    state["last_probe_elapsed"] = elapsed()
                    state["last_probe_attempt"] = state["attempts"]
                    if new_best:
                        state.update(best_model=freeze_model(model), best_iteration=iteration)
                    if args.search_diagnostics:
                        progress("measuring_search_throughput", elapsed())
                        state["search_diagnostics"] = benchmark_search(model, initial, config, device=args.device, budget=budget)
                        atomic_json(args.output / f"search-diagnostics-{iteration:04d}.json", state["search_diagnostics"])
                norm = changes(model, initial_parameters)
                record = {"iteration": iteration, "episodes": episodes, "losses": losses,
                    "elapsed_seconds": elapsed(), "value_validation": latest_values,
                    "value_calibration": latest_calibration,
                    "fixed_development_loss": latest_fixed, "loss_action": loss_action,
                    "value_search_weight": model.value_neural_weight, "value_training_games": state["value_train_games"],
                    "replay_samples": len(state["replay"]), "teacher_replay_samples": 0,
                    "parameter_change_l2": norm["all"], "head_change_l2": norm,
                    "learning_rate": optimizer.param_groups[0]["lr"], "early_stopping": dict(monitor.state),
                    "phase_seconds": {"self_play": collection_seconds,
                        "self_play_game_seconds": sum(game["seconds"] for game in episodes),
                        "optimization": optimization_seconds, "value_validation": perf_counter()-started}}
                state["history"].append(record)
                atomic_json(args.output / f"iteration-{iteration:04d}.json", record)
                progress("round_complete", elapsed())
                print(f"Round {iteration}: updates={losses['updates']}, policy={losses['policy_loss']}, "
                      f"value={losses.get('value_loss')}, learned-value weight={model.value_neural_weight:.0%}, "
                      f"stop={monitor.state['stop_reason']}", flush=True)
                if new_best or loss_action["action"] == "halve_learning_rate" or elapsed()-state["last_save_elapsed"] >= args.checkpoint_seconds:
                    checkpoint(elapsed(), best=new_best)
                if monitor.state["stop_reason"]:
                    stop_reason = monitor.state["stop_reason"]
                    break
                if state["no_value_games"] >= args.max_games_without_value:
                    stop_reason = "no_recent_completed_game_value_targets"
                    break
                if state["no_policy_games"] >= args.max_games_without_policy:
                    stop_reason = "no_recent_sufficient_visit_policy_targets"
                    break
                if state["no_neural_value_games"] >= args.max_games_without_neural_value:
                    stop_reason = "learned_value_gate_persistently_closed"
                    break
                if args.variant == "hybrid" and state["no_ab_games"] >= args.max_games_without_tactics:
                    stop_reason = "alpha_beta_never_completed_within_budget"
                    break
            stop_reason = stop_reason or ("readiness_check_complete" if args.readiness_only else
                "total_time_limit" if elapsed() >= args.total_seconds else
                "game_limit" if state["attempts"] >= args.max_games else budget.reason)
            checkpoint(elapsed())
        except BaseException as error:
            stop_reason = f"error:{type(error).__name__}"
            atomic_json(args.output / "error.json", {"type": type(error).__name__, "message": str(error),
                                                     "iteration": state["iteration"], "attempts": state["attempts"]})
            # A failure can interrupt a multi-batch optimizer update. Preserve
            # the previous committed checkpoint instead of saving partial work
            # with counters/history that describe a different optimizer state.
            print("Error: retain the last committed resume.pt; partial round work is not resumable"
                  if (args.output / "resume.pt").exists() else
                  "Error before first committed checkpoint; inspect error.json and development reports. "
                  "No resumable checkpoint was created.", flush=True)
            progress("failed", elapsed())
            raise
        finally:
            state["elapsed_seconds"] = elapsed()
    save_checkpoint(args.output / "final.pt", model, metadata=metadata)
    save_checkpoint(args.output / "best.pt", restore_model(state["best_model"], "cpu"),
                    metadata=metadata | {"iteration": state["best_iteration"], "selection": "development playing score; initial fallback"})
    norm = changes(model, initial_parameters)
    summary = {"profile": PROFILE, "trainer": "core-extensive-v4", "variant": args.variant,
        "attempts": state["attempts"], "completed_games": state["completed"],
        "cutoffs": state["attempts"]-state["completed"], "iterations": state["iteration"],
        "optimizer_updates": state["optimizer_updates"], "value_observations": state["value_observations"],
        "value_training_games": state["value_train_games"], "seconds": state["elapsed_seconds"],
        "value_evaluator": "convex_heuristic_neural", "value_search_weight": model.value_neural_weight,
        "value_gate_source": args.value_gate_source, "neural_value_self_play_games": state["neural_value_games"],
        "stop_reason": stop_reason, "parameter_change_l2": norm["all"], "head_change_l2": norm,
        "rl_verified": state["value_observations"] > 0 and norm["value_head"] > 0 and norm["policy_head"] > 0,
        "best_iteration": state["best_iteration"], "monitor": monitor.state, "playing_strength_validated": False}
    summary["startup_ready"] = state.get("startup_ready", False)
    summary["learning_evidence"] = learning_evidence(state, args.score_delta)
    atomic_json(args.output / "summary.json", summary)
    progress("stopped", state["elapsed_seconds"])
    if args.export_plots:
        from chess_app.mcts_training.extensive_reporting import export
        export(args.output, args.output / "plots" / "final")
    print(f"Saved {args.variant} training: {args.output}; RL verified={summary['rl_verified']}; {stop_reason}", flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--warm-start", type=Path)
    parser.add_argument("--readiness-only", action="store_true")
    parser.add_argument("--parent")
    parser.add_argument("--curriculum-manifest", type=Path)
    parser.add_argument("--dataset")
    parser.add_argument("--training-scope", choices=("standard", "core-small", "core"), default="core")
    parser.add_argument("--audit-openings", action="store_true")
    parser.add_argument("--value-gate-source", choices=("calibration", "validation"), default="calibration")
    parser.add_argument("--calibration-every-games", type=int, default=64)
    parser.add_argument("--calibration-games", type=int, default=8)
    parser.add_argument("--calibration-attempts", type=int, default=2)
    parser.add_argument("--calibration-seconds", type=float, default=1800)
    parser.add_argument("--calibration-minimum-games", type=int, default=8)
    parser.add_argument("--value-parameterization", choices=("direct", "heuristic_residual"), default="direct")
    parser.add_argument("--value-replay-sampling", choices=("uniform", "uniform_and_tail"), default="uniform")
    parser.add_argument("--calibration-seed", type=int, default=2066111902)
    parser.add_argument("--require-learning-improvement", action="store_true")
    parser.add_argument("--search-diagnostics", action="store_true")
    parser.add_argument("--registry", type=Path, default=Path("data/registry"))
    parser.add_argument("--variant", choices=("mcts", "hybrid"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--game-workers", type=int, default=8)
    parser.add_argument("--games-per-update", type=int, default=16)
    parser.add_argument("--ordinary-fraction", type=float, default=1/3)
    parser.add_argument("--seconds", type=float, default=79200)
    parser.add_argument("--total-seconds", type=float, default=259200)
    parser.add_argument("--rounds", type=int, default=-1)
    parser.add_argument("--max-games", type=int, default=100000)
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--minimum-policy-visits", type=int, default=32)
    parser.add_argument("--search-depth", type=int, default=64)
    parser.add_argument("--move-seconds", type=float, default=5.)
    parser.add_argument("--max-plies", type=int, default=512)
    parser.add_argument("--game-seconds", type=float, default=1200)
    parser.add_argument("--learning-rate", type=float, default=.0001)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--updates-per-round", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--replay-size", type=int, default=50000)
    parser.add_argument("--value-games-per-condition", type=int, default=32)
    parser.add_argument("--checkpoint-seconds", type=float, default=3600)
    parser.add_argument("--minimum-free-gb", type=float, default=5.)
    parser.add_argument("--ab-depth", type=int, default=2)
    parser.add_argument("--ab-nodes", type=int, default=128)
    parser.add_argument("--ab-every", type=int, default=8)
    parser.add_argument("--ab-seconds", type=float, default=.1)
    parser.add_argument("--ab-weight", type=float, default=.5)
    parser.add_argument("--value-validation-games", type=int, default=2)
    parser.add_argument("--value-validation-seconds", type=float, default=10800)
    parser.add_argument("--value-validation-game-seconds", type=float, default=1800)
    parser.add_argument("--value-validation-attempts", type=int, default=4)
    parser.add_argument("--development-max-plies", type=int, default=1024)
    parser.add_argument("--minimum-dev-games", type=int, default=12)
    parser.add_argument("--loss-every-games", type=int, default=150)
    parser.add_argument("--loss-patience", type=int, default=3)
    parser.add_argument("--loss-tolerance", type=float, default=.2)
    parser.add_argument("--strength-patience", type=int, default=5)
    parser.add_argument("--score-delta", type=float, default=.05)
    parser.add_argument("--burn-in-games", type=int, default=1000)
    parser.add_argument("--max-games-without-value", type=int, default=512)
    parser.add_argument("--max-games-without-policy", type=int, default=128)
    parser.add_argument("--max-games-without-neural-value", type=int, default=256)
    parser.add_argument("--max-games-without-tactics", type=int, default=128)
    parser.add_argument("--probe-every-seconds", type=float, default=14400)
    parser.add_argument("--probe-every-games", type=int, default=0)
    parser.add_argument("--probe-seconds", type=float, default=7200)
    parser.add_argument("--probe-game-seconds", type=float, default=900)
    parser.add_argument("--max-inadequate-probes", type=int, default=2)
    parser.add_argument("--probe-move-seconds", type=float, default=.5)
    parser.add_argument("--probe-simulations", type=int, default=4096)
    parser.add_argument("--probe-games", type=int, default=2)
    parser.add_argument("--ordinary-probe-games", type=int, default=8)
    parser.add_argument("--max-probe-cutoff-fraction", type=float, default=.2)
    parser.add_argument("--seed", type=int, default=2026311902)
    parser.add_argument("--value-validation-seed", type=int, default=2027311902)
    parser.add_argument("--probe-seed", type=int, default=2028311902)
    parser.add_argument("--test-seed", type=int, default=2029311902)
    parser.add_argument("--export-plots", action="store_true")
    values = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(values)
    if args.warm_start and (args.resume or args.parent):
        parser.error("--warm-start is weights-only initialization and cannot accompany --resume or --parent")
    if args.readiness_only and not (args.probe_every_seconds or args.probe_every_games):
        parser.error("--readiness-only requires playing checks enabled")
    explicit = {token.split("=", 1)[0][2:].replace("-", "_") for token in values if token.startswith("--")}
    # Validate before creating any files, including numeric values supplied on resume.
    nonnegative = {"move_seconds", "minimum_free_gb", "probe_every_seconds", "probe_every_games", "burn_in_games"}
    excluded = {"rounds", "seed", "value_validation_seed", "probe_seed", "test_seed", "calibration_seed",
                "ordinary_fraction", "ab_weight", "score_delta", "loss_tolerance", "max_probe_cutoff_fraction"}
    for key, value in vars(args).items():
        if isinstance(value, (int, float)) and not isinstance(value, bool) and key not in excluded:
            if not math.isfinite(value) or value < 0 or (not value and key not in nonnegative):
                parser.error(f"Invalid --{key.replace('_', '-')}")
    for key in ("ordinary_fraction", "ab_weight", "max_probe_cutoff_fraction", "score_delta", "loss_tolerance"):
        value = getattr(args, key)
        if not math.isfinite(value) or not 0 <= value < 1:
            parser.error(f"--{key.replace('_', '-')} must be in [0,1)")
    for key in ("value_validation_games", "probe_games", "ordinary_probe_games", "calibration_games"):
        if getattr(args, key) < 2 or getattr(args, key) % 2 or getattr(args, key) > 100:
            parser.error(f"--{key.replace('_', '-')} must be even and in [2,100]")
    if args.rounds != -1 and args.rounds < 1:
        parser.error("--rounds must be positive or -1")
    if args.minimum_policy_visits > args.simulations and not args.resume:
        parser.error("minimum-policy-visits exceeds the simulation budget")
    if args.calibration_minimum_games > args.calibration_games and not args.resume:
        parser.error("calibration-minimum-games exceeds the planned games per condition")
    summary = train(args, explicit)
    if args.require_learning_improvement and not args.readiness_only and not summary["learning_evidence"]["passed"]:
        return 3
    return 0 if summary["rl_verified"] or (args.readiness_only and summary["startup_ready"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
