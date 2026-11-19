"""Full starting-board, reviewed-challenge policy training and frozen evaluation.

MCTS visits supervise the policy even on unfinished trajectories. Only completed
games have terminal returns. Position values stay heuristic: there is no TD update.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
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
from chess_app.mcts.five_challenge import ANNOTATIONS, approved_challenges
from chess_app.mcts.io import write_json
from chess_app.mcts.run_budget import RunBudget
from chess_app.rl.challenges import ChallengeSpec


ANNOTATION_IDS = (*ANNOTATIONS, "AN000358")
DEFAULT_MANIFEST = Path("artifacts/mcts/full-games-20261119-v1/challenges.json")
DEFAULT_AUXILIARY = Path("artifacts/mcts/five-challenges-day-20261119-v1/data/tasks.json")
DEFAULT_AUXILIARY_SHA256 = "63f72203778ace24f66ab4243b6116b61325ab464547cd07a502c8037334b4bb"
ROLLOUT_POLICIES = ("policy", "heuristic", "challenge")
NOVELTY_CAPACITY = 50000


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(registry, output):
    rows = approved_challenges(registry, ANNOTATION_IDS)
    for row in rows:
        row["source"] = "human-reviewed registry annotation"
    document = {"schema": "reviewed-full-game-challenges-v1", "challenges": rows,
                "initial_fen": chess.STARTING_FEN,
                "include_standard_chess": True,
                "custom_challenges": [],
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
    if tuple(row["annotation_id"] for row in rows) != ANNOTATION_IDS:
        raise ValueError("The predeclared six reviewed dataset challenges are required")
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
    from chess_app.mcts.search import SearchConfig

    defaults = {"rollout_policies": (), "rollout_depth": 4,
                "rollout_candidates": 2, "rollout_weight": .5}
    defaults.update(inherited or {})
    policies = tuple(args.rollout_policy) if args.rollout_policy is not None else tuple(defaults["rollout_policies"])
    if args.no_rollouts:
        policies = ()
    return SearchConfig(simulations=args.simulations, max_depth=args.search_depth,
        rollout_policies=policies,
        **{key: getattr(args, key) if getattr(args, key) is not None else defaults[key]
           for key in ("rollout_depth", "rollout_candidates", "rollout_weight")})


def load_auxiliary(path, specs):
    """Use only the audited training split, preserving reserved proof families."""
    from chess_app.mcts.five_challenge import make_samples, validate_task_splits

    digest = sha256(path)
    if digest != DEFAULT_AUXILIARY_SHA256:
        raise ValueError("Auxiliary dataset differs from the audited expanded endgame split; audit it before changing the pinned hash")
    document = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    validate_task_splits(document["tasks"])
    grammars = {spec.name: spec.text for spec in specs}
    if any(grammars.get(row["name"]) != row["grammar"] for row in document["challenges"]):
        raise ValueError("Auxiliary challenge grammar differs from the full-game manifest")
    tasks = [task for task in document["tasks"] if task["split"] == "train"]
    reserved = {group for task in document["tasks"] if task["split"] != "train" for group in task["groups"]}
    pools = {row["name"]: make_samples([t for t in tasks if t["challenge"] == row["name"]], document["challenges"])
             for row in document["challenges"]}
    if not pools or any(not pool for pool in pools.values()):
        raise ValueError("Every auxiliary challenge needs nonempty training proof replay")
    metadata = {"path": str(path), "sha256": digest, "train_roots": len(tasks),
                "train_roots_by_challenge": dict(Counter(t["challenge"] for t in tasks)),
                "training_task_names": [t["name"] for t in tasks],
                "proof_positions_by_challenge": {name: len(pool) for name, pool in pools.items()},
                "reserved_board_groups": len(reserved),
                "sampling": "uniform challenge, then uniform proof decision within that challenge",
                "scope": "Training-only synthetic proof replay for the original five rules; no auxiliary proofs for CH001025 or standard chess"}
    return pools, reserved, metadata


def pgn_text(record, *, event):
    game = chess.pgn.Game()
    board = chess.Board(record["initial_fen"])
    game.setup(board)
    game.headers["Event"] = event
    game.headers["Challenge"] = record["challenge"]
    game.headers["Grammar"] = record["grammar"]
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
                    auxiliary_pools=None, auxiliary_fraction=0.):
    """No value loss: cutoff samples deliberately have no outcome target."""
    import torch
    from chess_app.mcts.train import sample_predictions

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
    pools = tuple((auxiliary_pools or {}).values())

    def statistics(batch):
        logits, _, mask, target = sample_predictions(model, batch, device)
        logp = logits.masked_fill(~mask, -1e9).log_softmax(1)
        return -(target * logp).sum(1).mean(), -(target * target.clamp_min(1e-30).log()).sum(1).mean()

    model.train()
    for _ in range(epochs):
        rng.shuffle(indices)
        for offset in range(0, len(indices), batch_size):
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
            entropy = (1 - auxiliary_fraction) * full_entropy + auxiliary_fraction * auxiliary_entropy
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite policy loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            totals[0] += loss.item() * len(batch)
            totals[1] += entropy.item() * len(batch)
            totals[2] += full_loss.item() * len(batch)
            totals[3] += auxiliary_loss.item() * len(batch)
            count += len(batch)
            updates += 1
    ce, entropy, full_ce, auxiliary_ce = (v / count for v in totals)
    return {"updates": updates, "policy_loss": ce, "target_entropy": entropy,
            "policy_kl": max(0., ce - entropy), "value_loss": None,
            "observations": count + auxiliary_count, "full_game_observations": count,
            "auxiliary_observations": auxiliary_count, "full_game_policy_loss": full_ce,
            "auxiliary_policy_loss": auxiliary_ce if auxiliary_fraction else None,
            "auxiliary_loss_fraction": auxiliary_fraction,
            "aggregation": "full-game-position-weighted batch means; explicit full-game/auxiliary loss weights; policy only"}


def runtime(args):
    import torch
    from chess_app.mcts.five_challenge import runtime_devices
    torch.set_num_threads(args.threads)
    return runtime_devices(args.device)


def train(args):
    import torch
    from chess_app.mcts.network import KnowledgePolicyValueNet, load_checkpoint, save_checkpoint, value_evaluator_name
    from chess_app.mcts.five_challenge import inference_evaluator
    from chess_app.mcts.search import MCTSAgent
    from chess_app.mcts.exploration import NoveltyMemory
    from chess_app.mcts.train import collect_game
    from chess_app.mcts.reporting import export_report, plotting_available

    document, specs = load_manifest(args.manifest)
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
    auxiliary_pools, reserved_groups, auxiliary_metadata = ({}, set(), None)
    if args.auxiliary_fraction:
        print("Preparing audited training-only endgame proof replay:", args.auxiliary_tasks, flush=True)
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
    metadata = {"profile": "full-starting-board-policy-v1", "parent_sha256": sha256(args.parent),
                "manifest_sha256": sha256(args.manifest), "value_evaluator": "heuristic",
                "search": asdict(config), "auxiliary_loss_fraction": args.auxiliary_fraction,
                "exploration": exploration,
                "auxiliary_sha256": auxiliary_metadata["sha256"] if auxiliary_metadata else None}
    write_json(output / "configuration.json", {
        "profile": metadata["profile"], "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "code_revision": revision, "value_evaluator": "heuristic", "value_learning_enabled": False,
        "devices": devices, "initial_fen": chess.STARTING_FEN,
        "manifest": document, "manifest_sha256": metadata["manifest_sha256"],
        "parent_checkpoint_sha256": metadata["parent_sha256"],
        "challenges": [{"name": spec.name, "grammar": spec.text} for spec in specs],
        "search": asdict(config), "exploration": exploration,
        "supervision": "MCTS visit distribution on played full games plus weighted training-only endgame proof replay; policy cross-entropy only",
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
    print("Full games: standard 32-piece starting board; six reviewed challenges plus standard chess", flush=True)
    print("Runtime devices:", json.dumps(devices), flush=True)
    print("Rollout settings:", json.dumps({key: value for key, value in asdict(config).items() if key.startswith("rollout_")}), flush=True)
    print(f"Auxiliary proof loss fraction: {args.auxiliary_fraction:.1%}; full-game loss fraction: {1 - args.auxiliary_fraction:.1%}", flush=True)
    print(f"Training novelty: initial weight={args.novelty_weight}; linear time decay; evaluation disabled", flush=True)
    with RunBudget(args.seconds) as budget, (output / "experience.jsonl").open("x", encoding="utf-8") as experience, \
            (output / "games.pgn").open("x", encoding="utf-8") as pgn:
        iteration = 0
        while not budget.training_done and (args.iterations == -1 or iteration < args.iterations):
            iteration += 1
            episodes = []
            evaluator = inference_evaluator(model, args.device)
            for _ in range(args.games_per_iteration):
                if budget.training_done:
                    break
                spec, color = schedule(attempt, specs)
                game_seed = args.seed + attempt
                novelty_weight = novelty_weight_at(args.novelty_weight, perf_counter() - budget.started, args.seconds)
                agent = MCTSAgent(config, evaluator, seed=game_seed,
                                  novelty=novelty_memory, novelty_weight=novelty_weight)
                game = ChessGame(spec.challenge, color)
                samples, record = collect_game(game, agent, max_plies=args.max_plies, seed=game_seed,
                    max_seconds=budget.remaining(args.game_seconds), progress=True, knowledge=True,
                    keep_cutoff_policy=True, stop_requested=lambda: budget.training_done,
                    forbidden_groups=reserved_groups)
                record.update(iteration=iteration, challenge=spec.name, grammar=spec.text,
                              task_type="full_game", source="neural_mcts")
                qs = [row["selected_search_q"] for row in record["trace"] if row.get("selected_search_q") is not None]
                record["search_q_mean"] = sum(qs) / len(qs) if qs else None
                record["search_q_decisions"] = len(qs)
                targets = Counter(sample.value for sample in samples if sample.value is not None)
                record["training_value_targets"] = {"win": targets[1.], "draw": targets[0.], "loss": targets[-1.]}
                record["outcome_targets_optimized"] = False
                replay.extend(samples)
                replay = replay[-args.replay_size:]
                experience.write(json.dumps(record, allow_nan=False) + "\n")
                experience.flush()
                pgn.write(pgn_text(record, event="Full-game training"))
                pgn.flush()
                episodes.append({k: v for k, v in record.items() if k != "trace"})
                attempt += 1
                print(f"Round {iteration}, game {attempt}: {spec.name} {chess.COLOR_NAMES[color]} "
                      f"{record['outcome']}, {len(record['moves'])} plies; {len(samples)} policy targets", flush=True)
            if not episodes:
                break
            started = perf_counter()
            if args.device.startswith("cuda"):
                torch.cuda.synchronize(args.device)
            losses = optimize_policy(model, optimizer, replay, epochs=args.epochs, batch_size=args.batch_size,
                                     device=args.device, rng=rng, auxiliary_pools=auxiliary_pools,
                                     auxiliary_fraction=args.auxiliary_fraction)
            if args.device.startswith("cuda"):
                torch.cuda.synchronize(args.device)
            record = {"iteration": iteration, "episodes": episodes, "losses": losses,
                      "replay_samples": len(replay), "teacher_replay_samples": 0,
                      "auxiliary_loss_fraction": args.auxiliary_fraction,
                      "novelty_memory_entries": len(novelty_memory.counts) if novelty_memory is not None else 0,
                      "elapsed_seconds": perf_counter() - budget.started,
                      "phase_seconds": {"self_play": sum(g["seconds"] for g in episodes),
                                        "optimization": perf_counter() - started},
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
                   "value_evaluator": "heuristic", "value_learning_enabled": False,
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
    print("Saved full-game training:", output, flush=True)
    return summary


def evaluate(args):
    from chess_app.mcts.network import load_checkpoint
    from chess_app.mcts.five_challenge import inference_evaluator
    from chess_app.mcts.search import MCTSAgent
    from chess_app.mcts.validation import evaluate_matches, summarize_games
    from chess_app.mcts.reporting import export_report

    run = args.run
    training = json.loads((run / "configuration.json").read_text(encoding="utf-8"))
    if training.get("profile") != "full-starting-board-policy-v1":
        raise ValueError("Expected a full-game training run")
    manifest = training["manifest"]
    specs = tuple(ChallengeSpec(r["name"], r["grammar"]) for r in manifest["challenges"])
    if manifest.get("include_standard_chess"):
        specs += (ChallengeSpec("standard", "CHALLENGE()"),)
    devices = runtime(args)
    config = search_config(args, training.get("search", {}))
    parent, _ = load_checkpoint(run / "initial.pt", device=args.device)
    trained, _ = load_checkpoint(run / "final.pt", device=args.device)
    evaluators = {"parent": inference_evaluator(parent, args.device), "trained": inference_evaluator(trained, args.device)}
    output = run / "evaluation"
    output.mkdir(exist_ok=False)
    matches = {}
    with RunBudget(args.seconds) as budget, (output / "games.pgn").open("x", encoding="utf-8") as pgn:
        # Evaluate both policies under the same opponent/seed/budgets. Match index
        # does not change seeds. All starts are standard; rule histories begin at ply 0.
        for mode in ("policy", "mcts"):
            for role, evaluator in evaluators.items():
                if budget.training_done:
                    break
                name = f"{role}-{mode}"
                factory = (lambda seed, ev=evaluator: ev) if mode == "policy" else \
                    (lambda seed, ev=evaluator: MCTSAgent(config, ev, seed=seed, novelty=None, novelty_weight=0.))
                rows = []
                for index, spec in enumerate(specs):
                    if budget.training_done:
                        break
                    print(f"Final evaluation: {name}, {spec.name} ({args.games_per_challenge} games)", flush=True)
                    match = evaluate_matches(factory, (spec,), opponent="heuristic_mcts",
                        opponent_factory=lambda seed: MCTSAgent(config, seed=seed, novelty=None, novelty_weight=0.),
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
        complete = len(matches) == 4 and all(len(m["episodes"]) == planned and
            not any(r["reason"] == "run_stop_requested" for r in m["episodes"]) for m in matches.values())
        report = {"matches": matches, "evaluation_complete": complete, "planned_games_per_configuration": planned,
                  "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  "initial_checkpoint_sha256": sha256(run / "initial.pt"), "final_checkpoint_sha256": sha256(run / "final.pt"),
                  "scope": "Standard starting-board games under six fixed rules plus standard chess; repeated seeded play, not unseen challenge generalization or Elo",
                  "devices": devices, "search": asdict(config),
                  "exploration": {"novelty_weight": 0., "novelty_memory": None, "scope": "all evaluation players"}}
        write_json(output / "results.json", report)
        lines = ["# Full-game challenge results", "",
                 f"Evaluation complete: {complete}. Every game starts from the standard 32-piece board.", "",
                 "All configurations face the same frozen heuristic-MCTS opponent with matched seeds and budgets.",
                 "Cutoffs are unresolved attempts. Rule masks enforce compliance; these results measure playing choices within the masks.", "",
                 "| Configuration | Challenge | Attempts | Wins | Draws | Losses | Cutoffs |",
                 "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for name, match in matches.items():
            for challenge, counts in match["by_challenge"].items():
                lines.append(f"| {name} | {challenge} | {counts['games']} | {counts['wins']} | {counts['draws']} | {counts['losses']} | {counts['truncated']} |")
        lines += ["", "This is one training seed on six fixed challenges plus standard chess. It is not an Elo estimate or evidence of general challenge understanding.",
                  "Compare policy-only and MCTS performance separately; neither lower training loss nor larger search Q establishes improved chess strength."]
        (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    export_report(run, run / "plots" / "evaluated")
    print("Saved full-game evaluation:", output / "results.json", flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    preparation = sub.add_parser("prepare")
    preparation.add_argument("--registry", type=Path, default=Path("data/registry"))
    preparation.add_argument("--output", type=Path, default=DEFAULT_MANIFEST)
    training = sub.add_parser("train")
    training.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    training.add_argument("--parent", type=Path, required=True)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--iterations", type=int, default=-1)
    training.add_argument("--games-per-iteration", type=int, default=2)
    training.add_argument("--epochs", type=int, default=2)
    training.add_argument("--learning-rate", type=float, default=.0001)
    training.add_argument("--batch-size", type=int, default=128)
    training.add_argument("--replay-size", type=int, default=10000)
    training.add_argument("--checkpoint-seconds", type=float, default=3600)
    training.add_argument("--export-plots", action="store_true")
    training.add_argument("--novelty-weight", type=float, default=0.,
                          help="Initial training-only count-based novelty weight in [0,.25]; linearly decays by wall time; 0 disables")
    training.add_argument("--auxiliary-tasks", type=Path, default=DEFAULT_AUXILIARY)
    training.add_argument("--auxiliary-fraction", type=float, default=.2,
                          help="Fraction of policy loss assigned to audited training-only proof replay; 0 disables")
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("--run", type=Path, required=True)
    evaluation.add_argument("--games-per-challenge", type=int, default=6)
    for command in (training, evaluation):
        command.add_argument("--device", default="cuda")
        command.add_argument("--threads", type=int, default=2)
        command.add_argument("--seconds", type=float, default=79200)
        command.add_argument("--seed", type=int, default=2026111902 if command is training else 2026112901)
        command.add_argument("--simulations", type=int, default=32)
        command.add_argument("--search-depth", type=int, default=64)
        command.add_argument("--max-plies", type=int, default=400)
        command.add_argument("--game-seconds", type=float, default=900 if command is training else 300)
        rollouts = command.add_mutually_exclusive_group()
        rollouts.add_argument("--rollout-policy", choices=ROLLOUT_POLICIES, action="append")
        rollouts.add_argument("--no-rollouts", action="store_true", help="Disable optional rollouts (training default); evaluation otherwise inherits training settings")
        command.add_argument("--rollout-depth", type=int)
        command.add_argument("--rollout-candidates", type=int)
        command.add_argument("--rollout-weight", type=float)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare(args.registry, args.output)
        return 0
    for key in ("seconds", "game_seconds", "max_plies", "simulations", "search_depth", "threads"):
        if not math.isfinite(getattr(args, key)) or getattr(args, key) <= 0:
            parser.error(f"--{key.replace('_', '-')} must be positive and finite")
    if args.command == "train":
        if not math.isfinite(args.novelty_weight) or not 0 <= args.novelty_weight <= .25:
            parser.error("--novelty-weight must be finite and in [0,.25]")
        if not math.isfinite(args.auxiliary_fraction) or not 0 <= args.auxiliary_fraction < 1:
            parser.error("--auxiliary-fraction must be finite and in [0,1)")
        if args.iterations != -1 and args.iterations < 1:
            parser.error("--iterations must be positive or -1 for the time budget")
        for key in ("games_per_iteration", "epochs", "learning_rate", "batch_size", "replay_size", "checkpoint_seconds"):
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
