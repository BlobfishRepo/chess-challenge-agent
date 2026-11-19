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


def optimize_policy(model, optimizer, samples, *, epochs, batch_size, device, rng):
    """No value loss: cutoff samples deliberately have no outcome target."""
    import torch
    from chess_app.mcts.train import sample_predictions

    if not samples:
        return {"updates": 0, "policy_loss": None, "value_loss": None}
    indices = list(range(len(samples)))
    totals = [0., 0.]
    count = updates = 0
    model.train()
    for _ in range(epochs):
        rng.shuffle(indices)
        for offset in range(0, len(indices), batch_size):
            batch = [samples[i] for i in indices[offset:offset + batch_size]]
            logits, _, mask, target = sample_predictions(model, batch, device)
            logp = logits.masked_fill(~mask, -1e9).log_softmax(1)
            loss = -(target * logp).sum(1).mean()
            entropy = -(target * target.clamp_min(1e-30).log()).sum(1).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite policy loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            totals[0] += loss.item() * len(batch)
            totals[1] += entropy.item() * len(batch)
            count += len(batch)
            updates += 1
    ce, entropy = (v / count for v in totals)
    return {"updates": updates, "policy_loss": ce, "target_entropy": entropy,
            "policy_kl": max(0., ce - entropy), "value_loss": None,
            "observations": count, "aggregation": "position-weighted across epochs; policy only"}


def runtime(args):
    import torch
    from chess_app.mcts.five_challenge import runtime_devices
    torch.set_num_threads(args.threads)
    return runtime_devices(args.device)


def train(args):
    import torch
    from chess_app.mcts.network import KnowledgePolicyValueNet, load_checkpoint, save_checkpoint, value_evaluator_name
    from chess_app.mcts.five_challenge import inference_evaluator
    from chess_app.mcts.search import MCTSAgent, SearchConfig
    from chess_app.mcts.train import collect_game
    from chess_app.mcts.reporting import export_report, plotting_available

    document, specs = load_manifest(args.manifest)
    devices = runtime(args)
    if args.export_plots:
        plotting_available()
    model, _ = load_checkpoint(args.parent, device=args.device)
    if not isinstance(model, KnowledgePolicyValueNet) or value_evaluator_name(model) != "heuristic":
        raise ValueError("Use the current knowledge-policy checkpoint with fixed heuristic values")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    initial_parameters = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    config = SearchConfig(simulations=args.simulations, max_depth=args.search_depth)
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                  check=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
    metadata = {"profile": "full-starting-board-policy-v1", "parent_sha256": sha256(args.parent),
                "manifest_sha256": sha256(args.manifest), "value_evaluator": "heuristic"}
    write_json(output / "configuration.json", {
        "profile": metadata["profile"], "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "code_revision": revision, "value_evaluator": "heuristic", "value_learning_enabled": False,
        "devices": devices, "initial_fen": chess.STARTING_FEN,
        "manifest": document, "manifest_sha256": metadata["manifest_sha256"],
        "parent_checkpoint_sha256": metadata["parent_sha256"],
        "challenges": [{"name": spec.name, "grammar": spec.text} for spec in specs],
        "search": asdict(config), "exploration": {"novelty_weight": 0},
        "supervision": "MCTS visit distribution on all played trajectories; policy cross-entropy only",
        "truncation": "Retain search-policy targets; terminal outcomes remain missing. No fabricated draws or TD targets.",
        "selection": "Fixed final training-time checkpoint; final evaluation is never used for selection",
        "loss_aggregation": "position-weighted across replay epochs; policy-only search targets",
        "evaluation_path": "evaluation/results.json",
        "validation_role": "No endgame proof or witness metric is used for full-game strength"})
    save_checkpoint(output / "initial.pt", model, metadata=metadata)
    replay = []
    iterations = []
    attempt = 0
    last_checkpoint = perf_counter()
    print("Full games: standard 32-piece starting board; six reviewed challenges plus standard chess", flush=True)
    print("Runtime devices:", json.dumps(devices), flush=True)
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
                agent = MCTSAgent(config, evaluator, seed=game_seed)
                game = ChessGame(spec.challenge, color)
                samples, record = collect_game(game, agent, max_plies=args.max_plies, seed=game_seed,
                    max_seconds=budget.remaining(args.game_seconds), progress=True, knowledge=True,
                    keep_cutoff_policy=True, stop_requested=lambda: budget.training_done)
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
                                     device=args.device, rng=rng)
            if args.device.startswith("cuda"):
                torch.cuda.synchronize(args.device)
            record = {"iteration": iteration, "episodes": episodes, "losses": losses,
                      "replay_samples": len(replay), "teacher_replay_samples": 0,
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
                                metadata={**metadata, "iteration": iteration})
                last_checkpoint = perf_counter()
            print(f"Round {iteration}: updates={losses['updates']}; policy loss={losses['policy_loss']}; "
                  f"weight change L2={record['parameter_change_l2']:.6f}", flush=True)
        save_checkpoint(output / "final.pt", model, optimizer=optimizer, metadata={**metadata, "iteration": len(iterations)})
        summary = {"profile": metadata["profile"], "stop_reason": budget.reason,
                   "iterations": len(iterations), "attempts": attempt,
                   "optimizer_updates": sum(r["losses"]["updates"] for r in iterations),
                   "completed_games": sum(g["outcome"] == "completed" for r in iterations for g in r["episodes"]),
                   "cutoffs": sum(g["outcome"] == "truncated" for r in iterations for g in r["episodes"]),
                   "seconds": perf_counter() - budget.started, "devices": devices,
                   "value_evaluator": "heuristic", "value_learning_enabled": False,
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
    from chess_app.mcts.search import MCTSAgent, SearchConfig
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
    config = SearchConfig(simulations=args.simulations, max_depth=args.search_depth)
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
                    (lambda seed, ev=evaluator: MCTSAgent(config, ev, seed=seed))
                rows = []
                for index, spec in enumerate(specs):
                    if budget.training_done:
                        break
                    print(f"Final evaluation: {name}, {spec.name} ({args.games_per_challenge} games)", flush=True)
                    match = evaluate_matches(factory, (spec,), opponent="heuristic_mcts",
                        opponent_factory=lambda seed: MCTSAgent(config, seed=seed),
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
                  "devices": devices}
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
    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare(args.registry, args.output)
        return 0
    for key in ("seconds", "game_seconds", "max_plies", "simulations", "search_depth", "threads"):
        if not math.isfinite(getattr(args, key)) or getattr(args, key) <= 0:
            parser.error(f"--{key.replace('_', '-')} must be positive and finite")
    if args.command == "train":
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
