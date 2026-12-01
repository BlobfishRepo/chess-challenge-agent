"""Offline supervised foundation; engine estimates are never terminal RL labels."""
import argparse
import csv
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter
from types import SimpleNamespace

import torch

from chess_app.mcts.engine_teacher import generate
from chess_app.mcts.extensive_state import atomic_json
from chess_app.mcts.network import enable_learned_value, load_checkpoint, save_checkpoint, with_value_blend
from chess_app.mcts.pretrain import load_corpus, measure
from chess_app.mcts.run_budget import RunBudget
from chess_app.mcts.train import optimize


def fit(args):
    if args.output.exists():
        raise FileExistsError("Foundation output must be new; preserve prior experiments")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True)
    corpus = args.corpus
    if corpus is None:
        if args.engine is None or not args.engine.is_file():
            raise ValueError("Supply --engine /absolute/path/to/stockfish or --corpus for offline reuse")
        bootstrap = args.bootstrap
        atomic_json(args.output / "progress.json", {"phase": "generating_teacher_corpus",
            "positions_requested": args.positions, "rl_verified": False})
        generate(SimpleNamespace(output=args.output / "teacher", engine=args.engine,
            suite=bootstrap / "positions.json", rm_corpus=bootstrap / "teacher.npz",
            rm_manifest=bootstrap / "teacher-manifest.json", positions=args.positions,
            minimum_positions=args.minimum_positions, nodes=args.nodes, temperature_cp=120.,
            threads=args.threads, seed=args.seed, seconds=args.generation_seconds,
            position_seconds=args.position_seconds, progress_path=args.output / "progress.json", ordinary_only=True))
        corpus = args.output / "teacher/teacher.npz"
    corpus = corpus.resolve()
    train, validation, corpus_metadata = load_corpus(corpus)
    if not train or not validation:
        raise ValueError("Supervision needs separate training and validation episodes")
    model, _ = load_checkpoint(args.parent, device=args.device)
    model = with_value_blend(enable_learned_value(model), 0., value_parameterization="heuristic_residual")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    baseline = measure(model, validation, device=args.device, batch_size=args.batch_size)
    save_checkpoint(args.output / "initial.pt", model, metadata={"phase": "before_supervised_foundation"})
    best, best_epoch, best_objective = deepcopy(model.state_dict()), 0, baseline["objective"]
    history, updates = [], 0
    rng = random.Random(args.seed)
    start = perf_counter()
    configuration = {"trainer": "engine-foundation-v1", "arguments": {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "corpus": str(corpus), "corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
        "supervision": "teacher_search_estimate; supervised phase, not reinforcement learning",
        "baseline_validation": baseline, "corpus_metadata": corpus_metadata}
    atomic_json(args.output / "configuration.json", configuration)
    with RunBudget(args.seconds) as budget:
        for epoch in range(1, args.epochs + 1):
            if budget.training_done:
                break
            # Bound each update group so cooperative scheduler stops are checked frequently.
            indices = list(range(len(train)))
            rng.shuffle(indices)
            totals, count = {"policy_loss": 0., "value_loss": 0.}, 0
            for offset in range(0, len(indices), args.batch_size):
                if budget.training_done:
                    break
                batch = [train[index] for index in indices[offset:offset + args.batch_size]]
                losses = optimize(model, optimizer, batch, epochs=1, batch_size=args.batch_size,
                                  device=args.device, rng=rng)
                updates += losses["updates"]
                for key in totals:
                    totals[key] += losses[key] * len(batch)
                count += len(batch)
            if not count:
                break
            reserved = measure(model, validation, device=args.device, batch_size=args.batch_size)
            if reserved["objective"] < best_objective:
                best_objective, best_epoch = reserved["objective"], epoch
                best = deepcopy(model.state_dict())
            record = {"epoch": epoch, "elapsed_seconds": perf_counter()-start,
                "optimizer_updates": updates, **{key: value/count for key, value in totals.items()},
                **{"validation_"+key: reserved[key] for key in ("objective", "policy_kl", "value_mse", "teacher_top_move_agreement")}}
            history.append(record)
            atomic_json(args.output / "progress.json", {"phase": "supervised_foundation", **record,
                "rl_verified": False, "playing_strength_validated": False})
            atomic_json(args.output / "history.json", history)
            print(f"Foundation epoch {epoch}: validation objective={reserved['objective']:.5f}; updates={updates}", flush=True)
            if epoch - best_epoch >= args.patience:
                break
        reason = budget.reason
    save_checkpoint(args.output / "last.pt", model, metadata={"phase": "supervised_foundation", "selected": False})
    model.load_state_dict(best)
    metadata = {"phase": "supervised_foundation", "teacher_corpus_sha256": configuration["corpus_sha256"],
                "value_target": "teacher_search_estimate", "playing_strength_validated": False}
    save_checkpoint(args.output / "best.pt", model, metadata=metadata)
    summary = {"supervised_verified": updates > 0 and best_epoch > 0 and best_objective < baseline["objective"] - 1e-4,
        "rl_verified": False, "playing_strength_validated": False, "best_epoch": best_epoch,
        "optimizer_updates": updates, "train_positions": len(train), "validation_positions": len(validation),
        "baseline_validation": baseline, "final_validation": measure(model, validation, device=args.device),
        "corpus": str(corpus), "seconds": perf_counter()-start, "stop_reason": reason,
        "scope": "Reserved teacher imitation improvement only; RL and playing strength require subsequent experiments"}
    atomic_json(args.output / "summary.json", summary)
    atomic_json(args.output / "progress.json", {"phase": "stopped", **summary})
    if history:
        with (args.output / "metrics.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--bootstrap", type=Path, default=Path("artifacts/mcts/remote-bootstrap-v1"))
    parser.add_argument("--parent", type=Path, default=Path("artifacts/mcts/remote-bootstrap-v1/final.pt"))
    parser.add_argument("--positions", type=int, default=8192)
    parser.add_argument("--minimum-positions", type=int, default=2048)
    parser.add_argument("--nodes", type=int, default=100000)
    parser.add_argument("--position-seconds", type=float, default=5.)
    parser.add_argument("--generation-seconds", type=float, default=14400)
    parser.add_argument("--seconds", type=float, default=7200)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2060000000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    for key in ("positions", "minimum_positions", "nodes", "position_seconds", "generation_seconds", "seconds",
                "epochs", "patience", "batch_size", "learning_rate", "threads"):
        import math
        if not math.isfinite(getattr(args, key)) or getattr(args, key) <= 0:
            parser.error(f"--{key.replace('_', '-')} must be finite and positive")
    if args.minimum_positions > args.positions:
        parser.error("minimum-positions exceeds positions")
    return 0 if fit(args)["supervised_verified"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
