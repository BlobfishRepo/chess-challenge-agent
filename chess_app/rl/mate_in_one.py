"""Train/evaluate a one-move chess diagnostic using the existing masked PPO network.

Examples:
    python -m chess_app.rl.mate_in_one train --output runs/mate-in-one
    python -m chess_app.rl.mate_in_one evaluate --model runs/mate-in-one/seed-0/final_model.zip --suite runs/mate-in-one/positions.json
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from importlib.metadata import version
from pathlib import Path

import chess
import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from chess_app.agents.ppo_agent import CHECKPOINT_SCHEMA, validate_checkpoint
from chess_app.core import ChessGame
from chess_app.rl.encoding import decode_action, encode_move, moves_to_mask
from chess_app.rl.evaluate import write_report
from chess_app.rl.features import ChessFeaturesExtractor
from chess_app.rl.mate_env import MateInOneEnv
from chess_app.rl.mate_positions import MatePosition, PositionSuite, generate_suite, load_suite, write_suite
from chess_app.rl.observations import encode_observation

EXPERIMENT_VERSION = 1


def evaluate_positions(model: MaskablePPO, positions: tuple[MatePosition, ...]) -> dict:
    """Measure top-choice success and exact success probability when sampling.

    Summing the masked policy's probability of ALL mating moves gives the exact
    expectation of sampled play. No Monte Carlo repetitions or RNG changes are
    necessary. Solution labels are never passed to the network or legal mask.
    """
    if not positions:
        raise ValueError("evaluation requires at least one position")
    observations, masks, boards = [], [], []
    for position in positions:
        board = chess.Board(position.fen)
        boards.append(board)
        game = ChessGame(challenged_color=board.turn, fen=position.fen)
        observations.append(encode_observation(game.snapshot()))
        masks.append(moves_to_mask(board.legal_moves))
    batch = {key: np.stack([obs[key] for obs in observations]) for key in observations[0]}
    legal_masks = np.stack(masks)
    was_training = model.policy.training
    model.policy.set_training_mode(False)
    try:
        with torch.no_grad():
            tensors, _ = model.policy.obs_to_tensor(batch)
            distribution = model.policy.get_distribution(tensors, action_masks=legal_masks)
            probabilities = distribution.distribution.probs.cpu().numpy().copy()
    finally:
        model.policy.set_training_mode(was_training)
    details = []
    for position, board, mask, probs in zip(positions, boards, masks, probabilities):
        best_action = int(probs.argmax())
        if not mask[best_action]:
            raise RuntimeError("masked policy selected an illegal action")
        mating_actions = [encode_move(chess.Move.from_uci(uci)) for uci in position.mating_moves]
        best_move = decode_action(best_action, board).uci()
        details.append({
            "position": position.name, "fen": position.fen, "best_move": best_move,
            "best_move_is_mate": best_move in position.mating_moves,
            "sampled_success_probability": float(probs[mating_actions].sum()),
            "random_success_probability": len(mating_actions) / int(mask.sum()),
            "legal_moves": int(mask.sum()), "mating_moves": list(position.mating_moves),
        })
    return {
        "positions": len(details),
        "deterministic_success_rate": sum(row["best_move_is_mate"] for row in details) / len(details),
        "sampled_success_probability": sum(row["sampled_success_probability"] for row in details) / len(details),
        "random_success_probability": sum(row["random_success_probability"] for row in details) / len(details),
        "by_position": details,
    }


def evaluate_suite(model: MaskablePPO, suite: PositionSuite) -> dict:
    validate_checkpoint(model)
    return {"train": evaluate_positions(model, suite.train), "test": evaluate_positions(model, suite.test)}


def compact(report: dict) -> dict:
    return {split: {key: value for key, value in metrics.items() if key != "by_position"}
            for split, metrics in report.items()}


def print_progress(seed: int, steps: int, total: int, report: dict, elapsed: float) -> None:
    training, test = report["train"], report["test"]
    print(
        f"[seed {seed}] {steps}/{total} decisions | "
        f"train: {training['deterministic_success_rate']:.1%} "
        f"(sampled {training['sampled_success_probability']:.1%}) | "
        f"held out: {test['deterministic_success_rate']:.1%} "
        f"(sampled {test['sampled_success_probability']:.1%}) | {elapsed:.1f}s",
        flush=True,
    )


class MateProgressCallback(BaseCallback):
    def __init__(self, suite: PositionSuite, seed: int, total: int, every: int, curve: list[dict]):
        super().__init__()
        self.suite, self.seed, self.total, self.every = suite, seed, total, every
        self.curve = curve
        self.started = time.perf_counter()

    def _on_step(self) -> bool:
        if self.every and self.num_timesteps % self.every == 0:
            report = compact(evaluate_suite(self.model, self.suite))
            self.curve.append({"phase": "periodic", "timesteps": self.num_timesteps,
                               "optimizer_epochs": self.model._n_updates, **report})
            print_progress(self.seed, self.num_timesteps, self.total, report, time.perf_counter() - self.started)
            for split in ("train", "test"):
                self.logger.record(f"mate/{split}_success", report[split]["deterministic_success_rate"])
                self.logger.record(f"mate/{split}_sampled_success", report[split]["sampled_success_probability"])
        return True


def make_model(env, args, seed: int) -> MaskablePPO:
    # Same feature extractor and actor/critic heads as full-game train.py.
    model = MaskablePPO(
        "MultiInputPolicy", env, seed=seed, device=args.device,
        learning_rate=args.learning_rate, gamma=0.995, ent_coef=args.ent_coef,
        n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.n_epochs,
        policy_kwargs={"features_extractor_class": ChessFeaturesExtractor,
                       "normalize_images": False, "net_arch": {"pi": [128], "vf": [128]}},
        verbose=0,
    )
    model.chess_schema = dict(CHECKPOINT_SCHEMA)
    model.chess_task = "mate_in_one"
    return model


def train_experiment(args) -> int:
    if args.timesteps < 1 or args.n_epochs < 1 or args.eval_every < 0:
        raise ValueError("timesteps/epochs must be positive and eval-every nonnegative")
    if args.n_steps < 2 or args.batch_size < 2 or args.n_steps % args.batch_size:
        raise ValueError("n-steps must be >= 2 and divisible by batch-size >= 2")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds):
        raise ValueError("training seeds must be unique nonnegative integers")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0 or not math.isfinite(args.ent_coef) or args.ent_coef < 0:
        raise ValueError("learning-rate must be finite and positive; ent-coef finite and nonnegative")
    if args.output.exists():
        raise ValueError("output already exists; choose a new run directory")
    if args.suite is not None and args.extra_defender:
        raise ValueError("--extra-defender applies to generated positions; omit it when loading --suite")
    suite = load_suite(args.suite) if args.suite is not None else generate_suite(
        args.positions, args.dataset_seed, extra_defender=args.extra_defender
    )
    args.output.mkdir(parents=True, exist_ok=False)
    write_suite(args.output / "positions.json", suite)
    configuration = {
        "experiment_version": EXPERIMENT_VERSION, "checkpoint_schema": CHECKPOINT_SCHEMA,
        "task": "one move; +1 checkmate, 0 otherwise; always terminated, never truncated",
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("torch", "numpy", "gymnasium", "stable-baselines3", "sb3-contrib", "chess")},
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "train_positions": len(suite.train), "held_out_positions": len(suite.test),
    }
    write_report(args.output / "configuration.json", configuration)
    print(f"Run directory: {args.output.resolve()}", flush=True)
    print(f"Mate-in-one: {len(suite.train)} training / {len(suite.test)} held-out positions; seeds {args.seeds}.", flush=True)
    results = []
    for seed in args.seeds:
        folder = args.output / f"seed-{seed}"
        folder.mkdir()
        env = Monitor(MateInOneEnv(suite.train))
        model = None
        curve = []
        try:
            model = make_model(env, args, seed)
            model.set_logger(configure(str(folder), ["csv"]))
            initial = evaluate_suite(model, suite)
            model.save(folder / "untrained_model.zip")
            curve.append({"phase": "initial", "timesteps": 0, "optimizer_epochs": 0, **compact(initial)})
            print(f"[seed {seed}] Random baseline: train {initial['train']['random_success_probability']:.1%}; "
                  f"held out {initial['test']['random_success_probability']:.1%}.", flush=True)
            print_progress(seed, 0, args.timesteps, initial, 0.0)
            callback = MateProgressCallback(suite, seed, args.timesteps, args.eval_every, curve)
            model.learn(total_timesteps=args.timesteps, callback=callback)
            model.save(folder / "final_model.zip")
            final = evaluate_suite(model, suite)
            curve.append({"phase": "final", "timesteps": model.num_timesteps,
                          "optimizer_epochs": model._n_updates, **compact(final)})
            print_progress(seed, model.num_timesteps, args.timesteps, final, time.perf_counter() - callback.started)
            write_report(folder / "learning_curve.json", curve)
            write_report(folder / "evaluation.json", {"initial": initial, "trained": final})
            result = {"seed": seed, "timesteps": model.num_timesteps,
                      "initial": compact(initial), "trained": compact(final),
                      "training_target_met": final["train"]["deterministic_success_rate"] >= 0.9}
            results.append(result)
            print(f"[seed {seed}] 90% training-position target: {'MET' if result['training_target_met'] else 'NOT MET'}", flush=True)
        except KeyboardInterrupt:
            if model is not None:
                model.save(folder / "interrupted_model.zip")
            write_report(folder / "interrupted_learning_curve.json", curve)
            write_report(args.output / "summary.json", {"status": "interrupted", "runs": results})
            print("Interrupted; available checkpoint and diagnostics saved.", flush=True)
            return 130
        finally:
            env.close()
    averages = {split: {metric: {
        "mean": float(np.mean([r["trained"][split][metric] for r in results])),
        "std": float(np.std([r["trained"][split][metric] for r in results])),
    } for metric in ("deterministic_success_rate", "sampled_success_probability")} for split in ("train", "test")}
    summary = {"status": "complete", "runs": results, "final_across_seeds": averages}
    write_report(args.output / "summary.json", summary)
    print(json.dumps({"final_across_seeds": averages}, indent=2), flush=True)
    return 0


def evaluate_experiment(args) -> int:
    if args.output is not None and args.output.exists():
        raise ValueError("output already exists; choose a new report path")
    suite = load_suite(args.suite)
    model = MaskablePPO.load(args.model, device=args.device)
    report = {"model": str(args.model), "suite": str(args.suite), "trained": evaluate_suite(model, suite)}
    reference = args.initial_model
    if reference is None:
        candidate = args.model.parent / "untrained_model.zip"
        reference = candidate if candidate.is_file() else None
    if reference is not None:
        report["initial_model"] = str(reference)
        report["initial"] = evaluate_suite(MaskablePPO.load(reference, device=args.device), suite)
    if args.output is not None:
        write_report(args.output, report)
    print(json.dumps({name: compact(report[name]) for name in ("initial", "trained") if name in report}, indent=2), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Create a suite, train fresh policies, and compare to initial/random baselines.")
    training.add_argument("--output", type=Path, required=True, help="NEW run directory.")
    training.add_argument("--suite", type=Path, help="Use a saved suite instead of generating positions.")
    training.add_argument("--positions", type=int, default=100, help="Generated count, a multiple of 20; default: 80 train / 20 held out.")
    training.add_argument("--extra-defender", action="store_true", help="Add a defending knight or bishop; required above 360 generated positions.")
    training.add_argument("--dataset-seed", type=int, default=0)
    training.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    training.add_argument("--timesteps", type=int, default=20000, help="Learner decisions PER seed; rounded up to complete rollouts.")
    training.add_argument("--n-steps", type=int, default=256)
    training.add_argument("--batch-size", type=int, default=64)
    training.add_argument("--n-epochs", type=int, default=4)
    training.add_argument("--learning-rate", type=float, default=3e-4)
    training.add_argument("--ent-coef", type=float, default=0.01)
    training.add_argument("--eval-every", type=int, default=1000, help="Print accuracy every N decisions; 0 disables periodic evaluation.")
    evaluation = commands.add_parser("evaluate", help="Evaluate each position once, including exact sampled-move success probability.")
    evaluation.add_argument("--model", type=Path, required=True)
    evaluation.add_argument("--suite", type=Path, required=True)
    evaluation.add_argument("--initial-model", type=Path, help="Default: untrained_model.zip beside the selected checkpoint, if present.")
    evaluation.add_argument("--output", type=Path, help="NEW JSON report; otherwise print summary only.")
    for command in (training, evaluation):
        command.add_argument("--device", default="cpu")
        command.add_argument("--torch-threads", type=int, default=1)
    args = parser.parse_args(argv)
    if args.torch_threads < 1:
        parser.error("torch-threads must be positive")
    torch.set_num_threads(args.torch_threads)
    try:
        return train_experiment(args) if args.command == "train" else evaluate_experiment(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
