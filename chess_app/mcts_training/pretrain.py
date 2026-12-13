"""Episode-disjoint teacher distillation before reward-machine self-play.

Teacher search values are supervised estimates, never reported as game outcomes.
The numeric corpus persists across phases so self-play can retain its foundation.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter

import chess
import numpy as np
import torch

from chess_app.core import ChessGame
from chess_app.grammar.serializer import challenge_text
from chess_app.mcts_training.io import suite_fingerprint, write_json
from chess_app.mcts_training.knowledge import knowledge_inputs, observation_group
from chess_app.mcts_training.network import (KnowledgePolicyValueNet, SpatialKnowledgePolicyValueNet,
                                    EngineKnowledgePolicyValueNet, LearnedValuePolicyValueNet,
                                    load_checkpoint, save_checkpoint)
from chess_app.mcts_training.search import HeuristicEvaluator, MCTSAgent, SearchConfig
from chess_app.mcts_training.train import Sample, optimize, sample_predictions
from chess_app.rl.challenges import PRESETS
from chess_app.rl.encoding import encode_move
from chess_app.rl.mate_positions import generate_suite, load_suite, symmetry_group, write_suite
from chess_app.rl.observations import encode_observation
from chess_app.rl.opponents import MaterialAgent


def save_corpus(path, samples, splits, metadata):
    width = max(len(sample.actions) for sample in samples)
    actions = np.full((len(samples), width), -1, dtype=np.int32)
    policy = np.zeros_like(actions, dtype=np.float32)
    base = np.zeros_like(policy)
    features = np.zeros((len(samples), width, 16), dtype=np.float32)
    for row, sample in enumerate(samples):
        size = len(sample.actions)
        actions[row, :size] = sample.actions
        policy[row, :size] = sample.probabilities
        base[row, :size] = sample.base_policy
        features[row, :size] = sample.move_features
    arrays = {("metadata_obs" if key == "metadata" else key):
              np.stack([sample.observation[key] for sample in samples]) for key in samples[0].observation}
    arrays.update(actions=actions, policy=policy, base_policy=base, move_features=features,
                  values=np.asarray([sample.value for sample in samples], dtype=np.float32),
                  base_values=np.asarray([sample.base_value for sample in samples], dtype=np.float32),
                  splits=np.asarray(splits), metadata=np.asarray(json.dumps(metadata)))
    with path.open("xb") as handle:
        np.savez_compressed(handle, **arrays)


def load_corpus(path):
    train, validation = [], []
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
        metadata = json.loads(str(data["metadata"].item()))
        if metadata.get("format") != "knowledge-teacher-corpus-v1":
            raise ValueError("incompatible teacher corpus")
        for row, split in enumerate(data["splits"]):
            if split not in ("train", "validation"):
                raise ValueError("unknown corpus split")
            size = int((data["actions"][row] >= 0).sum())
            if not size:
                raise ValueError("teacher sample has no actions")
            policy = data["policy"][row, :size].copy()
            base = data["base_policy"][row, :size].copy()
            if (not np.isfinite(policy).all() or not np.isfinite(base).all()
                    or np.any(policy < 0) or np.any(base <= 0)
                    or not np.isclose(policy.sum(), 1) or not np.isclose(base.sum(), 1)):
                raise ValueError("invalid teacher probabilities")
            sample = Sample({key: data[key][row].copy() for key in
                             ("board", "metadata_obs", "grammar", "reward_machine", "rm_global")},
                            data["actions"][row, :size].tolist(), policy.tolist(),
                            float(data["values"][row]), base.tolist(), float(data["base_values"][row]),
                            data["move_features"][row, :size].copy(), "teacher_search_estimate")
            sample.observation["metadata"] = sample.observation.pop("metadata_obs")
            if not -1 <= sample.value <= 1 or not -1 <= sample.base_value <= 1:
                raise ValueError("invalid teacher value")
            (train if split == "train" else validation).append(sample)
    if not train or not validation:
        raise ValueError("teacher corpus needs both splits")
    return train, validation, metadata


def generate_corpus(output, suite, *, positions=768, simulations=64, seed=0, reserved_manifest=None):
    rng = random.Random(seed)
    samples, splits, index = [], [], []
    groups = set()
    reserved = ({row["group_sha256"]: row["split"] for row in
                 json.loads(Path(reserved_manifest).read_text(encoding="utf-8"))["positions_index"]}
                if reserved_manifest else {})
    train_forbidden = {position.group for position in suite.test}
    started = perf_counter()

    def add(game, split, episode, kind):
        group = observation_group(game)
        if group in groups:
            return
        group_hash = hashlib.sha256(repr(group).encode()).hexdigest()
        if group_hash in reserved and reserved[group_hash] != split:
            return
        if split == "train" and len(game.board.piece_map()) == 3 and symmetry_group(game.board) in train_forbidden:
            return
        result = MCTSAgent(SearchConfig(simulations=simulations), seed=seed + len(samples)).search(game)
        moves = tuple(result.policy)
        base, value, features = knowledge_inputs(game, moves)
        samples.append(Sample(encode_observation(game.snapshot()), [encode_move(chess.Move.from_uci(move)) for move in moves],
                              list(result.policy.values()), result.value, base, value, features, "teacher_search_estimate"))
        splits.append(split)
        groups.add(group)
        index.append({"episode": episode, "split": split, "kind": kind,
                      "group_sha256": group_hash,
                      "initial_fen": game.snapshot().initial_fen, "history": list(game.snapshot().history),
                      "grammar": challenge_text(game.challenge), "challenged_color": game.challenged_color,
                      "teacher_value_estimate": result.value})
        if len(samples) % 64 == 0:
            print(f"teacher positions {len(samples)}/{positions}; {perf_counter() - started:.1f}s", flush=True)

    names = ("standard", "no_queen", "standard", "capture_within_20", "pawn_then_knight", "no_castling", "achieve_capture")
    full_target = max(16, int(positions * .8))
    for episode in range(max(32, positions // 8)):
        split = "validation" if episode % 5 == 4 else "train"
        name = names[episode % len(names)]
        game = ChessGame(PRESETS[name], bool(rng.getrandbits(1)))
        material = MaterialAgent(rng)
        for ply in range(96):
            if game.is_over:
                break
            if ply >= 8 and ply % 3 == 2 and len(samples) < full_target:
                add(game, split, episode, "game_position")
            if len(samples) >= full_target:
                break
            if ply < 8 or rng.random() < .3:
                move = rng.choice(game.compliant_moves())
            else:
                move = material.choose_move(game.snapshot())
            game.submit_move(move)
        if len(samples) >= full_target:
            break
    # Basic tactical positions supplement broad game states without crossing
    # the existing geometric/color-family split.
    for number in range(positions * 3):
        if len(samples) >= positions:
            break
        split = "validation" if number % 5 == 4 else "train"
        pool = suite.test if split == "validation" else suite.train
        position = pool[(number // 5 if split == "validation" else number) % len(pool)]
        board = chess.Board(position.fen)
        add(ChessGame("CHALLENGE()", board.turn, position.fen), split, f"mate-{position.group}", "tactic")
    if len(samples) < min(positions, 32) or "validation" not in splits:
        raise ValueError("insufficient disjoint teacher samples")
    metadata = {"format": "knowledge-teacher-corpus-v1", "suite_sha256": suite_fingerprint(suite),
                "positions": len(samples), "split_counts": dict(Counter(splits)),
                "kind_counts": dict(Counter(row["kind"] for row in index)),
                "grammar_counts": dict(Counter(row["grammar"] for row in index)),
                "teacher_simulations": simulations, "seed": seed,
                "reserved_manifest": str(reserved_manifest) if reserved_manifest else None,
                "value_target": "MCTS teacher estimate, not a terminal result",
                "split": "Episode-disjoint full games; symmetry-disjoint tactics; all repeated observation groups removed.",
                "seconds": perf_counter() - started}
    save_corpus(output / "teacher.npz", samples, splits, metadata)
    write_json(output / "teacher-manifest.json", {**metadata, "positions_index": index})
    return metadata


@torch.inference_mode()
def measure(model, samples, *, device="cpu", batch_size=128):
    model.eval()
    totals = np.zeros(3)
    for offset in range(0, len(samples), batch_size):
        batch = samples[offset:offset + batch_size]
        logits, values, mask, target = sample_predictions(model, batch, device)
        logp = logits.masked_fill(~mask, -1e9).log_softmax(1)
        kl = (target * (target.clamp_min(1e-30).log() - logp)).sum(1)
        mse = (values - torch.tensor([sample.value for sample in batch], device=device)).square()
        agreement = (logits.masked_fill(~mask, -1e9).argmax(1) == target.argmax(1)).float()
        totals += [float(kl.sum()), float(mse.sum()), float(agreement.sum())]
    kl, mse, agreement = (totals / len(samples)).tolist()
    return {"samples": len(samples), "policy_kl": kl, "value_mse": mse,
            "teacher_top_move_agreement": agreement, "objective": kl + mse,
            "scope": "Teacher imitation on reserved episodes; not playing strength."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--reserve-manifest", type=Path, help="Preserve earlier corpus split assignments when expanding data.")
    parser.add_argument("--positions", type=int, default=768)
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=0,
                        help="Stop after this many epochs without reserved-objective improvement; 0 disables.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--seed", type=int, default=20261114)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--engine-residual", action="store_true",
                        help="Use v4 correction limits for stronger offline engine supervision.")
    parser.add_argument("--policy-scale", type=float)
    parser.add_argument("--value-scale", type=float)
    parser.add_argument("--policy-temperature", type=float, default=1.0,
                        help="Sharpen teacher visit targets before distillation; save transformed replay separately.")
    args = parser.parse_args(argv)
    if min(args.positions, args.simulations, args.epochs, args.batch_size, args.threads) < 1 or not 0 < args.learning_rate < 1:
        raise ValueError("positive counts and learning rate in (0, 1) required")
    if args.patience < 0:
        raise ValueError("patience cannot be negative")
    if not 0 < args.policy_temperature <= 1:
        raise ValueError("policy-temperature must be in (0, 1]")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    suite = load_suite(args.suite) if args.suite else generate_suite(240, 20261114)
    args.output.mkdir(parents=True, exist_ok=False)
    write_suite(args.output / "positions.json", suite)
    corpus = args.corpus
    if corpus is None:
        generate_corpus(args.output, suite, positions=args.positions, simulations=args.simulations, seed=args.seed,
                        reserved_manifest=args.reserve_manifest)
        corpus = args.output / "teacher.npz"
    if args.generate_only:
        return 0
    train, validation, metadata = load_corpus(corpus)
    if metadata["suite_sha256"] != suite_fingerprint(suite):
        raise ValueError("corpus does not match supplied suite")
    if args.policy_temperature != 1:
        for sample in train + validation:
            probabilities = np.asarray(sample.probabilities, dtype=np.float64)
            positive = probabilities > 0
            logits = np.log(probabilities[positive]) / args.policy_temperature
            probabilities[positive] = np.exp(logits - logits.max())
            probabilities /= probabilities.sum()
            sample.probabilities = probabilities.tolist()
        metadata = {**metadata, "policy_temperature": args.policy_temperature, "parent_corpus": str(corpus.resolve())}
        corpus = args.output / "teacher-targets.npz"
        save_corpus(corpus, train + validation, ["train"] * len(train) + ["validation"] * len(validation), metadata)
    if args.resume:
        model, document = load_checkpoint(args.resume, device=args.device)
        if not isinstance(model, KnowledgePolicyValueNet) or document.get("metadata", {}).get("suite_sha256") != suite_fingerprint(suite):
            raise ValueError("resume needs residual model and matching suite")
        if args.engine_residual and not isinstance(model, EngineKnowledgePolicyValueNet):
            raise ValueError("engine-residual cannot reinterpret an older checkpoint; omit --resume for v4")
    else:
        model = (EngineKnowledgePolicyValueNet() if args.engine_residual else SpatialKnowledgePolicyValueNet()).to(args.device)
    for key in ("policy_scale", "value_scale"):
        requested = getattr(args, key)
        if requested is not None:
            if not 0 <= requested <= 1:
                raise ValueError("correction scales must be in [0, 1]")
            if key == "value_scale" and isinstance(model, LearnedValuePolicyValueNet) and requested != 1:
                raise ValueError("v5 neural values require value-scale=1; use the original v4 checkpoint for heuristic values")
            setattr(model, key, requested)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    checkpoint_metadata = {"suite_sha256": suite_fingerprint(suite), "teacher_replay": str(corpus.resolve()),
                           "method": "bounded heuristic residual with shared move scorer; teacher distillation"}
    save_checkpoint(args.output / "initial.pt", model, metadata=checkpoint_metadata)
    baseline = measure(model, validation, device=args.device, batch_size=args.batch_size)
    foundation = measure(KnowledgePolicyValueNet().to(args.device), validation,
                         device=args.device, batch_size=args.batch_size)
    best_score, best_epoch = baseline["objective"], 0
    best = deepcopy(model.state_dict())
    rng = random.Random(args.seed)
    updates = 0
    history = []
    started = perf_counter()
    for epoch in range(args.epochs):
        losses = optimize(model, optimizer, train, epochs=1, batch_size=args.batch_size, device=args.device, rng=rng)
        updates += losses["updates"]
        reserved = measure(model, validation, device=args.device, batch_size=args.batch_size)
        if reserved["objective"] < best_score:
            best_score, best_epoch = reserved["objective"], epoch + 1
            best = deepcopy(model.state_dict())
        history.append({"epoch": epoch + 1, "training": losses, "validation": reserved})
        print(f"epoch {epoch + 1}/{args.epochs}: validation KL {reserved['policy_kl']:.4f}, "
              f"MSE {reserved['value_mse']:.4f}, agreement {reserved['teacher_top_move_agreement']:.1%}", flush=True)
        if args.patience and epoch + 1 - best_epoch >= args.patience:
            print(f"early stop: no reserved-objective improvement for {args.patience} epochs", flush=True)
            break
    save_checkpoint(args.output / "last.pt", model, optimizer=optimizer, metadata=checkpoint_metadata)
    model.load_state_dict(best)
    # Final uses best reserved-set weights; omit optimizer from another epoch.
    save_checkpoint(args.output / "final.pt", model, metadata={**checkpoint_metadata, "selected_epoch": best_epoch})
    final = measure(model, validation, device=args.device, batch_size=args.batch_size)
    summary = {"baseline_validation": baseline, "heuristic_validation": foundation,
               "final_validation": final, "selected_epoch": best_epoch,
               "optimizer_updates": updates, "train_positions": len(train), "validation_positions": len(validation),
               "epochs_requested": args.epochs, "epochs_run": len(history), "patience": args.patience,
               "epochs": history, "seconds": perf_counter() - started, "device": args.device,
               "torch": torch.__version__, "corpus": str(corpus.resolve()),
               "correction_scales": {"policy": model.policy_scale, "value": model.value_scale},
               "correction_limits": {"policy": model.policy_limit, "value": model.value_limit},
               "resume": str(args.resume) if args.resume else None,
               "policy_temperature": metadata.get("policy_temperature", 1.0),
               "playing_strength_validated": False}
    write_json(args.output / "summary.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "epochs"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
