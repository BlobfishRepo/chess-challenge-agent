"""Fixed development validation and frozen-opponent checkpoint benchmarks."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from chess_app.mcts_training.io import write_json


def board_key(observation):
    """Ignore grammar, SELF and clocks, preserving pieces/EP/turn/castling."""
    board = np.asarray(observation["board"], dtype=np.uint8)
    metadata = np.asarray(observation["metadata"])[[0, 2, 3, 4, 5]].astype(np.uint8)
    return hashlib.sha256(board.tobytes() + metadata.tobytes()).digest()


@torch.inference_mode()
def measure_policy(model, samples, *, device, batch_size):
    from chess_app.mcts_training.train import sample_predictions

    if not samples:
        raise ValueError("fixed policy diagnostic needs nonempty samples")
    was_training = model.training
    model.eval()
    totals = np.zeros(3)
    try:
        for offset in range(0, len(samples), batch_size):
            batch = samples[offset:offset + batch_size]
            logits, _, mask, target = sample_predictions(model, batch, device)
            logp = logits.masked_fill(~mask, -1e9).log_softmax(1)
            ce = -(target * logp).sum(1)
            entropy = -(target * target.clamp_min(1e-30).log()).sum(1)
            agreement = (logits.masked_fill(~mask, -1e9).argmax(1) == target.argmax(1)).float()
            totals += [ce.sum().item(), (ce - entropy).sum().item(), agreement.sum().item()]
    finally:
        model.train(was_training)
    ce, kl, agreement = (totals / len(samples)).tolist()
    return {"samples": len(samples), "cross_entropy": ce, "policy_kl": max(0, kl),
            "teacher_top_move_agreement": agreement}


class FixedPolicyValidation:
    def __init__(self, path: Path, suite_sha256: str):
        from chess_app.mcts_training.pretrain import load_corpus

        self.train, self.validation, metadata = load_corpus(path)
        if metadata["suite_sha256"] != suite_sha256:
            raise ValueError("fixed policy validation corpus has a different suite")
        self.reserved = {board_key(sample.observation) for sample in self.validation}
        # Conservative board-only exclusion applies to the reference training set too.
        self.train = [sample for sample in self.train if board_key(sample.observation) not in self.reserved]
        if not self.train:
            raise ValueError("no disjoint fixed training-reference positions remain")
        with Path(path).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        self.metadata = {"corpus": str(Path(path).resolve()), "corpus_sha256": digest,
                         "training_reference_positions": len(self.train), "validation_positions": len(self.validation),
                         "reserved_board_groups": len(self.reserved),
                         "isolation": "No reserved board/EP/turn/castling state enters new teacher or self-play optimization.",
                         "scope": "Fixed teacher-imitation development split, previously used for model selection; not a blind final test.",
                         "parent_history": "Earlier parent self-play exposure is not audited by this continuation."}

    def exclude_reserved(self, samples):
        return [sample for sample in samples if board_key(sample.observation) not in self.reserved]

    def measure(self, model, *, device, batch_size):
        return {"training_reference": measure_policy(model, self.train, device=device, batch_size=batch_size),
                "validation": measure_policy(model, self.validation, device=device, batch_size=batch_size),
                "corpus_sha256": self.metadata["corpus_sha256"], "scope": self.metadata["scope"]}


def paired_score_interval(episodes):
    """Conservative pointwise 95% Hoeffding interval on paired-color scores."""
    groups = defaultdict(list)
    credit = {"win": 1., "draw": .5, "loss": 0., "truncated": 0.}
    for row in episodes:
        groups[row["seed"]].append(row)
    if not groups or any(len(pair) != 2 or {r["color"] for r in pair} != {"white", "black"}
                         for pair in groups.values()):
        raise ValueError("benchmark scores require complete paired-color observations")
    scores = [sum(credit[row["outcome"]] for row in pair) / 2 for pair in groups.values()]
    mean = float(np.mean(scores))
    radius = math.sqrt(math.log(2 / .05) / (2 * len(scores)))
    return {"score": mean, "lower": max(0., mean - radius), "upper": min(1., mean + radius),
            "pairs": len(scores), "confidence": .95,
            "method": "two-sided pointwise Hoeffding interval on color-pair means; cutoffs earn zero credit",
            "scope": "Repeated fixed development benchmark; not Elo, not a simultaneous confidence band."}


def checkpoint_benchmark(candidate, parent, config, challenges, *, output, iteration,
                         games, challenge_games, seed, max_plies, max_seconds):
    from chess_app.mcts_training.search import MCTSAgent
    from chess_app.mcts_training.validation import evaluate_matches
    from chess_app.rl.challenges import load_challenges
    from time import perf_counter

    started = perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    factory = lambda game_seed: MCTSAgent(config, candidate, seed=game_seed)
    opponents = {"parent": lambda game_seed: MCTSAgent(config, parent, seed=game_seed),
                 "heuristic": lambda game_seed: MCTSAgent(config, seed=game_seed)}
    report = {"iteration": iteration, "seed": seed, "simulations": config.simulations,
              "max_depth": config.max_depth, "max_game_seconds": max_seconds, "max_plies": max_plies,
              "matches": {}, "scope": "Fixed paired development matches; no automatic promotion or Elo claim."}
    schedules = [("standard", load_challenges(["standard"]), games, seed)]
    if challenge_games:
        schedules.append(("challenges", challenges, challenge_games, seed + 1000000))
    for scope, presets, count, match_seed in schedules:
        for name, opponent in opponents.items():
            key = f"{scope}-{name}"
            print(f"Checkpoint {iteration}: {key} ({count} games)", flush=True)
            match = evaluate_matches(factory, presets, opponent=name, opponent_factory=opponent,
                                     games=count, seed=match_seed, max_plies=max_plies,
                                     max_seconds=max_seconds, opening_plies=4 if scope == "standard" else 0)
            match["score_interval"] = paired_score_interval(match["episodes"])
            for summary_name, summary in match["by_challenge"].items():
                summary["score_interval"] = paired_score_interval(
                    [row for row in match["episodes"] if row["challenge"] == summary_name])
            write_json(output / f"{key}.json", match)
            report["matches"][key] = match
    report["seconds"] = perf_counter() - started
    write_json(output / "summary.json", report)
    return report
