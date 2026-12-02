"""Calibrate a neural value head from verified, completed self-play episodes."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from chess_app.core import ChessGame
from chess_app.mcts_training.network import LearnedValuePolicyValueNet, tensor_batch
from chess_app.mcts_training.state import encode_game_observation, terminal_value
from chess_app.rl.mate_positions import symmetry_group


@dataclass
class ValueExample:
    observation: dict[str, np.ndarray]
    value: float


def load_value_replay(path: Path, *, forbidden_groups: set[str], max_samples: int):
    """Re-adjudicate games; never trust a cutoff or the trace's cached value labels."""
    if max_samples < 1:
        raise ValueError("value replay capacity must be positive")
    examples = deque(maxlen=max_samples)
    completed = skipped = excluded = 0
    by_challenge = Counter()
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                episode = json.loads(line)
                if episode["outcome"] != "completed":
                    skipped += 1
                    continue
                game = ChessGame(episode["grammar"], episode["challenged_color"], episode["initial_fen"])
                pending = []
                overlaps = False
                if not episode["moves"] or game.is_over:
                    raise ValueError("completed training episode must contain decisions")
                for move in episode["moves"]:
                    if game.is_over:
                        raise ValueError("episode contains moves after termination")
                    if symmetry_group(game.board) in forbidden_groups:
                        overlaps = True
                    if not overlaps:
                        pending.append((encode_game_observation(game), game.board.turn))
                    if not game.submit_move(move).committed:
                        raise ValueError("episode contains an uncommitted move")
                if not game.is_over or episode["winner"] != game.result.winner:
                    raise ValueError("completed episode does not match the authoritative terminal result")
                if episode["reason"] != game.result.reason.value:
                    raise ValueError("episode termination reason does not match its rules")
                if overlaps:
                    excluded += 1
                    continue
                examples.extend(ValueExample(observation, terminal_value(game, color))
                                for observation, color in pending)
                completed += 1
                by_challenge[episode.get("challenge", episode["grammar"])] += 1
            except (KeyError, TypeError, ValueError, RuntimeError) as exc:
                raise ValueError(f"invalid value replay {path.name}, line {number}: {exc}") from exc
    if not examples:
        raise ValueError("value warm-up needs completed, nonreserved training games; cutoffs provide no targets")
    targets = Counter(example.value for example in examples)
    if len(targets) < 2:
        raise ValueError("value warm-up needs at least two distinct outcome targets, not only wins or only draws")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return list(examples), {
        "source": str(path.resolve()), "source_sha256": digest,
        "completed_episodes": completed, "skipped_unfinished_episodes": skipped,
        "excluded_reserved_episodes": excluded, "retained_positions": len(examples),
        "episodes_by_challenge": dict(by_challenge),
        "targets": {"win": targets[1.0], "draw": targets[0.0], "loss": targets[-1.0]},
        "perspective": "side_to_move", "labels": "recomputed actual terminal results, including reward machines",
        "scope": "training data only; warm-up loss is not held-out validation or playing strength",
    }


def warmup_value(model, examples, *, epochs, batch_size, learning_rate, device, seed):
    """Update only the value head; preserve all learned policy/observation features."""
    if not isinstance(model, LearnedValuePolicyValueNet):
        raise ValueError("value warm-up requires a v5/v6 learned-value model")
    if not examples or min(epochs, batch_size) < 1 or not 0 < learning_rate < 1:
        raise ValueError("value warm-up requires examples, positive counts and a learning rate in (0, 1)")
    optimizer = torch.optim.AdamW(model.value.parameters(), lr=learning_rate, weight_decay=1e-4)
    rng = random.Random(seed)
    model.eval()

    def predict(batch):
        observations = tensor_batch([example.observation for example in batch], device)
        with torch.no_grad():
            features = model.features(observations)
        return model.value(features).squeeze(-1).tanh()

    def measure():
        squared_error = 0.0
        with torch.no_grad():
            for offset in range(0, len(examples), batch_size):
                batch = examples[offset:offset + batch_size]
                target = torch.tensor([example.value for example in batch], device=device)
                squared_error += float(F.mse_loss(predict(batch), target, reduction="sum"))
        return squared_error / len(examples)

    before = measure()
    indices = list(range(len(examples)))
    updates = 0
    losses = []
    for epoch in range(epochs):
        rng.shuffle(indices)
        squared_error = 0.0
        for offset in range(0, len(indices), batch_size):
            batch = [examples[index] for index in indices[offset:offset + batch_size]]
            loss = F.mse_loss(predict(batch), torch.tensor([example.value for example in batch], device=device))
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite value warm-up loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.value.parameters(), 5.0)
            optimizer.step()
            squared_error += loss.item() * len(batch)
            updates += 1
        losses.append(squared_error / len(examples))
        print(f"value warm-up {epoch + 1}/{epochs}: training MSE {losses[-1]:.6f}", flush=True)
    # Do not leave warm-up gradients attached to the subsequent joint optimizer.
    model.zero_grad(set_to_none=True)
    return {"epochs": epochs, "updates": updates, "positions": len(examples),
            "initial_training_mse": before, "final_training_mse": measure(),
            "epoch_training_mse": losses, "policy_and_shared_features_frozen": True}
