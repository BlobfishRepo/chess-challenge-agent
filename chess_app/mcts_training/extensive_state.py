"""Portable, resumable state for the extensive trainer; never load arbitrary pickle."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import uuid

import numpy as np
import torch

from chess_app.mcts_training.train import Sample


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def pack(value):
    if isinstance(value, Sample):
        return {"__training_sample__": pack(asdict(value))}
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value)
    if isinstance(value, dict):
        return {key: pack(item) for key, item in value.items()}
    if isinstance(value, list):
        return [pack(item) for item in value]
    if isinstance(value, tuple):
        return tuple(pack(item) for item in value)
    return value


def unpack(value):
    if isinstance(value, dict) and set(value) == {"__training_sample__"}:
        fields = value["__training_sample__"]
        fields["observation"] = {key: item.numpy() for key, item in fields["observation"].items()}
        for name in ("move_features", "move_squares"):
            if isinstance(fields.get(name), torch.Tensor):
                fields[name] = fields[name].numpy()
        return Sample(**fields)
    if isinstance(value, dict):
        return {key: unpack(item) for key, item in value.items()}
    if isinstance(value, list):
        return [unpack(item) for item in value]
    if isinstance(value, tuple):
        return tuple(unpack(item) for item in value)
    return value


def save_state(path, state):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    with temporary.open("xb") as stream:
        torch.save(pack(state), stream)
    temporary.replace(path)


def load_state(path):
    state = unpack(torch.load(path, map_location="cpu", weights_only=True))
    if state.get("format") != "core-extensive-state-v1":
        raise ValueError("Not an extensive training resume state")
    return state


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    return {path.relative_to(root).as_posix(): hashlib.sha256(
                path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for folder in ("core", "grammar", "mcts_training", "rl", "registry", "nlp")
            for path in sorted((root / folder).rglob("*.py"))}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
