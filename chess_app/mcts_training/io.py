"""Create-only reports; old experiments are never replaced."""

import json
import hashlib
from dataclasses import asdict
from pathlib import Path


def write_json(path: Path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def suite_fingerprint(suite) -> str:
    return hashlib.sha256(json.dumps(asdict(suite), sort_keys=True).encode()).hexdigest()
