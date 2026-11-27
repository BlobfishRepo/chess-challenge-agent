"""Create a small, portable training bundle without changing source experiments."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chess_app.mcts.io import suite_fingerprint, write_json
from chess_app.mcts.network import load_checkpoint, save_checkpoint
from chess_app.mcts.pretrain import load_corpus, save_corpus
from chess_app.rl.mate_positions import load_suite, write_suite


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--teacher-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    relative = output.relative_to(ROOT).as_posix()
    model, checkpoint = load_checkpoint(args.model)
    train, validation, metadata = load_corpus(args.corpus)
    suite = load_suite(args.suite)
    index = json.loads(args.teacher_manifest.read_text(encoding="utf-8"))["positions_index"]
    expected = suite_fingerprint(suite)
    if expected != metadata["suite_sha256"] or expected != checkpoint["metadata"]["suite_sha256"]:
        raise ValueError("checkpoint, corpus and suite must have the same split fingerprint")
    if Counter(row["split"] for row in index) != {"train": len(train), "validation": len(validation)}:
        raise ValueError("teacher manifest does not describe the supplied corpus splits")
    # Old absolute paths are provenance only; hashes retain lineage on any OS.
    metadata = {key: value for key, value in metadata.items()
                if key not in ("parent_corpus", "rm_parent_corpus", "reserved_manifest")}
    metadata["source_corpus_sha256"] = digest(args.corpus)
    output.mkdir(parents=True, exist_ok=False)
    save_corpus(output / "teacher.npz", train + validation,
                ["train"] * len(train) + ["validation"] * len(validation), metadata)
    write_suite(output / "positions.json", suite)
    write_json(output / "teacher-manifest.json", {**metadata, "positions_index": index})
    save_checkpoint(output / "final.pt", model, metadata={**checkpoint["metadata"],
                    "teacher_replay": f"{relative}/teacher.npz", "portable_bootstrap": True,
                    "source_checkpoint_sha256": digest(args.model)})
    files = {name: {"sha256": digest(output / name), "bytes": (output / name).stat().st_size}
             for name in ("final.pt", "teacher.npz", "positions.json", "teacher-manifest.json")}
    write_json(output / "bundle.json", {"format": "mcts-remote-bootstrap-v1", "files": files,
               "suite_sha256": expected, "train_positions": len(train), "validation_positions": len(validation),
               "model_config": {"policy_scale": model.policy_scale, "value_scale": model.value_scale},
               "checkpoint_role": "Refined research candidate; weights only, fresh optimizer on resume.",
               "portability": "Run from repository root; launcher explicitly overrides teacher replay path."})
    print(f"Created {relative}: {sum(row['bytes'] for row in files.values()) / 1e6:.1f} MB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
