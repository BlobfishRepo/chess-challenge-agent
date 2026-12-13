"""Archive v29 checkpoints and the Core Stockfish results present at snapshot start."""

import argparse
import hashlib
from pathlib import Path
import tarfile


TRAINING = Path("mcts-research-20261201-v29/online-core-rm-policy")
NNUE = Path("mcts-research-20261201-v5/static-helper/src/stockfish")
CHECKPOINTS = ("initial.pt", "rm-initial.pt", "final.pt", "rm-final.pt")
REPORTS = ("configuration.json", "progress.json", "summary.json", "coverage.json", "history.csv",
           "scores-by-rule.csv", "scores-by-split.csv", "games.jsonl", "games.pgn", "outcomes.png", "outcomes.pdf")
EVALUATIONS = ("core-stockfish-v29", "core-stockfish-policy-only-v29", "core-stockfish-policy-v29")
MODES = ("candidate-only", "both-constrained", "standard")


def save(root, output):
    required = [*(TRAINING / name for name in CHECKPOINTS), NNUE]
    for path in required:
        if not (root / path).is_file():
            raise FileNotFoundError(root / path)
    files = required + [TRAINING / name for name in REPORTS[:5] if (root / TRAINING / name).is_file()]
    for evaluation in EVALUATIONS:
        for mode in MODES:
            directory = Path(evaluation) / mode
            files.extend(directory / name for name in REPORTS if (root / directory / name).is_file())
            files.extend(path.relative_to(root) for path in sorted((root / directory / "games").glob("*.json")))
    with tarfile.open(output, "x:gz") as archive:
        for relative in files:
            path = root / relative
            # Atomic replaces publish progress and game JSON. Open first so a replace
            # during backup cannot change which inode supplies the header and data.
            with path.open("rb") as stream:
                info = archive.gettarinfo(str(path), arcname=relative.as_posix(), fileobj=stream)
                archive.addfile(info, stream)
    digest = hashlib.sha256()
    with output.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    with tarfile.open(output, "r:gz") as archive:
        if archive.getnames() != [path.as_posix() for path in files]:
            raise RuntimeError("Backup archive does not match the selected files")
    print(f"Saved {len(files)} files to {output}")
    print(f"SHA256 {digest.hexdigest()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New .tar.gz archive path")
    args = parser.parse_args()
    save(args.research_root.resolve(strict=True), args.output)


if __name__ == "__main__":
    main()
