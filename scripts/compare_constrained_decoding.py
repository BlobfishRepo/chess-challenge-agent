"""Compare constrained and baseline generation on identical positive examples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from chess_app.nlp.constrained_evaluation import compare_decoding
from chess_app.nlp.io import read_json, write_json
from chess_app.nlp.model import Seq2SeqTranslator


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Prepared split JSON file")
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--example-id", action="append", help="Evaluate only selected example IDs")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.limit < 1: parser.error("--limit must be positive")
    rows = [row for row in read_json(args.dataset) if row.get("target", {}).get("status") == "translated"]
    if args.example_id:
        wanted = set(args.example_id)
        rows = [row for row in rows if row.get("example_id") in wanted]
        missing = wanted - {row.get("example_id") for row in rows}
        if missing: parser.error(f"Unknown translated example IDs: {sorted(missing)}")
    else:
        rows = rows[:args.limit]
    reports = {}
    for checkpoint in args.checkpoint:
        print(f"Evaluating {checkpoint} on {len(rows)} matched examples...", flush=True)
        translator = Seq2SeqTranslator(checkpoint, device=args.device)
        reports[str(checkpoint)] = compare_decoding(translator, rows)
        print(json.dumps(reports[str(checkpoint)]["metrics"], indent=2), flush=True)
    result = {"dataset": str(args.dataset), "examples": len(rows), "reports": reports}
    if args.output:
        if args.output.exists(): parser.error(f"Output already exists: {args.output}")
        write_json(args.output, result)
    else:
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
