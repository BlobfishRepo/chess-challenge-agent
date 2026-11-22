"""Profile one constrained generation with a local checkpoint."""

from __future__ import annotations

import argparse
import cProfile
from pathlib import Path
import pstats
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path: sys.path.insert(0, str(REPOSITORY_ROOT))

from chess_app.nlp.model import Seq2SeqTranslator


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=40)
    args = parser.parse_args()
    translator = Seq2SeqTranslator(args.checkpoint, args.device)
    profiler = cProfile.Profile()
    profiler.enable()
    result = translator.inspect(args.text, constrained=True)
    profiler.disable()
    pstats.Stats(profiler).strip_dirs().sort_stats("cumulative").print_stats(args.limit)
    print(result)
    return 0


if __name__ == "__main__": raise SystemExit(main())
