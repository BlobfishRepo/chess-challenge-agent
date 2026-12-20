"""Create a broader synthetic-only inventory from the frozen exposure manifest."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from chess_app.nlp.io import write_json
from scripts.prepare_expanded_nlp_test import distribution_summary, synthetic_inventory


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exposure", type=Path, default=Path("artifacts/nlp/expanded-test-preparation-v1/historical-exposure.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--familiar", type=int, default=100); parser.add_argument("--held-out", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261220); parser.add_argument("--max-per-family", type=int, default=12)
    args = parser.parse_args()
    exposure_path = args.exposure if args.exposure.is_absolute() else ROOT / args.exposure
    output = args.output if args.output.is_absolute() else ROOT / args.output
    if output.exists(): parser.error(f"Output already exists: {output}")
    output.mkdir(parents=True)
    exposure = json.loads(exposure_path.read_text(encoding="utf-8"))
    inventory = synthetic_inventory(exposure, args.familiar, args.held_out, args.seed, args.max_per_family)
    write_json(output / "synthetic-candidate-inventory.json", inventory)
    write_json(output / "synthetic-distribution-summary.json", distribution_summary(inventory))
    write_json(output / "manifest.json", {"schema": "expanded-synthetic-test-revision-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "published": False, "inference_run": False,
        "source_exposure": exposure_path.relative_to(ROOT).as_posix(),
        "original_inventory": "artifacts/nlp/expanded-test-preparation-v1/synthetic-candidate-inventory.json",
        "files": ["synthetic-candidate-inventory.json", "synthetic-distribution-summary.json"]})
    return 0


if __name__ == "__main__": raise SystemExit(main())
