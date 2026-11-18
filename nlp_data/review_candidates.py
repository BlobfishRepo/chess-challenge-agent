"""Prepare a conservative human-review packet from a candidate response."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from chess_app.nlp.contracts import normalize_text, text_hash
from chess_app.nlp.deterministic import export_paraphrases, import_paraphrases, validate_batch
from chess_app.registry.storage import load_registry


def risk_flags(source, wording):
    """Flag risks for a person; absence of a flag is not semantic validation."""
    family = source["template_id"]
    lower = normalize_text(wording)
    flags = []
    if family in {"move_group", "capture_group"} and source["scope"] == "BOTH":
        group = source["parameters"]["value"]
        terms = {"MINOR": ("minor", "bishop", "knight"), "MAJOR": ("major", "rook", "queen"),
                 "PIECE": ("non-pawn", "piece", "pawn"), "ALL": ("piece", "pawn", "capture", "material")}[group]
        if not any(term in lower for term in terms): flags.append("possible omission of restricted piece group")
        if "prohibit be captured" in lower or "be captured is" in lower: flags.append("malformed sentence omits capture target")
    if family == "within_event":
        flags.append("check combined-move window and inclusive deadline")
        if re.search(r"before the first \d+ moves have elapsed", lower): flags.append("possible exclusive deadline instead of inclusive")
    if family == "within_after_event": flags.append("check trigger, inclusive deadline, combined moves and overlap")
    if family == "when_event": flags.append("check every trigger and next SELF turn")
    if family == "before_events": flags.append("check earlier move and that later event is optional")
    if family == "sequence_events": flags.append("check both events required and later event forbidden before first")
    if family == "each_block_event": flags.append("check fixed blocks from first move and final partial-block exemption")
    if family == "quantified_board": flags.append("check owner, final win event, quantifier and empty-set behavior")
    if family == "periodic_move": flags.append("check individual player turn count, interval and offset")
    if family in {"end_piece_count", "event_count", "end_turn_number"}: flags.append("check count owner, comparison, number and final win timing")
    if family == "distance": flags.append("check absolute rank/file distance and threshold")
    if re.search(r"\b(?:remain|stay|kept|keep|stationary|statues)\b", lower) and family in {"move_piece", "move_group"}:
        flags.append("stationary wording may wrongly forbid capture or imply extra restrictions")
    if "your captures must precede any check" in lower:
        flags.append("may require every capture to precede checks, stronger than an earlier capture")
    original = normalize_text(source["text"])
    if original in lower and len(lower) > len(original) + 35:
        flags.append("source wording copied with unrelated framing; assess quality")
    if "\ufffd" in wording: flags.append("replacement character in text")
    return flags


def prepare(input_data, batch, original_export, snapshot):
    validate_batch(batch)
    if input_data.get("schema") != "paraphrase-candidates-v1": raise ValueError("Unsupported candidate schema")
    if input_data.get("source_batch_id") != original_export.get("batch_id"):
        raise ValueError("Candidate batch does not match the supplied export")
    expected_export = export_paraphrases(batch, original_export["examples"][0]["requested_count"])
    if original_export != expected_export: raise ValueError("Original export is stale or does not match source batch")
    source_by_id = {row["example_id"]: row for row in batch["examples"]}
    candidate_rows = input_data.get("examples")
    if not isinstance(candidate_rows, list): raise ValueError("Candidate examples must be a list")
    ids = [row.get("example_id") for row in candidate_rows if isinstance(row, dict)]
    if len(ids) != len(candidate_rows) or len(ids) != len(set(ids)) or set(ids) != set(source_by_id):
        raise ValueError("Candidate IDs must cover every source exactly once")
    count = input_data.get("paraphrases_per_example")
    if type(count) is not int or count < 1: raise ValueError("Invalid paraphrase count")
    response_rows = []
    for row in candidate_rows:
        source = source_by_id[row["example_id"]]
        for input_key, source_key in (("grammar", "grammar"), ("grammar_sha256", "grammar_sha256"),
                                      ("source_text", "text"), ("source", "source"),
                                      ("template_id", "template_id"), ("scope", "scope"),
                                      ("generation_method", "generation_method")):
            if row.get(input_key) != source.get(source_key): raise ValueError(f"{row['example_id']}: mismatched {input_key}")
        if not isinstance(row.get("paraphrases"), list) or len(row["paraphrases"]) != count:
            raise ValueError(f"{row['example_id']}: unexpected number of paraphrases")
        response_rows.append({"example_id": row["example_id"], "grammar_sha256": source["grammar_sha256"],
                              "paraphrases": row["paraphrases"]})
    # The supplied file retains the original three-request batch identity but
    # contains four wordings. Issue a new, explicitly four-request export and
    # bind the converted response to it; never edit the original export.
    export = export_paraphrases(batch, count)
    response = {"schema": "paraphrase-response-v1", "batch_id": export["batch_id"], "examples": response_rows}
    drafts = import_paraphrases(batch, export, response, snapshot=snapshot)
    accepted = Counter(row["example_id"] for row in drafts["examples"])
    records, risk_counts = [], Counter()
    for row in candidate_rows:
        source = source_by_id[row["example_id"]]
        for index, wording in enumerate(row["paraphrases"], 1):
            valid_text = isinstance(wording, str) and bool(wording.strip())
            trimmed = wording.strip() if valid_text else ""
            candidate_id = "det:" + text_hash(row["example_id"] + "|" + trimmed)[:24] if valid_text else ""
            risk = risk_flags(source, trimmed) if valid_text else ["invalid or empty text"]
            risk_counts.update(risk)
            is_accepted = bool(candidate_id and accepted[candidate_id])
            if is_accepted: accepted[candidate_id] -= 1
            records.append({"source_example_id": row["example_id"], "candidate_index": index,
                            "candidate_id": candidate_id, "family": source["template_id"], "scope": source["scope"],
                            "generation_method": source["generation_method"], "source_root_id": (source.get("source") or {}).get("root_id", ""),
                            "source_text": source["text"], "grammar": source["grammar"], "grammar_sha256": source["grammar_sha256"],
                            "paraphrase": wording, "structural_status": "accepted_pending_review" if is_accepted else "not_accepted_see_report",
                            "possible_issues": "; ".join(risk), "review_decision": "", "review_notes": ""})
    report = {"input_schema": input_data["schema"], "original_batch_id": original_export["batch_id"],
              "four_request_batch_id": export["batch_id"], "source_count": len(candidate_rows),
              "candidate_count": len(records), "structural_result": drafts["report"],
              "risk_flag_counts": dict(sorted(risk_counts.items())),
              "review_notice": "All candidates require human semantic review, including candidates without flags. Flags are heuristic and not exhaustive."}
    return export, response, drafts, records, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path); parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True); parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    def load(path): return json.loads(path.read_text(encoding="utf-8-sig"))
    result = prepare(load(args.input), load(args.sources), load(args.export), load_registry(ROOT / "data/registry"))
    export, response, drafts, records, report = result
    args.output_dir.mkdir(parents=False, exist_ok=False)
    for name, content in (("four-request-export.json", export), ("converted-response.json", response),
                          ("structurally-accepted-pending.json", drafts), ("report.json", report)):
        with (args.output_dir / name).open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(content, stream, ensure_ascii=False, indent=2); stream.write("\n")
    with (args.output_dir / "review.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]) if records else ["source_example_id"])
        writer.writeheader(); writer.writerows(records)
    print(json.dumps({key: value for key, value in report.items() if key != "structural_result"}, ensure_ascii=False, indent=2))
    print(json.dumps({"accepted": drafts["report"]["accepted"], "rejected": len(drafts["report"]["rejected"]),
                      "missing": len(drafts["report"]["missing_source_ids"])}, indent=2))
    return 0


if __name__ == "__main__": raise SystemExit(main())
