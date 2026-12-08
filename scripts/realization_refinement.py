"""Build preliminary refinement exports and dry-run returned responses."""

import argparse
from collections import Counter
import json
from pathlib import Path

from chess_app.grammar import parse_challenge
from chess_app.grammar.ast import FunctionCall, Literal, Symbol
from chess_app.nlp.contracts import text_hash
from chess_app.nlp.target_realization import import_target_wordings


ROOT = Path("artifacts/synthesis/compositional/final-v2")
MANIFEST = ROOT / "realizations/completion-manifest.json"
EXPORTS = ROOT / "refinement-exports"
SCHEMA = "target-realization-response-v1"
PIECES = {"PAWN", "KNIGHT", "BISHOP", "ROOK", "QUEEN", "KING"}


class Unsupported(ValueError):
    pass


def name(node):
    return getattr(node, "name", None)


def call(node, operator, *symbols):
    return isinstance(node, FunctionCall) and node.name == operator and (
        not symbols or tuple(arg.name if isinstance(arg, Symbol) else None
                             for arg in node.args) == symbols
    )


def article(piece):
    return "a " + piece.lower()


def event(node):
    if isinstance(node, FunctionCall) and node.name in {"AND", "OR", "NOT"}:
        parts = [event(arg) for arg in node.args]
        if node.name == "NOT":
            return "it is not the case that " + parts[0]
        joined = (" and " if node.name == "AND" else " or ").join(f"({p})" for p in parts)
        return joined + (" (or both, if applicable)" if node.name == "OR" else "")
    for predicate, phrase in {
        "CAPTURE": "the move captures something",
        "CHECK": "the move gives check",
        "CHECKMATE": "the move gives checkmate",
        "CASTLE": "the player castles",
        "EN_PASSANT": "the move captures en passant",
    }.items():
        if call(node, predicate, "T"):
            return phrase
    if call(node, "EQ"):
        lhs, rhs = node.args
        if call(lhs, "ACTOR", "T") and name(rhs) in {"SELF", "OPP"}:
            return "you make the move" if name(rhs) == "SELF" else "your opponent makes the move"
        if call(lhs, "TYPE") and call(lhs.args[0], "MAN", "T") and name(rhs) in PIECES:
            return "the move is played with " + article(name(rhs))
        if call(lhs, "CAPTURED_TYPE", "T") and name(rhs) in PIECES:
            return "the move takes " + article(name(rhs))
        if isinstance(lhs, FunctionCall) and lhs.name in {"COLOR", "FILE", "RANK"}:
            square = lhs.args[0]
            if call(square, "FROM", "T") or call(square, "TO", "T"):
                endpoint = "starting" if square.name == "FROM" else "landing"
                if lhs.name == "COLOR" and name(rhs) in {"LIGHT", "DARK"}:
                    return f"the {endpoint} square is {name(rhs).lower()}"
                if lhs.name == "FILE" and name(rhs) in set("ABCDEFGH"):
                    return f"the {endpoint} square is on file {name(rhs).lower()}"
                if lhs.name == "RANK" and isinstance(rhs, Literal):
                    return f"the {endpoint} square is on rank {rhs.value}"
    if isinstance(node, FunctionCall) and node.name in {"EQ", "GT", "GTE", "LT", "LTE"}:
        lhs, rhs = node.args
        comparison = {"EQ": "exactly", "GT": "more than", "GTE": "at least",
                      "LT": "fewer than", "LTE": "at most"}[node.name]
        if isinstance(rhs, Literal):
            if call(lhs, "TURN_NUMBER", "T"):
                return f"the move's number is {comparison} {rhs.value}, counting both players' moves individually"
            if call(lhs, "PLAYER_TURN_NUMBER", "T"):
                return f"the move's number is {comparison} {rhs.value}, counting only the mover's turns"
            if call(lhs, "DISTANCE") and all(call(arg, op, "T") for arg, op in
                                                zip(lhs.args, ("FROM", "TO"), strict=True)):
                return f"the landing square is {comparison} {rhs.value} geometric king steps from the starting square"
            if call(lhs, "COUNT_EVENTS"):
                return f"there have been {comparison} {rhs.value} moves meeting this description: {event(lhs.args[0])}"
    raise Unsupported(f"Unsupported preliminary condition: {name(node) or type(node).__name__}")


def rule_draft(rule, variant):
    conditions = [event(arg) for arg in rule.args]
    if rule.kind in {"ACHIEVE", "FORBID", "AT_END"}:
        prefixes = {
            "ACHIEVE": ("At least one move must meet these conditions: ",
                        "During the game, find a move for which all of this holds: ",
                        "The game needs a move described as follows: "),
            "FORBID": ("Never allow a move that meets all these conditions: ",
                       "A move breaks the challenge if all of this is true: ",
                       "Throughout the game, avoid any move described as follows: "),
            "AT_END": ("On the winning move, require the following: ",
                       "This must hold when you win: ",
                       "The final winning position and move must satisfy this: "),
        }
        return prefixes[rule.kind][variant] + conditions[0] + "."
    if rule.kind == "BEFORE":
        a, b = conditions
        return (
            f"If a move meets ({b}), an earlier move must have met ({a}).",
            f"Moves meeting ({b}) are allowed only after a move meeting ({a}).",
            f"No move may meet ({b}) unless a strictly earlier move met ({a}).",
        )[variant]
    if rule.kind == "WHEN":
        a, b = conditions
        return (
            f"Whenever a move meets ({a}), your next turn must meet ({b}).",
            f"On your next turn after each move meeting ({a}), play a move meeting ({b}).",
            f"Each move meeting ({a}) requires this response on your next turn: {b}.",
        )[variant]
    raise Unsupported(f"Unsupported preliminary rule: {rule.kind}")


def drafts(grammar):
    ast = parse_challenge(grammar)
    try:
        return [" ".join(rule_draft(rule, i) for rule in ast.rules) for i in range(3)], []
    except Unsupported as exc:
        return [], [str(exc)]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sources(entry):
    original = read(ROOT / f"batches/batch-{entry['batch_number']:03}.json")
    require(original["batch_id"] == entry["batch_id"], "Frozen batch identity mismatch")
    targets = original["targets"]
    require(len({t["target_id"] for t in targets}) == len(targets) == entry["expected_target_count"],
            "Unexpected frozen target coverage")
    require(all(text_hash(t["grammar"]) == t["grammar_sha256"] for t in targets),
            "Frozen grammar hash mismatch")
    saved = []
    for path in entry.get("validated_partial_paths", []):
        partial = read(Path(path))
        require(partial["batch_id"] == original["batch_id"] and partial["schema"] == SCHEMA,
                "Saved partial identity mismatch")
        saved.extend(partial["targets"])
    saved_ids = {t["target_id"] for t in saved}
    index = {t["target_id"]: t for t in targets}
    require(len(saved_ids) == len(saved) == entry["completed_target_count"] and saved_ids <= index.keys()
            and all(t["grammar_sha256"] == index[t["target_id"]]["grammar_sha256"] for t in saved),
            "Saved partial coverage or hash mismatch")
    return original, saved, [t for t in targets if t["target_id"] not in saved_ids]


def prepare():
    manifest = read(MANIFEST)
    require(not EXPORTS.exists(), f"Export destination already exists: {EXPORTS}")
    plan = []
    notes = Path("docs/GRAMMAR_V1_1.md").read_text(encoding="utf-8").split("## Preview, commitment")[0].strip()
    for entry in manifest["batches"]:
        if entry["completion_status"] == "complete":
            continue
        original, _, pending = sources(entry)
        rows = []
        for target in pending:
            wordings, concerns = drafts(target["grammar"])
            keys = ("target_id", "grammar", "grammar_sha256", "controlled_description",
                    "semantic_notes", "semantic_annotations", "contrast_family",
                    "contrast_factor", "contrast_memberships", "provisional_split",
                    "requested_natural_wordings")
            row = {key: target.get(key) for key in keys}
            row.update(preliminary_wordings=wordings, realization_concerns=concerns)
            rows.append(row)
        # The frozen export already groups connected components.
        counts = Counter(r["contrast_family"] for r in rows if r["contrast_family"])
        frozen = Counter(t["contrast_family"] for t in original["targets"] if t["contrast_family"])
        require(all(count == frozen[key] for key, count in counts.items()), "Split contrast component")
        path = EXPORTS / f"batch-{entry['batch_number']:03}-refinement.json"
        plan.append((path, rows, entry))
    require(len(plan) == 15 and sum(len(rows) for _, rows, _ in plan) == 1430,
            "Unexpected refinement scope")
    EXPORTS.mkdir()
    index = []
    for path, rows, entry in plan:
        write(path, {
            "batch_number": entry["batch_number"], "batch_id": entry["batch_id"],
            "instructions": "Refine each target from its grammar. Treat preliminary wording as an unaccepted draft. "
                            "Give three independently usable natural-language challenges per target. Preserve scope "
                            "and winning semantics. Use semantic_concerns to report unresolved ambiguity.",
            "grammar_reference": notes,
            "response_contract": {"schema": SCHEMA, "batch_id": entry["batch_id"],
                                  "targets": [{"target_id": "string", "grammar_sha256": "string",
                                               "wordings": ["string", "string", "string"],
                                               "semantic_concerns": ["optional unresolved concern"]}]},
            "targets": rows,
        })
        require(read(path)["targets"] == rows, "Export round-trip failed")
        attention = [r["target_id"] for r in rows if r["realization_concerns"]]
        index.append({
            "batch_number": entry["batch_number"], "batch_id": entry["batch_id"],
            "refinement_status": "awaiting_external_refinement", "export_path": str(path.as_posix()),
            "targets": len(rows), "preliminary_wordings": sum(len(r["preliminary_wordings"]) for r in rows),
            "attention_target_ids": attention,
        })
    write(EXPORTS / "refinement-manifest.json", {"batches": index})
    print(json.dumps({"exports": len(index), "targets": sum(x["targets"] for x in index),
                      "drafts": sum(x["preliminary_wordings"] for x in index),
                      "attention": sum(len(x["attention_target_ids"]) for x in index)}))


def check(response_path, merged_preview):
    incoming = read(response_path)
    require(isinstance(incoming, dict) and incoming.get("schema") == SCHEMA,
            "Unexpected response schema")
    entries = [e for e in read(MANIFEST)["batches"] if e["batch_id"] == incoming.get("batch_id")]
    require(len(entries) == 1 and entries[0]["completion_status"] != "complete",
            "Unknown or already complete batch")
    entry = entries[0]
    original, saved, pending = sources(entry)
    expected = {t["target_id"]: t for t in pending}
    rows = incoming.get("targets")
    require(isinstance(rows, list), "targets must be an array")
    seen = set()
    concerns = []
    for row in rows:
        require(isinstance(row, dict) and isinstance(row.get("target_id"), str), "Malformed target")
        key = row["target_id"]
        require(key in expected and key not in seen, f"Unexpected or duplicate target: {key}")
        seen.add(key)
        require(row.get("grammar_sha256") == expected[key]["grammar_sha256"], f"Hash mismatch: {key}")
        issues = row.get("semantic_concerns", [])
        require(isinstance(issues, list) and all(isinstance(x, str) and x.strip() for x in issues),
                f"Malformed semantic concerns: {key}")
        words = row.get("wordings")
        require(isinstance(words, list) and all(isinstance(x, str) and x.strip() for x in words)
                and (len(words) == 3 or (issues and len(words) < 3)), f"Malformed wording list: {key}")
        concerns.extend({"target_id": key, "detail": issue} for issue in issues)
    require(seen == expected.keys(), f"Missing targets: {sorted(expected.keys() - seen)}")
    combined = {r["target_id"]: r for r in saved + rows}
    merged = {"schema": SCHEMA, "batch_id": original["batch_id"],
              "targets": [combined[t["target_id"]] for t in original["targets"]]}
    report = import_target_wordings(original, merged)
    print(json.dumps({"batch": entry["batch_number"], "targets": len(merged["targets"]),
                      "accepted": len(report["accepted"]), "rejected": report["rejected"],
                      "advisory_flags": [f for f in report["flags"] if f["reason"] == "near_duplicate_wording"],
                      "unresolved_concerns": concerns}, ensure_ascii=True, indent=2))
    require(not report["rejected"] and not concerns
            and len(report["accepted"]) == 3 * entry["expected_target_count"],
            "Batch is not ready for finalization")
    if merged_preview:
        write(merged_preview, merged)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    validate = commands.add_parser("check")
    validate.add_argument("response", type=Path)
    validate.add_argument("--merged-preview", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    else:
        check(args.response, args.merged_preview)


if __name__ == "__main__":
    main()
