"""Finalize the audited 1,148-row semantic assessment and supporting evidence."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import random
import shutil

import chess

from chess_app.grammar import compile_reward_machines, parse_challenge
from chess_app.grammar.evaluator import EvaluationContext
from chess_app.nlp.io import write_json


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data_collection/inbox/final-expanded-semantic-assessment-reviewed.json"
INPUT_SUMMARY = ROOT / "data_collection/inbox/final-expanded-semantic-assessment-summary.json"
OUTPUT = ROOT / "artifacts/nlp/final-expanded-semantic-audit-v1"
PRELIM = OUTPUT / "preliminary-normalization-audit.json"
CATEGORIES = ("Exact", "Equivalent", "Minor Error", "Partial Translation", "Major Error")


def monitor_signature(monitor) -> tuple:
    return tuple(sorted((progress.rule.kind, progress.state, progress.failed, progress.pending,
                         progress.satisfied, progress.progress)
                        for progress in monitor.progress))


def trace_equivalence(claims: list[dict]) -> dict:
    pairs = []
    for claim in claims:
        reference = parse_challenge(claim["reference"]["rules"][0])
        predicted = parse_challenge(claim["predicted"]["rules"][0])
        pairs.append((claim, reference, predicted))
    rng = random.Random(20261220)
    comparisons = 0
    mismatches = []
    for self_color in (chess.WHITE, chess.BLACK):
        for game_index in range(24):
            board = chess.Board()
            events = []
            monitors = [(compile_reward_machines(reference), compile_reward_machines(predicted))
                        for _, reference, predicted in pairs]
            for ply in range(64):
                legal = list(board.legal_moves)
                if not legal:
                    break
                # Prefer checks and captures periodically to exercise history/count predicates.
                checks = [move for move in legal if board.gives_check(move)]
                captures = [move for move in legal if board.is_capture(move)]
                pool = checks if checks and ply % 3 == 0 else captures if captures and ply % 4 == 0 else legal
                move = rng.choice(pool)
                pre = board.copy(stack=True); post = pre.copy(stack=True); post.push(move)
                actor = pre.turn
                event = EvaluationContext(pre, move, self_color, post, ply + 1,
                    1 + sum(prior.actor == actor for prior in events), tuple(events),
                    post.is_game_over(), None if not post.is_game_over() else
                    (not post.turn if post.is_checkmate() else None))
                for pair_index, ((claim, _, _), (left, right)) in enumerate(zip(pairs, monitors)):
                    left.transition(event); right.transition(event); comparisons += 1
                    if monitor_signature(left) != monitor_signature(right):
                        mismatches.append({"example_id": claim["example_id"],
                                           "checkpoint_name": claim["checkpoint_name"],
                                           "self_color": "white" if self_color else "black",
                                           "game": game_index, "ply": ply + 1,
                                           "left": repr(monitor_signature(left)),
                                           "right": repr(monitor_signature(right))})
                        if len(mismatches) >= 20:
                            return {"contexts_compared": comparisons, "mismatches": mismatches}
                board = post
                events.append(event.without_history())
                if board.is_game_over():
                    break
    return {"contexts_compared": comparisons, "mismatches": mismatches,
            "scope": "deterministic legal-game traces for non-normal-form equivalence claims; supportive, not exhaustive proof"}


def aggregate(rows: list[dict]) -> dict:
    populations = ("natural", "synthetic_familiar", "synthetic_held_out",
                   "synthetic_held_out_temporal_supplement")
    result = {}
    for model in sorted({row["checkpoint_name"] for row in rows}):
        result[model] = {}
        model_rows = [row for row in rows if row["checkpoint_name"] == model]
        groups = {population: [row for row in model_rows if row["population"] == population]
                  for population in populations}
        groups["synthetic_held_out_combined"] = [row for row in model_rows if row["population"] in
            {"synthetic_held_out", "synthetic_held_out_temporal_supplement"}]
        groups["all"] = model_rows
        for population, selected in groups.items():
            counts = Counter(row["semantic_category"] for row in selected)
            total = len(selected)
            result[model][population] = {
                "total": total, "counts": {name: counts[name] for name in CATEGORIES},
                "semantic_correct": counts["Exact"] + counts["Equivalent"],
                "semantic_correct_rate": ((counts["Exact"] + counts["Equivalent"]) / total if total else 0),
                "correct_or_locally_repairable": counts["Exact"] + counts["Equivalent"] + counts["Minor Error"],
                "correct_or_locally_repairable_rate": ((counts["Exact"] + counts["Equivalent"] + counts["Minor Error"]) / total if total else 0),
                "static_valid": sum(row["static_valid"] for row in selected),
                "executable": sum(row["executable"] for row in selected),
                "canonical_match": sum(row["canonical_match"] for row in selected),
                "latency_seconds": sum(row["latency_seconds"] for row in selected),
            }
    return result


def main() -> int:
    preliminary = json.loads(PRELIM.read_text(encoding="utf-8"))
    supplied_bytes = INPUT.read_bytes()
    supplied = json.loads(supplied_bytes.decode("utf-8"))
    rows = supplied["rows"]
    evidence = trace_equivalence(preliminary["equivalence_claims_requiring_targeted_review"])
    if evidence["mismatches"]:
        raise ValueError("Targeted equivalence traces found mismatches; manual classification required")
    changes = preliminary["automatic_changes"]
    if changes:
        audited_rows = json.loads((OUTPUT / "preliminary-audited-assessment.json").read_text(encoding="utf-8"))["rows"]
    else:
        audited_rows = deepcopy(rows)
    statistics = aggregate(audited_rows)
    overall = {model: values["all"] for model, values in statistics.items()}
    findings = {
        "rows_audited": len(audited_rows), "classification_changes": len(changes),
        "prediction_integrity_errors": len(preliminary["integrity_errors"]),
        "non_normal_form_equivalence_claims": len(preliminary["equivalence_claims_requiring_targeted_review"]),
        "targeted_runtime_evidence": evidence,
        "reference_or_description_concerns": [
            {"scope": "supplied_summary", "status": "confirmed_summary_diagnostic_error",
             "detail": "The supplied half-deadline diagnostic includes rows based on broad token matching; at least EX007964/original_qwen uses the correct deadline and is Equivalent. Audited aggregates are recomputed from rows."},
            {"scope": "temporal_deadline_wording", "status": "not_a_reference_error",
             "detail": "Descriptions such as 'first twelve moves' map to WITHIN(24, actor=SELF) because the production deadline unit is global plies; predictions using 12 halve the allowed personal moves."},
            {"scope": "temporal-held-out-024", "status": "reviewed_feasibility_retained",
             "detail": "The reference and wording are consistent; feasibility is color-specific (Black) and was explicitly accepted."},
        ],
        "principal_findings": [
            "Canonical matching substantially understates correctness because safe Boolean flattening, binder renaming, and independent rule reordering account for many Equivalent outputs.",
            "The principal remaining failures are omitted independent requirements and temporal-scope substitutions, which consistently fall under Partial Translation rather than Minor Error.",
            "Deadline-only numeric errors are Minor Error; combining a deadline error with an omitted or changed independent rule is Partial Translation.",
            "Compositional and corrective Qwen materially outperform the original Qwen and FLAN checkpoints on semantic correctness, especially on synthetic held-out structure.",
            "The temporal supplement remains separately reported because it was constructed after the original coverage gap was identified.",
        ],
        "overall_by_checkpoint": overall,
    }
    audited = {**{key: value for key, value in supplied.items() if key != "rows"},
               "schema": "final-expanded-semantic-assessment-audited-v1",
               "audit": {"classification_changes": len(changes),
                         "runtime_equivalence_contexts": evidence["contexts_compared"],
                         "source_sha256": sha256(supplied_bytes).hexdigest()},
               "rows": audited_rows}
    change_log = {
        "schema": "final-expanded-semantic-change-log-v1",
        "source_sha256": sha256(supplied_bytes).hexdigest(),
        "classification_changes": changes,
        "unchanged_after_targeted_review": [
            {"example_id": item["example_id"], "checkpoint_name": item["checkpoint_name"],
             "category": "Equivalent", "basis": item["explanation"]}
            for item in preliminary["equivalence_claims_requiring_targeted_review"]],
        "unresolved_concerns": [],
    }
    write_json(OUTPUT / "audited-semantic-assessment.json", audited)
    write_json(OUTPUT / "classification-change-log.json", change_log)
    write_json(OUTPUT / "aggregate-statistics.json", statistics)
    write_json(OUTPUT / "report-findings.json", findings)
    shutil.copyfile(INPUT, OUTPUT / "source-semantic-assessment-reviewed.json")
    shutil.copyfile(INPUT_SUMMARY, OUTPUT / "source-semantic-assessment-summary.json")
    print(json.dumps({"rows": len(audited_rows), "changes": len(changes),
                      "runtime_contexts": evidence["contexts_compared"],
                      "runtime_mismatches": len(evidence["mismatches"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
