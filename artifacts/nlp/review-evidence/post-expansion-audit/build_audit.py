"""Rebuild read-only post-expansion statistics from saved validation predictions."""
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path
import re
from statistics import mean

from tokenizers import Tokenizer

from chess_app.grammar import Challenge, FunctionCall, Literal, Rule, Symbol, parse_challenge
from chess_app.nlp.composition import resolve_nlp_dataset
from chess_app.nlp.deterministic_profiles import grammar_identity
from chess_app.registry.storage import load_registry

OUT = Path(__file__).resolve().parent
BASE = Path("runs/generic-core-base-native-30ep-20261205")
EXPANDED = Path("runs/expanded-synthesis-base-native-30ep-v1")
TEMPORAL = {"BEFORE", "WHEN", "SEQUENCE", "WITHIN", "WITHIN_AFTER", "EACH_BLOCK"}
HISTORY = {"PREVIOUS_TURN", "EVER_OCCURRED", "COUNT_EVENTS"}
PIECES = set("PAWN KNIGHT BISHOP ROOK QUEEN KING MINOR MAJOR PIECE ALL".split())
LOGIC = {"AND", "OR", "NOT"}
QUANT = {"EXISTS", "FORALL"}
GEOMETRY = set("FROM TO FILE RANK SQUARE COLOR DISTANCE DELTA_FILE DELTA_RANK".split())
NUMBER = set("GT LT GTE LTE MOD ADD SUB ABS TURN_NUMBER PLAYER_TURN_NUMBER COUNT_MANS COUNT_EVENTS".split())
EVENT = set("CAPTURE CHECK CHECKMATE CASTLE EN_PASSANT ATTACKED DEFENDED".split())


def read(path):
    return json.loads(path.read_bytes())


def csv_rows(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def frame(text):
    return re.sub(r"\b(?:you|your opponent|either player|both players|pawns?|knights?|bishops?|rooks?|queens?|kings?|[a-h][1-8]|\d+)\b",
                  "#", re.sub(r"\s+", " ", text.lower())).strip()


def frame_shingles(text):
    tokens = re.findall(r"[a-z]+|#|[^\s\w]", frame(text))
    return set(zip(tokens, tokens[1:]))


def tree(node, abstract=False):
    if isinstance(node, Challenge):
        return ("CHALLENGE", *(tree(r, abstract) for r in node.rules))
    if isinstance(node, (FunctionCall, Rule)):
        return (getattr(node, "name", None) or node.kind, *(tree(x, abstract) for x in node.args))
    if isinstance(node, Literal):
        return ("literal", (type(node.value).__name__ if abstract else node.value))
    assert isinstance(node, Symbol)
    val = node.name
    if abstract:
        val = ("piece" if val in PIECES else "actor" if val in {"SELF", "OPP"} else
               "file" if val in "ABCDEFGH" and len(val) == 1 else
               "color" if val in {"LIGHT", "DARK"} else "variable" if val.islower() else val)
    return ("symbol", val)


def subtrees(node):
    if node[0] not in {"symbol", "literal"}:
        yield node
        for child in node[1:]:
            yield from subtrees(child)


@lru_cache(maxsize=4096)
def shape(grammar):
    ast = parse_challenge(grammar)
    exact = tree(ast)
    abstract = tree(ast, True)
    calls = Counter()
    symbols = Counter()
    numeric = Counter()
    locations = Counter()
    depths = []
    logic_depths = []

    def visit(node, depth=0, logic_depth=0):
        depths.append(depth)
        if isinstance(node, Challenge):
            children = node.rules
        elif isinstance(node, (FunctionCall, Rule)):
            name = getattr(node, "name", None) or node.kind
            calls[name] += 1
            logic_depth += name in LOGIC
            children = node.args
        else:
            children = ()
            if isinstance(node, Symbol):
                symbols[node.name] += 1
            elif isinstance(node.value, (int, float)):
                numeric[node.value] += 1
            else:
                locations[node.value] += 1
        logic_depths.append(logic_depth)
        for child in children:
            visit(child, depth + 1, logic_depth)

    visit(ast)
    rules = Counter(r.kind for r in ast.rules)
    functions = {n[0] for n in subtrees(exact)} - {"CHALLENGE", "FORBID", "ACHIEVE", "AT_END", *TEMPORAL}
    advanced = bool(set(calls) & (TEMPORAL | HISTORY | QUANT | NUMBER))
    tier = (4 if len(ast.rules) > 1 else 3 if advanced else
            1 if sum(calls.values()) <= 6 and sum(calls[x] for x in EVENT) <= 1 else 2)
    return {"rules": rules, "calls": calls, "symbols": symbols, "functions": functions,
            "numeric": numeric, "locations": locations, "nodes": len(depths),
            "depth": max(depths), "logic_nesting": max(logic_depths), "tier_proxy": tier,
            "abstract": abstract, "subtrees": set(subtrees(abstract)) - {abstract},
            "exact_subtrees": set(subtrees(exact)) - {exact}}


def diagnostic_errors(reference, prediction, status, exact):
    if exact:
        return set()
    if status != "translated" or not prediction:
        return {"invalid or incomplete output"}
    a, b = shape(reference), shape(prediction)
    ac, bc = a["calls"], b["calls"]
    sa, sb = a["symbols"], b["symbols"]
    categories = set()
    if a["rules"] != b["rules"]:
        categories.add("top-level rule")
    if any(sa[k] != sb[k] for k in ("SELF", "OPP")):
        categories.add("actor or ownership")
    if any(ac[k] != bc[k] for k in ("CAPTURED_TYPE", "MAN", "TYPE")):
        categories.add("piece-role expression")
    if any(sa[k] != sb[k] for k in PIECES):
        categories.add("piece type or group")
    for flag, names in [("logic or negation", LOGIC), ("event or board predicate", EVENT),
                        ("geometry", GEOMETRY), ("quantifiers", QUANT), ("temporal", TEMPORAL),
                        ("history", HISTORY), ("numeric comparisons or arithmetic", NUMBER)]:
        if any(ac[k] != bc[k] for k in names):
            categories.add(flag)
    if a["numeric"] != b["numeric"]:
        categories.add("numerical constants")
    if a["locations"] != b["locations"] or any(sa[k] != sb[k] for k in ("LIGHT", "DARK", *"ABCDEFGH")):
        categories.add("square, file, rank or color literal")
    if a["nodes"] > b["nodes"] + 2:
        categories.add("smaller AST (possible omission)")
    if b["nodes"] > a["nodes"] + 2:
        categories.add("larger AST (possible addition)")
    if ac == bc and sa == sb and a["numeric"] == b["numeric"] and a["locations"] == b["locations"]:
        categories.add("same inventory, different structure")
    if grammar_identity(reference) == grammar_identity(prediction):
        categories.add("normalized structural equivalence")
    return categories


def grammar(detail, field):
    row = detail.get(field)
    return (row.get("rules") or [""])[0] if row else ""


def predictions(run, epoch):
    report = read(run / f"epoch-{epoch:03}.json")
    details = report.get("validation_report")
    return report["training"], {row["example_id"]: row for row in details["details"]} if details else {}


def jaccard(first, second):
    return len(first & second) / len(first | second) if first or second else 1.0


def score(values):
    return {"correct": sum(values), "total": len(values),
            "rate": mean(values) if values else None}


def by_key(rows, fields):
    bins = defaultdict(list)
    for row in rows:
        bins[fields(row)].append(row["exact"])
    return {str(key): score(vals) for key, vals in bins.items()}


def main():
    base_config, exp_config = [read(run / "configuration.json") for run in (BASE, EXPANDED)]
    base_epoch, exp_epoch = [read(run / "training_summary.json")["best_epoch"] for run in (BASE, EXPANDED)]
    _, previous = predictions(BASE, base_epoch)
    _, current = predictions(EXPANDED, exp_epoch)
    memberships = {eid: dataset for dataset, ids in exp_config["validation_membership"].items() for eid in ids}
    assert len(previous) == 127 and len(current) == len(memberships) == 241
    snapshot = load_registry(Path("data/registry"))
    registered = {row["example_id"]: row for row in snapshot.examples}
    annotation = {row["annotation_id"]: row for row in snapshot.annotations}
    variants = {row["text_variant_id"]: row for row in snapshot.text_variants}
    training = []
    for dataset, config in [("DS000009", base_config), ("DS000010", exp_config)]:
        _, splits = resolve_nlp_dataset(snapshot, dataset)
        for row in splits["train"]:
            reg = registered[row["example_id"]]
            proposal = reg.get("synthetic_generation", {}).get("proposal", {})
            training.append(dict(row, grammar=row["target"]["rules"][0], dataset=dataset, proposal=proposal,
                                 words=set(words(row["text"])), frame=frame(row["text"]),
                                 frame_shingles=frame_shingles(row["text"])))
    assert {r["example_id"] for r in training} == set(exp_config["example_ids"]["train"])
    assert {r["example_id"] for r in training if r["dataset"] == "DS000009"} == set(base_config["example_ids"]["train"])
    prepared = [(r, shape(r["grammar"])) for r in training]
    known_functions = set().union(*(s["functions"] for _, s in prepared))
    all_subtrees = set().union(*(s["subtrees"] for _, s in prepared))
    exact_subtrees = set().union(*(s["exact_subtrees"] for _, s in prepared))
    training_identities = {grammar_identity(r["grammar"]) for r in training}
    training_frames = {r["frame"] for r in training}
    tokenizer = Tokenizer.from_file(str(EXPANDED / "best/tokenizer.json"))
    prior = {}
    with (OUT.parent / "next-stage-audit/prediction-errors.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            prior[row["example_id"]] = row["primary_error_category"] + "|" + row["secondary_error_categories"]
    paired, structural, synthetic = [], [], []
    transitions = defaultdict(Counter)
    flags = defaultdict(Counter)
    for eid, item in current.items():
        pop = memberships[eid]
        reference = grammar(item, "expected")
        actual = grammar(item, "prediction")
        reg = registered[eid]
        proposal = reg.get("synthetic_generation", {}).get("proposal", {})
        assert reference == annotation[reg["annotation_id"]]["grammar"]
        assert item["text"] == variants[reg["text_variant_id"]]["text"]
        target_shape = shape(reference)
        base = previous.get(eid)
        exact = item["canonical_match"]
        actual_flags = diagnostic_errors(reference, actual, item["actual_status"], exact)
        flags[(pop, "expanded")].update(actual_flags)
        target_words = set(words(item["text"]))
        lexical = max(prepared, key=lambda x: jaccard(target_words, x[0]["words"]))
        shingles = frame_shingles(item["text"])
        frame_neighbor = max(prepared, key=lambda x: jaccard(shingles, x[0]["frame_shingles"]))
        structural_neighbor = max(prepared, key=lambda x: jaccard(target_shape["subtrees"], x[1]["subtrees"]))
        masked_match = [r for r, s in prepared if s["abstract"] == target_shape["abstract"]]
        same_profile = [r for r in training if proposal.get("profile_id") and
                        r["proposal"].get("profile_id") == proposal["profile_id"]]
        profile_neighbor = max(same_profile, key=lambda r: jaccard(shingles, r["frame_shingles"]), default=None)
        near = jaccard(target_shape["subtrees"], structural_neighbor[1]["subtrees"])
        structural.append({
            "dataset": pop, "example_id": eid, "challenge_id": reg["challenge_id"],
            "expanded_exact": exact, "baseline_exact": base["canonical_match"] if base else "",
            "tier_proxy": target_shape["tier_proxy"], "published_tier": proposal.get("complexity", {}).get("tier", ""),
            "ast_nodes": target_shape["nodes"], "ast_depth": target_shape["depth"],
            "target_native_tokens": len(tokenizer.encode("TRANSLATED\n" + reference).ids),
            "top_rules": "|".join(target_shape["rules"]), "rule_count": sum(target_shape["rules"].values()),
            "distinct_functions": len(target_shape["functions"]), "logic_nesting": target_shape["logic_nesting"],
            **{label: sum(target_shape["calls"][name] for name in group) for label,group in
               [("quantifiers", QUANT), ("temporal", TEMPORAL), ("history", HISTORY), ("numeric_ops", NUMBER)]},
            "unseen_functions": "|".join(sorted(target_shape["functions"] - known_functions)),
            "subtrees_unseen": len(target_shape["subtrees"] - all_subtrees),
            "unabstracted_subtrees_unseen": len(target_shape["exact_subtrees"] - exact_subtrees),
            "subtree_similarity": round(near, 4), "structural_neighbor": structural_neighbor[0]["example_id"],
            "lexical_similarity": round(jaccard(target_words, lexical[0]["words"]), 4),
            "lexical_neighbor": lexical[0]["example_id"],
            "abstract_match_train_count": len(masked_match),
            "abstract_neighbor": masked_match[0]["example_id"] if masked_match else "",
            "exact_normalized_train_overlap": grammar_identity(reference) in training_identities,
            "template_profile": proposal.get("profile_id", ""),
            "same_profile_train_count": len(same_profile) if proposal.get("profile_id") else "",
            "profile_neighbor": profile_neighbor["example_id"] if profile_neighbor else "",
            "masked_frame_neighbor": frame_neighbor[0]["example_id"],
            "masked_frame_bigram_similarity": round(jaccard(shingles, frame_neighbor[0]["frame_shingles"]), 4),
            "same_masked_frame_in_training": frame(item["text"]) in training_frames,
        })
        if base:
            assert base["text"] == item["text"] and grammar(base, "expected") == reference
            before = base["canonical_match"]
            old = grammar(base, "prediction")
            old_flags = diagnostic_errors(reference, old, base["actual_status"], before)
            flags[(pop, "baseline")].update(old_flags)
            label = {(True, True): "remained correct", (False, True): "improved",
                     (True, False): "regressed", (False, False): "remained incorrect"}[before, exact]
            transitions[pop][label] += 1
            persistence = ""
            if not before and not exact:
                if old and actual and old == actual:
                    persistence = "same wrong grammar"
                elif old_flags and old_flags == actual_flags:
                    persistence = "same heuristic flags"
                elif actual_flags < old_flags:
                    persistence = "fewer flagged dimensions"
                elif old_flags < actual_flags:
                    persistence = "additional flagged dimensions"
                else:
                    persistence = "mixed changes or no clear direction"
            paired.append({"dataset": pop, "example_id": eid, "challenge_id": reg["challenge_id"],
                           "text": item["text"], "reference": reference, "baseline_prediction": old,
                           "expanded_prediction": actual, "baseline_exact": before, "expanded_exact": exact,
                           "baseline_status": base["actual_status"], "expanded_status": item["actual_status"],
                           "baseline_executable": base["actual_status"] == "translated",
                           "expanded_executable": item["actual_status"] == "translated",
                           "baseline_error": base["error"], "expanded_error": item["error"],
                           "tier_proxy": target_shape["tier_proxy"], "transition": label,
                           "persistence_heuristic": persistence, "baseline_historical_labels": prior[eid],
                           "baseline_audit_flags": "|".join(sorted(old_flags)),
                           "expanded_audit_flags": "|".join(sorted(actual_flags))})
        if pop == "DS000010":
            provenance = ("inbox paraphrase" if proposal.get("paraphrase_source") else
                          "deterministic alternate" if proposal.get("parent_example_id") else "deterministic primary")
            synthetic.append({"example_id": eid, "grammar": reference, "tier": proposal["complexity"]["tier"],
                              "profile": proposal["profile_id"], "provenance": provenance,
                              "family": proposal.get("contrast_family_id"), "exact": exact})

    errors = []
    for pop in ("DS000009", "core-nlp", "pooled"):
        populations = ("DS000009", "core-nlp") if pop == "pooled" else (pop,)
        selected = [r for r in paired if r["dataset"] in populations]
        bfail = sum(not r["baseline_exact"] for r in selected)
        efail = sum(not r["expanded_exact"] for r in selected)
        a = sum((flags[p, "baseline"] for p in populations), Counter())
        b = sum((flags[p, "expanded"] for p in populations), Counter())
        for category in sorted(a.keys() | b.keys()):
            errors.append({"dataset": pop, "flag": category, "baseline_count": a[category],
                           "expanded_count": b[category], "count_delta": b[category] - a[category],
                           "baseline_all_rate": a[category]/len(selected), "expanded_all_rate": b[category]/len(selected),
                           "baseline_error_rate": a[category]/bfail, "expanded_error_rate": b[category]/efail,
                           "baseline_errors": bfail, "expanded_errors": efail,
                           "relative_count_change": (b[category]-a[category])/a[category] if a[category] else ""})
    timeline, union = {}, {}
    for label, run, updates in [("baseline", BASE, 150), ("expanded", EXPANDED, 408)]:
        history = []
        successes = defaultdict(Counter)
        for epoch in range(1, 31):
            training_report, details = predictions(run, epoch)
            record = {"epoch": epoch, "updates": epoch * updates, "loss": training_report["validation_loss"]}
            if details:
                for pop in sorted({memberships[eid] for eid in details}):
                    part = [row for eid, row in details.items() if memberships[eid] == pop]
                    record[pop] = score([r["canonical_match"] for r in part])
                    record[pop]["executable"] = sum(r["actual_status"] == "translated" for r in part)
                    for r in part:
                        successes[pop][r["example_id"]] += r["canonical_match"]
            history.append(record)
        timeline[label] = history
        union[label] = {pop: dict(sorted(Counter(counter.values()).items())) for pop, counter in successes.items()}
    synth_metrics = {}
    for epoch in (15, 20):
        _, stored = predictions(EXPANDED, epoch)
        cases = [dict(r, exact=stored[r["example_id"]]["canonical_match"]) for r in synthetic]
        groups = defaultdict(list)
        family_groups = defaultdict(lambda: defaultdict(list))
        for row in cases:
            groups[row["grammar"]].append(row["exact"])
            if row["family"]:
                family_groups[row["family"]][row["grammar"]].append(row["exact"])
        members = [mean(vals) for family in family_groups.values() for vals in family.values()]
        synth_metrics[epoch] = {"example": score([r["exact"] for r in cases]),
                                "target_macro": score([mean(vals) for vals in groups.values()]),
                                "tier": by_key(cases, lambda r: r["tier"]),
                                "profile": by_key(cases, lambda r: r["profile"]),
                                "provenance": by_key(cases, lambda r: r["provenance"]),
                                "family_member_macro": score(members),
                                "complete_family_all_wordings": score([all(all(vals) for vals in f.values()) for f in family_groups.values()]),
                                "complete_family_any_wording_per_member": score([all(any(vals) for vals in f.values()) for f in family_groups.values()])}
    language = {}
    populations = defaultdict(list)
    for row in training:
        populations[row["dataset"] + " train"].append((row["text"], row["grammar"], row["proposal"], row["provenance"]))
    for eid, row in current.items():
        reg = registered[eid]
        proposal = reg.get("synthetic_generation", {}).get("proposal", {})
        populations[memberships[eid] + " validation"].append((row["text"], grammar(row, "expected"), proposal,
                                                              annotation[reg["annotation_id"]]["provenance"]))
    for pop, rows in populations.items():
        lexical = [words(row[0]) for row in rows]
        grammars = list(dict.fromkeys(grammar_identity(r[1]) for r in rows))
        targets = list({grammar_identity(r[1]): r[1] for r in rows}.values())
        frames = Counter(frame(r[0]) for r in rows)
        language[pop] = {"examples": len(rows), "targets": len(grammars),
                         "mean_words": mean(map(len, lexical)),
                         "vocabulary_types": len(set().union(*map(set, lexical))),
                         "token_total": sum(map(len, lexical)), "masked_frames": len(frames),
                         "rows_in_repeated_frames": sum(v for v in frames.values() if v > 1),
                         "top_frames": frames.most_common(5),
                         "explicit_actor": sum(bool(re.search(r"\b(?:you|your opponent|either player|both players)\b", r[0], re.I)) for r in rows),
                         "explicit_temporal": sum(bool(re.search(r"\b(?:ply|plies|within|after|before|next)\b", r[0], re.I)) for r in rows),
                         "multi_sentence_proxy": sum(bool(re.search(r"[.!?]\s+\w", r[0])) for r in rows),
                         "grammar_like_frame": sum(bool(re.search(r"must (?:satisfy|be true)|this condition|this must happen|you lose if this occurs|the challenge fails on any move", r[0], re.I)) for r in rows),
                         "provenance": dict(Counter("inbox paraphrase" if p.get("paraphrase_source") else
                                                    "deterministic alternate" if p.get("parent_example_id") else
                                                    "deterministic primary" if p else source for _, _, p, source in rows)),
                         "example_rule_counts": dict(sum((shape(r[1])["rules"] for r in rows), Counter())),
                         "target_rule_counts": dict(sum((shape(g)["rules"] for g in targets), Counter())),
                         "example_tiers": dict(Counter(p.get("complexity", {}).get("tier", shape(g)["tier_proxy"]) for _,g,p,_ in rows)),
                         "target_tier_proxy": dict(Counter(shape(g)["tier_proxy"] for g in targets))}
    complexity = {}
    for dataset in sorted(set(memberships.values())):
        part = [r for r in structural if r["dataset"] == dataset]
        divisions = {
            "tier": lambda r: r["tier_proxy"], "nodes": lambda r: min(r["ast_nodes"]//10, 4),
            "depth": lambda r: min(r["ast_depth"], 9), "target_tokens": lambda r: min(r["target_native_tokens"]//32, 4),
            "rule_count": lambda r: r["rule_count"], "functions": lambda r: min(r["distinct_functions"]//4, 4),
            "logical_nesting": lambda r: min(r["logic_nesting"], 3),
            **{k: (lambda r, k=k: bool(r[k])) for k in ("quantifiers", "temporal", "history", "numeric_ops")},
        }
        complexity[dataset] = {}
        for name, divide in divisions.items():
            bins = defaultdict(list)
            for row in part:
                bins[divide(row)].append(row)
            complexity[dataset][name] = {str(k): {"expanded": score([r["expanded_exact"] for r in rs]),
                                                   "baseline": score([r["baseline_exact"] for r in rs if r["baseline_exact"] != ""])}
                                          for k, rs in bins.items()}
    csv_rows("prediction-comparison.csv", paired)
    csv_rows("error-category-comparison.csv", errors)
    csv_rows("complexity-analysis.csv", structural)
    summary = {"selected_epochs": {"baseline": base_epoch, "expanded": exp_epoch},
               "transitions": dict(transitions), "persistent": dict(Counter(
                   r["persistence_heuristic"] for r in paired if r["persistence_heuristic"])),
               "timeline": timeline, "checkpoint_success_frequency": union,
               "expanded_validation": synth_metrics, "language": language, "complexity_accuracy_bins": complexity}
    if (OUT / "confidence-probe.json").exists():
        probes = read(OUT / "confidence-probe.json")
        summary["teacher_forced_confidence"] = {
            "rows": len(probes),
            "blocked_reference_steps": sum(len(r["blocked_reference_steps"]) for r in probes),
            "allowed_divergence_ranks": dict(Counter(r["first_retokenized_divergence"]["reference_rank_among_allowed"]
                                                    for r in probes if r["first_retokenized_divergence"])),
        }
    if (OUT / "wording-diagnostic-results.json").exists():
        summary["exploratory_wording"] = read(OUT / "wording-diagnostic-results.json")["summary"]
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
