"""Conservative, reproducible proposals for grammar-first challenge data.

Proposals are deliberately separate from the registry until reviewed.  In
particular, a valid grammar does not establish that a paraphrase is faithful.
"""
from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
from itertools import product
import json
import random

from chess_app.grammar import Challenge, FunctionCall as Call, Literal, Rule, Symbol, challenge_text, parse_challenge, validate_challenge
from chess_app.nlp.contracts import TranslationResult, normalize_text, text_hash

VERSION = "1.0"


def generate_generic_core(snapshot, inventory, native, grammar_aware, *, seed, run_id, quotas=None):
    """Generate the quota-controlled profile batch through the deterministic proposal path."""
    from chess_app.nlp.deterministic_profiles import generate_profiles

    return generate_profiles(snapshot, inventory, native, grammar_aware,
                             seed=seed, run_id=run_id, quotas=quotas)
FAMILIES = ("move_piece", "capture_piece", "destination_rank", "destination_file", "destination_color", "distance", "required_event",
            "move_group", "forbid_event", "end_piece_count", "periodic_move", "event_count", "within_event",
            "before_events", "sequence_events", "when_event", "within_after_event", "each_block_event", "quantified_board",
            "capture_group", "end_turn_number")
SCOPES = ("SELF", "OPP", "BOTH")
PIECES = ("PAWN", "KNIGHT", "BISHOP", "ROOK", "QUEEN", "KING")
EVENTS = ("CAPTURE", "CHECK", "CASTLE")
GROUPS = ("MINOR", "MAJOR", "PIECE", "ALL")
SINGLE_OWNER_FAMILIES = {"required_event", "end_piece_count", "quantified_board", "end_turn_number"}
GROUP_WORDS = {"MINOR": "minor piece", "MAJOR": "major piece", "PIECE": "non-pawn piece", "ALL": "piece or pawn"}
EVENT_WORDS = {"CAPTURE": "makes a capture", "CHECK": "gives check", "CASTLE": "castles"}
COMPARISONS = {"GTE": "at least", "LTE": "at most", "EQ": "exactly", "GT": "more than", "LT": "fewer than"}


def call(name, *args):
    return Call(name, args)


def event(scope, kind):
    condition = call(kind, Symbol("T"))
    return condition if scope == "BOTH" else call("AND", call("EQ", call("ACTOR", Symbol("T")), Symbol(scope)), condition)


def event_phrase(scope, kind):
    return {"SELF": "you", "OPP": "your opponent", "BOTH": "either player"}[scope] + " " + (
        {"CAPTURE": "make a capture", "CHECK": "give check", "CASTLE": "castle"}[kind] if scope == "SELF" else EVENT_WORDS[kind])


def filter_reason(family, scope, parameter):
    """Conservative arithmetic redundancies, not a chess-solvability filter."""
    if family == "capture_piece" and parameter == "KING":
        return "king capture cannot occur in legal chess"
    if family in {"end_piece_count", "event_count", "end_turn_number"}:
        comparison, count = parameter[-2:]
        if family == "end_turn_number" and (comparison, count) in {("GTE", 1), ("LT", 1), ("GT", 0)}:
            return "player turn numbers start at one"
        if count == 0 and comparison in {"GTE", "LT"}:
            return "nonnegative count comparison always true or false"
        if count == 0 and comparison == "LTE":
            return "count comparison duplicates equality to zero"
        if (comparison, count) in {("GT", 0), ("LT", 1), ("GT", 1), ("LT", 2)}:
            return "integer comparison duplicates another threshold"
    return None


def render(family, scope, parameter, explicit=False):
    """Return a typed rule and its wording from the same parameters."""
    t = Symbol("T")
    if scope not in SCOPES: raise ValueError("Invalid scope")
    if scope == "BOTH" and family in SINGLE_OWNER_FAMILIES: raise ValueError(f"{family} does not support BOTH")
    if family == "end_piece_count":
        piece, comparison, count = parameter
        predicate = call(comparison, call("COUNT_MANS", Symbol(scope), Symbol(piece)), Literal(count))
        owner = "you have" if scope == "SELF" else "your opponent has"
        return Rule("AT_END", (predicate,)), f"When you win, {owner} {COMPARISONS[comparison]} {count} {piece.lower()}{'' if count == 1 else 's'} on the board."
    if family == "end_turn_number":
        comparison, count = parameter
        number = call("PLAYER_TURN_NUMBER", t) if scope == "SELF" else call("TURN_NUMBER", t)
        # AT_END observes the final SELF event; OPP's player-turn number is not available there.
        if scope != "SELF": raise ValueError("end_turn_number supports SELF only")
        phrase = "less than" if comparison == "LT" else COMPARISONS[comparison]
        return Rule("AT_END", (call(comparison, number, Literal(count)),)), f"Win on a turn of yours numbered {phrase} {count}, counting only your own turns."
    if family == "quantified_board":
        piece, quantifier, state = parameter
        man = Symbol("m"); predicate = call(state, man)
        expression = call(quantifier, man, call("MANS", Symbol(scope), Symbol(piece)), predicate)
        owner = "your" if scope == "SELF" else "your opponent's"
        desc = "at least one" if quantifier == "EXISTS" else "every"
        number = piece.lower() + ("" if quantifier == "FORALL" else "s")
        wording = f"When you win, {desc} of {owner} {number} {'is' if quantifier == 'EXISTS' else 'are'} {state.lower()}."
        if quantifier == "FORALL": wording = f"When you win, every {piece.lower()} belonging to {owner} side is {state.lower()} (also true if there are none)."
        return Rule("AT_END", (expression,)), wording
    if family == "event_count":
        kind, comparison, count = parameter
        condition = call(comparison, call("COUNT_EVENTS", event(scope, kind)), Literal(count))
        owner = {"SELF": "you have", "OPP": "your opponent has", "BOTH": "both players together have"}[scope]
        event_noun = {"CAPTURE": "capture", "CHECK": "check", "CASTLE": "castling move"}[kind] + ("" if count == 1 else "s")
        return Rule("AT_END", (condition,)), f"When you win, {owner} made {COMPARISONS[comparison]} {count} {event_noun} in total."
    if family == "within_event":
        kind, interval = parameter
        return Rule("WITHIN", (Literal(interval), event(scope, kind))), f"Within the first {interval} moves by either player combined, {event_phrase(scope, kind)} at least once."
    if family in {"before_events", "sequence_events"}:
        first, second = parameter
        a, b = event(scope, first), event(scope, second)
        if family == "before_events":
            return Rule("BEFORE", (a, b)), f"Before {event_phrase(scope, second)}, {event_phrase(scope, first)} on an earlier move. The later event is not required."
        return Rule("SEQUENCE", (a, b)), f"First {event_phrase(scope, first)}, then {event_phrase(scope, second)} on a later move. The second event cannot occur before or on the first event's move. Both events are required; other moves are ignored."
    if family in {"when_event", "within_after_event"}:
        trigger, consequent, interval = parameter
        a, b = event(scope, trigger), event("SELF", consequent)
        if family == "when_event":
            return Rule("WHEN", (a, b)), f"Whenever {event_phrase(scope, trigger)}, you must { {'CAPTURE': 'make a capture', 'CHECK': 'give check', 'CASTLE': 'castle'}[consequent] } on your next turn; the triggering move does not count."
        return Rule("WITHIN_AFTER", (Literal(interval), a, b)), f"Whenever {event_phrase(scope, trigger)}, you must { {'CAPTURE': 'make a capture', 'CHECK': 'give check', 'CASTLE': 'castle'}[consequent] } within the next {interval} moves by either player combined; the triggering move does not count."
    if family == "each_block_event":
        kind, interval = parameter
        return Rule("EACH_BLOCK", (Literal(interval), Rule("ACHIEVE", (event(scope, kind),)))), f"Starting from the first move, divide both players' moves into consecutive groups of {interval}. In each complete group, {event_phrase(scope, kind)} at least once; an incomplete final group is exempt."
    if family == "periodic_move":
        piece, interval, offset = parameter
        # BOTH means each player's own turn counter, not the global ply.
        condition = call("AND", call("EQ", call("MOD", call("PLAYER_TURN_NUMBER", t), Literal(interval)), Literal(offset)),
                         call("EQ", call("TYPE", call("MAN", t)), Symbol(piece)))
        ordinal = {2: "2nd", 3: "3rd", 4: "4th"}.get(interval, f"{interval}th")
        timing = f"every {ordinal} turn" if offset == 0 else f"turn {offset} and every {interval} turns after that"
        action = f"move a {piece.lower()} on {timing}, counting only the moving player's own turns"
        neutral = "No player may " + action + "."
    elif family == "move_group":
        condition = call("IN", call("TYPE", call("MAN", t)), Symbol(parameter))
        action = "move a " + GROUP_WORDS[parameter]
        neutral = "No " + GROUP_WORDS[parameter] + " may move."
    elif family == "capture_group":
        condition = call("AND", call("CAPTURE", t), call("IN", call("CAPTURED_TYPE", t), Symbol(parameter)))
        action = "capture a " + GROUP_WORDS[parameter]
        neutral = "No " + GROUP_WORDS[parameter] + " may be captured."
    elif family == "forbid_event":
        condition = call(parameter, t)
        action = {"CAPTURE": "make a capture", "CHECK": "give check", "CASTLE": "castle"}[parameter]
        neutral = {"CAPTURE": "No captures are allowed.", "CHECK": "Neither player may give check.", "CASTLE": "Neither player may castle."}[parameter]
    elif family == "move_piece":
        condition = call("EQ", call("TYPE", call("MAN", t)), Symbol(parameter))
        action = "move a " + parameter.lower()
        neutral = "No " + parameter.lower() + " can move."
    elif family == "capture_piece":
        condition = call("AND", call("CAPTURE", t), call("EQ", call("CAPTURED_TYPE", t), Symbol(parameter)))
        action = "capture a " + parameter.lower()
        neutral = "No " + parameter.lower() + " may be captured."
    elif family in {"destination_rank", "destination_file", "destination_color"}:
        op = {"destination_rank": "RANK", "destination_file": "FILE", "destination_color": "COLOR"}[family]
        value = Literal(parameter) if family == "destination_rank" else Symbol(parameter)
        condition = call("EQ", call(op, call("TO", t)), value)
        place = {"destination_rank": f"rank {parameter}", "destination_file": f"the {str(parameter).lower()}-file", "destination_color": f"a {str(parameter).lower()} square"}[family]
        action = "move to " + place
        neutral = "No piece or pawn may move to " + place + "."
    elif family == "distance":
        condition = call("GT", call("DISTANCE", call("FROM", t), call("TO", t)), Literal(parameter))
        action = f"move farther than {parameter} square" + ("" if parameter == 1 else "s") + ", measured by the larger change in rank or file"
        neutral = "No piece or pawn may " + action + "."
    elif family == "required_event":
        condition = call(parameter, t)
        action = {"CAPTURE": "make a capture", "CHECK": "give check", "CASTLE": "castle"}[parameter]
        # ACHIEVE with BOTH means an event by either player, not each player.
        if scope == "BOTH": raise ValueError("required_event does not support BOTH")
        condition = call("AND", call("EQ", call("ACTOR", t), Symbol(scope)), condition)
        subject = "You must" if scope == "SELF" else "Your opponent must"
        return Rule("ACHIEVE", (condition,)), f"{subject} {action} at least once before the game ends."
    else:
        raise ValueError("Unknown family")
    if scope != "BOTH":
        condition = call("AND", call("EQ", call("ACTOR", t), Symbol(scope)), condition)
        subject = "You cannot" if scope == "SELF" else "Your opponent cannot"
        text = f"{subject} {action}."
    else:
        text = f"Neither player can {action}." if explicit else neutral
    return Rule("FORBID", (condition,)), text


def parameters(family):
    return {"move_piece": PIECES, "capture_piece": PIECES,
            "destination_rank": tuple(range(1, 9)), "destination_file": tuple("ABCDEFGH"),
            "destination_color": ("LIGHT", "DARK"), "distance": tuple(range(1, 5)),
            "required_event": EVENTS, "forbid_event": EVENTS, "move_group": GROUPS, "capture_group": GROUPS,
            "end_piece_count": tuple(product(PIECES, COMPARISONS, (0, 1, 2, 4, 8))),
            "end_turn_number": tuple(product(COMPARISONS, (1, 2, 5, 10, 20, 100))),
            "periodic_move": tuple((piece, interval, offset) for piece in PIECES for interval in (2, 3, 4) for offset in range(interval)),
            "event_count": tuple(product(EVENTS, COMPARISONS, (0, 1, 2, 4))),
            "within_event": tuple(product(EVENTS, (2, 4, 8, 10))),
            "before_events": tuple((a, b) for a in EVENTS for b in EVENTS if a != b),
            "sequence_events": tuple((a, b) for a in EVENTS for b in EVENTS if a != b),
            "when_event": tuple((a, b, 0) for a in EVENTS for b in EVENTS),
            "within_after_event": tuple(product(EVENTS, EVENTS, (2, 4, 8))),
            "each_block_event": tuple(product(EVENTS, (2, 4, 8, 10, 20))),
            "quantified_board": tuple(product(PIECES, ("EXISTS", "FORALL"), ("ATTACKED", "DEFENDED")))}[family]


def canonical(rule):
    return challenge_text(validate_challenge(Challenge((rule,))))


def make_row(rule, text, family, scope, parameter, seed, method="synthetic_template", source=None, parent=None):
    grammar = canonical(rule)
    identity = json.dumps([VERSION, grammar, text, method, source, parent], sort_keys=True, ensure_ascii=False)
    return {"example_id": "det:" + text_hash(identity)[:24], "text": text, "text_sha256": text_hash(text),
            "grammar": grammar, "normalized_grammar": grammar, "grammar_sha256": text_hash(grammar),
            "generation_method": method, "template_id": family, "template_version": VERSION,
            "parameters": {"value": parameter}, "scope": scope, "source": source,
            "parent_example_id": parent, "seed": seed, "generator_version": VERSION,
            "review_status": "needs_review", "human_reviewed": False}


def generate(snapshot, *, count=100, seed=2026, families=FAMILIES, scopes=SCOPES,
             per_family=100, per_source=10, per_grammar=1, variants=False, compose=False):
    if count < 1 or min(per_family, per_source, per_grammar) < 1: raise ValueError("Limits must be positive")
    if not families or set(families) - set(FAMILIES): raise ValueError("Invalid families")
    if not scopes or set(scopes) - set(SCOPES): raise ValueError("Invalid scopes")
    registry_texts = {v["text_variant_id"]: v for v in snapshot.text_variants}
    challenges = {c["challenge_id"]: c for c in snapshot.challenges}
    existing = set()
    for a in snapshot.annotations:
        try:
            g = challenge_text(validate_challenge(parse_challenge(a["grammar"])))
            existing.add((normalize_text(registry_texts[a["text_variant_id"]]["text"]), g))
        except (KeyError, TypeError, ValueError): pass
    pool = []
    filtered, generation_failures = Counter(), Counter()
    for family, scope in product(families, scopes):
        if (scope == "BOTH" and family in SINGLE_OWNER_FAMILIES) or (scope == "OPP" and family == "end_turn_number"):
            continue
        for p in parameters(family):
            reason = filter_reason(family, scope, p)
            if reason:
                filtered[reason] += 1
                continue
            try:
                rule, text = render(family, scope, p)
                pool.append(make_row(rule, text, family, scope, p, seed))
                if scope == "BOTH" and per_grammar > 1 and rule.kind == "FORBID":
                    _, alternative = render(family, scope, p, True)
                    pool.append(make_row(rule, alternative, family, scope, p, seed, "deterministic_wording",
                                         parent=pool[-1]["example_id"]))
            except ValueError as error:
                if (scope == "BOTH" and family in SINGLE_OWNER_FAMILIES) or (scope == "OPP" and family == "end_turn_number"):
                    continue
                generation_failures[str(error)] += 1
    candidates = []
    unsupported, source_matches, source_report = [], [], []
    if variants:
        # Match both text and grammar exactly to a known template. No automatic
        # reinterpretation of arbitrary English is attempted.
        templates = {(normalize_text(r["text"]), r["grammar"]): r for r in pool}
        # Explicit complete text aliases; the grammar must also match exactly.
        aliases = [
            ("Your queen is forbidden from making any move.", "move_piece", "SELF", "QUEEN"),
            ("Every turn of yours must be a non-capturing move.", "forbid_event", "SELF", "CAPTURE"),
            ("A checking turn by your opponent causes you to lose.", "forbid_event", "OPP", "CHECK"),
            ("If a pawn dies, you lose.", "capture_piece", "BOTH", "PAWN"),
            ("If a piece, not pawn, dies, you have to draw it.", "capture_group", "BOTH", "PIECE"),
            ("If someone moves a bishop, you draw an elephant (lose).", "move_piece", "BOTH", "BISHOP"),
            ("Chess, but queens are always protected. You cannot take your opponent's queen, or lose your own queen.", "capture_piece", "BOTH", "QUEEN"),
            ("It's American Independence Day. No pieces or pawns can die on such a happy day.", "forbid_event", "BOTH", "CAPTURE"),
            ("All of your pawns must die before the game ends.", "end_piece_count", "SELF", ("PAWN", "EQ", 0)),
            ("You must have at least eight queens remaining on the board when you win.", "end_piece_count", "SELF", ("QUEEN", "GTE", 8)),
            ("Chess, but you can only move pieces, and pawns, one square at a time.", "distance", "SELF", 1),
            ("Whenever your opponent captures a piece, you must capture a piece on your next turn.", "when_event", "OPP", ("CAPTURE", "CAPTURE", 0)),
        ]
        for row in pool:
            for text, family, scope, value in aliases:
                if (row["template_id"], row["scope"], row["parameters"]["value"]) == (family, scope, value):
                    templates[(normalize_text(text), row["grammar"])] = row
        for a in snapshot.annotations:
            if a.get("review_status") != "approved" or a.get("annotation_state") == "superseded": continue
            grammar = None
            try:
                grammar = challenge_text(validate_challenge(parse_challenge(a["grammar"])))
                original = templates.get((normalize_text(registry_texts[a["text_variant_id"]]["text"]), grammar))
            except (KeyError, TypeError, ValueError): original = None
            if original is None:
                unsupported.append(a["annotation_id"])
                if grammar is None: reason = "Missing or invalid source grammar or text"
                elif any(item[1] == grammar for item in templates): reason = "Grammar matches a selected template but wording has no exact mapping"
                else: reason = "Grammar does not match the selected templates and scopes"
                source_report.append({"annotation_id": a["annotation_id"], "eligible": False,
                                      "reason": reason})
                continue
            source_matches.append(a["annotation_id"])
            source_report.append({"annotation_id": a["annotation_id"], "eligible": True,
                                  "family": original["template_id"], "reason": "Exact text and canonical grammar match"})
            source = {"annotation_id": a["annotation_id"], "challenge_id": a["challenge_id"],
                      "root_id": challenges[a["challenge_id"]]["root_id"],
                      "text_sha256": text_hash(registry_texts[a["text_variant_id"]]["text"]),
                      "grammar_sha256": text_hash(a["grammar"])}
            for row in pool:
                if row["template_id"] == original["template_id"] and row["grammar"] != original["grammar"]:
                    rule, text = render(row["template_id"], row["scope"], row["parameters"]["value"])
                    candidates.append(make_row(rule, text, row["template_id"], row["scope"], row["parameters"]["value"], seed, "approved_variant", source))
    else: candidates = list(pool)
    if compose and not variants:
        singles = [r for r in pool if r["generation_method"] == "synthetic_template"]
        rng = random.Random(seed); rng.shuffle(singles)
        for left, right in zip(singles[::2], singles[1::2]):
            if left["template_id"] == right["template_id"]: continue
            rules = parse_challenge(left["grammar"]).rules + parse_challenge(right["grammar"]).rules
            grammar = challenge_text(validate_challenge(Challenge(rules)))
            row = dict(left, grammar=grammar, normalized_grammar=grammar, grammar_sha256=text_hash(grammar),
                       text=left["text"] + " " + right["text"], generation_method="composition",
                       template_id=left["template_id"] + "+" + right["template_id"],
                       parameters={"rules": [left["parameters"], right["parameters"]]}, scope="MIXED",
                       components=[left["example_id"], right["example_id"]])
            row["text_sha256"] = text_hash(row["text"]); row["example_id"] = "det:" + text_hash(json.dumps(row, sort_keys=True))[:24]
            candidates.append(row)
    random.Random(seed).shuffle(candidates)
    accepted, rejected, family_counts, grammar_counts, source_counts = [], Counter(), Counter(), Counter(), Counter()
    for row in candidates:
        key = (normalize_text(row["text"]), row["grammar"])
        source_id = (row["source"] or {}).get("challenge_id")
        if key in existing: rejected["duplicate_pair"] += 1; continue
        if family_counts[row["template_id"]] >= per_family: rejected["family_limit"] += 1; continue
        if grammar_counts[row["grammar"]] >= per_grammar: rejected["grammar_limit"] += 1; continue
        if source_id and source_counts[source_id] >= per_source: rejected["source_limit"] += 1; continue
        existing.add(key); accepted.append(row); family_counts[row["template_id"]] += 1
        grammar_counts[row["grammar"]] += 1
        if source_id: source_counts[source_id] += 1
        if len(accepted) == count: break
    castling_impossible = 0
    for row in accepted:
        if row["template_id"] == "event_count":
            kind, comparison, number = row["parameters"]["value"]
            maximum = 2 if row["scope"] == "BOTH" else 1
            if kind == "CASTLE" and ((comparison in {"EQ", "GTE"} and number > maximum)
                                     or (comparison == "GT" and number >= maximum)):
                castling_impossible += 1
    return {"schema": "deterministic-batch-v1", "examples": accepted,
            "report": {"requested": count, "generated": len(accepted), "families": dict(sorted(family_counts.items())),
                       "scopes": dict(sorted(Counter(r["scope"] for r in accepted).items())),
                       "methods": dict(sorted(Counter(r["generation_method"] for r in accepted).items())),
                       "rejections": dict(sorted(rejected.items())), "filtered_parameters": dict(sorted(filtered.items())),
                       "validation_failures": dict(sorted(generation_failures.items())),
                       "diagnostics": {"castling_count_above_legal_maximum": castling_impossible},
                       "unsupported_annotations": unsupported,
                       "source_matches": source_matches, "source_matching": source_report,
                       "scope_exclusions": [name + ":BOTH" for name in sorted(SINGLE_OWNER_FAMILIES)] + ["end_turn_number:OPP"]}}


def validate_batch(batch):
    if not isinstance(batch, dict) or batch.get("schema") != "deterministic-batch-v1" or not isinstance(batch.get("examples"), list):
        raise ValueError("Invalid deterministic batch schema")
    ids, pairs = set(), set()
    for row in batch["examples"]:
        grammar = challenge_text(validate_challenge(parse_challenge(row["grammar"])))
        if grammar != row["normalized_grammar"] or text_hash(grammar) != row["grammar_sha256"]: raise ValueError("Invalid grammar hash or normalization")
        if not isinstance(row["text"], str) or not row["text"].strip() or text_hash(row["text"]) != row["text_sha256"]: raise ValueError("Invalid text or hash")
        pair = (normalize_text(row["text"]), grammar)
        if row["example_id"] in ids or pair in pairs: raise ValueError("Duplicate ID or pair")
        ids.add(row["example_id"]); pairs.add(pair)
    return {"valid": True, "examples": len(ids)}


def export_paraphrases(batch, count=3):
    validate_batch(batch)
    if count < 1: raise ValueError("Requested count must be positive")
    rows = [{"example_id": r["example_id"], "text": r["text"], "grammar": r["grammar"],
             "grammar_sha256": r["grammar_sha256"], "requested_count": count,
             "text_sha256": r["text_sha256"], "template_id": r["template_id"], "scope": r["scope"],
             "template_version": r.get("template_version"), "parameters": r.get("parameters"),
             "seed": r.get("seed"), "generator_version": r.get("generator_version"),
             "generation_method": r["generation_method"], "source": r.get("source"),
             "parent_example_id": r.get("parent_example_id"),
             "semantic_notes": "Preserve the precise scope and rule; do not change the grammar."} for r in batch["examples"]]
    digest = text_hash(json.dumps(rows, sort_keys=True, ensure_ascii=False))
    return {"schema": "paraphrase-export-v2", "batch_id": digest, "examples": rows}


def import_paraphrases(batch, export, response, *, snapshot=None):
    validate_batch(batch)
    if not isinstance(export, dict) or not isinstance(response, dict): raise ValueError("Expected JSON objects")
    expected = export_paraphrases(batch, export["examples"][0]["requested_count"]) if export.get("examples") else export_paraphrases(batch)
    if export.get("schema") == "paraphrase-export-v1":
        fields = {"example_id", "text", "grammar", "grammar_sha256", "requested_count", "semantic_notes"}
        rows = [{key: value for key, value in row.items() if key in fields} for row in expected["examples"]]
        expected = {"schema": "paraphrase-export-v1", "batch_id": text_hash(json.dumps(rows, sort_keys=True, ensure_ascii=False)), "examples": rows}
    if export != expected: raise ValueError("Export is stale or does not match source batch")
    if response.get("schema") != "paraphrase-response-v1" or response.get("batch_id") != export["batch_id"] or not isinstance(response.get("examples"), list):
        raise ValueError("Invalid response schema or batch identity")
    sources = {r["example_id"]: r for r in batch["examples"]}; seen_ids = set(); accepted = []; rejected = []
    existing = [normalize_text(r["text"]) for r in batch["examples"]]
    if snapshot is not None:
        existing.extend(normalize_text(row["text"]) for row in snapshot.text_variants if isinstance(row.get("text"), str))
    annotations = {a["annotation_id"]: a for a in snapshot.annotations} if snapshot is not None else {}
    variants = {v["text_variant_id"]: v for v in snapshot.text_variants} if snapshot is not None else {}
    challenges = {c["challenge_id"]: c for c in snapshot.challenges} if snapshot is not None else {}
    for item in response["examples"]:
        if not isinstance(item, dict): rejected.append({"reason": "malformed record"}); continue
        eid = item.get("example_id"); src = sources.get(eid)
        if eid in seen_ids: rejected.append({"example_id": eid, "reason": "duplicate source record"}); continue
        seen_ids.add(eid)
        if not src or item.get("grammar_sha256") != src["grammar_sha256"] or not isinstance(item.get("paraphrases"), list):
            rejected.append({"example_id": eid, "reason": "unknown, stale or malformed source"}); continue
        if snapshot is not None and src.get("source"):
            reference = src["source"]; annotation = annotations.get(reference.get("annotation_id"), {})
            variant = variants.get(annotation.get("text_variant_id"), {})
            challenge = challenges.get(annotation.get("challenge_id"), {})
            if (annotation.get("review_status") != "approved" or annotation.get("annotation_state") == "superseded"
                    or annotation.get("challenge_id") != reference.get("challenge_id")
                    or challenge.get("root_id") != reference.get("root_id")
                    or not isinstance(variant.get("text"), str) or not isinstance(annotation.get("grammar"), str)
                    or text_hash(variant["text"]) != reference.get("text_sha256")
                    or text_hash(annotation["grammar"]) != reference.get("grammar_sha256")):
                rejected.append({"example_id": eid, "reason": "stale approved-source registry reference"}); continue
        requested = next(row["requested_count"] for row in export["examples"] if row["example_id"] == eid)
        for index, text in enumerate(item["paraphrases"]):
            if index >= requested:
                rejected.append({"example_id": eid, "reason": "requested count exceeded"}); continue
            if not isinstance(text, str) or not text.strip() or any(ord(c) < 32 and c not in "\n\t\r" for c in text):
                rejected.append({"example_id": eid, "reason": "invalid text"}); continue
            text = text.strip(); norm = normalize_text(text)
            def near_duplicate(old):
                matcher = SequenceMatcher(None, norm, old)
                return matcher.real_quick_ratio() >= .95 and matcher.quick_ratio() >= .95 and matcher.ratio() >= .95
            if any(near_duplicate(old) for old in existing):
                rejected.append({"example_id": eid, "reason": "duplicate or near duplicate"}); continue
            existing.append(norm); row = dict(src, text=text, text_sha256=text_hash(text), generation_method="llm_paraphrase",
                                               parent_example_id=eid, review_status="needs_review", human_reviewed=False)
            if src.get("generator_version") == "expanded-profiles-v1":
                row["new_semantic_target"] = False
            row["example_id"] = "det:" + text_hash(eid + "|" + text)[:24]; accepted.append(row)
    return {"schema": "deterministic-batch-v1", "examples": accepted,
            "report": {"accepted": len(accepted), "pending_review": len(accepted), "rejected": rejected,
                       "missing_source_ids": sorted(set(sources) - seen_ids),
                       "note": "Structural checks do not establish semantic equivalence."}}


def registry_rows(batch):
    """Convert proposals to the existing registry ingestion contract."""
    validate_batch(batch)
    rows = []
    for source in batch["examples"]:
        validation = {"level": "structural"}
        if source.get("generator_version") in {"generic-core-profiles-v1", "expanded-profiles-v1"}:
            from chess_app.nlp.deterministic_profiles import behavioral_checks

            if not source.get("registry_eligible"):
                raise ValueError("An NLP-only profile target cannot be ingested into the registry")
            ast = validate_challenge(parse_challenge(source["grammar"]))
            if source["generator_version"] == "expanded-profiles-v1":
                from chess_app.nlp.expanded_profiles import expanded_cases
                evidence = behavioral_checks(ast, expanded_cases)
            else:
                evidence = behavioral_checks(ast)
            if evidence != source.get("behavioral_fixtures"):
                raise ValueError("Profile fixture evidence failed verification")
            validation = {"level": "evaluator_fixture", "profile_fixture_count": len(evidence)}
        meaning = "det-meaning:" + text_hash(source["grammar"] + json.dumps(source.get("source"), sort_keys=True))[:24]
        row = {"example_id": source["example_id"], "group_id": meaning, "meaning_id": meaning,
               "text": source["text"], "text_sha256": source["text_sha256"],
               "provenance": "deterministic_synthetic", "source_category": "deterministic_synthetic",
               "review_status": "machine_checked", "human_reviewed": False, "reviewer": None,
               "target": TranslationResult("translated", (source["grammar"],)).to_dict(), "fixtures": [],
               "generation": {"recipe_id": source["template_id"], "template_variant": 1 if source.get("parent_example_id") else 0,
                              "proposal": source}, "validation": validation,
               "parent_example_id": source.get("parent_example_id")}
        if source.get("source"):
            row["registry_seed"] = {"annotation_id": source["source"]["annotation_id"], "mode": "semantic_modification"}
        rows.append(row)
    return rows
