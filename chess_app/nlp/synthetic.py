"""Bounded grammar-first synthetic data generation for Grammar v1.1.0."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Iterable

import chess

from chess_app.grammar import (Challenge, FunctionCall as Call, Literal, Rule, Symbol,
                               challenge_text, parse_challenge, validate_challenge)
from chess_app.grammar.ast import Expression
from chess_app.nlp.contracts import (GRAMMAR_VERSION, MAX_GRAMMAR_BYTES, PIPELINE_VERSION,
                                     TranslationResult, normalize_text, text_hash)
from chess_app.nlp.io import new_directory, read_json, write_json


RULE_FAMILIES = ("FORBID", "ACHIEVE", "AT_END", "BEFORE", "SEQUENCE", "WHEN",
                 "WITHIN", "WITHIN_AFTER", "EACH_BLOCK")
TIER_NAMES = {1: "basic", 2: "intermediate", 3: "temporal", 4: "compositional"}
FAMILY_MIN_TIER = {"FORBID": 1, "ACHIEVE": 1, "AT_END": 2, "WITHIN": 2,
                   "BEFORE": 3, "SEQUENCE": 3, "WHEN": 3,
                   "WITHIN_AFTER": 3, "EACH_BLOCK": 3}
PIECES = ("PAWN", "KNIGHT", "BISHOP", "ROOK", "QUEEN", "KING")
GROUP_NAMES = ("MINOR", "MAJOR", "PIECE", "ALL")
OPERATOR_FAMILIES = ("event", "spatial", "numeric", "historical", "quantification", "logical")
PIECE_WORDS = {name: name.lower() for name in PIECES}
PLAYERS = ("SELF", "OPP")
SQUARES = tuple(f"{file}{rank}" for file in "abcdefgh" for rank in range(1, 9))


@dataclass(frozen=True)
class SyntheticConfig:
    count: int = 150
    seed: int = 2026
    paraphrases_per_target: int = 3
    max_expression_depth: int = 5
    max_rule_count: int = 3
    max_temporal_nesting: int = 1
    max_grammar_bytes: int = MAX_GRAMMAR_BYTES
    numeric_min: int = 2
    numeric_max: int = 8
    tiers: tuple[int, ...] = (1, 2, 3, 4)
    rule_families: tuple[str, ...] = RULE_FAMILIES
    operator_families: tuple[str, ...] = OPERATOR_FAMILIES
    piece_types: tuple[str, ...] = PIECES
    piece_groups: tuple[str, ...] = GROUP_NAMES
    tier_weights: dict[int, float] = field(default_factory=dict)
    rule_family_weights: dict[str, float] = field(default_factory=dict)

    def validate(self) -> SyntheticConfig:
        if min(self.count, self.paraphrases_per_target, self.max_expression_depth,
               self.max_rule_count, self.max_temporal_nesting, self.max_grammar_bytes) < 1:
            raise ValueError("Synthetic generation limits must be positive")
        if self.numeric_min < 1 or self.numeric_max < self.numeric_min:
            raise ValueError("Invalid synthetic numeric range")
        if not self.tiers or any(tier not in TIER_NAMES for tier in self.tiers):
            raise ValueError("Tiers must be selected from 1, 2, 3, and 4")
        unknown = set(self.rule_families) - set(RULE_FAMILIES)
        if unknown: raise ValueError(f"Unknown rule families: {', '.join(sorted(unknown))}")
        if set(self.operator_families) - set(OPERATOR_FAMILIES): raise ValueError("Unknown operator family")
        if not self.operator_families: raise ValueError("At least one operator family is required")
        if not self.piece_types or set(self.piece_types) - set(PIECES): raise ValueError("Invalid piece_types")
        if set(self.piece_groups) - set(GROUP_NAMES): raise ValueError("Invalid piece_groups")
        if any(value <= 0 for value in (*self.tier_weights.values(), *self.rule_family_weights.values())):
            raise ValueError("Generation weights must be positive")
        return self

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SyntheticConfig:
        allowed = set(cls.__dataclass_fields__)
        unknown = set(raw) - allowed
        if unknown: raise ValueError(f"Unknown generation configuration fields: {', '.join(sorted(unknown))}")
        values = dict(raw)
        for key in ("tiers", "rule_families", "operator_families", "piece_types", "piece_groups"):
            if key in values: values[key] = tuple(values[key])
        if "tier_weights" in values: values["tier_weights"] = {int(key): float(value) for key, value in values["tier_weights"].items()}
        if "rule_family_weights" in values: values["rule_family_weights"] = {str(key).upper(): float(value) for key, value in values["rule_family_weights"].items()}
        return cls(**values).validate()


@dataclass(frozen=True)
class Condition:
    expression: Expression
    wording: str
    recipe: str


def _call(name: str, *args: Expression) -> Call: return Call(name, tuple(args))
def _symbol(name: str) -> Symbol: return Symbol(name)
def _actor(player: str) -> Call: return _call("EQ", _call("ACTOR", _symbol("T")), _symbol(player))
def _and(*args: Expression) -> Call: return _call("AND", *args)


def _player_word(player: str) -> str: return "you" if player == "SELF" else "your opponent"
def _verb(player: str, base: str) -> str:
    if player == "SELF": return base
    return {"move": "moves", "make": "makes", "give": "gives", "castle": "castles",
            "capture": "captures", "finish": "finishes", "have": "has"}.get(base, base + "s")


def _atomic_condition(rng: random.Random, tier: int, config: SyntheticConfig) -> Condition:
    player, piece = rng.choice(PLAYERS), rng.choice(config.piece_types)
    subject, piece_word = _player_word(player), PIECE_WORDS[piece]
    choices = []
    if "event" in config.operator_families:
        choices += ["piece", "capture", "piece_capture", "check", "castle", "not_check"]
        if config.piece_groups: choices.append("piece_group")
    if "spatial" in config.operator_families: choices += ["square"] + (["distance", "rank"] if tier >= 2 else [])
    if tier >= 2 and "numeric" in config.operator_families:
        choices += ["even_ply"]
        if any(item != "KING" for item in config.piece_types): choices.append("board_count")
    if tier >= 3 and "historical" in config.operator_families: choices += ["ever_capture", "count_capture", "previous_piece"]
    if tier >= 4 and "quantification" in config.operator_families: choices += ["quantified_attack"]
    if not choices: raise ValueError("no condition recipes available for selected operator families and tier")
    kind = rng.choice(choices)
    if kind == "piece":
        return Condition(_and(_actor(player), _call("EQ", _call("TYPE", _call("MAN", _symbol("T"))), _symbol(piece))),
                         f"{subject} {_verb(player, 'move')} a {piece_word}", "actor_piece")
    if kind == "piece_group":
        group = rng.choice(config.piece_groups)
        wording = {"MINOR": "minor piece", "MAJOR": "major piece", "PIECE": "non-pawn piece", "ALL": "piece"}[group]
        return Condition(_and(_actor(player), _call("IN", _call("TYPE", _call("MAN", _symbol("T"))), _symbol(group))),
                         f"{subject} {_verb(player, 'move')} a {wording}", "actor_piece_group")
    if kind == "capture":
        return Condition(_and(_actor(player), _call("CAPTURE", _symbol("T"))),
                         f"{subject} {_verb(player, 'make')} a capture", "actor_capture")
    if kind == "piece_capture":
        return Condition(_and(_actor(player), _call("CAPTURE", _symbol("T")),
                              _call("EQ", _call("TYPE", _call("MAN", _symbol("T"))), _symbol(piece))),
                         f"{subject} {_verb(player, 'capture')} with a {piece_word}", "actor_piece_capture")
    if kind == "check":
        return Condition(_and(_actor(player), _call("CHECK", _symbol("T"))), f"{subject} {_verb(player, 'give')} check", "actor_check")
    if kind == "castle":
        return Condition(_and(_actor(player), _call("CASTLE", _symbol("T"))), f"{subject} {_verb(player, 'castle')}", "actor_castle")
    if kind == "square":
        square = rng.choice(SQUARES)
        return Condition(_and(_actor(player), _call("EQ", _call("TO", _symbol("T")), Literal(square))),
                         f"{subject} {_verb(player, 'move')} to {square}", "actor_destination")
    if kind == "distance":
        distance = rng.randint(1, 4)
        return Condition(_and(_actor(player), _call("GT", _call("DISTANCE", _call("FROM", _symbol("T")),
                         _call("TO", _symbol("T"))), Literal(distance))),
                         f"{subject} {_verb(player, 'move')} farther than {distance} square{'' if distance == 1 else 's'}", "actor_distance")
    if kind == "rank":
        rank = rng.randint(1, 8)
        return Condition(_and(_actor(player), _call("EQ", _call("RANK", _call("TO", _symbol("T"))), Literal(rank))),
                         f"{subject} {_verb(player, 'finish')} a move on rank {rank}", "actor_rank")
    if kind == "board_count":
        piece = rng.choice(tuple(item for item in config.piece_types if item != "KING"))
        piece_word = PIECE_WORDS[piece]
        count = rng.randint(1, 4)
        return Condition(_call("GTE", _call("COUNT_MANS", _symbol(player), _symbol(piece)), Literal(count)),
                         f"{subject} {_verb(player, 'have')} at least {count} {piece_word}{'' if count == 1 else 's'} after the turn",
                         "board_count")
    if kind == "even_ply":
        return Condition(_call("EQ", _call("MOD", _call("TURN_NUMBER", _symbol("T")), Literal(2)), Literal(0)),
                         "the global individual-turn number is even", "turn_parity")
    if kind == "not_check":
        return Condition(_and(_actor(player), _call("NOT", _call("CHECK", _symbol("T")))),
                         f"{subject} {_verb(player, 'make')} a move that does not give check", "actor_not_check")
    capture = _and(_actor(player), _call("CAPTURE", _symbol("T")))
    if kind == "ever_capture":
        return Condition(_call("EVER_OCCURRED", capture),
                         f"{subject} {_verb(player, 'have')} made a capture at least once by this turn", "history_ever_capture")
    if kind == "count_capture":
        count = rng.randint(2, 4)
        return Condition(_call("GTE", _call("COUNT_EVENTS", capture), Literal(count)),
                         f"{subject} {_verb(player, 'have')} made at least {count} captures by this turn", "history_count_capture")
    if kind == "previous_piece":
        previous = _call("PREVIOUS_TURN", _symbol("T"), _symbol(player))
        return Condition(_and(_call("DEFINED", previous),
                              _call("EQ", _call("TYPE", _call("MAN", previous)), _symbol(piece))),
                         f"{subject}'s previous turn moved a {piece_word}", "history_previous_piece")
    man = _symbol("man")
    owner = "your" if player == "SELF" else "your opponent's"
    return Condition(_call("EXISTS", man, _call("MANS", _symbol(player), _symbol(piece)), _call("ATTACKED", man)),
                     f"at least one of {owner} {piece_word}s is attacked after the turn",
                     "quantified_attack")


def _condition(rng: random.Random, tier: int, config: SyntheticConfig) -> Condition:
    left = _atomic_condition(rng, tier, config)
    if ("logical" not in config.operator_families or tier < 2 or config.max_expression_depth < 4
            or rng.random() >= (0.25 if tier < 4 else 0.45)): return left
    right = _atomic_condition(rng, tier, config)
    if right.expression == left.expression: return left
    operator = rng.choice(("AND", "OR"))
    conjunction = "and" if operator == "AND" else "or"
    return Condition(_call(operator, left.expression, right.expression),
                     f"({left.wording}) {conjunction} ({right.wording})",
                     f"logical_{operator.lower()}:{left.recipe}+{right.recipe}")


def _render_rule(rule: Rule, conditions: tuple[Condition, ...], variant: int) -> str:
    kind = rule.kind
    if kind == "FORBID":
        return ("The following event or state is forbidden: " if variant % 2 else "The challenge fails whenever this is true: ") + conditions[0].wording + "."
    if kind == "ACHIEVE":
        return ("Make this condition true at least once before the game ends: " if variant % 2 else "Before the game ends, this condition must become true at least once: ") + conditions[0].wording + "."
    if kind == "AT_END":
        return f"When you win the chess game, your final individual turn must satisfy this condition: {conditions[0].wording}."
    if kind == "BEFORE":
        return f"Before the condition “{conditions[1].wording}” is allowed, “{conditions[0].wording}” must have occurred on an earlier individual turn; the later event is not required."
    if kind == "SEQUENCE":
        joined = "; then ".join(condition.wording for condition in conditions)
        return f"If the following relevant events occur, they must occur in this order: {joined}. Unrelated individual turns are ignored."
    if kind == "WHEN":
        return f"Whenever “{conditions[0].wording}” becomes true, “{conditions[1].wording}” must become true on your next individual turn; the triggering turn does not count."
    if kind == "WITHIN":
        return f"Within the first {rule.args[0].value} individual plies, this condition must become true: {conditions[0].wording}."
    if kind == "WITHIN_AFTER":
        return f"Whenever “{conditions[0].wording}” becomes true, “{conditions[1].wording}” must become true within the following {rule.args[0].value} individual plies, excluding the triggering ply."
    return (f"In every complete nonoverlapping block of {rule.args[0].value} individual plies, "
            f"this condition must become true at least once: {conditions[0].wording}. An incomplete final block is exempt.")


def _make_rule(rng: random.Random, family: str, tier: int, config: SyntheticConfig) -> tuple[Rule, tuple[Condition, ...], str]:
    count = 3 if family == "SEQUENCE" and rng.random() < .35 else (2 if family in {"BEFORE", "SEQUENCE", "WHEN", "WITHIN_AFTER"} else 1)
    conditions: list[Condition] = []
    attempts = 0
    while len(conditions) < count and attempts < 30:
        candidate = _condition(rng, tier, config)
        # AT_END observes SELF's winning event. WHEN's consequent is evaluated
        # on SELF's next turn. Direct opponent-actor conditions are impossible
        # in those positions, so conservatively exclude opponent clauses.
        if family == "AT_END" and "your opponent" in candidate.wording:
            attempts += 1; continue
        if family == "WHEN" and len(conditions) == 1 and "your opponent" in candidate.wording:
            attempts += 1; continue
        if candidate.expression not in {item.expression for item in conditions}: conditions.append(candidate)
        attempts += 1
    if len(conditions) != count: raise ValueError("could not generate distinct rule conditions")
    expressions = tuple(item.expression for item in conditions)
    deadline = Literal(rng.randint(config.numeric_min, config.numeric_max))
    if family in {"FORBID", "ACHIEVE", "AT_END"}: rule = Rule(family, (expressions[0],))
    elif family in {"BEFORE", "WHEN"}: rule = Rule(family, expressions)
    elif family == "SEQUENCE": rule = Rule(family, expressions)
    elif family == "WITHIN": rule = Rule(family, (deadline, expressions[0]))
    elif family == "WITHIN_AFTER": rule = Rule(family, (deadline, *expressions))
    else: rule = Rule(family, (deadline, Rule("ACHIEVE", (expressions[0],))))
    recipe = family.lower() + ":" + "+".join(item.recipe for item in conditions)
    return rule, tuple(conditions), recipe


def _depth(node: Any) -> int:
    if isinstance(node, (Symbol, Literal)): return 1
    if isinstance(node, Rule): return 1 + max((_depth(item) for item in node.args), default=0)
    if isinstance(node, Call): return 1 + max((_depth(item) for item in node.args), default=0)
    if isinstance(node, Challenge): return 1 + max((_depth(item) for item in node.rules), default=0)
    return 0


def _expression_depth(challenge: Challenge) -> int:
    expressions = [node for node in _walk(challenge) if isinstance(node, Call)]
    return max((_depth(node) for node in expressions), default=1)


def _walk(node: Any) -> Iterable[Any]:
    yield node
    children = node.rules if isinstance(node, Challenge) else node.args if isinstance(node, (Rule, Call)) else ()
    for child in children: yield from _walk(child)


def _features(challenge: Challenge) -> dict[str, Any]:
    operators = sorted({node.name for node in _walk(challenge) if isinstance(node, Call)})
    symbols = sorted({node.name for node in _walk(challenge) if isinstance(node, Symbol) and node.name != "T"})
    literals = sorted({str(node.value) for node in _walk(challenge) if isinstance(node, Literal)})
    kinds = [rule.kind for rule in challenge.rules]
    structure = challenge_text(challenge)
    for value in sorted(literals, key=len, reverse=True): structure = structure.replace(value, "#")
    for value in PIECES + PLAYERS: structure = structure.replace(value, "PARAM")
    return {"rule_families": kinds, "operators": operators, "parameters": symbols + literals,
            "expression_depth": _expression_depth(challenge), "rule_count": len(kinds),
            "combination_signature": "+".join(kinds) + "|" + "+".join(operators),
            "structure_signature": structure,
            "parameter_signature": "+".join(symbols + literals)}


def grammar_features(grammar: str) -> dict[str, Any]:
    """Return the synthesizer's public compatibility signatures for canonical grammar."""
    return _features(validate_challenge(parse_challenge(grammar)))


def _sanity_check(challenge: Challenge, canonical: str, config: SyntheticConfig) -> None:
    if len(canonical.encode("ascii")) > min(config.max_grammar_bytes, MAX_GRAMMAR_BYTES):
        raise ValueError("grammar length limit")
    if _expression_depth(challenge) > config.max_expression_depth: raise ValueError("expression depth limit")
    texts = [challenge_text(Challenge((rule,))) for rule in challenge.rules]
    if len(texts) != len(set(texts)): raise ValueError("duplicate top-level rule")
    forbids = {repr(rule.args) for rule in challenge.rules if rule.kind == "FORBID"}
    achieves = {repr(rule.args) for rule in challenge.rules if rule.kind == "ACHIEVE"}
    if forbids & achieves: raise ValueError("directly contradictory FORBID and ACHIEVE")
    for rule in challenge.rules:
        if rule.kind == "SEQUENCE":
            for index, later in enumerate(rule.args):
                if (index and isinstance(later, Call) and later.name == "EVER_OCCURRED"
                        and later.args[0] in rule.args[:index]):
                    raise ValueError("sequence stage is forced simultaneously by an earlier stage")


def _fixture_for(challenge: Challenge) -> list[dict]:
    if len(challenge.rules) != 1 or challenge.rules[0].kind != "FORBID": return []
    text = challenge_text(challenge)
    exact = "CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T))))"
    if text != exact: return []
    return [
        {"fen": "4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1", "move": "e4d5", "self_color": "white", "violated": True},
        {"fen": chess.STARTING_FEN, "move": "e2e4", "self_color": "white", "violated": False},
    ]


def generate_examples(config: SyntheticConfig) -> tuple[list[dict], dict[str, int]]:
    config.validate()
    rng = random.Random(config.seed)
    examples: list[dict] = []
    seen_targets: set[str] = set()
    seen_texts: set[str] = set()
    rejected: Counter[str] = Counter()
    target_index = 0
    max_attempts = max(1000, config.count * 100)
    attempts = 0
    while len(examples) < config.count and attempts < max_attempts:
        attempts += 1
        tier = rng.choices(config.tiers, weights=[config.tier_weights.get(item, 1.0) for item in config.tiers], k=1)[0]
        eligible = [family for family in config.rule_families if FAMILY_MIN_TIER[family] <= tier]
        if not eligible:
            rejected["no eligible family for tier"] += 1; continue
        rule_count = 1 if tier < 4 else rng.randint(2, config.max_rule_count)
        rules, renderers, recipes = [], [], []
        try:
            for _ in range(rule_count):
                family = rng.choices(eligible, weights=[config.rule_family_weights.get(item, 1.0) for item in eligible], k=1)[0]
                rule, conditions, recipe = _make_rule(rng, family, tier, config)
                rules.append(rule); renderers.append(conditions); recipes.append(recipe)
            challenge = validate_challenge(Challenge(tuple(rules)))
            canonical = challenge_text(challenge)
            parsed = validate_challenge(parse_challenge(canonical))
            if parsed != challenge or challenge_text(parsed) != canonical: raise ValueError("canonical round-trip")
            _sanity_check(challenge, canonical, config)
            if canonical in seen_targets: rejected["duplicate grammar target"] += 1; continue
        except (ValueError, TypeError) as error:
            rejected[str(error)] += 1; continue
        seen_targets.add(canonical)
        features = _features(challenge)
        meaning_id = "meaning:" + hashlib.sha256(canonical.encode()).hexdigest()[:16]
        target_index += 1
        fixtures = _fixture_for(challenge)
        parent_digest = hashlib.sha256(f"{canonical}|0|{config.seed}".encode()).hexdigest()[:20]
        parent_id = "synthetic:" + parent_digest
        for variant in range(config.paraphrases_per_target):
            clauses = [_render_rule(rule, conditions, variant) for rule, conditions in zip(rules, renderers)]
            if len(clauses) == 1: text = clauses[0]
            elif variant % 2:
                text = "Follow all of these independent challenge rules: " + " ".join(
                    f"({index}) {clause}" for index, clause in enumerate(clauses, 1))
            else: text = "You must satisfy each independent rule: " + " Also, ".join(clauses)
            if variant == 1: text = "Required: " + text
            elif variant >= 2: text = "Formal challenge requirement: " + text
            normalized = normalize_text(text)
            if normalized in seen_texts:
                rejected["duplicate natural-language text"] += 1; continue
            seen_texts.add(normalized)
            digest = hashlib.sha256(f"{canonical}|{variant}|{config.seed}".encode()).hexdigest()[:20]
            level = "evaluator_fixture" if fixtures else "semantic_sanity"
            examples.append({
                "example_id": "synthetic:" + digest,
                "group_id": meaning_id,
                "meaning_id": meaning_id,
                "text": text,
                "text_sha256": text_hash(text),
                "provenance": "deterministic_synthetic",
                "source_category": "deterministic_synthetic",
                "review_status": "machine_checked",
                "human_reviewed": False,
                "reviewer": None,
                "target": TranslationResult("translated", (canonical,)).to_dict(),
                "fixtures": fixtures,
                "generation": {"recipe_id": "+".join(recipes), "seed": config.seed,
                               "target_index": target_index - 1, "template_variant": variant,
                               "complexity_tier": tier, **features},
                "validation": {"level": level, "structural": True, "canonical_round_trip": True,
                               "semantic_sanity": True, "evaluator_fixture": bool(fixtures),
                               "human_reviewed": False},
                "parent_example_id": parent_id if variant else None,
            })
            if len(examples) >= config.count: break
    if len(examples) != config.count:
        raise ValueError(f"Generated only {len(examples)} of {config.count} examples after {attempts} attempts")
    return examples, dict(sorted(rejected.items()))


def coverage_report(rows: list[dict], rejected: dict[str, int] | None = None) -> dict[str, Any]:
    targets = [TranslationResult.from_dict(row["target"]).grammar for row in rows]
    generation = [row.get("generation", {}) for row in rows]
    return {
        "examples": len(rows), "unique_grammar_targets": len(set(targets)),
        "unique_texts": len({normalize_text(row["text"]) for row in rows}),
        "rule_family_distribution": dict(sorted(Counter(family for item in generation for family in item.get("rule_families", [])).items())),
        "operator_distribution": dict(sorted(Counter(operator for item in generation for operator in item.get("operators", [])).items())),
        "complexity_tier_distribution": dict(sorted(Counter(str(item.get("complexity_tier")) for item in generation).items())),
        "expression_depth_distribution": dict(sorted(Counter(str(item.get("expression_depth")) for item in generation).items())),
        "multi_rule_examples": sum(item.get("rule_count", 0) > 1 for item in generation),
        "validation_level_distribution": dict(sorted(Counter(row.get("validation", {}).get("level", "unknown") for row in rows).items())),
        "rejections": rejected or {},
    }


def validate_synthetic_rows(rows: Any) -> dict[str, Any]:
    from chess_app.nlp.dataset import validate_example
    if not isinstance(rows, list) or not rows: raise ValueError("Synthetic dataset must be a nonempty array")
    ids, texts = set(), set()
    for row in rows:
        validate_example(row)
        if row["example_id"] in ids: raise ValueError("Duplicate synthetic example ID")
        normalized = normalize_text(row["text"])
        if normalized in texts: raise ValueError("Duplicate synthetic natural-language text")
        ids.add(row["example_id"]); texts.add(normalized)
        result = TranslationResult.from_dict(row["target"])
        canonical = challenge_text(validate_challenge(parse_challenge(result.grammar)))
        if canonical != result.grammar: raise ValueError("Synthetic grammar is not canonical")
    return coverage_report(rows)


def write_generated_dataset(output: Path, config: SyntheticConfig) -> dict[str, Any]:
    rows, rejected = generate_examples(config)
    validate_synthetic_rows(rows)
    report = coverage_report(rows, rejected)
    manifest = {"pipeline_version": PIPELINE_VERSION, "grammar_version": GRAMMAR_VERSION,
                "artifact": "synthetic_examples_v1", "seed": config.seed,
                "config": {key: list(value) if isinstance(value, tuple) else value for key, value in config.__dict__.items()},
                "count": len(rows), "examples_sha256": text_hash(json.dumps(rows, ensure_ascii=False, sort_keys=True)),
                "human_reviewed": False, "coverage": report}
    new_directory(output)
    write_json(output / "examples.json", rows)
    write_json(output / "coverage.json", report)
    write_json(output / "manifest.json", manifest)
    return manifest


def _split_groups(groups: dict[str, list[dict]], seed: int) -> dict[str, list[dict]]:
    chunks = sorted(groups.items())
    if len(chunks) < 3: raise ValueError("Need at least three independent protocol groups for train/validation/test")
    random.Random(seed).shuffle(chunks)
    n_test = max(1, round(len(chunks) * .15)); n_validation = max(1, round(len(chunks) * .15))
    if n_test + n_validation >= len(chunks): raise ValueError("Insufficient independent examples for requested split")
    selected = {"test": chunks[:n_test], "validation": chunks[n_test:n_test + n_validation],
                "train": chunks[n_test + n_validation:]}
    return {name: sorted((row for _, group in items for row in group), key=lambda row: row["example_id"])
            for name, items in selected.items()}


def split_examples(rows: list[dict], protocol: str, seed: int) -> dict[str, list[dict]]:
    validate_synthetic_rows(rows)
    if protocol == "unseen-wording":
        by_meaning: dict[str, list[dict]] = {}
        for row in rows: by_meaning.setdefault(row["meaning_id"], []).append(row)
        if any(len(group) < 3 for group in by_meaning.values()):
            raise ValueError("Unseen-wording requires at least three paraphrases per meaning")
        result = {"train": [], "validation": [], "test": []}
        for meaning, group in sorted(by_meaning.items()):
            ordered = sorted(group, key=lambda row: row["example_id"])
            random.Random(f"{seed}:{meaning}").shuffle(ordered)
            result["validation"].append(ordered[0]); result["test"].append(ordered[1]); result["train"].extend(ordered[2:])
        return {name: sorted(group, key=lambda row: row["example_id"]) for name, group in result.items()}
    field = {"unseen-parameters": "parameter_signature", "unseen-combinations": "combination_signature",
             "unseen-structures": "structure_signature"}.get(protocol)
    if field is None: raise ValueError("Unknown split protocol")
    groups: dict[str, list[dict]] = {}
    for row in rows: groups.setdefault(row["generation"][field], []).append(row)
    return _split_groups(groups, seed)


def _audit_splits(splits: dict[str, list[dict]], protocol: str) -> dict[str, Any]:
    names = ("train", "validation", "test")
    texts = {name: {normalize_text(row["text"]) for row in splits[name]} for name in names}
    if any(texts[left] & texts[right] for i, left in enumerate(names) for right in names[i + 1:]):
        raise ValueError("Exact-text leakage across synthetic splits")
    meanings = {name: {row["meaning_id"] for row in splits[name]} for name in names}
    if protocol != "unseen-wording" and any(meanings[left] & meanings[right] for i, left in enumerate(names) for right in names[i + 1:]):
        raise ValueError("Canonical-target leakage across synthetic splits")
    if protocol == "unseen-wording" and not (meanings["train"] & meanings["validation"] & meanings["test"]):
        raise ValueError("Unseen-wording must share meanings across splits")
    return {"exact_text_overlap": False, "canonical_target_overlap_allowed": protocol == "unseen-wording",
            "meaning_counts": {name: len(meanings[name]) for name in names}}


def write_splits(rows: list[dict], output: Path, protocol: str, seed: int) -> dict[str, Any]:
    splits = split_examples(rows, protocol, seed)
    audit = _audit_splits(splits, protocol)
    manifest = {"pipeline_version": PIPELINE_VERSION, "grammar_version": GRAMMAR_VERSION,
                "protocol": "synthetic_" + protocol.replace("-", "_") + "_v1", "seed": seed,
                "human_reviewed": False, "split_integrity": audit, "splits": {}}
    for name, group in splits.items():
        manifest["splits"][name] = {"count": len(group),
            "sha256": text_hash(json.dumps(group, ensure_ascii=False, sort_keys=True)),
            "unique_meanings": len({row["meaning_id"] for row in group})}
    new_directory(output)
    for name, group in splits.items(): write_json(output / f"{name}.json", group)
    write_json(output / "manifest.json", manifest)
    write_json(output / "coverage.json", coverage_report([row for group in splits.values() for row in group]))
    return manifest


def load_synthetic_prepared(path: Path, manifest: dict | None = None) -> tuple[dict, dict[str, list[dict]]]:
    manifest = read_json(path / "manifest.json") if manifest is None else manifest
    if not str(manifest.get("protocol", "")).startswith("synthetic_"):
        raise ValueError("Not a controlled synthetic dataset")
    if manifest.get("pipeline_version") != PIPELINE_VERSION or manifest.get("grammar_version") != GRAMMAR_VERSION:
        raise ValueError("Incompatible synthetic dataset version")
    splits = {name: read_json(path / f"{name}.json") for name in ("train", "validation", "test")}
    for name, rows in splits.items():
        validate_synthetic_rows(rows)
        digest = text_hash(json.dumps(rows, ensure_ascii=False, sort_keys=True))
        if digest != manifest["splits"][name]["sha256"]: raise ValueError(f"Dataset hash mismatch: {name}")
    protocol = manifest["protocol"].removeprefix("synthetic_").removesuffix("_v1").replace("_", "-")
    _audit_splits(splits, protocol)
    return manifest, splits


def import_external_paraphrases(rows: list[dict], additions: Any) -> list[dict]:
    """Validate untrusted external paraphrases without marking them reviewed."""
    if not isinstance(additions, list): raise ValueError("Paraphrase import must be an array")
    parents = {row["example_id"]: row for row in rows}
    imported = list(rows)
    for index, item in enumerate(additions):
        if not isinstance(item, dict) or not isinstance(item.get("parent_example_id"), str) or not isinstance(item.get("text"), str):
            raise ValueError("Each paraphrase requires parent_example_id and text")
        parent = parents.get(item["parent_example_id"])
        if parent is None: raise ValueError("Unknown paraphrase parent")
        row = json.loads(json.dumps(parent))
        row["example_id"] = f"external-paraphrase:{index}:{text_hash(item['text'])[:12]}"
        row["text"] = item["text"]; row["text_sha256"] = text_hash(item["text"])
        row["parent_example_id"] = item["parent_example_id"]
        row["source_category"] = "external_unverified_paraphrase"
        row["provenance"] = "external_paraphrase"
        row["review_status"] = "machine_checked"; row["human_reviewed"] = False
        row["validation"] = {**row["validation"], "level": "structural", "semantic_sanity": False}
        imported.append(row)
    validate_synthetic_rows(imported)
    return imported
