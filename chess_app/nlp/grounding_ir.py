"""Experimental grounding and reversible grammar shorthand."""

from collections import defaultdict
import re

from chess_app.grammar.ast import Challenge, FunctionCall, Literal, Rule, Symbol
from chess_app.grammar.parser import parse_challenge
from chess_app.grammar.registry import SYMBOL_TYPES
from chess_app.grammar.serializer import challenge_text
from chess_app.grammar.validator import validate_challenge


T = Symbol("T")
PATHS = {"ACTING": ("ACTOR",), "MOVER": ("TYPE", "MAN"),
         "CAPTURED": ("CAPTURED_TYPE",), "DEST_FILE": ("FILE", "TO"),
         "SOURCE_FILE": ("FILE", "FROM")}
EVENTS = {"CAPTURE", "CHECK", "CHECKMATE", "CASTLE", "EN_PASSANT"}
BOARD = {"ATTACKED", "DEFENDED", "MANS", "COUNT_MANS", "SQUARE"}
HISTORY = {"PREVIOUS_TURN", "EVER_OCCURRED", "COUNT_EVENTS"}
PIECES = "pawn knight bishop rook queen king".split()


def call(name, *args):
    return FunctionCall(name, args)


def transform(node, rewrite):
    if isinstance(node, Challenge):
        return Challenge(tuple(transform(rule, rewrite) for rule in node.rules))
    if isinstance(node, Rule):
        return Rule(node.kind, tuple(transform(arg, rewrite) for arg in node.args))
    if isinstance(node, FunctionCall):
        return rewrite(call(node.name, *(transform(arg, rewrite) for arg in node.args)))
    return node


def selector(path):
    node = T
    for name in reversed(path):
        node = call(name, node)
    return node


def encode(grammar, *, grouped=False):
    def shorten(node):
        if node.name == "EQ" and len(node.args) == 2:
            left, right = node.args
            for name, path in PATHS.items():
                if left == selector(path) and isinstance(right, Symbol) and right.name in SYMBOL_TYPES:
                    return call(name, right)
        if node.name in EVENTS and node.args == (T,):
            return call("EVENT", Symbol(node.name))
        if grouped and node.name == "AND" and len(node.args) >= 2 and all(
                isinstance(arg, FunctionCall) and arg.name in {*PATHS, "EVENT"} for arg in node.args):
            return call("MOVE", *node.args)
        return node

    return challenge_text(transform(validate_challenge(parse_challenge(grammar)), shorten))


def compile_ir(text):
    parsed = parse_challenge(text)

    def expand(node):
        if node.name in {*PATHS, "EVENT"}:
            if len(node.args) != 1 or not isinstance(node.args[0], Symbol):
                raise ValueError(f"{node.name} expects exactly one symbol")
            arg = node.args[0]
            if node.name == "EVENT":
                if arg.name not in EVENTS:
                    raise ValueError("Unknown move event")
                return call(arg.name, T)
            return call("EQ", selector(PATHS[node.name]), arg)
        if node.name == "MOVE":
            return call("AND", *node.args)
        return node

    grammar = challenge_text(validate_challenge(transform(parsed, expand)))
    if challenge_text(parsed) not in {encode(grammar), encode(grammar, grouped=True)}:
        raise ValueError("Expected canonical shorthand or grouped IR")
    return grammar


def walk(node, path=()):
    yield path, node
    children = node.rules if isinstance(node, Challenge) else getattr(node, "args", ())
    for index, child in enumerate(children):
        yield from walk(child, (*path, index))


def oracle(grammar, *, associated=False):
    ast = validate_challenge(parse_challenge(grammar))
    shorthand = parse_challenge(encode(grammar))
    tags = defaultdict(set)

    def add(level, key, value, path):
        suffix = "@" + ".".join(map(str, path)) if associated else ""
        tags[level].add(f"{key}={value}{suffix}")

    for path, node in walk(ast):
        if isinstance(node, Symbol) and node.name in SYMBOL_TYPES:
            kind = SYMBOL_TYPES[node.name].value
            if kind not in {"Turn", "File"}:
                add(1, kind, node.name, path[:-1])
            elif kind == "File":
                add(1, "File", node.name, path[:-1])
        elif isinstance(node, Literal):
            add(1, "Square" if isinstance(node.value, str) else "Number", node.value, path[:-1])
        elif isinstance(node, Rule):
            add(3, "Rule", node.kind, path)
        elif isinstance(node, FunctionCall):
            if node.name in EVENTS:
                add(1, "Event", node.name, path)
            if node.name in BOARD | {"FROM", "TO", "DISTANCE", "EQ", "NEQ", "GT", "LT", "GTE", "LTE"}:
                add(2, "Relation", node.name, path)
            if node.name in HISTORY | {"AND", "OR", "NOT", "EXISTS", "FORALL"}:
                add(3, "Structure", node.name, path)
            if node.name in {"MANS", "COUNT_MANS"} and isinstance(node.args[0], Symbol):
                add(2, "Ownership", node.args[0].name, path)
    for path, node in walk(shorthand):
        if isinstance(node, FunctionCall) and node.name in PATHS:
            add(2, node.name, node.args[0].name, path)
    if len(ast.rules) > 1:
        add(3, "Structure", "COMPOUND", ())
    return {level: sorted(tags[level]) for level in (1, 2, 3)}


def serialize(tags):
    return "GROUNDING_V1 " + " ".join(f"L{level}:{tag}" for level in (1, 2, 3) for tag in tags[level])


def extract(text):
    """Return observed cues and unresolved roles based on text alone."""
    text = text.lower().replace("’", "'")
    tags = defaultdict(set)
    def add(level, key, value):
        tags[level].add(f"{key}={value}")

    for piece in PIECES:
        if re.search(rf"\b{piece}s?\b", text):
            add(1, "ManType", piece.upper())
    for match in re.finditer(r"\b(minor|major) pieces?\b", text):
        add(1, "ManTypeGroup", match[1].upper())
    for pattern, key in [(r"\b([a-h][1-8])\b", "Square"), (r"\bfile\s+([a-h])\b", "File"),
                         (r"\b(light|dark) squares?\b", "SquareColor")]:
        for match in re.finditer(pattern, text):
            add(1, key, match[1] if key == "Square" else match[1].upper())
    numbers = "zero one two three four five six seven eight nine ten eleven twelve".split()
    for match in re.findall(r"\b\d+\b|\b(?:" + "|".join(numbers) + r")\b", text):
        add(1, "Number", int(match) if match.isdigit() else numbers.index(match))
    for pattern, player in [(r"\b(?:you|your)\b", "SELF"), (r"\bopponent\b", "OPP")]:
        if re.search(pattern, text):
            add(1, "Player", player)
    for pattern, event in [(r"\bcaptur(?:e|es|ed|ing)\b", "CAPTURE"), (r"\b(?:gives?|giving) check\b", "CHECK"),
                           (r"\bcheckmate\b", "CHECKMATE"), (r"\bcastl(?:e|es|ing)\b", "CASTLE"),
                           (r"\ben passant\b", "EN_PASSANT")]:
        if re.search(pattern, text):
            add(1, "Event", event)
    pieces = "|".join(PIECES)
    match = re.search(rf"\b(?:you )?capture (?:a|an|the) ({pieces})\b(?: with (?:a|an|the|your) ({pieces})\b)?", text)
    if match:
        add(2, "CAPTURED", match[1].upper())
        if match[2]:
            add(2, "MOVER", match[2].upper())
    for pattern, key, value in [
        (r"\byou (?:cannot |must |may )?(?:move|capture)\b", "ACTING", "SELF"),
        (r"\b(?:cannot|must not|never)\b", "Rule", "FORBID"),
        (r"\bwithin\b", "Rule", "WITHIN"), (r"\bbefore\b", "Rule", "BEFORE"),
        (r"\bprevious turn\b", "Structure", "PREVIOUS_TURN"),
    ]:
        if re.search(pattern, text):
            add(2 if key == "ACTING" else 3, key, value)
    unresolved = sorted({"ACTING", "MOVER", "CAPTURED"} - {tag.split("=")[0] for tag in tags[2]})
    return {level: sorted(tags[level]) for level in (1, 2, 3)}, unresolved
