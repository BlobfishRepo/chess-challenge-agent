"""Recursive-descent parser for formal challenge rules."""

from __future__ import annotations

import re
from dataclasses import dataclass

from chess_app.grammar.ast import Challenge, Expression, FunctionCall, Literal, Rule, Symbol

_TOKEN = re.compile(r"\s*(?:(?P<number>[+-]?(?:\d+\.\d+|\d+))|(?P<square>[a-h][1-8])|(?P<ident>[A-Za-z_][A-Za-z_0-9]*)|(?P<punct>[(),])|(?P<bad>\S))")


class ParseError(ValueError):
    """Raised for malformed challenge text, with a source offset."""

    def __init__(self, message: str, position: int):
        super().__init__(f"{message} at position {position}")
        self.position = position


@dataclass(frozen=True, slots=True)
class _Token:
    kind: str
    text: str
    position: int


def _tokens(text: str) -> list[_Token]:
    result: list[_Token] = []
    position = 0
    while position < len(text):
        match = _TOKEN.match(text, position)
        if not match:
            if text[position:].strip() == "":
                break
            raise ParseError("invalid input", position)
        kind = match.lastgroup or "bad"
        token_position = match.start(kind)
        value = match.group(kind)
        if kind == "bad":
            raise ParseError(f"unexpected character {value!r}", token_position)
        result.append(_Token(kind, value, token_position))
        position = match.end()
    result.append(_Token("eof", "", len(text)))
    return result


class _Parser:
    def __init__(self, text: str, *, max_depth: int = 100):
        self.tokens = _tokens(text)
        self.index = 0
        self.max_depth = max_depth

    @property
    def current(self) -> _Token:
        return self.tokens[self.index]

    def take(self, text: str | None = None) -> _Token:
        token = self.current
        if text is not None and token.text != text:
            raise ParseError(f"expected {text!r}, found {token.text or 'end of input'!r}", token.position)
        self.index += 1
        return token

    def expression(self, depth: int = 0) -> Expression:
        if depth > self.max_depth:
            raise ParseError("maximum expression nesting exceeded", self.current.position)
        token = self.current
        if token.kind == "number":
            self.take()
            return Literal(float(token.text) if "." in token.text else int(token.text))
        if token.kind == "square":
            self.take()
            return Literal(token.text)
        if token.kind != "ident":
            raise ParseError("expected an expression", token.position)
        name = self.take().text
        if self.current.text != "(":
            return Symbol(name)
        self.take("(")
        args: list[Expression] = []
        if self.current.text != ")":
            while True:
                args.append(self.expression(depth + 1))
                if self.current.text != ",":
                    break
                self.take(",")
        self.take(")")
        return FunctionCall(name, tuple(args))

    def rule(self, depth: int = 0) -> Rule:
        token = self.current
        if token.kind != "ident": raise ParseError("expected a rule", token.position)
        kind = self.take().text
        if kind not in {"FORBID", "ACHIEVE", "AT_END", "BEFORE", "SEQUENCE", "WHEN", "WITHIN", "WITHIN_AFTER", "EACH_BLOCK"}:
            raise ParseError(f"unknown rule {kind!r}", token.position)
        self.take("(")
        args: list[Expression | Rule] = []
        if self.current.text != ")":
            while True:
                if kind == "EACH_BLOCK" and len(args) == 1 and self.current.text == "ACHIEVE":
                    args.append(self.rule(depth + 1))
                else: args.append(self.expression(depth + 1))
                if self.current.text != ",": break
                self.take(",")
        self.take(")")
        return Rule(kind, tuple(args))

    def challenge(self) -> Challenge:
        keyword = self.take()
        if keyword.kind != "ident" or keyword.text != "CHALLENGE":
            raise ParseError("expected 'CHALLENGE'", keyword.position)
        self.take("(")
        rules: list[Rule] = []
        if self.current.text != ")":
            while True:
                rules.append(self.rule())
                if self.current.text != ",": break
                self.take(",")
        self.take(")")
        return Challenge(tuple(rules))


def parse_rule(text: str, *, max_depth: int = 100) -> Rule:
    parser = _Parser(text, max_depth=max_depth)
    rule = parser.rule()
    if parser.current.kind != "eof":
        raise ParseError(f"unexpected trailing token {parser.current.text!r}", parser.current.position)
    return rule


def parse_challenge(text: str, *, max_depth: int = 100) -> Challenge:
    """Parse the single canonical CHALLENGE(...) root."""
    parser = _Parser(text, max_depth=max_depth)
    challenge = parser.challenge()
    if parser.current.kind != "eof":
        raise ParseError(f"unexpected trailing token {parser.current.text!r}", parser.current.position)
    return challenge
