"""Small gold-grammar challenge catalog, independent of collected NLP data."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from chess_app.grammar import Rule, parse_challenge, validate_challenge
from chess_app.rl.observations import encode_grammar


@dataclass(frozen=True)
class ChallengeSpec:
    name: str
    text: str
    rules: tuple[Rule, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("challenge name cannot be empty")
        rules = validate_challenge(parse_challenge(self.text))
        encode_grammar(rules)  # Reject oversized inputs, never silently truncate.
        object.__setattr__(self, "rules", rules)


PRESETS = {
    "standard": "",
    "no_queen": "FORBID AND(EQ(ACTOR(T), SELF), EQ(TYPE(MAN(T)), QUEEN))",
    "no_castling": "FORBID AND(EQ(ACTOR(T), SELF), CASTLE(T))",
    "no_captures": "FORBID AND(EQ(ACTOR(T), SELF), CAPTURE(T))",
    "pawn_captures_only": "FORBID AND(EQ(ACTOR(T), SELF), CAPTURE(T), NEQ(TYPE(MAN(T)), PAWN))",
    "opponent_no_check": "FORBID AND(EQ(ACTOR(T), OPP), CHECK(T))",
}


def load_challenges(names: list[str] | None = None, files: list[Path] | None = None) -> tuple[ChallengeSpec, ...]:
    if not names and not files:
        names = ["no_queen"]
    challenges = [ChallengeSpec(name, PRESETS[name]) for name in (names or [])]
    challenges.extend(ChallengeSpec(path.stem, path.read_text(encoding="utf-8-sig")) for path in (files or []))
    if len({challenge.name for challenge in challenges}) != len(challenges):
        raise ValueError("challenge names must be unique (including rules-file stems)")
    return tuple(challenges)
