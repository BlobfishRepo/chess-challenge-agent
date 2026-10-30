"""Small gold-grammar challenge catalog, independent of collected NLP data."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from chess_app.grammar import Challenge, Rule, parse_challenge, validate_challenge
from chess_app.rl.observations import encode_grammar, validate_reward_machine_capacity


@dataclass(frozen=True)
class ChallengeSpec:
    name: str
    text: str
    challenge: Challenge = field(init=False, repr=False)
    rules: tuple[Rule, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("challenge name cannot be empty")
        challenge = validate_challenge(parse_challenge(self.text))
        encode_grammar(challenge)  # Reject oversized inputs, never silently truncate.
        validate_reward_machine_capacity(challenge)
        object.__setattr__(self, "challenge", challenge)
        object.__setattr__(self, "rules", challenge.rules)


PRESETS = {
    "standard": "CHALLENGE()",
    "no_queen": "CHALLENGE(FORBID(AND(EQ(ACTOR(T), SELF), EQ(TYPE(MAN(T)), QUEEN))))",
    "no_castling": "CHALLENGE(FORBID(AND(EQ(ACTOR(T), SELF), CASTLE(T))))",
    "no_captures": "CHALLENGE(FORBID(AND(EQ(ACTOR(T), SELF), CAPTURE(T))))",
    "pawn_captures_only": "CHALLENGE(FORBID(AND(EQ(ACTOR(T), SELF), CAPTURE(T), NEQ(TYPE(MAN(T)), PAWN))))",
    "opponent_no_check": "CHALLENGE(FORBID(AND(EQ(ACTOR(T), OPP), CHECK(T))))",
    "achieve_capture": "CHALLENGE(ACHIEVE(AND(EQ(ACTOR(T), SELF), CAPTURE(T))))",
    "capture_within_20": "CHALLENGE(WITHIN(20, AND(EQ(ACTOR(T), SELF), CAPTURE(T))))",
    "pawn_then_knight": "CHALLENGE(SEQUENCE(AND(EQ(ACTOR(T), SELF), EQ(TYPE(MAN(T)), PAWN)), AND(EQ(ACTOR(T), SELF), EQ(TYPE(MAN(T)), KNIGHT))))",
    "castle_before_check": "CHALLENGE(BEFORE(AND(EQ(ACTOR(T), SELF), CASTLE(T)), AND(EQ(ACTOR(T), SELF), CHECK(T))))",
    "answer_capture": "CHALLENGE(WHEN(AND(EQ(ACTOR(T), OPP), CAPTURE(T)), AND(EQ(ACTOR(T), SELF), CAPTURE(T))))",
}


def load_challenges(names: list[str] | None = None, files: list[Path] | None = None) -> tuple[ChallengeSpec, ...]:
    if not names and not files:
        names = ["no_queen"]
    challenges = [ChallengeSpec(name, PRESETS[name]) for name in (names or [])]
    challenges.extend(ChallengeSpec(path.stem, path.read_text(encoding="utf-8-sig")) for path in (files or []))
    if len({challenge.name for challenge in challenges}) != len(challenges):
        raise ValueError("challenge names must be unique (including rules-file stems)")
    return tuple(challenges)
