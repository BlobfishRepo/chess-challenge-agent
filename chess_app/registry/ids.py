"""Stable universal challenge identifier validation and allocation."""

from __future__ import annotations

import re

CHALLENGE_ID = re.compile(r"^CH(?P<root>\d{6})(?:-(?P<derived>\d{4}))?$")


def challenge_id_parts(value: str) -> tuple[str, int | None]:
    match = CHALLENGE_ID.fullmatch(value)
    if not match:
        raise ValueError(f"Invalid challenge ID: {value!r}")
    root = f"CH{match.group('root')}"
    suffix = int(match.group("derived")) if match.group("derived") else None
    if suffix == 0:
        raise ValueError("Derived challenge suffixes start at 0001")
    return root, suffix


def is_challenge_id(value: object) -> bool:
    try:
        challenge_id_parts(value)  # type: ignore[arg-type]
        return True
    except (TypeError, ValueError):
        return False


class ChallengeIdAllocator:
    """Allocate roots and one-level descendants without reusing reserved IDs."""

    def __init__(self, reserved: set[str] | None = None):
        self.reserved = set(reserved or ())
        for value in self.reserved:
            challenge_id_parts(value)

    def allocate_root(self) -> str:
        highest = max((int(challenge_id_parts(value)[0][2:]) for value in self.reserved), default=0)
        candidate = f"CH{highest + 1:06d}"
        self.reserved.add(candidate)
        return candidate

    def allocate_derived(self, parent_id: str) -> str:
        root_id, _ = challenge_id_parts(parent_id)
        if root_id not in self.reserved:
            raise ValueError(f"Cannot derive from unreserved root {root_id}")
        used = {suffix for value in self.reserved
                for root, suffix in [challenge_id_parts(value)] if root == root_id and suffix is not None}
        suffix = max(used, default=0) + 1
        candidate = f"{root_id}-{suffix:04d}"
        self.reserved.add(candidate)
        return candidate
