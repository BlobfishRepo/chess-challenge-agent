"""Authoritative challenge identity, provenance, and dataset registry."""

from .ids import ChallengeIdAllocator, challenge_id_parts, is_challenge_id
from .migration import MigrationPlan, build_migration_plan, apply_migration
from .storage import RegistryPaths, RegistrySnapshot, load_registry
from .validation import validate_registry

__all__ = [
    "ChallengeIdAllocator", "MigrationPlan", "RegistryPaths", "RegistrySnapshot",
    "apply_migration", "build_migration_plan", "challenge_id_parts", "is_challenge_id",
    "load_registry", "validate_registry",
]
