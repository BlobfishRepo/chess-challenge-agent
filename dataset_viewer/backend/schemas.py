from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class InferenceRequest(BaseModel):
    checkpoint_id: str
    text: str = Field(min_length=1)
    challenge_id: str | None = None
    text_variant_id: str | None = None
    device: str = "cpu"
    constrained_decoding: bool = True


class BatchRequest(BaseModel):
    checkpoint_id: str
    challenge_ids: list[str] = Field(min_length=1)
    device: str = "cpu"
    input_mode: Literal["canonical", "all_variants"] = "canonical"
    constrained_decoding: bool = True


class GrammarRequest(BaseModel):
    grammar: str


class ColumnPreferences(BaseModel):
    fields: list[str]


class DraftCreateRequest(BaseModel):
    name: str = Field(min_length=1)
    description: str = ""
    collection_kind: Literal["training_release", "evaluation_collection"]
    evaluation_role: Literal["baseline", "target"] | None = None
    tags: list[str] = []
    training_only: bool = False
    split_mode: Literal["train_validation_test", "train_validation", "training_only"] | None = None


class DraftUpdateRequest(BaseModel):
    name: str | None = None
    description: str | None = None
    tags: list[str] | None = None
    training_only: bool | None = None
    split_mode: Literal["train_validation_test", "train_validation", "training_only"] | None = None
    example_ids: list[str] | None = None


class DraftMembersRequest(BaseModel):
    challenge_ids: list[str] = []
    example_ids: list[str] = []
    operation: Literal["add", "remove"] = "add"


class DraftPublishRequest(BaseModel):
    seed: int = 2026
    split_strategy: Literal["grouped_by_root_challenge", "grouped_by_root_and_grammar"] = "grouped_by_root_challenge"


class CompositionPreviewRequest(BaseModel):
    dataset_ids: list[str] = Field(min_length=1)
    validation_dataset_ids: list[str] | None = None


JSON = dict[str, Any]
