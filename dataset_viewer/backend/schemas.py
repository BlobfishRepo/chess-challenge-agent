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


JSON = dict[str, Any]
