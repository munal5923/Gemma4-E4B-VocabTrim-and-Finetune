"""Data contracts for Phase 2b.

Two layers:
- Pydantic models: strict validation (0-5 items, alternation, word limits) done in Python.
- gemini_response_schema(): flat JSON schema sent to Gemini (no min/max constraints).
"""
from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

LanguageTrack = Literal["hausa", "code_switched", "english"]
InteractionType = Literal["single_turn", "multi_turn"]
ClinicalTask = Literal[
    "triage_and_referral",
    "protocol_explanation",
    "bedside_hausa_counseling",
    "medication_and_prevention",
    "checklist_summary",
]
FollowupPattern = Literal[
    "none",
    "explain_tricky_term",
    "expand_step",
    "translate_for_mother",
    "summarize_checklist",
    "clarify_edge_case",
]

LANGUAGE_TRACKS = list(LanguageTrack.__args__)
CLINICAL_TASKS = list(ClinicalTask.__args__)
FOLLOWUP_PATTERNS = list(FollowupPattern.__args__)


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str

    @field_validator("content")
    @classmethod
    def non_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("empty turn")
        return v.strip()


class ClinicalConversation(BaseModel):
    language_track: LanguageTrack
    interaction_type: InteractionType
    clinical_task: ClinicalTask
    followup_pattern: FollowupPattern
    red_flag_case: bool
    inline_glossed_terms: list[str] = Field(default_factory=list)
    turns: list[Turn]

    @model_validator(mode="after")
    def check_structure(self) -> "ClinicalConversation":
        n = len(self.turns)
        if self.interaction_type == "single_turn":
            if n != 2:
                raise ValueError(f"single_turn must have 2 turns, got {n}")
            if self.followup_pattern != "none":
                raise ValueError("single_turn must use followup_pattern='none'")
        else:
            if n not in (4, 6):
                raise ValueError(f"multi_turn must have 4 or 6 turns, got {n}")
            if self.followup_pattern == "none":
                raise ValueError("multi_turn needs a followup_pattern")
        for i, t in enumerate(self.turns):
            expected = "user" if i % 2 == 0 else "assistant"
            if t.role != expected:
                raise ValueError(f"turn {i} should be {expected}, got {t.role}")
        return self

    def assistant_turns(self) -> list[str]:
        return [t.content for t in self.turns if t.role == "assistant"]

    def user_turns(self) -> list[str]:
        return [t.content for t in self.turns if t.role == "user"]


class ChunkExtractionResult(BaseModel):
    chunk_usable: bool
    skip_reason: Optional[str] = None
    items: list[ClinicalConversation] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_items(self) -> "ChunkExtractionResult":
        if len(self.items) > 5:
            raise ValueError(f"max 5 items, got {len(self.items)}")
        if not self.chunk_usable and self.items:
            raise ValueError("chunk_usable=false but items present")
        if self.chunk_usable and not self.items:
            raise ValueError("chunk_usable=true but no items")
        if not self.chunk_usable and not (self.skip_reason or "").strip():
            raise ValueError("skip_reason required when chunk_usable=false")
        return self


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def gemini_response_schema() -> dict:
    """Flat JSON schema for Gemini structured output (bounds enforced in Python, not here)."""
    turn = {
        "type": "object",
        "properties": {
            "role": {"type": "string", "enum": ["user", "assistant"]},
            "content": {"type": "string"},
        },
        "required": ["role", "content"],
    }
    conv = {
        "type": "object",
        "properties": {
            "language_track": {"type": "string", "enum": LANGUAGE_TRACKS},
            "interaction_type": {"type": "string", "enum": ["single_turn", "multi_turn"]},
            "clinical_task": {"type": "string", "enum": CLINICAL_TASKS},
            "followup_pattern": {"type": "string", "enum": FOLLOWUP_PATTERNS},
            "red_flag_case": {"type": "boolean"},
            "inline_glossed_terms": {"type": "array", "items": {"type": "string"}},
            "turns": {"type": "array", "items": turn},
        },
        "required": [
            "language_track",
            "interaction_type",
            "clinical_task",
            "followup_pattern",
            "red_flag_case",
            "inline_glossed_terms",
            "turns",
        ],
        "propertyOrdering": [
            "language_track",
            "interaction_type",
            "clinical_task",
            "followup_pattern",
            "red_flag_case",
            "inline_glossed_terms",
            "turns",
        ],
    }
    return {
        "type": "object",
        "properties": {
            "chunk_usable": {"type": "boolean"},
            "skip_reason": {"type": "string"},
            "items": {"type": "array", "items": conv},
        },
        "required": ["chunk_usable", "items"],
        "propertyOrdering": ["chunk_usable", "skip_reason", "items"],
    }


def parse_extraction(raw: str | dict) -> tuple[ChunkExtractionResult | None, list[str]]:
    """Parse teacher output leniently: drop invalid items individually instead of whole chunk."""
    import json

    errors: list[str] = []
    data = json.loads(raw) if isinstance(raw, str) else raw
    items_ok = []
    for i, it in enumerate(data.get("items", []) or []):
        try:
            items_ok.append(ClinicalConversation.model_validate(it))
        except Exception as e:  # noqa: BLE001
            errors.append(f"item{i}: {str(e).splitlines()[0][:200]}")
    usable = bool(data.get("chunk_usable")) and bool(items_ok)
    skip = data.get("skip_reason") or ("all items invalid" if data.get("chunk_usable") else None)
    try:
        res = ChunkExtractionResult(
            chunk_usable=usable, skip_reason=None if usable else (skip or "unusable"), items=items_ok[:5]
        )
    except Exception as e:  # noqa: BLE001
        return None, errors + [f"chunk: {e}"]
    if len(items_ok) > 5:
        errors.append(f"truncated {len(items_ok)} -> 5 items")
    return res, errors

