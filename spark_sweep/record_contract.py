"""Typed projections of saved sweep records: recipe verdicts and the owner profile list."""

from enum import StrEnum

from pydantic import BaseModel, Field


class RecipeVerdict(StrEnum):
    PENDING = "pending"
    DEFERRED = "deferred"
    SKIPPED = "skipped"
    PASSED = "passed"
    FAILED = "failed"


class ProfileAssignment(BaseModel):
    recipe_selector: str
    model_variant: str | None = None


class ProfileDefinition(BaseModel):
    assignments: list[ProfileAssignment] = Field(default_factory=list)
    labels: dict[str, str] = Field(default_factory=dict)


class OwnerProfile(BaseModel):
    number: int
    definition: ProfileDefinition | None


class ProfileList(BaseModel):
    profiles: list[OwnerProfile]
