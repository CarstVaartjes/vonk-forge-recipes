"""Typed projections of saved sweep records: the owner profile list."""

from pydantic import BaseModel, Field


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
