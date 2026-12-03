"""The sweep's fixed settings, read from ``policy/sweep.json`` (their one owner).

``authority_id`` names the qualification authority the results log belongs to (the
catalog build derives the same authority from the same file), ``default_boost`` is the
keyword the queue prioritises by default, ``owner_profiles`` is the range of Controller
profiles a sweep never writes, and ``sweep_profile`` / ``pin_profile`` are the default
profiles it does write (above that range).
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from recipe_tooling.paths import REPO_ROOT

SETTINGS_PATH = REPO_ROOT / "policy" / "sweep.json"


class ProfileRange(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    first: int = Field(ge=1)
    last: int = Field(ge=1)

    @model_validator(mode="after")
    def _ordered(self) -> ProfileRange:
        if self.first > self.last:
            raise ValueError("owner_profiles.first must not exceed last")
        return self

    @property
    def numbers(self) -> range:
        return range(self.first, self.last + 1)


class SweepSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    authority_id: str
    default_boost: tuple[str, ...]
    owner_profiles: ProfileRange
    sweep_profile: int
    pin_profile: int

    @model_validator(mode="after")
    def _sweep_profiles_are_outside_the_owner_range(self) -> SweepSettings:
        numbers = self.owner_profiles.numbers
        if self.sweep_profile in numbers or self.pin_profile in numbers:
            raise ValueError(
                "sweep_profile and pin_profile must lie outside owner_profiles"
            )
        if self.sweep_profile == self.pin_profile:
            raise ValueError("sweep_profile and pin_profile must differ")
        return self


SETTINGS = SweepSettings.model_validate_json(SETTINGS_PATH.read_bytes())
