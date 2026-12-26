"""A local check judges exactly the recipes a change touches, with the newest platform."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_recipe_tools import FakeChannel, Verifier

from recipe_tooling import recipe_tools
from recipe_tooling.checks import changed_recipes
from recipe_tooling.qualification.documents import recipe

SLUG = "qwen3-8b-fp8-nvidia-vllm-single"


def test_a_recipe_is_touched_by_every_file_its_catalog_entry_is_built_from() -> None:
    definition = recipe(SLUG)
    build, model = definition.execution.build, definition.models[0].model.slug
    for name in (
        f"recipes/{SLUG}.json",
        f"display/recipes/{SLUG}.json",
        f"api/recipes/{SLUG}.json",
        f"qualification/recipes/{SLUG}.json",
        f"models/{model}.json",
        build.dockerfile,
        f"{build.context.path}/deep/launcher.py",
    ):
        assert changed_recipes.is_touched(definition, {name}), name
    for name in (f"recipes/{SLUG}-2.json", f"{build.context.path}-2/Dockerfile"):
        assert not changed_recipes.is_touched(definition, {name}), name


@pytest.fixture
def channel(monkeypatch: pytest.MonkeyPatch) -> FakeChannel:
    fake = FakeChannel()
    monkeypatch.setattr(recipe_tools, "channel_fetch", lambda _: fake.fetch)
    monkeypatch.setattr(recipe_tools, "attestation_verify", Verifier())
    return fake


def test_the_extracted_platform_is_kept_until_a_newer_release(
    tmp_path: Path, channel: FakeChannel
) -> None:
    def features() -> str:
        bundle = changed_recipes.platform(tmp_path / "cache" / "dev")
        return (bundle / "platform-features.json").read_text()

    channel.publish("one")
    assert features() == "one"
    (tmp_path / "cache/dev/platform/environment").write_text("kept")
    assert features() == "one"
    assert (tmp_path / "cache/dev/platform/environment").exists()
    channel.publish("two", source="b" * 40)
    assert features() == "two"


def test_a_changed_recipe_never_passes_without_the_platform(
    tmp_path: Path, channel: FakeChannel, monkeypatch: pytest.MonkeyPatch
) -> None:
    changed = {f"recipes/{SLUG}.json"}
    channel.down = True
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(changed_recipes, "materialize_or_exit", lambda _: None)
    monkeypatch.setattr(changed_recipes, "changed_paths", lambda *_: changed)
    monkeypatch.setattr(changed_recipes, "touched", lambda *_: frozenset({SLUG}))
    monkeypatch.setattr(changed_recipes, "build_library", lambda *_: None)
    with pytest.raises(SystemExit) as stop:
        changed_recipes.main([])
    assert stop.value.code not in (0, None)
