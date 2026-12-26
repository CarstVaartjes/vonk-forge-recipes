"""A local check judges exactly the recipes a change touches, with the newest platform."""

from __future__ import annotations

import os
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
    def bundle() -> Path:
        return recipe_tools.extracted("dev", tmp_path / "cache" / "dev")

    channel.publish("one")
    running = bundle()
    (running / "environment").write_text("kept")
    assert bundle() == running
    assert (running / "environment").exists()
    channel.publish("two", source="b" * 40)
    assert (bundle() / "platform-features.json").read_text() == "two"
    assert running.is_dir()  # a check that started before the release still reads it
    channel.publish("three", source="c" * 40)
    bundle()
    assert not running.exists()


@pytest.fixture
def one_changed_recipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    changed = {f"recipes/{SLUG}.json"}
    monkeypatch.setenv("VONK_ADAPTER_SOURCE_CACHE", str(tmp_path / "adapter-sources"))
    monkeypatch.setattr(changed_recipes, "materialize_or_exit", lambda _: None)
    monkeypatch.setattr(changed_recipes, "changed_paths", lambda *_: changed)
    monkeypatch.setattr(changed_recipes, "build_library", lambda *_: [SLUG])


@pytest.mark.usefixtures("one_changed_recipe")
def test_a_changed_recipe_never_passes_without_the_platform(
    channel: FakeChannel,
) -> None:
    channel.down = True
    with pytest.raises(SystemExit) as stop:
        changed_recipes.main([])
    assert stop.value.code not in (0, None)


@pytest.mark.usefixtures("one_changed_recipe")
def test_a_validator_still_running_at_the_limit_is_stopped_and_refused(
    tmp_path: Path, channel: FakeChannel, monkeypatch: pytest.MonkeyPatch
) -> None:
    channel.publish("one")
    monkeypatch.setattr(recipe_tools, "extracted", lambda *_: tmp_path)
    (tmp_path / ".python-version").write_text("3")
    uv = tmp_path / "bin" / "uv"
    uv.parent.mkdir()
    # Like uv: the validator is a child, which a SIGTERM reaches and a SIGKILL does not.
    uv.write_text(
        "#!/bin/sh\nsleep 60 & trap 'kill $!; wait $!' TERM\n"
        f"echo $! > {tmp_path}/pid; wait $!\n"
    )
    uv.chmod(0o755)
    monkeypatch.setenv("PATH", str(uv.parent), prepend=os.pathsep)
    monkeypatch.setattr(recipe_tools, "VALIDATE_SECONDS", 1)
    with pytest.raises(SystemExit) as stop:
        changed_recipes.main([])
    assert stop.value.code not in (0, None)
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "pid").read_text()), 0)
