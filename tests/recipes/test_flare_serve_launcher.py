"""The Flare launcher's two state machines: rank 0 exports or serves, rank 1 follows what it observes."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path
from types import ModuleType

import pytest
from repo_root import ROOT

ADAPTER = ROOT / "adapters/glm/reederey87-flare-dual"
REVISION = "76348ddb2be2e35e39ecfc00e75dc07703f4f3d5"
PLACEMENT = {
    "VONK_RANK": "0",
    "VONK_WORLD_SIZE": "2",
    "VONK_LOCAL_ADDR": "10.0.0.1",
    "VONK_MASTER_ADDR": "10.0.0.1",
    "VONK_MASTER_PORT": "29800",
    "FLARE_MODEL_REVISION": REVISION,
}
ARGUMENTS = [
    "--served-model-name",
    "m",
    "--prefix-cache-disk-limit",
    "1G",
    "--verify-weights",
]


def load() -> ModuleType:
    loader = SourceFileLoader("flare_serve", str(ADAPTER / "flare-serve"))
    spec = spec_from_loader("flare_serve", loader)
    assert spec is not None
    module = module_from_spec(spec)
    loader.exec_module(module)
    return module


@pytest.fixture
def launcher(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    module = load()
    models = tmp_path / "models"
    (models / "tensors").mkdir(parents=True)
    (models / "config.json").write_text("{}")
    (models / "tensors/native-QB.safetensors").write_text("x")
    monkeypatch.setattr(module, "STATE_ROOT", tmp_path / "cache")
    monkeypatch.setattr(module, "MODEL_DIRECTORY", models)
    monkeypatch.setattr(module, "KIT", ADAPTER / "flare")
    monkeypatch.setattr(module, "pause", lambda _seconds: None)
    return module


class Run:
    """Fakes for everything outside the launcher: the exports, the inspect, the exec and the listeners."""

    def __init__(self, module: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
        self.module = module
        self.calls: list[str] = []
        self.executed: list[str] = []
        self.inspect_ok = True
        self.export_exit = 0
        self.leave_core = True
        self.listeners: list[set[int]] = []
        self.clock = 0.0
        self.current: set[int] = set()
        monkeypatch.setattr(module, "stream", self.stream)
        monkeypatch.setattr(module, "inspect", lambda _layout, _core: self.inspect_ok)
        monkeypatch.setattr(module, "execute", self.executed.extend)
        monkeypatch.setattr(module, "listening", self.listening)
        monkeypatch.setattr(module, "now", self.monotonic)
        monkeypatch.setattr(
            module.shutil,
            "disk_usage",
            lambda _path: type("D", (), {"free": 1 << 40})(),
        )

    def monotonic(self) -> float:
        self.clock += 1.0
        return self.clock

    def stream(
        self, command: list[str], _environment: dict[str, str], _stall: float
    ) -> int:
        self.calls.append(command[1])
        if command[1] == "export" and self.leave_core:
            layout = self.module.Layout(REVISION)
            core = layout.cores / "models/glm/model.safetensors"
            core.parent.mkdir(parents=True)
            core.write_text("core")
        return self.export_exit

    def listening(self, _address: str, port: int) -> bool:
        if (
            port == 29800
        ):  # one observation asks the serve rendezvous first, then the export one
            self.current = self.listeners.pop(0) if self.listeners else set()
        return port - 29800 in self.current


def serve(module: ModuleType, rank: int) -> int:
    return module.main(ARGUMENTS, {**PLACEMENT, "VONK_RANK": str(rank)})


def test_transition_tables_have_only_the_documented_edges(launcher: ModuleType) -> None:
    phases, events = launcher.Phase, launcher.Event
    assert (
        launcher.transition(launcher.RANK0, phases.RESOLVE, events.STALE)
        is phases.EXPORT
    )
    assert (
        launcher.transition(launcher.RANK1, phases.JOIN, events.JOINED)
        is phases.OBSERVE
    )
    with pytest.raises(launcher.Refused):
        launcher.transition(launcher.RANK0, phases.EXPORT, events.READY)
    with pytest.raises(launcher.Refused):
        launcher.transition(launcher.RANK1, phases.SERVE, events.SERVING)


def test_rank_zero_exports_once_then_serves_the_cached_core(
    launcher: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = Run(launcher, monkeypatch)
    assert serve(launcher, 0) == 0
    assert run.calls == ["export"]
    key = launcher.Layout(REVISION).signing_key
    assert key.stat().st_mode & 0o777 == 0o600, (
        "Ignition refuses a signing key that is not owner-only"
    )
    assert key.read_text().startswith("-----BEGIN PRIVATE KEY-----\n")
    command = run.executed
    assert command[:3] == [
        launcher.FLARE,
        "run",
        str(launcher.Layout(REVISION).cores / "models/glm/model.safetensors"),
    ]
    assert command[command.index("--rendezvous") + 1] == "10.0.0.1:29800"
    assert (
        command[command.index("--dangerously-approve-key") + 1] == launcher.FINGERPRINT
    )
    assert command[-len(ARGUMENTS) :] == ARGUMENTS
    run.calls.clear()
    run.executed.clear()
    assert serve(launcher, 0) == 0
    assert run.calls == [], "a verified core is not exported again"
    assert run.executed[:2] == [launcher.FLARE, "run"]


def test_rank_zero_doubt_deletes_the_core_and_exports_again(
    launcher: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = Run(launcher, monkeypatch)
    assert serve(launcher, 0) == 0
    (launcher.Layout(REVISION).cores / "models/glm/model.safetensors").unlink()
    run.calls.clear()
    assert serve(launcher, 0) == 0
    assert run.calls == ["export"], "a marker whose core is gone exports again"
    run.calls.clear()
    run.inspect_ok = False
    assert serve(launcher, 0) == 1, (
        "a core that no longer verifies is deleted and exported again, and this one fails the same way"
    )
    assert run.calls == ["export"]


def test_a_failed_or_unverified_export_ends_with_no_marker(
    launcher: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = Run(launcher, monkeypatch)
    run.export_exit = 1
    assert serve(launcher, 0) == 1
    run.export_exit = 0
    run.inspect_ok = False
    assert serve(launcher, 0) == 1
    layout = launcher.Layout(REVISION)
    assert not layout.marker.exists()
    assert not layout.cores.exists()
    assert run.executed == []


def test_rank_one_joins_the_export_then_serves_what_rank_zero_serves(
    launcher: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = Run(launcher, monkeypatch)
    run.listeners = [
        set(),
        {1},
        set(),
        {0},
    ]  # nothing, export, nothing after the join, then the serve rendezvous
    assert serve(launcher, 1) == 0
    assert run.calls == ["join"]
    assert run.executed[:2] == [launcher.FLARE, "run"]
    assert "--rank" in run.executed
    assert run.executed[run.executed.index("--rank") + 1] == "1"
    assert str(launcher.Layout(REVISION).cores) in run.executed
    assert not (launcher.Layout(REVISION).root / "development-signing-key.pem").exists()


def test_rank_one_gives_up_when_rank_zero_opens_nothing(
    launcher: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = Run(launcher, monkeypatch)
    assert serve(launcher, 1) == 1
    assert run.executed == []
    assert run.calls == []


def test_the_export_key_follows_the_checkpoint_revision(launcher: ModuleType) -> None:
    assert launcher.Layout(REVISION).key == launcher.Layout(REVISION).key
    assert launcher.Layout(REVISION).key != launcher.Layout("0" * 40).key


@pytest.mark.parametrize(
    "mutate",
    [
        lambda env: env.pop("VONK_MASTER_PORT"),
        lambda env: env.update(VONK_WORLD_SIZE="4"),
        lambda env: env.update(FLARE_MODEL_REVISION="main"),
        lambda env: env.update(VONK_LOCAL_ADDR="host.example"),
    ],
)
def test_a_placement_that_is_not_two_sparks_is_refused(
    launcher: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    mutate: Callable[[dict[str, str]], object],
) -> None:
    run = Run(launcher, monkeypatch)
    environment = dict(PLACEMENT)
    mutate(environment)
    assert launcher.main(ARGUMENTS, environment) == 1
    assert run.executed == []
    assert run.calls == []


def test_the_recipe_cannot_name_flags_the_launcher_owns(
    launcher: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = Run(launcher, monkeypatch)
    assert launcher.main(["--rank=1", "--verify-weights"], PLACEMENT) == 1
    assert run.executed == []


def test_the_committed_development_identity_matches_its_pinned_fingerprint(
    launcher: ModuleType,
) -> None:
    profile = (ADAPTER / "flare/development-publisher.json").read_bytes()
    launcher.check_profile(profile)
    entries = json.loads(profile)
    entries[0]["public_key"][0] ^= 1
    with pytest.raises(launcher.Refused):
        launcher.check_profile(json.dumps(entries).encode())


def test_a_child_that_prints_without_newlines_is_not_a_stall_and_a_silent_one_is(
    launcher: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capfdbinary: pytest.CaptureFixture[bytes],
) -> None:
    monkeypatch.setattr(launcher, "POLL_SECONDS", 0.02)
    monkeypatch.setattr(launcher.signal, "signal", lambda *_args: None)
    busy = "import sys, time\nfor _ in range(6):\n    sys.stdout.write('\\r50%'); sys.stdout.flush(); time.sleep(0.1)"
    assert launcher.stream([sys.executable, "-c", busy], dict(os.environ), 0.4) == 0
    assert b"50%" in capfdbinary.readouterr().out
    with pytest.raises(launcher.Refused):
        launcher.stream(
            [sys.executable, "-c", "import time; time.sleep(30)"], dict(os.environ), 0.3
        )
