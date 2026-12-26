from __future__ import annotations

import ast
import contextlib
import shutil
import subprocess
import tempfile
import types
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from added_diff import added_diff
from own_adapter_files import own_adapter_files
from repo_root import ROOT

from recipe_tooling.checks import job_scratch

REPAIRED_ADAPTERS = ("video/mova-pytorch/run.py",)


def _load(relative: str, name: str) -> types.ModuleType:
    path = ROOT / "adapters" / relative
    module = types.ModuleType(name)
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)  # noqa: S102
    return module


@pytest.fixture(params=REPAIRED_ADAPTERS)
def runner(request: pytest.FixtureRequest) -> types.ModuleType:
    return _load(request.param, "output_staging_runner")


@pytest.fixture
def outputs(tmp_path: Path) -> Path:
    root = tmp_path / "outputs"
    for relative in ("tmp/vonk-mova-abandoned/partial.mp4", "cache/model.bin"):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"retained")
    return root


def test_output_preparation_is_fresh_and_preserves_existing_entries(
    runner: types.ModuleType, outputs: Path
) -> None:
    retained = {
        path: path.read_bytes() for path in outputs.rglob("*") if path.is_file()
    }
    with runner._prepare_output_directory(outputs) as first:
        first_path = Path(first)
        assert first_path.parent == outputs / "tmp"
        assert list(first_path.iterdir()) == []
        (first_path / "partial.mp4").write_bytes(b"incomplete")
        with runner._prepare_output_directory(outputs) as second:
            assert Path(second) != first_path
            assert list(Path(second).iterdir()) == []
    assert not first_path.exists()
    assert not Path(second).exists()
    assert {
        path: path.read_bytes() for path in outputs.rglob("*") if path.is_file()
    } == retained


@pytest.mark.parametrize("failure", [None, "inference", "validation", "publication"])
def test_mova_publishes_only_validated_output_and_can_retry(
    runner: types.ModuleType, outputs: Path, failure: str | None
) -> None:
    final = outputs / "mova.mp4"
    final.write_bytes(b"previous complete artifact")
    args = SimpleNamespace(
        output_dir=outputs, seed=0, num_frames=1, num_inference_steps=2
    )
    staged: list[Path] = []
    replace = runner.os.replace

    def infer(command: list[str], *_args: object) -> None:
        path = Path(command[command.index("--output_path") + 1])
        assert path.parent.parent == outputs / "tmp"
        staged.append(path)
        path.write_bytes(b"new complete artifact")
        assert final.read_bytes() == b"previous complete artifact"
        if failure == "inference":
            raise subprocess.TimeoutExpired(command, 10)

    def verify(path: Path, **_kwargs: object) -> None:
        assert path == staged[-1]
        assert final.read_bytes() == b"previous complete artifact"
        if failure == "validation":
            raise ValueError("invalid media")

    def publish(source: Path, target: Path) -> None:
        assert source == staged[-1]
        assert target == final
        if failure == "publication":
            raise OSError("injected rename failure")
        replace(source, target)

    with (
        mock.patch.dict(runner.os.environ, {"VONK_JOB_TIMEOUT_SECONDS": "10"}),
        mock.patch.object(runner, "_arguments", return_value=args),
        mock.patch.object(runner, "_input_manifest", return_value=None),
        mock.patch.object(runner, "_prompt", return_value="A lake"),
        mock.patch.object(runner, "_variant", return_value=(352, 640)),
        mock.patch.object(runner, "_OFFICIAL_RUNNER", final),
        mock.patch.object(
            runner, "_reference_frame", return_value=outputs / "input.png"
        ),
        mock.patch.object(runner, "_generate", side_effect=infer),
        mock.patch.object(runner, "_verify_synchronized_mp4", side_effect=verify),
        mock.patch.object(runner.os, "replace", side_effect=publish),
    ):
        if failure is not None:
            with pytest.raises((subprocess.TimeoutExpired, ValueError, OSError)):
                runner.main()
            assert final.read_bytes() == b"previous complete artifact"
            assert not staged[-1].parent.exists()
            failure = None
        runner.main()

    assert final.read_bytes() == b"new complete artifact"
    assert len(set(staged)) == len(staged)
    assert all(not path.parent.exists() for path in staged)
    assert (outputs / "tmp/vonk-mova-abandoned/partial.mp4").read_bytes() == b"retained"
    assert (outputs / "cache/model.bin").read_bytes() == b"retained"
    assert {path.name for path in outputs.iterdir()} == {"tmp", "cache", "mova.mp4"}


def test_job_adapters_do_not_require_an_empty_output_root() -> None:
    violations: list[str] = []
    for path in own_adapter_files():
        if path.suffix != ".py":
            continue
        source = path.read_text(encoding="utf-8")
        if "--output-dir" not in source:
            continue
        for branch in ast.walk(ast.parse(source)):
            if not isinstance(branch, ast.If):
                continue
            for node in ast.walk(branch.test):
                if not isinstance(node, ast.Call) or not isinstance(
                    node.func, ast.Attribute
                ):
                    continue
                if node.func.attr not in {"iterdir", "listdir", "scandir"}:
                    continue
                # Input inventories are valid; conditioning a job on output-root
                # contents conflicts with the platform's tmp/cache ownership.
                directory = ast.unparse(node.func.value)
                if "output" in directory.lower() or any(
                    "output" in ast.unparse(argument).lower() for argument in node.args
                ):
                    violations.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not violations, "job adapters check output-root contents: " + ", ".join(
        violations
    )


def _flagged_lines(root: Path, existing: str, added: str) -> list[int]:
    """The lines ``job_scratch`` refuses when a job entrypoint gains ``added``."""
    name = "adapters/audio/demo/run.py"
    run = root / name
    run.parent.mkdir(parents=True)
    run.write_text(existing + added)
    # The pre-existing (proven) site is never flagged; only what a change adds.
    diff = added_diff(
        {name: existing + added}, old_lines={name: len(existing.splitlines())}
    )
    problems = job_scratch.check(root, diff)
    assert all(problem.startswith(f"{name}:") for problem in problems)
    return [int(problem.split(":")[1]) for problem in problems]


EXISTING_STAGING = (
    '# --output-dir\nstaging = args.output_dir / ".staging"\nstaging.mkdir()\n'
)


@pytest.mark.parametrize(
    ("added", "flagged"),
    [
        ("", []),
        ("value = 1\n", []),
        ('tempfile.TemporaryDirectory(prefix="w")\n', []),
        ('tempfile.mkdtemp(dir=args.output_dir / "tmp")\n', []),
        ('tempfile.TemporaryDirectory(\n    prefix="w", dir=args.output_dir\n)\n', [4]),
        ('tempfile.mkdtemp(None, "w", output_dir)\n', [4]),
        ('work = args.output_dir / "work"\nwork.mkdir()\n', [5]),
        ('os.makedirs(output_dir / "work", exist_ok=True)\n', [4]),
        ('comfy_output = temporary / "output"\ncomfy_output.mkdir()\n', []),
        ('(args.output_dir / "tmp" / "work").mkdir(parents=True)\n', []),
        ('(args.output_dir / "cache" / "hf").mkdir(parents=True)\n', []),
    ],
)
def test_scratch_guard_flags_only_new_output_root_scratch(
    tmp_path: Path, added: str, flagged: list[int]
) -> None:
    assert _flagged_lines(tmp_path, EXISTING_STAGING, added) == flagged


EXISTING_IMAGE_CWD = (
    '# --output-dir\nSOURCE = Path("/opt/demo")\nsubprocess.run(c, cwd=SOURCE)\n'
)


@pytest.mark.parametrize(
    ("added", "flagged"),
    [
        ("", []),
        ("subprocess.run(c, cwd=work)\n", []),
        ('subprocess.run(c, cwd="/outputs/tmp/w")\n', []),
        ('subprocess.run(c, cwd=Path("/tmp") / "w")\n', []),
        ("subprocess.run(c, cwd=SOURCE)\n", [4]),
        ("subprocess.run(\n    c,\n    cwd=SOURCE.parent,\n)\n", [6]),
        ('subprocess.run(c, cwd="/opt/demo")\n', [4]),
        ('subprocess.Popen(c, cwd=Path("/app"))\n', [4]),
        ('subprocess.run(c, cwd="/state/w")\n', [4]),
        ("subprocess.run(c, cwd=Path(__file__).parent)\n", [4]),
        ("subprocess.run(c, cwd=os.path.dirname(__file__))\n", [4]),
        ("HERE = Path(__file__).parent\nsubprocess.run(c, cwd=HERE)\n", [5]),
        ('HERE = Path(__file__).parent\nSRC = HERE / "src"\nrun(c, cwd=SRC)\n', [6]),
    ],
)
def test_image_cwd_guard_flags_only_new_image_working_directories(
    tmp_path: Path, added: str, flagged: list[int]
) -> None:
    assert _flagged_lines(tmp_path, EXISTING_IMAGE_CWD, added) == flagged


class _Killed(BaseException):
    """The job process is killed (SIGKILL): no ``finally`` or ``__exit__`` runs."""


@contextlib.contextmanager
def _killed_run(outputs: Path) -> Generator[None]:
    """Run with the platform's TMPDIR and with every cleanup path skipped."""

    @contextlib.contextmanager
    def uncleaned(
        suffix: str | None = None,
        prefix: str | None = None,
        dir: str | Path | None = None,
        **_options: object,
    ) -> Generator[str]:
        yield tempfile.mkdtemp(suffix, prefix, dir)

    (outputs / "tmp").mkdir(parents=True, exist_ok=True)
    with (
        mock.patch.object(tempfile, "tempdir", str(outputs / "tmp")),
        mock.patch.object(tempfile, "TemporaryDirectory", uncleaned),
        mock.patch.object(shutil, "rmtree"),
        pytest.raises(_Killed),
    ):
        yield


def _exported(outputs: Path) -> dict[str, bool]:
    """What the output collector inspects: name -> is a plain file."""
    return {
        path.name: path.is_file() and not path.is_symlink()
        for path in outputs.iterdir()
        if not (path.name in job_scratch.RUNTIME_OWNED and path.is_dir())
    }


def test_killed_wan_dancer_leaves_no_entry_for_the_collector(tmp_path: Path) -> None:
    runner = _load("video/wan-dancer-native/run.py", "wan_dancer_killed_runner")
    outputs = tmp_path / "outputs"
    source = tmp_path / "source"
    for global_style, local_style in runner.STYLE_PROMPTS.values():
        for name in (global_style, local_style):
            prompt = source / "gen_video/prompt" / name
            prompt.parent.mkdir(parents=True, exist_ok=True)
            prompt.write_text("style", encoding="utf-8")
    args = SimpleNamespace(
        output_mime="video/mp4",
        style="k-pop",
        height=512,
        width=512,
        num_inference_steps_global=2,
        num_inference_steps_local=2,
        cfg_scale=5.0,
        seed=0,
        timeout_seconds=600,
        output_dir=outputs,
    )
    request = {"reference_image": "a.png", "music": "a.wav", "prompt": "Dance"}
    with (
        mock.patch.object(runner, "_arguments", return_value=args),
        mock.patch.object(runner, "REQUIRED_MODEL_FILES", set()),
        mock.patch.object(runner, "SOURCE_ROOT", source),
        mock.patch.object(runner, "_manifest", return_value=None),
        mock.patch.object(runner, "_request", return_value=request),
        mock.patch.object(runner, "_input_file", return_value=tmp_path / "input"),
        mock.patch.object(runner, "_generation_dimensions", return_value=(512, 512)),
        mock.patch.object(runner, "_probe_duration", return_value=1.0),
        mock.patch.object(runner, "_expected_output", return_value=(512, 512, 24, 0.8)),
        mock.patch.object(runner, "_run", side_effect=_Killed),
        _killed_run(outputs),
    ):
        runner.main()
    assert _exported(outputs) == {}
