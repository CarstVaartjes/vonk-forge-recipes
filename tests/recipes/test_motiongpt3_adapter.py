"""MotionGPT3 adapter behaviour that needs no GPU, weights or upstream source checkout."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import sys
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

import pytest
from repo_root import ROOT

from recipe_tooling.qualification import documents
from spark_sweep.definitions import Definitions
from spark_sweep.job_assertions import Output, evaluate
from vonk_forge_contracts.recipe import RecipeJobSettings

np: Any = importlib.import_module("numpy")

ADAPTER = ROOT / "adapters/three-d/motiongpt3"
SLUG = "motiongpt3-pytorch-single"
FIXTURE = ROOT / "qualification/fixtures/motiongpt3-prompt.txt"


def _load(name: str) -> Any:
    sys.path.insert(0, str(ADAPTER))
    try:
        spec = importlib.util.spec_from_file_location(
            f"motiongpt3_{name}", ADAPTER / f"{name}.py"
        )
        assert spec
        assert spec.loader
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(ADAPTER))


exporter = _load("export_bvh")
sys.modules["export_bvh"] = exporter
run = _load("run")

JOINTS = exporter.JOINTS


def _axis(index: int) -> Any:
    def rotate(angle: float) -> Any:
        c, s = np.cos(angle), np.sin(angle)
        rows = [[1, 0, 0], [0, c, -s], [0, s, c]]
        return np.roll(np.roll(np.array(rows), index, axis=0), index, axis=1)

    return rotate


def _articulated_joints(frames: int = 8) -> Any:
    """Synthetic 22-joint HumanML3D motion with root turn and limb rotations."""
    lengths = np.full(JOINTS, 0.25, dtype=np.float64)
    lengths[0] = 0.0
    offsets = np.zeros((JOINTS, 3), dtype=np.float64)
    for joint in range(1, JOINTS):
        direction = exporter.RAW_OFFSETS[joint]
        offsets[joint] = (direction / np.linalg.norm(direction)) * lengths[joint]

    rx, ry, rz = _axis(0), _axis(1), _axis(2)
    positions = np.zeros((frames, JOINTS, 3), dtype=np.float64)
    for frame in range(frames):
        yaw = 0.25 * frame
        swing = 0.35 * np.sin(0.8 * frame)
        world_rot = [np.eye(3, dtype=np.float64) for _ in range(JOINTS)]
        for joint in range(JOINTS):
            parent = exporter.PARENTS[joint]
            if joint == 0:
                local = ry(yaw)
                positions[frame, 0] = [0.1 * frame, 0.9, 0.05 * frame]
                world_rot[0] = local
            else:
                if joint in (4, 5):
                    local = rx(swing if joint == 4 else -swing)
                elif joint in (16, 17):
                    local = rz(0.3 if joint == 16 else -0.3)
                elif joint == 9:
                    local = ry(0.15 * np.cos(0.5 * frame))
                else:
                    local = np.eye(3, dtype=np.float64)
                positions[frame, joint] = (
                    positions[frame, parent] + world_rot[parent] @ offsets[joint]
                )
                world_rot[joint] = world_rot[parent] @ local
    return positions


def _bvh_joints(text: str) -> tuple[Any, list[str]]:
    """Forward kinematics of a BVH, returning ``(frames, joints, 3)`` in metres."""
    lines = text.splitlines()
    names: list[str] = []
    parents: list[int] = []
    offsets: list[list[float]] = []
    stack: list[int] = []
    cursor = 0
    while lines[cursor] != "MOTION":
        words = lines[cursor].split()
        if words[0] in ("ROOT", "JOINT"):
            names.append(words[1])
            parents.append(stack[-1] if stack else -1)
            stack.append(len(names) - 1)
        elif words[0] == "OFFSET":
            offsets.append([float(value) for value in words[1:]])
        elif words[0] == "}":
            stack.pop()
        cursor += 1
    rows = np.array([[float(v) for v in line.split()] for line in lines[cursor + 3 :]])
    rx, ry, rz = _axis(0), _axis(1), _axis(2)
    positions = np.zeros((rows.shape[0], len(names), 3))
    for frame, row in enumerate(rows):
        world: list[Any] = []
        for joint in range(len(names)):
            z, y, x = np.radians(row[3 + 3 * joint : 6 + 3 * joint])
            local = rz(z) @ ry(y) @ rx(x)
            parent = parents[joint]
            if parent < 0:
                positions[frame, joint] = row[:3] / 100.0
                world.append(local)
            else:
                offset = np.array(offsets[joint]) / 100.0
                positions[frame, joint] = (
                    positions[frame, parent] + world[parent] @ offset
                )
                world.append(world[parent] @ local)
    return positions, names


def test_the_bvh_reproduces_the_articulated_22_joint_skeleton() -> None:
    joints = _articulated_joints(frames=8)
    text = exporter.bvh_text(joints, fps=exporter.FPS)
    reconstructed, names = _bvh_joints(text)
    order = exporter._depth_first(exporter._children(exporter.PARENTS))
    assert names == [exporter.JOINT_NAMES[index] for index in order]
    expected = joints[:, order]
    assert np.abs(reconstructed - expected).max() < 1e-4
    assert "Frame Time: 0.0500000" in text


def test_recover_from_ric_reconstructs_root_and_local_joints() -> None:
    # 3 frames of HumanML3D-263 features: upstream recover_root_rot_pos builds
    # [cos(ang), 0, sin(ang), 0], so ang=pi/4 rotates by 90 degrees about Y.
    data = np.zeros((3, 263), dtype=np.float32)
    data[0, 0] = np.pi / 4.0  # applied to frame 1+
    data[0, 1:3] = [0.0, 1.0]  # local +Z step between frame 0 and 1
    data[1, 1:3] = [0.0, 1.0]  # local +Z step between frame 1 and 2
    data[:, 3] = 0.9  # root Y
    # joint 1 (index 0 in positions array, slice 4:7) at local (+1, 0.5, 0)
    data[:, 4:7] = [1.0, 0.5, 0.0]

    joints = exporter.recover_from_ric(data, JOINTS)
    assert joints.shape == (3, JOINTS, 3)
    # Frame 0: yaw = 0, root = (0, 0.9, 0), joint 1 = (1, 0.5, 0)
    assert np.allclose(joints[0, 0], [0.0, 0.9, 0.0], atol=1e-5)
    assert np.allclose(joints[0, 1], [1.0, 0.5, 0.0], atol=1e-5)
    # Frame 1: qinv rotates local +Z (0,0,1) -> (-1,0,0) and +X (1,0,0) -> (0,0,1)
    assert np.allclose(joints[1, 0], [-1.0, 0.9, 0.0], atol=1e-5)
    assert np.allclose(joints[1, 1], [-1.0, 0.5, 1.0], atol=1e-5)
    # Frame 2: cumulative root translation moves another -1 along X
    assert np.allclose(joints[2, 0], [-2.0, 0.9, 0.0], atol=1e-5)
    assert np.allclose(joints[2, 1], [-2.0, 0.5, 1.0], atol=1e-5)


def test_worker_and_dockerfile_never_import_motgpt_data() -> None:
    worker_src = (ADAPTER / "worker.py").read_text(encoding="utf-8")
    dockerfile_src = (ADAPTER / "Dockerfile").read_text(encoding="utf-8")
    assert "motGPT.data" not in worker_src
    assert "motGPT.data" not in dockerfile_src


def test_invalid_joints_or_fps_are_refused() -> None:
    good = _articulated_joints(frames=4)
    for bad in (good[:, :-1], np.zeros((0, JOINTS, 3)), np.full_like(good, np.nan)):
        with pytest.raises(SystemExit):
            exporter.bvh_text(bad)
    with pytest.raises(SystemExit):
        exporter.bvh_text(good, fps=0)


# --- recipe, models and adapter agree ----------------------------------------


def test_the_recipe_passes_exactly_the_arguments_the_adapter_parses() -> None:
    recipe = documents.recipe(SLUG)
    arguments = {item.name: item for item in recipe.runtime.arguments}
    assert set(arguments) == {"entrypoint", "output-mime", "seed", "duration-seconds"}
    assert arguments["entrypoint"].value == run.ENTRYPOINT
    assert arguments["output-mime"].value == "application/zip"
    assert isinstance(recipe.settings, RecipeJobSettings)
    knobs = recipe.settings.knobs
    assert knobs["duration-seconds"].minimum == run.MIN_DURATION_SECONDS
    assert knobs["duration-seconds"].maximum == run.MAX_DURATION_SECONDS
    assert knobs["seed"].maximum == run.MAX_SEED
    for name, knob in knobs.items():
        assert arguments[name].setting == name
        args = run._arguments(
            [
                "--entrypoint=" + run.ENTRYPOINT,
                "--output-mime=application/zip",
                "--seed=0",
                f"--duration-seconds={knob.value if name == 'duration-seconds' else 5.0}",
                "--output-dir=/outputs",
            ]
        )
        assert args.output_dir == Path("/outputs")


def test_every_file_the_adapter_reads_is_a_mounted_model_file() -> None:
    mounted: set[PurePosixPath] = set()
    for selection in documents.recipe(SLUG).models:
        paths = {
            item.id: item.path for item in documents.model(selection.model.slug).files
        }
        for item in selection.files:
            mounted.add(PurePosixPath(item.mount.target) / paths[item.file_id])
    wanted = {
        PurePosixPath(directory) / name
        for directory, names in run.MODEL_FILES.items()
        for name in names
    }
    assert wanted <= mounted


def test_the_qualification_asks_for_a_duration_the_adapter_accepts() -> None:
    definition = Definitions.load().artifact(f"vonk-forge/{SLUG}")
    assert definition is not None
    parameters = definition["parameters"]
    assert set(parameters) == set(documents.recipe(SLUG).settings.knobs)
    assert (
        run.MIN_DURATION_SECONDS
        <= parameters["duration-seconds"]
        <= run.MAX_DURATION_SECONDS
    )
    assert FIXTURE.read_text(encoding="utf-8").strip()


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(1.0, 20), (2.0, 40), (2.15, 44), (5.0, 100), (10.0, 200)],
)
def test_expected_frames_aligns_to_humanml3d_unit_length(
    seconds: float, expected: int
) -> None:
    assert run.expected_frames(seconds) == expected
    assert expected % run.UNIT_LENGTH == 0


# --- job inputs and arguments ---------------------------------------------------


def _stage_inputs(root: Path, payload: bytes, *, name: str = "prompt.txt") -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / name).write_bytes(payload)
    manifest = {
        "schema_version": 1,
        "total_bytes": len(payload),
        "files": [
            {
                "slot": "prompt",
                "name": name,
                "media_type": "text/plain",
                "size_bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        ],
    }
    (root / "manifest.json").write_text(json.dumps(manifest))


def _argv(outputs: Path, **overrides: str) -> list[str]:
    values = {
        "entrypoint": run.ENTRYPOINT,
        "output-mime": "application/zip",
        "seed": "7",
        "duration-seconds": "2.0",
        "output-dir": str(outputs),
        **overrides,
    }
    return [f"--{name}={value}" for name, value in values.items()]


@pytest.mark.parametrize(
    "override",
    [
        {"entrypoint": "/other.py"},
        {"output-mime": "model/gltf-binary"},
        {"seed": "-1"},
        {"seed": str(run.MAX_SEED + 1)},
        {"duration-seconds": "0.5"},
        {"duration-seconds": "10.5"},
        {"duration-seconds": "nan"},
    ],
)
def test_arguments_outside_the_contract_are_refused(
    tmp_path: Path, override: dict[str, str]
) -> None:
    with pytest.raises(SystemExit):
        run._arguments(_argv(tmp_path, **override))


@pytest.mark.parametrize(
    "payload", [b"", b"   \n", b"\xff\xfe", b"walk\x00", b"a" * 4097]
)
def test_a_prompt_outside_the_declared_slot_is_refused(
    tmp_path: Path, payload: bytes
) -> None:
    _stage_inputs(tmp_path, payload)
    with pytest.raises(SystemExit):
        run._load_prompt(tmp_path)


def test_the_generator_command_uses_mounted_weights_and_offline_env() -> None:
    command = run.generation_command(
        Path("/s/prompt.txt"), frames=40, seed=3, output_npz=Path("/s/motion.npz")
    )
    assert command[command.index("--guidance-scale") + 1] == "7.5"
    assert command[command.index("--seed") + 1] == "3"
    assert command[command.index("--frames") + 1] == "40"
    assert command[command.index("--checkpoint") + 1].startswith("/models/motiongpt3/")
    assert command[command.index("--mot-gpt2-dir") + 1].startswith(
        "/models/motiongpt3/"
    )
    environment = run.generation_environment({"HOME": "/h"})
    assert environment["PYTHONPATH"] == str(run.SOURCE_ROOT)
    assert environment["HF_HUB_OFFLINE"] == "1"
    assert environment["TRANSFORMERS_OFFLINE"] == "1"


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_a_generator_past_the_deadline_is_killed_with_its_children(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    marker = tmp_path / "child.pid"
    child = (
        "import subprocess, sys, time\n"
        "grandchild = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
        f"open({str(marker)!r}, 'w').write(str(grandchild.pid))\n"
        "time.sleep(600)\n"
    )
    monkeypatch.setattr(run, "PUBLISH_RESERVE_SECONDS", 0)
    with pytest.raises(SystemExit, match="exceeded the job budget"):
        run.run_generation(
            [sys.executable, "-c", child],
            dict(os.environ),
            tmp_path,
            time.monotonic() + 3,
        )
    pid = int(marker.read_text())
    for _ in range(100):
        if not _alive(pid):
            break
        time.sleep(0.1)
    assert not _alive(pid)


# --- the job -------------------------------------------------------------------------


def _write_generated(command: list[str], *, frames: int) -> None:
    output_npz = Path(command[command.index("--output-npz") + 1])
    joints = _articulated_joints(frames=frames).astype(np.float32)
    features = np.zeros((frames, 263), dtype=np.float32)
    np.savez_compressed(
        output_npz,
        joints=joints,
        features=features,
        fps=np.array(exporter.FPS, dtype=np.int32),
        frames=np.array(frames, dtype=np.int32),
        seed=np.array(7, dtype=np.int64),
        prompt=np.array("walk forward"),
    )


def _job(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, frames: int | None = None
) -> Path:
    inputs = tmp_path / "inputs"
    _stage_inputs(inputs, FIXTURE.read_bytes())
    outputs = tmp_path / "outputs"
    for name in ("tmp", "cache"):
        (outputs / name).mkdir(parents=True)
    (outputs / "cache/model.bin").write_bytes(b"kept")
    monkeypatch.setenv("TMPDIR", str(outputs / "tmp"))
    monkeypatch.setenv("VONK_JOB_TIMEOUT_SECONDS", "60")
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.setattr(run, "INPUT_ROOT", inputs)
    monkeypatch.setattr(run, "check_model_files", lambda *_: None)
    expected = run.expected_frames(2.0)

    def generate(command: list[str], *_: object) -> None:
        _write_generated(command, frames=expected if frames is None else frames)

    monkeypatch.setattr(run, "run_generation", generate)
    return outputs


def test_the_job_publishes_one_zip_the_sweep_accepts_and_no_scratch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    outputs = _job(monkeypatch, tmp_path)
    run.main(_argv(outputs))
    assert sorted(path.name for path in outputs.iterdir()) == [
        "cache",
        "motion.zip",
        "tmp",
    ]
    assert list((outputs / "tmp").iterdir()) == []
    assert (outputs / "cache/model.bin").read_bytes() == b"kept"
    archive = outputs / "motion.zip"
    with zipfile.ZipFile(archive) as opened:
        assert opened.namelist() == ["motion.bvh", "motion.npz"]
        assert {info.date_time for info in opened.infolist()} == {run.ZIP_TIMESTAMP}
        assert opened.read("motion.bvh").startswith(b"HIERARCHY")
    definition = Definitions.load().artifact(f"vonk-forge/{SLUG}")
    assert definition is not None
    verdict = evaluate(
        definition["assertions"],
        [Output(archive.name, "application/zip", archive.read_bytes())],
    )
    assert verdict == {}


def test_the_zip_bytes_depend_only_on_the_members(tmp_path: Path) -> None:
    first, second = tmp_path / "a", tmp_path / "b"
    names = {}
    for directory, stamp in ((first, 1_000_000_000), (second, 1_500_000_000)):
        directory.mkdir()
        for member in run.MEMBERS:
            (directory / member).write_bytes(member.encode())
            os.utime(directory / member, (stamp, stamp))
        names[directory] = {member: directory / member for member in run.MEMBERS}
    one = run.publish(names[first], first, first).read_bytes()
    two = run.publish(names[second], second, second).read_bytes()
    assert one == two


def test_a_generation_off_the_contract_publishes_nothing_and_keeps_the_runtime_dirs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    outputs = _job(monkeypatch, tmp_path, frames=5)
    with pytest.raises(SystemExit, match="expected"):
        run.main(_argv(outputs))
    assert sorted(path.name for path in outputs.iterdir()) == ["cache", "tmp"]
    assert list((outputs / "tmp").iterdir()) == []
    monkeypatch.setattr(run, "run_generation", lambda *_: None)
    with pytest.raises(SystemExit, match="did not write"):
        run.main(_argv(outputs))
    assert sorted(path.name for path in outputs.iterdir()) == ["cache", "tmp"]
