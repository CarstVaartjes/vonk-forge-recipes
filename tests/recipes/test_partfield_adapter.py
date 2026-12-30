"""PartField adapter behaviour without GPU, weights or upstream source."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import pickle
import pickletools
import sys
import tempfile
import types
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import trimesh
from repo_root import ROOT

from recipe_tooling.qualification import documents
from spark_sweep.definitions import Definitions
from spark_sweep.job_assertions import Output, evaluate
from vonk_forge_contracts.recipe import RecipeJobSettings

ADAPTER = ROOT / "adapters/three-d/partfield"
SLUG = "partfield-pytorch-single"
FIXTURE = (ROOT / "qualification/fixtures/tiny.glb").read_bytes()
EXPECTED_BOUNDS = [0.0, -8.0, -3.0, 10.0, 2.0, 7.0]
MEDIA_TYPES = {
    ".glb": "model/gltf-binary",
    ".obj": "model/obj",
    ".ply": "model/ply",
}


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


sys.path.insert(0, str(ADAPTER))
run = _load("partfield_run", ADAPTER / "run.py")


def _stage(root: Path, name: str, payload: bytes, slot: str = "mesh") -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / name).write_bytes(payload)
    entry = {
        "slot": slot,
        "name": name,
        "media_type": MEDIA_TYPES[Path(name).suffix],
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    manifest = {"schema_version": 1, "total_bytes": len(payload), "files": [entry]}
    (root / "manifest.json").write_text(json.dumps(manifest))


def _argv(outputs: Path, **overrides: str) -> list[str]:
    values = {
        "entrypoint": run.ENTRYPOINT,
        "num-clusters": "4",
        "clustering": "agglomerative",
        "seed": "2",
        "output-dir": str(outputs),
        **overrides,
    }
    return [f"--{name}={value}" for name, value in values.items()]


def _moved_cube(suffix: str) -> bytes:
    box = trimesh.creation.box(extents=(10.0, 10.0, 10.0))
    box.apply_translation((5.0, -3.0, 2.0))
    exported: Any = box.export(file_type=suffix.lstrip("."))
    return exported if isinstance(exported, bytes) else exported.encode()


def test_the_recipe_knobs_are_the_arguments_the_adapter_parses() -> None:
    recipe = documents.recipe(SLUG)
    assert isinstance(recipe.settings, RecipeJobSettings)
    arguments = {item.name: item for item in recipe.runtime.arguments}
    knobs = recipe.settings.knobs
    assert set(arguments) == {"entrypoint", *knobs}
    assert arguments["entrypoint"].value == run.ENTRYPOINT
    assert all(arguments[name].setting == name for name in knobs)
    assert (knobs["num-clusters"].minimum, knobs["num-clusters"].maximum) == (
        run.MIN_CLUSTERS,
        run.MAX_CLUSTERS,
    )
    assert tuple(knobs["clustering"].allowed_values or ()) == run.CLUSTERING_METHODS
    assert knobs["seed"].maximum == run.MAX_SEED
    argv = [f"--{name}={knob.value}" for name, knob in knobs.items()]
    args = run._arguments(
        [
            f"--entrypoint={run.ENTRYPOINT}",
            *argv,
            "--output-dir=/outputs",
        ]
    )
    assert args.num_clusters == 8
    assert args.clustering == "agglomerative"
    assert args.seed == 0


def test_the_checkpoint_the_adapter_reads_is_a_mounted_model_file() -> None:
    mounted: set[Path] = set()
    for selection in documents.recipe(SLUG).models:
        paths = {
            item.id: item.path for item in documents.model(selection.model.slug).files
        }
        for item in selection.files:
            mounted.add(Path(item.mount.target) / paths[item.file_id])
    assert run.CHECKPOINT in mounted


def test_the_qualification_fixture_is_a_valid_input(tmp_path: Path) -> None:
    _stage(tmp_path, "tiny.glb", FIXTURE)
    source = run.load_mesh(tmp_path)
    assert source.faces == 12


@pytest.mark.parametrize("suffix", [".glb", ".obj", ".ply"])
def test_each_declared_mesh_format_loads(tmp_path: Path, suffix: str) -> None:
    _stage(tmp_path, f"cube{suffix}", _moved_cube(suffix))
    source = run.load_mesh(tmp_path)
    assert source.faces == 12


def test_a_mesh_without_faces_or_an_undeclared_file_is_refused(tmp_path: Path) -> None:
    cloud = trimesh.PointCloud(np.random.default_rng(0).random((50, 3)))
    payload: Any = cloud.export(file_type="ply")
    _stage(tmp_path / "cloud", "cloud.ply", payload)
    with pytest.raises(SystemExit, match="not a triangle mesh|could not be loaded"):
        run.load_mesh(tmp_path / "cloud")
    _stage(tmp_path / "extra", "tiny.glb", FIXTURE)
    (tmp_path / "extra" / "other.glb").write_bytes(FIXTURE)
    with pytest.raises(SystemExit, match="do not match"):
        run.load_mesh(tmp_path / "extra")


@pytest.mark.parametrize(
    "override",
    [
        {"entrypoint": "/other.py"},
        {"num-clusters": "1"},
        {"num-clusters": "65"},
        {"clustering": "dbscan"},
        {"seed": "-1"},
        {"seed": str(2**31)},
    ],
)
def test_arguments_outside_the_contract_are_refused(
    tmp_path: Path, override: dict[str, str]
) -> None:
    with pytest.raises(SystemExit):
        run._arguments(_argv(tmp_path, **override))


def test_command_carries_arguments_and_pythonpath(tmp_path: Path) -> None:
    _stage(tmp_path / "in", "tiny.glb", FIXTURE)
    mesh = run.load_mesh(tmp_path / "in")
    args = run._arguments(
        _argv(tmp_path, **{"clustering": "kmeans", "num-clusters": "6"})
    )
    command = run.generation_command(mesh, args, output=tmp_path / "o.npz")
    assert command[command.index("--num-clusters") + 1] == "6"
    assert command[command.index("--clustering") + 1] == "kmeans"
    assert command[command.index("--seed") + 1] == "2"
    assert command[command.index("--checkpoint") + 1] == str(run.CHECKPOINT)
    assert run.generation_environment({"HOME": "/h"})["PYTHONPATH"] == str(
        run.SOURCE_ROOT
    )


def _job(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, written: bool = True
) -> Path:
    _stage(tmp_path / "inputs", "cube.glb", _moved_cube(".glb"))
    outputs = tmp_path / "outputs"
    for name in ("tmp", "cache"):
        (outputs / name).mkdir(parents=True)
    monkeypatch.setenv("TMPDIR", str(outputs / "tmp"))
    monkeypatch.setenv("VONK_JOB_TIMEOUT_SECONDS", "120")
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.setattr(run, "INPUT_ROOT", tmp_path / "inputs")
    monkeypatch.setattr(run, "check_model_files", lambda *_: None)

    def generate(command: list[str], *_: object) -> None:
        if not written:
            return
        box = trimesh.creation.box(extents=(10.0, 10.0, 10.0))
        box.apply_translation((5.0, -3.0, 2.0))
        # Assign 4 repeating cluster labels (with non-contiguous ids to verify relabelling).
        labels = np.array([10, 20, 30, 40] * 3, dtype=np.int32)
        np.savez(
            Path(command[command.index("--output") + 1]),
            vertices=box.vertices,
            faces=box.faces,
            labels=labels,
        )

    monkeypatch.setattr(run, "run_generation", generate)
    return outputs


def test_the_job_publishes_segmented_glb_and_labels_json_and_sweep_accepts_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    outputs = _job(monkeypatch, tmp_path)
    run.main(_argv(outputs))
    assert sorted(path.name for path in outputs.iterdir()) == [
        "cache",
        "labels.json",
        "segmented.glb",
        "tmp",
    ]
    assert list((outputs / "tmp").iterdir()) == []
    produced = trimesh.load(outputs / "segmented.glb", force="mesh")
    assert isinstance(produced, trimesh.Trimesh)
    assert produced.bounds.ravel().tolist() == pytest.approx(EXPECTED_BOUNDS, abs=1e-5)
    assert len(produced.faces) == 12
    labels_doc = json.loads((outputs / "labels.json").read_text(encoding="utf-8"))
    assert labels_doc["schema_version"] == 1
    assert labels_doc["method"] == "agglomerative"
    assert labels_doc["requested_clusters"] == 4
    assert labels_doc["cluster_count"] == 4
    assert labels_doc["face_count"] == 12
    assert labels_doc["face_labels"] == [0, 1, 2, 3] * 3
    assert len(labels_doc["palette"]) == 4

    definition = Definitions.load().artifact(f"vonk-forge/{SLUG}")
    assert definition is not None
    verdict = evaluate(
        definition["assertions"],
        [
            Output(
                "labels.json",
                "application/json",
                (outputs / "labels.json").read_bytes(),
            ),
            Output(
                "segmented.glb",
                "model/gltf-binary",
                (outputs / "segmented.glb").read_bytes(),
            ),
        ],
    )
    assert verdict == {}


def test_mismatched_labels_or_missing_output_publishes_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    outputs_missing = _job(monkeypatch, tmp_path / "missing", written=False)
    with pytest.raises(SystemExit, match="did not write"):
        run.main(_argv(outputs_missing))
    assert sorted(path.name for path in outputs_missing.iterdir()) == ["cache", "tmp"]

    outputs_bad = _job(monkeypatch, tmp_path / "bad")

    def generate_bad(command: list[str], *_: object) -> None:
        box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
        np.savez(
            Path(command[command.index("--output") + 1]),
            vertices=box.vertices,
            faces=box.faces,
            labels=np.zeros(3, dtype=np.int32),
        )

    monkeypatch.setattr(run, "run_generation", generate_bad)
    with pytest.raises(SystemExit, match="label count"):
        run.main(_argv(outputs_bad))
    assert sorted(path.name for path in outputs_bad.iterdir()) == ["cache", "tmp"]


def _load_worker_for_adjacency(
    monkeypatch: pytest.MonkeyPatch, captured: dict[str, Any]
) -> Any:
    """Import ``worker.py`` without GPU/ML wheels using tiny exact sparse/KNN stubs."""

    class _FakeSparse:
        def __init__(self, arg: Any, shape: tuple[int, int]) -> None:
            self.shape = shape
            self.mat = np.zeros(shape, dtype=np.float64)
            if isinstance(arg, tuple) and len(arg) == 2 and isinstance(arg[1], tuple):
                data, (rows, cols) = arg
                for d, r, c in zip(data, rows, cols, strict=True):
                    self.mat[r, c] += d
            self.row: np.ndarray = np.array([], dtype=np.int64)
            self.col: np.ndarray = np.array([], dtype=np.int64)

        def tocsr(self) -> _FakeSparse:
            return self

        def tocoo(self) -> _FakeSparse:
            rr, cc = np.nonzero(self.mat)
            self.row, self.col = rr, cc
            return self

        def __add__(self, other: _FakeSparse) -> _FakeSparse:
            out = _FakeSparse((0, 0), self.shape)
            out.mat = self.mat + other.mat
            return out

    def _connected_components(csgraph: _FakeSparse, directed: bool = False) -> Any:
        n = csgraph.shape[0]
        labels = np.full(n, -1, dtype=np.int64)
        comp = 0
        for start in range(n):
            if labels[start] != -1:
                continue
            stack = [start]
            labels[start] = comp
            while stack:
                node = stack.pop()
                for nxt in np.flatnonzero(csgraph.mat[node] != 0):
                    if labels[nxt] == -1:
                        labels[nxt] = comp
                        stack.append(int(nxt))
            comp += 1
        return comp, labels

    def _mst(graph: _FakeSparse) -> _FakeSparse:
        n = graph.shape[0]
        out = _FakeSparse((0, 0), (n, n))
        visited = {0}
        while len(visited) < n:
            best: tuple[float, int, int] | None = None
            for u in visited:
                for v in range(n):
                    w = graph.mat[u, v]
                    if v not in visited and w > 0 and (best is None or w < best[0]):
                        best = (float(w), u, v)
            assert best is not None
            _, u, v = best
            out.mat[u, v] = best[0]
            visited.add(v)
        return out

    class _FakeNearestNeighbors:
        def __init__(self, n_neighbors: int) -> None:
            self.n_neighbors = n_neighbors
            self.pts = np.zeros((0, 3))

        def fit(self, pts: np.ndarray) -> _FakeNearestNeighbors:
            self.pts = pts.copy()
            captured["centroids"] = pts.copy()
            return self

        def kneighbors(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            diff = pts[:, None, :] - pts[None, :, :]
            dists = np.linalg.norm(diff, axis=-1)
            order = np.argsort(dists, axis=-1)[:, : self.n_neighbors]
            sorted_d = np.take_along_axis(dists, order, axis=-1)
            return sorted_d, order

    class _FakeTensor:
        pass

    class _FakeModule:
        pass

    def _mod(name: str, **attrs: Any) -> types.ModuleType:
        module = types.ModuleType(name)
        vars(module).update(attrs)
        return module

    torch_nn = _mod("torch.nn", Module=_FakeModule)
    stubs = {
        "torch": _mod("torch", Tensor=_FakeTensor, nn=torch_nn),
        "torch.nn": torch_nn,
        "scipy": _mod("scipy"),
        "scipy.sparse": _mod(
            "scipy.sparse", coo_matrix=_FakeSparse, csr_matrix=_FakeSparse
        ),
        "scipy.sparse.csgraph": _mod(
            "scipy.sparse.csgraph",
            connected_components=_connected_components,
            minimum_spanning_tree=_mst,
        ),
        "sklearn": _mod("sklearn"),
        "sklearn.cluster": _mod(
            "sklearn.cluster", AgglomerativeClustering=object, KMeans=object
        ),
        "sklearn.neighbors": _mod(
            "sklearn.neighbors", NearestNeighbors=_FakeNearestNeighbors
        ),
        "yacs": _mod("yacs"),
        "yacs.config": _mod("yacs.config", CfgNode=dict),
        "partfield": _mod("partfield"),
        "partfield.model": _mod("partfield.model"),
        "partfield.model.model_utils": _mod(
            "partfield.model.model_utils", VanillaMLP=object
        ),
        "partfield.model.PVCNN": _mod("partfield.model.PVCNN"),
        "partfield.model.PVCNN.encoder_pc": _mod(
            "partfield.model.PVCNN.encoder_pc",
            TriPlanePC2Encoder=object,
            sample_triplane_feat=object,
        ),
        "partfield.model.triplane": _mod(
            "partfield.model.triplane", TriplaneTransformer=object
        ),
    }
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    return _load("partfield_worker_adj_test", ADAPTER / "worker.py")


def test_build_face_adjacency_bridges_disconnected_components(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    worker = _load_worker_for_adjacency(monkeypatch, captured)
    assert not hasattr(worker, "TAB20_RGB")

    # Component 0: two edge-sharing triangles near x=0 (faces 0, 1).
    # Component 1: isolated triangle near x=10 (face 2).
    # Component 2: isolated triangle near x=12 (face 3).
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [10.0, 0.0, 0.0],
            [11.0, 0.0, 0.0],
            [10.0, 1.0, 0.0],
            [12.0, 0.0, 0.0],
            [13.0, 0.0, 0.0],
            [12.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [1, 3, 2],
            [4, 5, 6],
            [7, 8, 9],
        ],
        dtype=np.int64,
    )
    adj = worker.build_face_adjacency(faces, vertices)
    # Exact component centroids (comp 0 averages faces 0 & 1).
    expected_centroids = np.array(
        [
            vertices[[0, 1, 2, 1, 3, 2]].mean(axis=0),
            vertices[[4, 5, 6]].mean(axis=0),
            vertices[[7, 8, 9]].mean(axis=0),
        ]
    )
    assert captured["centroids"] == pytest.approx(expected_centroids)
    # Shared edge between faces 0 and 1 plus symmetric MST bridges (0<->2 and 2<->3).
    assert np.array_equal(adj.mat, adj.mat.T)
    assert adj.mat[0, 1] == 1
    assert adj.mat[0, 2] == 1
    assert adj.mat[2, 3] == 1
    # All 4 faces form a single connected component.
    n_comp, _ = sys.modules["scipy.sparse.csgraph"].connected_components(
        csgraph=adj, directed=False
    )
    assert n_comp == 1


def _weights_only_unpickle(data: bytes, safe_globals: list[tuple[Any, str]]) -> Any:
    """Minimal replay of PyTorch WeightsUnpickler checks for CfgNode protocol-2 pickles."""
    allowed: dict[str, Any] = {
        "builtins.set": set,
        **{name: obj for obj, name in safe_globals},
    }
    allowed_values = set(allowed.values())
    stack: list[Any] = []
    metastack: list[list[Any]] = []
    memo: dict[int, Any] = {}
    mark: Any = object()
    for opcode, arg, _ in pickletools.genops(data):
        name = opcode.name
        if name == "PROTO":
            continue
        if name == "GLOBAL":
            assert isinstance(arg, str)
            module, attr = arg.split(" ", 1)
            if module == "__builtin__":
                module = "builtins"
            full_path = f"{module}.{attr}"
            if full_path not in allowed:
                raise pickle.UnpicklingError(f"Unsupported global: {full_path}")
            stack.append(allowed[full_path])
        elif name == "BINPUT":
            assert isinstance(arg, int)
            memo[arg] = stack[-1]
        elif name == "BINGET":
            assert isinstance(arg, int)
            stack.append(memo[arg])
        elif name == "TUPLE1":
            stack[-1] = (stack[-1],)
        elif name == "EMPTY_TUPLE":
            stack.append(())
        elif name == "EMPTY_DICT":
            stack.append({})
        elif name == "EMPTY_LIST":
            stack.append([])
        elif name == "MARK":
            metastack.append(stack)
            stack = [mark]
        elif name == "NEWOBJ":
            args = stack.pop()
            cls = stack.pop()
            assert cls in allowed_values
            stack.append(cls.__new__(cls, *args))
        elif name == "REDUCE":
            args = stack.pop()
            func: Any = stack[-1]
            assert func in allowed_values
            stack[-1] = func(*args)
        elif name in {"BINUNICODE", "BININT1"}:
            stack.append(arg)
        elif name == "NEWFALSE":
            stack.append(False)
        elif name == "SETITEM":
            val = stack.pop()
            key = stack.pop()
            target: Any = stack[-1]
            if type(target) not in (dict, OrderedDict, Counter):
                raise pickle.UnpicklingError(
                    f"Can only SETITEM for dict, collections.OrderedDict, "
                    f"collections.Counter, but got {type(target)}"
                )
            target[key] = val
        elif name == "SETITEMS":
            items = stack[1:]
            stack = metastack.pop()
            target: Any = stack[-1]
            if type(target) not in (dict, OrderedDict, Counter):
                raise pickle.UnpicklingError(
                    f"Can only SETITEMS for dict, collections.OrderedDict, "
                    f"collections.Counter, but got {type(target)}"
                )
            for idx in range(0, len(items), 2):
                target[items[idx]] = items[idx + 1]
        elif name == "BUILD":
            state = stack.pop()
            inst: Any = stack[-1]
            if type(inst) is OrderedDict:
                inst.__dict__.update(state)
            elif hasattr(inst, "__setstate__"):
                inst.__setstate__(state)
            elif state:
                inst.__dict__.update(state)
        elif name == "STOP":
            return stack.pop()
        else:
            raise AssertionError(f"unexpected pickle opcode: {name} ({arg!r})")
    raise AssertionError("pickle stream ended without STOP")


def test_checkpoint_globals_accepts_cfgnode_setitems_and_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _load_worker_for_adjacency(monkeypatch, {})

    class CfgNode(dict[str, Any]):
        def __init__(self, init_dict: dict[str, Any] | None = None) -> None:
            super().__init__(init_dict or {})
            self.__dict__["__immutable__"] = False
            self.__dict__["__deprecated_keys__"] = set()
            self.__dict__["__renamed_keys__"] = {}
            self.__dict__["__new_allowed__"] = False

    CfgNode.__module__ = "yacs.config"
    CfgNode.__qualname__ = "CfgNode"
    # Mirror real pickle.dumps output by registering under yacs.config.CfgNode temporarily.
    monkeypatch.setattr(sys.modules["yacs.config"], "CfgNode", CfgNode)
    payload = CfgNode({"a": 1, "nested": CfgNode({"b": 2, "c": 3})})
    raw = pickle.dumps(payload, protocol=2)

    loaded = _weights_only_unpickle(raw, worker.CHECKPOINT_GLOBALS)
    assert type(loaded) in (dict, OrderedDict, Counter)
    assert dict(loaded) == {"a": 1, "nested": {"b": 2, "c": 3}}
    assert loaded.__dict__["__immutable__"] is False

    # Guard against regressing to either a dict subclass (SETITEMS error) or bare dict (BUILD error).
    class _SubDict(dict[str, Any]):
        pass

    with pytest.raises(pickle.UnpicklingError, match="Can only SETITEMS"):
        _weights_only_unpickle(raw, [(_SubDict, "yacs.config.CfgNode")])
    with pytest.raises(AttributeError, match="__dict__"):
        _weights_only_unpickle(raw, [(dict, "yacs.config.CfgNode")])
