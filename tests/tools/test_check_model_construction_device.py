"""New adapter runtime code may not build models eagerly on CPU or pin them to CUDA."""

from __future__ import annotations

from pathlib import Path

from added_diff import added_diff

from recipe_tooling.checks import model_construction_device as guard

EXISTING = "pipe = load(low_cpu_mem_usage=False)\n"
CPU_BUILD = 'with init_weights_on_device(device=torch.device("cpu")):\n'


def _change(
    root: Path, files: dict[str, str], *, old_lines: dict[str, int] | None = None
) -> list[str]:
    """What the guard finds when each file is new after its first ``old_lines`` lines."""
    adapter = "adapters/video/demo"
    changed = {f"{adapter}/{name}": text for name, text in files.items()}
    for name, text in changed.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    skipped = {f"{adapter}/{name}": count for name, count in (old_lines or {}).items()}
    diff = added_diff(changed, old_lines=skipped)
    return [finding.message() for finding in guard.violations(root, diff)]


def _lines(problems: list[str]) -> list[str]:
    return [problem.split(": ")[0] for problem in problems]


def test_existing_lines_pass_and_new_eager_construction_fails(tmp_path) -> None:
    problems = _change(
        tmp_path,
        {
            "run.py": EXISTING + "x = 1\n",
            "load.py": "m = Model.from_pretrained(p, low_cpu_mem_usage=False)\n"
            + CPU_BUILD
            + "    model = Model()\n"
            + "with init_weights_on_device('cpu'):\n"
            + "    model = Model()\n"
            + "with init_weights_on_device(device=torch.device('meta')):\n"
            + "    model = Model()\n",
        },
        old_lines={"run.py": 1},
    )
    assert _lines(problems) == [
        "adapters/video/demo/load.py:1",
        "adapters/video/demo/load.py:2",
        "adapters/video/demo/load.py:4",
    ]


def test_cuda_device_only_inside_a_model_constructor(tmp_path) -> None:
    problems = _change(
        tmp_path,
        {
            "model.py": (
                "class Encoder(nn.Module):\n"
                "    def __init__(self):\n"
                "        self.attn = nn.MultiheadAttention(8, 2, device='cuda')\n"
                "        self.proj = nn.Linear(4, 4, device=torch.device('cuda'))\n"
                '        self.where = torch.device(type="cuda", index=0)\n'
                "        self.cpu = torch.device('cpu')\n"
                "class Runner:\n"
                "    def __init__(self):\n"
                '        self.flag = torch.zeros((1,), device="cuda")\n'
                "def run(model):\n"
                '    return model.to(device="cuda")\n'
            )
        },
    )
    assert _lines(problems) == [
        "adapters/video/demo/model.py:3",
        "adapters/video/demo/model.py:4",
        "adapters/video/demo/model.py:5",
    ]


def test_comment_only_edit_passes(tmp_path) -> None:
    edit = EXISTING + "# keep low_cpu_mem_usage=False until TorchAo loads on meta\n"
    assert _change(tmp_path, {"run.py": edit}, old_lines={"run.py": 1}) == []


def test_patch_script_text_is_out_of_scope(tmp_path) -> None:
    # Upstream source a patch inserts is text here; the adapter's own
    # patched-source behaviour test covers it.
    pin = "replace_once(dit, 'rotary,', \"rotary, device='cuda',\")\n" + (
        "replace_once(mm, 'meta', 'init_weights_on_device(device=torch.device(\"cpu\"))')\n"
    )
    assert _change(tmp_path, {"patch-upstream.py": pin}) == []


def test_vendored_and_verbatim_creator_files_are_not_checked(tmp_path) -> None:
    manifest = '{"source": {"repo": "o/r", "commit": "c"}, "ours": ["job.py", "ours/"]}'
    problems = _change(
        tmp_path,
        {
            "vendor/upstream.py": CPU_BUILD + "    m()\n",
            "vendored-upstream.json": manifest,
            "creator.py": CPU_BUILD + "    m()\n",
            "job.py": CPU_BUILD + "    m()\n",
            "ours/load.py": CPU_BUILD + "    m()\n",
        },
    )
    assert _lines(problems) == [
        "adapters/video/demo/job.py:1",
        "adapters/video/demo/ours/load.py:1",
    ]


def test_main_reports_failure(tmp_path, capsys) -> None:
    name = "adapters/video/demo/load.py"
    text = CPU_BUILD + "    model = Model()\n"
    _change(tmp_path, {"load.py": text})
    diff = tmp_path / "added.diff"
    diff.write_text(added_diff({name: text}))
    assert guard.main(["--root", str(tmp_path), "--diff", str(diff)]) == 1
    assert f"{name}:1" in capsys.readouterr().err
