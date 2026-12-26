"""An adapter line that hands NCCL's "=" selector to another variable fails; strips and forwards pass."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from recipe_tooling.checks import nccl_selector_copy as guard


@pytest.mark.parametrize(
    "code",
    [
        'os.environ[name] = os.environ["NCCL_SOCKET_IFNAME"]',
        'os.environ["B12X_ROCE_HCA"] = os.environ["NCCL_IB_HCA"]',
        'os.environ.setdefault("GLOO_SOCKET_IFNAME", os.environ.get("NCCL_SOCKET_IFNAME", ""))',
        '    "OMPI_MCA_btl_tcp_if_include": environ["NCCL_SOCKET_IFNAME"],',
        "export UCX_NET_DEVICES=$NCCL_SOCKET_IFNAME",
        'export iface="${NCCL_SOCKET_IFNAME}"',
        '  -e MN_IF_NAME="${NCCL_SOCKET_IFNAME:-}" \\',
        "TF_ROCE_HCA=${NCCL_IB_HCA:?unset} exec engine",
        'env["UCX_NET_DEVICES"] = env["NCCL_SOCKET_IFNAME"]',
        'child_env["UCX_NET_DEVICES"] = os.environ["NCCL_SOCKET_IFNAME"]',
        'export UCX_NET_DEVICES="${UCX_NET_DEVICES:-${NCCL_SOCKET_IFNAME}}"',
        "UCX_NET_DEVICES=${UCX_NET_DEVICES:-$NCCL_SOCKET_IFNAME}",
        'mpirun --mca btl_tcp_if_include "$NCCL_SOCKET_IFNAME" engine',
        'command += ["--iface", os.environ["NCCL_SOCKET_IFNAME"]]',
        'engine --iface="$NCCL_SOCKET_IFNAME"',
    ],
)
def test_the_raw_selector_in_another_variable_is_a_hit(code: str) -> None:
    assert guard.scan(code + "\n", {1}) == [1]


@pytest.mark.parametrize(
    "code",
    [
        'os.environ["B12X_ROCE_HCA"] = os.environ["NCCL_IB_HCA"].lstrip("=")',
        '"FABRIC_INTERFACE": environ["NCCL_SOCKET_IFNAME"].lstrip("="),',
        "export TF_ROCE_HCA=${NCCL_IB_HCA#=}",
        "hca=${NCCL_IB_HCA:?dsgb10-launch: NCCL_IB_HCA is not set}",
        'rails = environ.get("NCCL_IB_HCA", "")',
        "  -e NCCL_SOCKET_IFNAME=$NCCL_SOCKET_IFNAME \\",
        '    "NCCL_IB_HCA": environ["NCCL_IB_HCA"],',
        'if not os.environ.get("NCCL_SOCKET_IFNAME"):',
        'echo "fabric $NCCL_SOCKET_IFNAME"',
        "# export UCX_NET_DEVICES=$NCCL_SOCKET_IFNAME",
        'env["UCX_NET_DEVICES"] = env["NCCL_SOCKET_IFNAME"].lstrip("=")',
        'env["NCCL_SOCKET_IFNAME"] = os.environ["NCCL_SOCKET_IFNAME"]',
        'engine --iface "${NCCL_SOCKET_IFNAME#=}"',
        'command += ["--iface", os.environ["NCCL_SOCKET_IFNAME"].lstrip("=")]',
        "docker run --env NCCL_IB_HCA=$NCCL_IB_HCA image",
    ],
)
def test_strips_forwards_locals_and_reads_pass(code: str) -> None:
    assert guard.scan(code + "\n", {1}) == []


def test_only_added_lines_of_our_adapter_code_are_judged(tmp_path: Path) -> None:
    adapter = tmp_path / "adapters/a/b"
    adapter.mkdir(parents=True)
    manifest = {
        "source": {"repo": "creator/kit", "commit": "a" * 40},
        "ours": ["serve"],
    }
    (adapter / "vendored-upstream.json").write_text(json.dumps(manifest))
    line = "export UCX_NET_DEVICES=$NCCL_SOCKET_IFNAME\n"
    (adapter / "serve").write_text(line + line)
    (adapter / "launch.sh").write_text(line)
    (adapter / "NOTES.md").write_text(line)
    diff = "".join(
        f"+++ b/adapters/a/b/{name}\n@@ -0,0 +{start} @@\n+{line}"
        for name, start in (("serve", 2), ("launch.sh", 1), ("NOTES.md", 1))
    )
    problems = guard.check(tmp_path, diff)
    assert [p.split(":")[:2] for p in problems] == [["adapters/a/b/serve", "2"]]
