"""The tonyd2wild Qwen3.8 Flash Next image runs the CUDA 13 build of upstream's vLLM.

The CUDA 12.9 build of the same commit carries its SM12x kernels as sm_120a only,
which GB10 (sm_121) cannot load ("no kernel image is available"). The adapter's
build-time scan rejects such a fatbin; the entry flags below are the ones measured
in vLLM's 8a728663 cu129 (sm_120a: 0x1100011) and CUDA 13 (sm_120f: 0x1208011)
aarch64 wheels.
"""

from __future__ import annotations

import importlib.util
import struct

from repo_root import ROOT

ADAPTER = ROOT / "adapters/qwen/flash-next-tonyd2wild-vllm"
spec = importlib.util.spec_from_file_location(
    "verify_runtime", ADAPTER / "verify-runtime.py"
)
assert spec
assert spec.loader
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)

PLAIN = 0x1000011
SM120A = 0x1100011
SM120F = 0x1208011


def fatbin(*entries: tuple[int, int, int]) -> bytes:
    body = b""
    for kind, sm, flags in entries:
        header = struct.pack("<HHIQ", kind, 0x101, 64, 8)
        header += struct.pack("<IIHHI", 0, 0, 8, 1, sm)
        header += struct.pack("<IIQQQ", 0, 0, flags, 0, 8)
        body += header + b"\0" * 8
    return struct.pack("<IHHQ", 0xBA55ED50, 1, 16, len(body)) + body


def test_header_layout_matches_measured_wheel_entries() -> None:
    assert verify.fatbin_entries(fatbin((2, 120, SM120A), (1, 80, 0x11)), 0) == [
        (2, 120, SM120A),
        (1, 80, 0x11),
    ]


def test_sm120a_only_fatbin_is_stranded_on_gb10() -> None:
    data = b"pad" + fatbin((2, 90, 0x100011), (2, 120, SM120A))
    assert verify.stranded_fatbins(data) == [3]


def test_cuda12_plain_sm120_and_arch_specific_ptx_are_stranded() -> None:
    assert verify.stranded_fatbins(
        fatbin((2, 80, 0x11), (2, 120, SM120A), (1, 120, SM120A))
    )
    assert verify.stranded_fatbins(fatbin((2, 100, SM120A), (2, 120, SM120A)))


def test_family_plain_sm121_and_ptx_images_load_on_gb10() -> None:
    for entries in (
        ((2, 120, SM120F),),
        ((2, 120, PLAIN),),
        ((2, 121, SM120A),),
        ((2, 120, SM120A), (1, 120, 0x1000011)),
        ((2, 90, 0x100011), (2, 120, SM120A), (2, 120, SM120F)),
    ):
        assert verify.stranded_fatbins(fatbin(*entries)) == [], entries


def test_family_ptx_only_loads_inside_its_family() -> None:
    assert verify.stranded_fatbins(fatbin((1, 100, 0x1200011), (2, 120, SM120A)))
    assert not verify.stranded_fatbins(fatbin((1, 120, 0x1200011), (2, 120, SM120A)))


def test_libraries_without_sm12x_code_are_not_judged() -> None:
    assert verify.stranded_fatbins(fatbin((2, 90, 0x100011), (2, 100, SM120A))) == []
    assert verify.stranded_fatbins(b"no fatbin here") == []


def test_every_fatbin_in_a_library_is_checked() -> None:
    data = fatbin((2, 120, SM120F)) + b"\0" * 5 + fatbin((2, 120, SM120A))
    assert verify.stranded_fatbins(data) == [len(fatbin((2, 120, SM120F))) + 5]
