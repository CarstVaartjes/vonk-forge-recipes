"""Runtime HTTPS adapters must refresh and verify both Python trust stores."""

from __future__ import annotations

import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from repo_root import ROOT

ADAPTERS = (
    "deepseek/mia-vllm-vision",
    "deepseek/sfxnz-vllm-vision-dual",
    "qwen/drowzeys-aday777-single",
)


def run_guard(
    *,
    version: str = "2026.10.19",
    system_root: str = "unaffected root",
    certifi_root: str = "unaffected root",
    empty: bool = False,
) -> None:
    def context(*, cafile: str | None = None) -> SimpleNamespace:
        name = certifi_root if cafile else system_root
        roots = [] if empty else [{"subject": ((("commonName", name),),)}]
        return SimpleNamespace(get_ca_certs=lambda: roots)

    with patch.dict(
        sys.modules,
        {
            "certifi": SimpleNamespace(
                __version__=version, where=lambda: "certifi.pem"
            ),
            "ssl": SimpleNamespace(create_default_context=context),
        },
    ):
        runpy.run_path(str(ROOT / "adapters" / ADAPTERS[0] / "verify-runtime-tls.py"))


def test_guard_copies_agree_and_accept_unaffected_roots() -> None:
    assert (
        len(
            {
                (ROOT / "adapters" / adapter / "verify-runtime-tls.py").read_bytes()
                for adapter in ADAPTERS
            }
        )
        == 1
    )
    run_guard(system_root="emSign ECC Root CA - C3", certifi_root="emSign Root CA - G1")


def test_guard_rejects_old_certifi() -> None:
    with pytest.raises(AssertionError, match="2026.10.18"):
        run_guard(version="2026.10.18")


@pytest.mark.parametrize("store", ["system_root", "certifi_root"])
def test_guard_rejects_compromised_root_in_either_store(store: str) -> None:
    with pytest.raises(AssertionError, match="compromised emSign root"):
        run_guard(
            system_root="emSign ECC Root CA - G3"
            if store == "system_root"
            else "unaffected root",
            certifi_root="emSign ECC Root CA - G3"
            if store == "certifi_root"
            else "unaffected root",
        )


def test_guard_rejects_empty_store() -> None:
    with pytest.raises(AssertionError, match="empty runtime CA store"):
        run_guard(empty=True)
