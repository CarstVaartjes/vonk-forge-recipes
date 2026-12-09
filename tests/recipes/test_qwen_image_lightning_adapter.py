from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import pytest
from repo_root import ROOT

SCRIPT = ROOT / "adapters/image/qwen-image-lightning-diffusers/qwen_image_lightning.py"
LOADER = importlib.machinery.SourceFileLoader("qwen_image_lightning", str(SCRIPT))
SPEC = importlib.util.spec_from_loader(LOADER.name, LOADER)
assert SPEC is not None
adapter = importlib.util.module_from_spec(SPEC)
sys.dont_write_bytecode = True
LOADER.exec_module(adapter)


class QwenImageLightningAdapterTests(unittest.TestCase):
    def test_prompt_contract_reads_exactly_one_bounded_utf8_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            inputs = Path(temporary)
            (inputs / "prompt.txt").write_text("  draw a red fox  \n", encoding="utf-8")
            previous = adapter._INPUT_DIR
            adapter._INPUT_DIR = inputs  # pyright: ignore[reportAttributeAccessIssue]
            try:
                assert adapter._prompt() == "draw a red fox"
                (inputs / "second.text").write_text("another", encoding="utf-8")
                with pytest.raises(SystemExit, match="exactly one"):
                    adapter._prompt()
            finally:
                adapter._INPUT_DIR = previous  # pyright: ignore[reportAttributeAccessIssue]


if __name__ == "__main__":
    unittest.main()
