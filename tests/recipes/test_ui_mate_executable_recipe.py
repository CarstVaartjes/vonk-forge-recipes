from __future__ import annotations

import importlib.util
import sys
import types
import unittest

from repo_root import ROOT

ADAPTER = ROOT / "adapters/llm/ui-mate-vllm"


class UIMateExecutableRecipeTests(unittest.TestCase):
    def test_adapter_build_is_offline_and_never_executes_actions(self) -> None:
        dockerfile = (ADAPTER / "Dockerfile").read_text(encoding="utf-8")
        assert (
            "FROM docker.io/vllm/vllm-openai@sha256:e06f024cf1dd864a2f4b6e033b496807c55952404c14cf8c1b08e4ca9888597e"
            in dockerfile
        )
        for cache in ("HOME", "HF_HOME", "VLLM_CACHE_ROOT", "TRITON_CACHE_DIR"):
            assert cache in dockerfile
        runtime_wrapper = (ADAPTER / "vllm-wrapper.sh").read_text(encoding="utf-8")
        assert 'mkdir -p \\\n  "$HOME"' in runtime_wrapper
        for forbidden in ("curl ", "wget ", "git clone", "pip install", "uv pip"):
            assert forbidden not in dockerfile
        wrapper = (ADAPTER / "ui-mate-step.py").read_text(encoding="utf-8")
        assert "exec(" not in wrapper
        assert "pyautogui." not in wrapper

    def test_vendored_parser_scales_official_actions_without_actuating(self) -> None:
        pil = types.ModuleType("PIL")
        pil.Image = object()  # pyright: ignore[reportAttributeAccessIssue]
        previous_pil = sys.modules.get("PIL")
        previous_dont_write_bytecode = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        sys.modules["PIL"] = pil
        sys.path.insert(0, str(ADAPTER))
        try:
            spec = importlib.util.spec_from_file_location(
                "ui_mate_agent_test", ADAPTER / "agents/ui_mate_agent.py"
            )
            assert spec is not None
            assert spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            response = """<think>Inspect.</think><action>Click.</action>
<tool_call>
<function=computer_use>
<parameter=action>
left_click
</parameter>
<parameter=coordinate>
[500,250]
</parameter>
</function>
</tool_call>"""
            action, code = module.parse_response(response, 1920, 1080)
            assert action == "Click."
            assert code == ["pyautogui.click(960, 270)"]
        finally:
            sys.dont_write_bytecode = previous_dont_write_bytecode
            sys.path.remove(str(ADAPTER))
            if previous_pil is None:
                sys.modules.pop("PIL", None)
            else:
                sys.modules["PIL"] = previous_pil


if __name__ == "__main__":
    unittest.main()
