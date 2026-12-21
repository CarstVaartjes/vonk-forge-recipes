"""A reasoning recipe that serves a repository chat template must honour the switch.

The strength rule applies to every engine; the `<think>` rule to SGLang and to
the vLLM `glm47` parser. The opening tag is in the prompt, so
the output has none; the parser is forced from the chat template's
`enable_thinking` switch. A template that always writes `<think>` and ignores
the switch leaves the parser unforced for a request that turns thinking off,
and the end tag leaks into `content` (smoke case A391 on the GLM-5.3 EXL3
baseline; the vLLM K2 recipe with `glm47`). The switch is a per-request input,
never a recipe option.

Other vLLM parsers are not held to the rule: `glm45` on the proven NVFP4 recipes
(`glm-5-3-flash-nvfp4-spark-eugr-vllm-dual`, unswitched baked template) passed
A391 on hardware. A template baked into the HF weights cannot be checked
statically; A391 on hardware covers it.

A vendored `glm47` copy must be the model's own `chat_template.jinja` plus the
switch line and nothing else, proven against the sha256 in the Model document.
The #1906 SGLang copies also carry a multimodal edit, so they are not covered
by that byte check.

The Muse Glimmer template has no `<think>` tag: `render_reasoning` always writes
"Reasoning strength: high.", so a request with thinking off reasoned to
finish_reason=length with null content (smoke V7). Any repository template with a
"Reasoning strength" line must derive it from the switch.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from documents import model, recipe
from repo_root import ROOT

GENERATION_PROMPT = re.compile(
    r"add_generation_prompt\s*-?%\}(?P<tail>.*?)\{%-?\s*endif", re.DOTALL
)
SWITCH = re.compile(
    r"enable_thinking\s+is\s+defined\s+and\s+not\s+enable_thinking"
    r"|enable_thinking\s+is\s+not\s+defined\s+or\s+enable_thinking"
)
GLM_VLLM_PARSERS = {"glm47"}
SWITCH_LINE = (
    "<|assistant|>{{- '<think></think>' if "
    "(enable_thinking is defined and not enable_thinking) else '<think>' -}}"
)
UPSTREAM_LINE = "<|assistant|>{{- '<think>' -}}"
MUSE_TEMPLATES = sorted(
    (ROOT / "adapters").glob("*/*/vonk-muse-glimmer-chat-template.jinja")
)
MUSE_SERVED_PATH = "/opt/vonk/muse-glimmer-chat-template.jinja"
MUSE_UPSTREAM_SHA256 = (
    "114f55ebdc1804c1af371197b9fdf2d6bb925966c9dfe46b73782a71bc07965e"
)
MUSE_SWITCHED_RS = (
    "'low' if (enable_thinking is defined and not enable_thinking) or "
    "(thinking is defined and not thinking) else (reasoning_strength if "
    "reasoning_strength is defined and reasoning_strength else 'high')"
)
MUSE_UPSTREAM_RS = "reasoning_strength if reasoning_strength is defined and reasoning_strength else 'high'"
MUSE_15_SERVED_PATH = "/opt/vonk/muse-glimmer-1-5-chat-template.jinja"
MUSE_15_SWITCHED_LINE = (
    "{%- set reasoning_effort = 'low' if (enable_thinking is defined and not "
    "enable_thinking) or (thinking is defined and not thinking) else "
    "(reasoning_effort | default('xhigh', true)) -%}"
)
MUSE_15_UPSTREAM_LINE = (
    "{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}"
)


def _copied_templates(build_dir: Path) -> dict[str, Path]:
    """Container path -> repository file for each `COPY src dest` in the Dockerfile."""
    copies: dict[str, Path] = {}
    for line in (build_dir / "Dockerfile").read_text().splitlines():
        parts = [p for p in line.split() if not p.startswith("--")]
        if len(parts) == 3 and parts[0] == "COPY":
            copies[parts[2]] = build_dir / parts[1]
    return copies


def _reasoning_templates() -> tuple[list[tuple[str, str, str, str, Path]], list[str]]:
    found: list[tuple[str, str, str, str, Path]] = []
    baked: list[str] = []
    for path in sorted((ROOT / "recipes").glob("*.json")):
        recipe = json.loads(path.read_text())
        runtime = recipe.get("runtime", {})
        args = {a["name"]: a.get("value") for a in runtime.get("arguments", [])}
        template = args.get("chat-template")
        build = recipe.get("execution", {}).get("build", {})
        context = build.get("context", {}).get("path")
        if not (args.get("reasoning-parser") and template and context):
            continue
        source = _copied_templates(ROOT / context).get(str(template))
        if source is not None:
            found.append(
                (
                    path.stem,
                    runtime.get("engine", ""),
                    str(args["reasoning-parser"]),
                    str(template),
                    source,
                )
            )
        elif runtime.get("engine") == "sglang":
            baked.append(f"{path.stem}: {template}")
    return found, baked


def test_reasoning_templates_honour_enable_thinking() -> None:
    templates, baked = _reasoning_templates()
    assert not baked, (
        "template must be a repository file so the thinking switch can be checked: "
        + "; ".join(baked)
    )
    for slug, engine, parser, _, source in templates:
        text = source.read_text()
        if "Reasoning strength" in text:
            assert SWITCH.search(text), (
                f"{slug}: {source.relative_to(ROOT)} writes a reasoning strength "
                "without the enable_thinking switch"
            )
        prompts = GENERATION_PROMPT.findall(text)
        tail = prompts[-1] if prompts else ""
        if (engine == "sglang" or parser in GLM_VLLM_PARSERS) and "<think>" in tail:
            assert SWITCH.search(tail), (
                f"{slug}: {source.relative_to(ROOT)} opens <think> in the generation "
                "prompt without the enable_thinking switch"
            )


def test_reasoning_strength_templates_honour_the_switch() -> None:
    for path in sorted((ROOT / "adapters").rglob("*.jinja")):
        text = path.read_text()
        if "Reasoning strength" in text:
            assert SWITCH.search(text), (
                f"{path.relative_to(ROOT)} writes a reasoning strength without the "
                "enable_thinking switch"
            )


def test_muse_template_differs_from_upstream_only_in_the_switch() -> None:
    served = {
        source
        for _, _, _, template, source in _reasoning_templates()[0]
        if template == MUSE_SERVED_PATH
    }
    assert served
    assert served == set(MUSE_TEMPLATES)
    for path in MUSE_TEMPLATES:
        ours = path.read_bytes()
        assert ours.count(MUSE_SWITCHED_RS.encode()) == 1
        upstream = ours.replace(MUSE_SWITCHED_RS.encode(), MUSE_UPSTREAM_RS.encode())
        assert hashlib.sha256(upstream).hexdigest() == MUSE_UPSTREAM_SHA256
    assert len({p.read_bytes() for p in MUSE_TEMPLATES}) == 1


def _published_template_shas(slug: str) -> set[str]:
    return {
        file.sha256
        for selection in recipe(slug).models
        for file in model(selection.model.slug).files
        if file.path == "chat_template.jinja"
    }


def _assert_models_own_plus_switch(selected, switched: str, upstream_line: str) -> None:
    """Reverting the switch line must give the exact bytes of the template in the
    recipe's Model document, so a refreshed model revision turns this red until
    the copy is re-derived from it."""
    checked = 0
    for slug, _, _, _, source in selected:
        text = source.read_bytes().decode()
        if switched not in text:
            continue
        assert text.count(switched) == 1, source
        upstream = hashlib.sha256(
            text.replace(switched, upstream_line).encode()
        ).hexdigest()
        assert upstream in _published_template_shas(slug), (
            f"{slug}: {source.relative_to(ROOT)} without the switch line is not the "
            "chat_template.jinja of the recipe's model; re-derive it from the model"
        )
        checked += 1
    assert checked


def test_glm47_template_is_the_models_own_plus_the_switch() -> None:
    templates = _reasoning_templates()[0]
    _assert_models_own_plus_switch(
        [t for t in templates if t[2] in GLM_VLLM_PARSERS], SWITCH_LINE, UPSTREAM_LINE
    )


def test_muse_15_template_is_the_models_own_plus_the_switch() -> None:
    templates = _reasoning_templates()[0]
    _assert_models_own_plus_switch(
        [t for t in templates if t[3] == MUSE_15_SERVED_PATH],
        MUSE_15_SWITCHED_LINE,
        MUSE_15_UPSTREAM_LINE,
    )


MUSE_TENSORFOLD_TEMPLATE = (
    ROOT
    / "adapters/llm/mia-muse-glimmer-1-5-tensorfold-single"
    / "vonk-muse-glimmer-1-5-tensorfold-chat-template.jinja"
)
# The creator's scripts/chat_template.jinja at MiaAI-Lab/Muse-Glimmer-1.5-DGX-Spark 85b03b3d (git blob sha).
MUSE_TENSORFOLD_CREATOR_BLOB = "76a8ea5ef18109e17559995eb7539577728ef188"
BARE_ASSISTANT_BRANCH = (
    "    {%- elif tools and (tool_choice is not defined or tool_choice != 'none') -%}\n"
    "        {{- '<|start|>assistant' -}}\n"
)
PRE_OPENED_USER = re.compile(r"'<\|start\|>assistant to=(?!self\b)\w+<\|message\|>'")


def test_no_template_pre_opens_a_recipient_when_tools_can_be_called() -> None:
    """A generation prompt that opens `to=user` for callable tools leaves the model unable to address one."""
    for path in sorted((ROOT / "adapters").glob("**/*.jinja")):
        text = path.read_text()
        if "add_generation_prompt" not in text:
            continue
        tail = text[text.rindex("add_generation_prompt") :]
        for match in PRE_OPENED_USER.finditer(tail):
            gate = tail[: match.start()].rsplit("{%-", 2)[-2:]
            assert any("tools" in g and "'none'" in g for g in gate), (
                f"{path.relative_to(ROOT)} pre-opens a recipient for callable tools"
            )


def test_muse_tensorfold_template_is_the_creators_plus_the_tool_gate() -> None:
    ours = MUSE_TENSORFOLD_TEMPLATE.read_text()
    assert ours.count(BARE_ASSISTANT_BRANCH) == 1
    creator = ours.replace(BARE_ASSISTANT_BRANCH, "").encode()
    blob = hashlib.sha1(
        b"blob %d\0" % len(creator) + creator, usedforsecurity=False
    ).hexdigest()
    assert blob == MUSE_TENSORFOLD_CREATOR_BLOB
