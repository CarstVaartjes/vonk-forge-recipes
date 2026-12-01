"""AST source pins, checked without importing torch or SGLang."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path


def segment(text, qualname):
    node = ast.parse(text)
    for name in qualname.split("."):
        hits = [n for n in node.body if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name]
        if len(hits) != 1:
            raise ValueError(f"missing or ambiguous {qualname}")
        node = hits[0]
    start = min([node.lineno] + [n.lineno for n in node.decorator_list])
    return "".join(text.splitlines(keepends=True)[start-1:node.end_lineno])


def digest(text, qualname):
    return hashlib.sha256((text if qualname == "__file__" else segment(text, qualname)).encode()).hexdigest()


def check(root=None):
    from . import RehitFatal
    try:
        if root is None:
            root = list(importlib.util.find_spec("sglang").submodule_search_locations)[0]
        expected = json.loads(Path(__file__).with_name("sources.json").read_text())
        for path, names in expected.items():
            text = (Path(root) / path).read_text()
            for name, want in names.items():
                if digest(text, name) != want:
                    raise ValueError(f"{path}:{name} differs from pinned image")
    except Exception as exc:
        raise RehitFatal(f"inkling_rehit: compatibility check failed: {exc}; set INKLING_REHIT=0") from exc
